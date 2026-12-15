"""Voice-tone prosody analyzer & adaptive user-emotion sensing for Aiko.

Combines 3 signals without extra cloud API calls:
1. Acoustic prosody from raw 16kHz PCM microphone audio:
   - Loudness & dynamic range (RMS mean/std)
   - Fundamental voice pitch F0 median & intonation spread (autocorrelation, 75..420 Hz)
   - Speaking tempo / syllable rate (2..9 Hz energy-envelope peaks per second) & pause ratio
   - Spectral centroid (voice brightness / tension vs soft / muffled fatigue)
2. Self-calibrating personal voice baseline stored in SQLite (`state['voice_baseline']`),
   so Aiko compares your voice today against *your own* normal pitch & volume.
3. Feedback learning: if you confirm or correct her mood guess (e.g., "khuya nên nói nhỏ thôi,
   không phải buồn đâu"), she stores a calibration rule in SQLite `facts` and adjusts!
"""
import datetime as dt
import math
import re

import numpy as np

from riko import memory
from riko.wake import fold_ascii

BASELINE_KEY = "voice_baseline_v1"

_LEX_TIRED = (
    "met", "duoi", "buon ngu", "kiet suc", "oai", "dau dau", "moi",
    "tired", "exhausted", "sleepy", "drained", "burned out", "burnt out",
)
_LEX_SAD = (
    "buon", "chan qua", "co don", "tui than", "te qua", "that vong", "nan",
    "sad", "lonely", "depressed", "upset", "down", "miserable",
)
_LEX_STRESSED = (
    "buc", "cang thang", "ap luc", "deadline", "loi hoai", "dien mat", "kho chiu", "cay",
    "stressed", "frustrated", "annoyed", "angry", "overwhelmed", "ugh",
)
_LEX_HAPPY = (
    "vui", "tuyet", "ngon", "haha", "hehe", "hanh phuc", "thanh cong", "xong roi", "yay",
    "happy", "awesome", "great", "excited", "nice", "love it",
)

# Phrases where user corrects a sad/tired misread (e.g. speaking quietly at night or focusing)
_QUIET_NOT_SAD_PATTERNS = (
    "khong phai buon",
    "khong buon dau",
    "khong met dau",
    "chi noi nho",
    "khuya nen noi nho",
    "dem nen noi nho",
    "dang tap trung",
    "binh thuong ma",
    "toi on ma",
    "not sad",
    "not tired",
    "just speaking quietly",
    "just whispering",
    "i'm fine just",
    "im fine just",
)


def extract_prosody(pcm: np.ndarray, sample_rate: int = 16000) -> dict:
    """Compute acoustic voice features from a 1D float32 mono audio signal."""
    if pcm is None or len(pcm) < int(sample_rate * 0.35):
        return {}

    x = np.asarray(pcm, dtype=np.float32)
    x = x - float(np.mean(x))

    frame_len = int(sample_rate * 0.03)  # 30ms
    hop = int(sample_rate * 0.015)       # 15ms
    if len(x) < frame_len * 3:
        return {}

    n_frames = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx]
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-10)

    noise_floor = float(np.percentile(frame_rms, 15))
    voice_mask = frame_rms > max(0.010, noise_floor * 2.2)
    voiced_count = int(np.sum(voice_mask))
    if voiced_count < 5:
        return {}

    # Trim leading/trailing silence to measure true utterance span & internal pause ratio
    active_indices = np.where(voice_mask)[0]
    first_i, last_i = int(active_indices[0]), int(active_indices[-1])
    span_frames = max(1, last_i - first_i + 1)
    utterance_sec = (span_frames * hop + frame_len) / sample_rate
    pause_ratio = float(1.0 - (voiced_count / span_frames))

    voiced_rms = frame_rms[voice_mask]
    rms_mean = float(np.mean(voiced_rms))
    rms_std = float(np.std(voiced_rms))

    # Fundamental frequency (F0) via normalized autocorrelation on voiced frames (75..420 Hz)
    min_lag = int(sample_rate / 420)
    max_lag = int(sample_rate / 75)
    pitches = []
    win = np.hanning(frame_len).astype(np.float32)
    # Subsample up to 45 voiced frames so latency stays < 4ms
    voiced_frames = frames[voice_mask]
    if len(voiced_frames) > 45:
        step = max(1, len(voiced_frames) // 45)
        voiced_frames = voiced_frames[::step]

    n_fft = 1 << (frame_len * 2 - 1).bit_length()
    for vf in voiced_frames:
        vw = vf * win
        energy0 = float(np.dot(vw, vw))
        if energy0 < 1e-6:
            continue
        spec = np.fft.rfft(vw, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        acf /= energy0
        search = acf[min_lag : max_lag + 1]
        if len(search) == 0:
            continue
        best_off = int(np.argmax(search))
        peak_val = float(search[best_off])
        if peak_val >= 0.34:
            lag = min_lag + best_off
            pitches.append(sample_rate / lag)

    pitch_median = float(np.median(pitches)) if len(pitches) >= 3 else 0.0
    pitch_iqr = float(np.percentile(pitches, 75) - np.percentile(pitches, 25)) if len(pitches) >= 4 else 0.0

    # Syllable tempo: count smoothed RMS envelope peaks inside active speech span
    env = frame_rms[first_i : last_i + 1]
    if len(env) >= 7:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        smooth_env = np.convolve(env, kernel, mode="same")
        thresh = max(0.012, float(np.mean(smooth_env)) * 0.72)
        peaks = 0
        last_peak = -6
        for k in range(1, len(smooth_env) - 1):
            if (k - last_peak) >= 5 and smooth_env[k] > thresh and smooth_env[k] >= smooth_env[k - 1] and smooth_env[k] > smooth_env[k + 1]:
                peaks += 1
                last_peak = k
        tempo_hz = float(peaks / max(0.45, utterance_sec))
    else:
        tempo_hz = 2.8

    # Spectral centroid (voice brightness)
    active_pcm = x[first_i * hop : min(len(x), last_i * hop + frame_len)]
    sp = np.abs(np.fft.rfft(active_pcm * np.hanning(len(active_pcm))))
    fr = np.fft.rfftfreq(len(active_pcm), d=1.0 / sample_rate)
    centroid_hz = float(np.sum(fr * sp) / (np.sum(sp) + 1e-8))

    return {
        "rms_mean": round(rms_mean, 5),
        "rms_std": round(rms_std, 5),
        "pitch_hz": round(pitch_median, 1),
        "pitch_iqr": round(pitch_iqr, 1),
        "tempo_hz": round(tempo_hz, 2),
        "pause_ratio": round(pause_ratio, 3),
        "centroid_hz": round(centroid_hz, 1),
        "duration_sec": round(utterance_sec, 2),
    }


def _load_baseline() -> dict:
    return memory.get_state_json(
        BASELINE_KEY,
        default={
            "samples": 0,
            "rms_mean": 0.045,
            "pitch_hz": 165.0,
            "tempo_hz": 3.2,
            "centroid_hz": 950.0,
            "night_quiet_calibrated": False,
        },
    )


def _update_baseline(base: dict, feat: dict) -> dict:
    if not feat:
        return base
    n = int(base.get("samples", 0))
    alpha = 0.35 if n < 4 else 0.12
    base["rms_mean"] = round((1 - alpha) * base["rms_mean"] + alpha * feat["rms_mean"], 5)
    if feat.get("pitch_hz", 0) > 60:
        if n == 0:
            base["pitch_hz"] = feat["pitch_hz"]
        else:
            base["pitch_hz"] = round((1 - alpha) * base["pitch_hz"] + alpha * feat["pitch_hz"], 1)
    base["tempo_hz"] = round((1 - alpha) * base["tempo_hz"] + alpha * feat["tempo_hz"], 2)
    base["centroid_hz"] = round((1 - alpha) * base["centroid_hz"] + alpha * feat["centroid_hz"], 1)
    base["samples"] = n + 1
    # Persist gently without forcing immediate cloud backup every single turn
    memory.set_state_json(BASELINE_KEY, base, mark_dirty=(n % 5 == 0))
    return base


def _check_feedback_learning(user_text: str, base: dict, now_hour: int):
    """Learn when the user corrects or explains their tone of voice."""
    folded = fold_ascii(user_text)
    if not folded:
        return
    if any(pat in folded for pat in _QUIET_NOT_SAD_PATTERNS):
        is_night = now_hour >= 22 or now_hour < 6
        if is_night or "khuya" in folded or "dem" in folded or "nho" in folded or "quiet" in folded:
            base["night_quiet_calibrated"] = True
            memory.set_state_json(BASELINE_KEY, base, mark_dirty=True)
            memory.upsert_fact(
                "mood_calibration",
                "quiet_voice_habit",
                "When the user speaks softly (especially at night or while focusing), they are keeping quiet, NOT sad or upset.",
                confidence=1.0,
            )
            print("[prosody] Learned user mood calibration: soft/night voice != sad.")
        else:
            memory.upsert_fact(
                "mood_calibration",
                "calm_baseline_note",
                f"User clarified their calm/low-key tone is normal for them ({user_text.strip()[:90]}).",
                confidence=0.95,
            )


def analyze_user_mood(pcm: np.ndarray, user_text: str, sample_rate: int = 16000) -> dict:
    """Analyze voice acoustics + text + personal baseline to infer the user's current emotional state.

    Returns dict with `mood`, `confidence`, `prompt_hint`, and `features`.
    """
    now_hour = dt.datetime.now().hour
    base = _load_baseline()
    _check_feedback_learning(user_text, base, now_hour)

    feat = extract_prosody(pcm, sample_rate=sample_rate) if pcm is not None else {}
    folded = f" {fold_ascii(user_text)} "

    scores = {
        "calm": 0.35,
        "happy": 0.0,
        "tired": 0.0,
        "sad": 0.0,
        "stressed": 0.0,
    }
    cues = []

    if feat and base.get("samples", 0) >= 2:
        e_rel = feat["rms_mean"] / max(0.008, base["rms_mean"])
        t_rel = feat["tempo_hz"] / max(1.2, base["tempo_hz"])
        c_rel = feat["centroid_hz"] / max(300.0, base["centroid_hz"])
        p_st = 0.0
        if feat["pitch_hz"] > 60 and base["pitch_hz"] > 60:
            p_st = 12.0 * math.log2(feat["pitch_hz"] / base["pitch_hz"])

        is_late_night = now_hour >= 23 or now_hour < 5
        night_quiet_ok = base.get("night_quiet_calibrated", False) and is_late_night

        if e_rel < 0.70 and not night_quiet_ok:
            scores["tired"] += 0.32
            scores["sad"] += 0.22
            cues.append("softer volume than usual")
        elif e_rel > 1.32:
            scores["stressed"] += 0.24
            scores["happy"] += 0.20
            cues.append("louder/stronger voice")

        if p_st <= -1.6 and not night_quiet_ok:
            scores["sad"] += 0.26
            scores["tired"] += 0.22
            cues.append("lower pitch than usual")
        elif p_st >= 1.7:
            if feat["pitch_iqr"] >= 26:
                scores["happy"] += 0.30
                cues.append("bright expressive pitch")
            else:
                scores["stressed"] += 0.26
                cues.append("tense raised pitch")

        if t_rel < 0.78 or feat["pause_ratio"] > 0.38:
            scores["tired"] += 0.24
            scores["sad"] += 0.16
            cues.append("slower pace / more pauses")
        elif t_rel > 1.25:
            scores["stressed"] += 0.22
            scores["happy"] += 0.16
            cues.append("fast speaking pace")

        if c_rel < 0.82 and not night_quiet_ok:
            scores["tired"] += 0.15
        elif c_rel > 1.20 and e_rel > 1.15:
            scores["stressed"] += 0.18

        if is_late_night:
            scores["tired"] += 0.14

    # Lexical cues (high precision anchor)
    if any(f" {w} " in folded or folded.strip().startswith(w) for w in _LEX_TIRED):
        scores["tired"] += 0.55
        cues.append("mentioned feeling tired")
    if any(f" {w} " in folded or folded.strip().startswith(w) for w in _LEX_SAD):
        scores["sad"] += 0.58
        cues.append("expressed sadness/low mood")
    if any(f" {w} " in folded or folded.strip().startswith(w) for w in _LEX_STRESSED):
        scores["stressed"] += 0.55
        cues.append("expressed stress/frustration")
    if any(f" {w} " in folded or folded.strip().startswith(w) for w in _LEX_HAPPY):
        scores["happy"] += 0.52
        cues.append("upbeat/happy wording")

    best_mood = max(scores, key=scores.get)
    raw_score = scores[best_mood]
    conf = round(min(0.96, raw_score / (raw_score + 0.42)), 2) if best_mood != "calm" else 0.65

    # Only update neutral baseline when the user isn't strongly emotional, so baseline stays true-neutral!
    if feat and (best_mood == "calm" or raw_score < 0.52):
        _update_baseline(base, feat)
    elif feat and base.get("samples", 0) < 3:
        _update_baseline(base, feat)

    if best_mood != "calm" and raw_score >= 0.44:
        memory.record_mood_observation(
            detected_mood=best_mood,
            confidence=conf,
            pitch_hz=feat.get("pitch_hz", 0.0),
            energy_rms=feat.get("rms_mean", 0.0),
            tempo_hz=feat.get("tempo_hz", 0.0),
            note=", ".join(cues[:3]),
        )

    cue_str = f" ({', '.join(cues[:3])})" if cues else ""
    if best_mood == "calm" or raw_score < 0.42:
        hint = "[User mood signal: calm/normal tone.]"
        best_mood = "calm"
    elif best_mood == "tired":
        hint = (
            f"[User mood signal: sounds TIRED / low-energy{cue_str} (confidence {conf}). "
            "Soften your attitude—be gentle, warm, and considerate without nagging.]"
        )
    elif best_mood == "sad":
        hint = (
            f"[User mood signal: sounds DOWN / SAD{cue_str} (confidence {conf}). "
            "Drop any teasing sharpness—respond with quiet, genuine warmth and empathy.]"
        )
    elif best_mood == "stressed":
        hint = (
            f"[User mood signal: sounds STRESSED / FRUSTRATED{cue_str} (confidence {conf}). "
            "Stay calm, supportive, and grounded to help ease their tension.]"
        )
    else:
        hint = (
            f"[User mood signal: sounds UPBEAT / HAPPY{cue_str} (confidence {conf}). "
            "Match their bright, lively energy!]"
        )

    return {
        "mood": best_mood,
        "confidence": conf,
        "cues": cues,
        "prompt_hint": hint,
        "features": feat,
    }
