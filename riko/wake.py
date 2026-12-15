"""Hands-free wake-word & conversational intent matching (Vietnamese + English).

Provides:
1. Local NumPy human-voice spectral gate (`is_likely_human_speech`) so desk bumps,
   keyboard clicks, fan hum, and short coughs are filtered locally at 0 API cost.
2. Fuzzy phonetic wake-name matching (`match_wake_word`) catching "Aiko", "Aiko ơi",
   "Hey Aiko", "Ê Aiko", and common Whisper phonetic drifts ("Ai cô", "Aico", "Ayko", "Iko").
3. Quiet/DND voice commands ("im lặng một lát", "đừng làm phiền") and natural conversation
   sign-offs ("thôi nhé", "cảm ơn nhé", "tạm biệt", "that's all") for hands-free follow-up windows.
"""
from difflib import SequenceMatcher
import re
import unicodedata

import numpy as np

# Exact single-token wake aliases after ASCII folding
_EXACT_WAKE_TOKENS = {
    "aiko", "aico", "ayko", "aikko", "eiko", "eyko", "aigo", "aiiko",
}
# Short phonetic drifts that count as wake words when spoken with a call/greeting particle
# or right at the start of an utterance (e.g., "iko", "ai co", "ai ko")
_CALL_PREFIXES = {
    "hey", "hi", "hello", "yo", "oi", "nay", "ne", "e", "alo", "dear", "ok", "okay",
}
_CALL_SUFFIXES = {
    "oi", "a", "nha", "nhe", "ơi", "à", "ơi", "ha", "chan", "san",
}

_SIGNOFF_PHRASES = (
    "thoi nhe",
    "vay thoi nhe",
    "duoc roi cam on",
    "cam on nhe",
    "cam on aiko",
    "tam biet",
    "bye aiko",
    "goodbye",
    "talk to you later",
    "talk later",
    "that's all",
    "thats all",
    "stop listening",
    "nghi nhe",
)

_QUIET_PHRASES = (
    "im lang mot lat",
    "yen lang mot lat",
    "yen lang nhe",
    "dung lam phien",
    "trat tu nhe",
    "do not disturb",
    "be quiet for a bit",
    "quiet mode",
    "mute proactive",
)


def fold_ascii(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics & punctuation for robust phonetic matching."""
    if not text:
        return ""
    s = text.lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_likely_human_speech(pcm: np.ndarray, sample_rate: int = 16000) -> bool:
    """Local acoustic pre-filter before calling Whisper ASR during passive background listening.

    Rejects clicks, keyboard clatter, steady fan hum, and brief thuds at 0 API cost.
    """
    if pcm is None or len(pcm) < int(sample_rate * 0.38):
        return False

    rms = float(np.sqrt(np.mean(np.square(pcm))))
    if rms < 0.009:
        return False

    # Count active 40ms frames above adaptive floor
    frame_len = int(sample_rate * 0.04)
    n_frames = len(pcm) // frame_len
    if n_frames < 9:
        return False
    frames = pcm[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    noise_est = float(np.percentile(frame_rms, 20))
    voiced_frames = int(np.sum(frame_rms > max(0.012, noise_est * 2.1)))
    # Require at least ~0.32s of actual voiced energy (rejects single keyboard/mouse snaps)
    if voiced_frames < 8:
        return False

    # Check speech formant band energy concentration (110 Hz .. 3500 Hz)
    seg = pcm[: min(len(pcm), sample_rate * 3)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate)
    total_e = float(np.sum(spec)) + 1e-8
    speech_e = float(np.sum(spec[(freqs >= 110) & (freqs <= 3500)]))
    if (speech_e / total_e) < 0.42:
        return False

    # Require amplitude modulation (syllabic variance) so flat fan/AC drone is ignored
    crest_var = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-6))
    return crest_var >= 0.22


def match_wake_word(transcript: str, character_name: str = "Aiko") -> tuple[bool, str]:
    """Check whether `transcript` addresses Aiko.

    Returns `(matched, cleaned_text)` where `cleaned_text` keeps the full natural message
    (or normalizes misheard 'Ai cô' -> 'Aiko' so the LLM sees her proper name).
    """
    raw = (transcript or "").strip()
    if not raw:
        return False, ""

    folded = fold_ascii(raw)
    if not folded:
        return False, ""

    target = fold_ascii(character_name) or "aiko"
    tokens = folded.split()
    head = tokens[:8]  # Wake address nearly always appears within the first 8 words

    # 1. Direct token match ("aiko", "aico", "ayko", etc.)
    for idx, tok in enumerate(head):
        if tok == target or tok in _EXACT_WAKE_TOKENS:
            return True, raw
        if len(tok) >= 4 and SequenceMatcher(None, tok, target).ratio() >= 0.80:
            return True, raw

    # 2. Two-syllable split common in Vietnamese Whisper ("ai ko", "ai co", "hai ko", "ey ko")
    for idx in range(len(head) - 1):
        pair = head[idx] + head[idx + 1]
        if pair in ("aiko", "aico", "ayko", "haiko", "eyko", "eiko"):
            # Note: in Vietnamese "ai có ..." can mean "who has ...", so verify call context:
            # matched if at start followed by call particle ("ai cô ơi"), preceded by greeting ("ê ai cô", "này ai cô"),
            # or standalone short call ("ai cô", "ai ko")!
            prev_tok = head[idx - 1] if idx > 0 else ""
            next_tok = head[idx + 2] if idx + 2 < len(head) else ""
            raw_lower = raw.lower()
            is_who_has_question = ("ai có " in raw_lower) and prev_tok not in _CALL_PREFIXES and next_tok not in _CALL_SUFFIXES
            if not is_who_has_question:
                normalized = re.sub(r"(?i)\b(ai\s*c[oôơ]|ai\s*ko|aico)\b", character_name, raw, count=1)
                return True, normalized

    # 3. Clipped initial vowel ("iko" right at start or after "hey/ê/này")
    for idx, tok in enumerate(head[:4]):
        if tok == "iko":
            prev_tok = head[idx - 1] if idx > 0 else ""
            next_tok = head[idx + 1] if idx + 1 < len(head) else ""
            if idx == 0 or prev_tok in _CALL_PREFIXES or next_tok in _CALL_SUFFIXES:
                normalized = re.sub(r"(?i)\biko\b", character_name, raw, count=1)
                return True, normalized

    return False, raw


def is_conversation_signoff(transcript: str) -> bool:
    """Return True if the user is politely ending the active follow-up conversation window."""
    folded = fold_ascii(transcript)
    if not folded:
        return False
    if folded in ("thoi", "bye", "stop", "nghi", "tam biet"):
        return True
    return any(p in folded for p in _SIGNOFF_PHRASES)


def detect_quiet_command(transcript: str) -> bool:
    """Return True if the user asks Aiko to stay quiet / enter Do-Not-Disturb mode."""
    folded = fold_ascii(transcript)
    if not folded:
        return False
    return any(p in folded for p in _QUIET_PHRASES)
