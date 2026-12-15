r"""Aiko 24/7 Desktop Assistant for Windows (Patch 1.2).

- Lives quietly in the Windows System Tray (0% UI/GPU when idle).
- Hands-Free Wake Word ("Aiko", "Aiko ơi", "Hey Aiko") + 18s natural follow-up conversation window,
  alongside global hotkeys Alt+Space / Ctrl+Shift+Space / Ctrl+Shift+A.
- Acoustic Voice-Tone Prosody & Emotion Sensing (`riko/prosody.py`) + Self-Calibrating User Baseline.
- Inner Consciousness & Polite Proactive Initiative (`riko/affect.py`) with fullscreen & DND guardrails.
- Automatic SQLite memory backup to Google Drive + D:\Aiko_Memory_Backup & OTA updates from Codespaces.
"""
import argparse
import collections
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import webbrowser
try:
    import winreg
except ImportError:
    winreg = None

# Ensure project root is on sys.path and redirect windowless pythonw.exe output before heavy imports
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if sys.stdout is None or sys.stderr is None:
    _log_dir = _PROJECT_ROOT / "memory"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_fp = open(_log_dir / "aiko_daemon.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fp
    if sys.stderr is None:
        sys.stderr = _log_fp

import numpy as np
from PIL import Image, ImageDraw
import pystray
import sounddevice as sd
import soundfile as sf

from main import (
    build_flip_prompt,
    build_hand_prompt,
    build_pat_prompt,
    infer_pose_from_dialogue,
    pick_curiosity_topic,
)
from riko import affect, asr, learner, llm, memory, prosody, tts, updater, viewer, vrm_inspect, wake
from riko.config import ROOT, load_config
from riko.overlay import LineWaveOverlay

RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_REG_NAME = "AikoAssistant247"
PREFS_KEY = "desktop_prefs_v1"

# Win32 Hotkey constants
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
VK_A = 0x41


def _compute_spectral_bands(mono_chunk: np.ndarray, sample_rate: int):
    """Extract normalized (rms, low, mid, high) levels in 0..1.3 for the 60 FPS Line Wave."""
    if mono_chunk is None or len(mono_chunk) == 0:
        return 0.0, 0.0, 0.0, 0.0
    rms = float(np.sqrt(np.mean(np.square(mono_chunk))))
    norm_rms = min(1.3, rms * 5.2)
    if len(mono_chunk) < 64:
        return norm_rms, norm_rms, norm_rms * 0.7, norm_rms * 0.4

    win = mono_chunk * np.hanning(len(mono_chunk))
    spec = np.abs(np.fft.rfft(win))
    freqs = np.fft.rfftfreq(len(mono_chunk), d=1.0 / sample_rate)
    total = float(np.sum(spec)) + 1e-6

    low = float(np.sum(spec[(freqs >= 80) & (freqs < 420)])) / total
    mid = float(np.sum(spec[(freqs >= 420) & (freqs < 1800)])) / total
    high = float(np.sum(spec[(freqs >= 1800) & (freqs <= 5500)])) / total

    gain = min(1.4, norm_rms * 1.45)
    return (
        norm_rms,
        min(1.4, gain * (0.4 + low * 1.9)),
        min(1.4, gain * (0.3 + mid * 2.2)),
        min(1.4, gain * (0.2 + high * 2.8)),
    )


def _make_tray_icon_image(size=64) -> Image.Image:
    """Draw a crisp rounded dark-rose System Tray icon with an audio Line Wave emblem."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((2, 2, size - 3, size - 3), radius=16, fill=(15, 23, 42, 255), outline=(244, 63, 94, 255), width=3)

    cy = size // 2
    heights = [4, 10, 18, 12, 22, 14, 8, 4]
    xs = np.linspace(13, size - 13, len(heights))
    pts = []
    for idx, (x, h) in enumerate(zip(xs, heights)):
        sign = -1 if idx % 2 == 0 else 1
        pts.append((float(x), float(cy + sign * h * 0.65)))
    draw.line([(9, cy), *pts, (size - 9, cy)], fill=(251, 113, 133, 255), width=4, joint="curve")
    return img


def is_autostart_enabled() -> bool:
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, RUN_REG_NAME)
            return bool(val)
    except OSError:
        return False


def set_autostart(enable: bool):
    if winreg is None:
        return
    vbs_launcher = ROOT / "start_aiko_247.vbs"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
        if enable:
            cmd = f'wscript.exe "{vbs_launcher}"'
            winreg.SetValueEx(key, RUN_REG_NAME, 0, winreg.REG_SZ, cmd)
        else:
            try:
                winreg.DeleteValue(key, RUN_REG_NAME)
            except FileNotFoundError:
                pass


def _current_win32_desktop_name() -> str:
    if os.name != "nt":
        return "posix"
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u32.GetThreadDesktop.argtypes = [wintypes.DWORD]
        u32.GetThreadDesktop.restype = wintypes.HANDLE
        hdesk = u32.GetThreadDesktop(k32.GetCurrentThreadId())
        buf = ctypes.create_unicode_buffer(256)
        needed = wintypes.DWORD(0)
        u32.GetUserObjectInformationW(hdesk, 2, buf, ctypes.sizeof(buf), ctypes.byref(needed))
        return buf.value or "unknown"
    except Exception:
        return "unknown"


class AikoDesktopDaemon:
    def __init__(self, cfg, show_startup_wave=True, updated_sha="", mutex_handle=None):
        self.cfg = cfg
        self.name = cfg.get("name", "Aiko")
        self.overlay = LineWaveOverlay(on_cancel=self.cancel_current_action, avatar_url="http://127.0.0.1:8080")
        self.stop_event = threading.Event()
        self._mutex_handle = mutex_handle
        self.updated_sha = updated_sha

        aw = cfg.get("awareness") or {}
        self.hands_free_enabled = bool(aw.get("hands_free_wake", True))
        self.followup_window_sec = max(5.0, float(aw.get("followup_window_sec", 18.0)))

        self._rec_lock = threading.Lock()
        self._manual_summon = False
        self._pending_manual_summon = False
        self._manual_stop_now = False
        self._rec_cancelled = False
        self._capturing_utt = False
        self._followup_until = 0.0
        self._post_speak_mute_until = 0.0

        self._playback_abort = threading.Event()
        self._busy_turn = threading.Event()

        self._hotkey_thread_id = None
        self._active_hotkeys = []
        self.tray_icon = None
        self.show_startup_wave = show_startup_wave

    def _load_prefs(self):
        prefs = memory.get_state_json(PREFS_KEY)
        if isinstance(prefs, dict) and "hands_free_wake" in prefs:
            self.hands_free_enabled = bool(prefs["hands_free_wake"])

    def _save_prefs(self):
        memory.set_state_json(PREFS_KEY, {"hands_free_wake": self.hands_free_enabled}, mark_dirty=True)

    @property
    def _is_actively_interacting(self) -> bool:
        return (
            self._busy_turn.is_set()
            or self._manual_summon
            or self._capturing_utt
            or (time.monotonic() < self._followup_until)
        )

    # ── Unified Single-Stream Mic Monitor (Hands-Free "Aiko" Wake + Follow-Up + Alt+Space) ──

    def toggle_listen(self):
        with self._rec_lock:
            if self._manual_summon:
                # Second press finishes & sends immediately
                self._manual_stop_now = True
                return
            if self._busy_turn.is_set():
                # Interrupt ongoing speech playback and immediately listen after abort
                self._pending_manual_summon = True
                self._playback_abort.set()
                return
            self._manual_summon = True
            self._manual_stop_now = False
            self._rec_cancelled = False

    def cancel_current_action(self):
        with self._rec_lock:
            self._rec_cancelled = True
            self._manual_stop_now = True
            self._manual_summon = False
            self._pending_manual_summon = False
            self._followup_until = 0.0
        self._playback_abort.set()

    def _always_on_mic_loop(self):
        """Single owner of `sd.InputStream` handling passive wake-word, follow-up window, and manual Alt+Space."""
        sr = asr.SAMPLE_RATE
        block_dur = 0.04  # 40ms blocks (25 Hz)
        block_size = int(sr * block_dur)
        last_reject_mono = 0.0

        while not self.stop_event.is_set():
            # Wait while Aiko is thinking/speaking or during the 380ms post-speaker reverb guard
            now_m = time.monotonic()
            if self._busy_turn.is_set() or now_m < self._post_speak_mute_until:
                time.sleep(0.06)
                continue

            with self._rec_lock:
                if self._pending_manual_summon:
                    self._pending_manual_summon = False
                    self._manual_summon = True
                    self._manual_stop_now = False
                    self._rec_cancelled = False
                want_stream = (
                    self._manual_summon
                    or (now_m < self._followup_until)
                    or self.hands_free_enabled
                )

            if not want_stream:
                time.sleep(0.12)
                continue

            q = collections.deque(maxlen=800)
            preroll = collections.deque(maxlen=12)  # 0.48s pre-roll preserves initial "Ai-" of "Aiko"
            utt_chunks = []
            speech_frames = 0
            silence_sec = 0.0
            active_utt_sec = 0.0
            manual_wait_sec = 0.0
            noise_floor = 0.007
            active_mode = "passive"  # 'passive' | 'followup' | 'manual'
            overlay_mode_shown = ""

            def _mic_cb(indata, _frames, _time_info, _status):
                q.append(indata[:, 0].copy())

            stream_payload = None
            try:
                with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block_size, callback=_mic_cb):
                    while not self.stop_event.is_set() and not self._busy_turn.is_set():
                        if not q:
                            time.sleep(0.015)
                            # Check follow-up expiration even during quiet moments
                            now_m = time.monotonic()
                            with self._rec_lock:
                                is_man = self._manual_summon
                                in_fu = now_m < self._followup_until
                            if not is_man and not in_fu and overlay_mode_shown == "followup" and speech_frames < 3:
                                self.overlay.set_state("idle", auto_hide_sec=0.2)
                                overlay_mode_shown = ""
                                if not self.hands_free_enabled:
                                    break
                            continue

                        chunk = q.popleft()
                        now_m = time.monotonic()

                        with self._rec_lock:
                            if self._rec_cancelled:
                                self._rec_cancelled = False
                                self._manual_summon = False
                                self._manual_stop_now = False
                                self._capturing_utt = False
                                utt_chunks.clear()
                                speech_frames = 0
                                self.overlay.set_state("idle", subtitle="", auto_hide_sec=0.2)
                                overlay_mode_shown = ""
                                if not self.hands_free_enabled:
                                    break
                                continue

                            is_man = self._manual_summon
                            stop_now = self._manual_stop_now
                            in_fu = now_m < self._followup_until

                        # Determine desired mode for this frame
                        if is_man:
                            if active_mode != "manual":
                                active_mode = "manual"
                                if speech_frames == 0:
                                    utt_chunks = list(preroll)
                                manual_wait_sec = 0.0
                            if overlay_mode_shown != "listening":
                                self.overlay.set_state(
                                    "listening",
                                    subtitle="",
                                    title="Listening... (speak now · Alt+Space to send)",
                                )
                                overlay_mode_shown = "listening"
                        elif in_fu or (active_mode == "followup" and speech_frames >= 3):
                            active_mode = "followup"
                            if speech_frames >= 3:
                                if overlay_mode_shown != "listening":
                                    self.overlay.set_state("listening", title=f"{self.name} · Listening...")
                                    overlay_mode_shown = "listening"
                            elif overlay_mode_shown != "followup":
                                self.overlay.set_state(
                                    "followup",
                                    title=f"{self.name} · Listening for reply (say 'thôi nhé' to pause)",
                                )
                                overlay_mode_shown = "followup"
                        else:
                            if overlay_mode_shown in ("followup", "listening") and speech_frames < 3:
                                self.overlay.set_state("idle", auto_hide_sec=0.2)
                                overlay_mode_shown = ""
                            active_mode = "passive"
                            if not self.hands_free_enabled:
                                break

                        # Feed live Line Wave audio bands whenever overlay is visible
                        if overlay_mode_shown:
                            self.overlay.set_audio_bands(*_compute_spectral_bands(chunk, sr))

                        rms_raw = float(np.sqrt(np.mean(np.square(chunk))))
                        if speech_frames == 0:
                            noise_floor = 0.92 * noise_floor + 0.08 * max(0.0035, min(0.024, rms_raw))

                        mult = 2.2 if active_mode != "passive" else 2.5
                        min_th = 0.012 if active_mode != "passive" else 0.014
                        speech_thresh = max(min_th, noise_floor * mult)

                        if rms_raw >= speech_thresh:
                            if speech_frames == 0 and active_mode != "manual":
                                utt_chunks = list(preroll)
                            utt_chunks.append(chunk)
                            speech_frames += 1
                            silence_sec = 0.0
                            active_utt_sec += block_dur
                            self._capturing_utt = speech_frames >= 4
                        else:
                            preroll.append(chunk)
                            if speech_frames > 0:
                                utt_chunks.append(chunk)
                                silence_sec += block_dur
                                active_utt_sec += block_dur
                                # Reset tiny 1-2 frame transient blips in passive/followup mode
                                if active_mode != "manual" and speech_frames < 3 and silence_sec >= 0.24:
                                    utt_chunks.clear()
                                    speech_frames = 0
                                    silence_sec = 0.0
                                    active_utt_sec = 0.0
                                    self._capturing_utt = False
                            elif active_mode == "manual":
                                manual_wait_sec += block_dur

                        # Check utterance completion rules per mode
                        if active_mode == "manual":
                            if stop_now or (speech_frames >= 5 and silence_sec >= 1.20) or active_utt_sec >= 25.0:
                                with self._rec_lock:
                                    self._manual_summon = False
                                    self._manual_stop_now = False
                                    self._capturing_utt = False
                                if speech_frames >= 3 and utt_chunks:
                                    stream_payload = ("manual", np.concatenate(utt_chunks))
                                else:
                                    self.overlay.set_state("idle", subtitle="", auto_hide_sec=0.25)
                                break
                            if speech_frames < 3 and manual_wait_sec >= 8.0:
                                with self._rec_lock:
                                    self._manual_summon = False
                                    self._manual_stop_now = False
                                    self._capturing_utt = False
                                self.overlay.set_state("idle", subtitle="", auto_hide_sec=0.25)
                                break

                        elif active_mode == "followup":
                            if (speech_frames >= 6 and silence_sec >= 1.15) or active_utt_sec >= 22.0:
                                self._capturing_utt = False
                                stream_payload = ("followup", np.concatenate(utt_chunks))
                                break

                        else:  # passive wake-word detection
                            if (speech_frames >= 8 and silence_sec >= 0.90) or (speech_frames >= 10 and active_utt_sec >= 6.2):
                                self._capturing_utt = False
                                cand_pcm = np.concatenate(utt_chunks)
                                utt_chunks.clear()
                                speech_frames = 0
                                silence_sec = 0.0
                                active_utt_sec = 0.0
                                if (time.monotonic() - last_reject_mono) >= 1.8 and wake.is_likely_human_speech(cand_pcm, sr):
                                    stream_payload = ("passive", cand_pcm)
                                    break
            except Exception as err:
                print(f"[mic] Audio input stream error: {err}")
                with self._rec_lock:
                    was_man = self._manual_summon
                    self._manual_summon = False
                    self._capturing_utt = False
                if was_man:
                    self.overlay.flash_notice("Microphone error", str(err), duration=3.5)
                time.sleep(1.5)
                continue

            # Process captured utterance outside `sd.InputStream` context so mic buffer never overflows
            if stream_payload is None:
                continue

            cap_mode, pcm = stream_payload
            wav_bytes = asr.pcm_to_wav_bytes(pcm, sample_rate=sr)
            if not wav_bytes:
                continue

            if cap_mode == "passive":
                text_probe = asr.transcribe(wav_bytes, self.cfg)
                matched, cleaned = wake.match_wake_word(text_probe, self.name)
                if not matched:
                    last_reject_mono = time.monotonic()
                    if text_probe:
                        print(f"[wake] Ignored background speech (no wake word): {text_probe[:48]}")
                    continue
                print(f"[wake] Wake word matched: {cleaned}")
                self.overlay.set_state("thinking", subtitle=f"You: {cleaned}", title=f"{self.name} · Heard you!")
                viewer.push_input("voice_turn", {"wav": wav_bytes, "pcm": pcm, "pre_text": cleaned, "mode": "wake"})
            else:
                self._followup_until = 0.0
                viewer.push_input("voice_turn", {"wav": wav_bytes, "pcm": pcm, "pre_text": None, "mode": cap_mode})

    # ── Sample-Accurate Speaker Playback Synced to Line Wave ──

    def _play_voice_with_linewave(self, wav_path: Path, reply_text: str):
        self._playback_abort.clear()
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        total_samples = len(mono)
        if total_samples == 0:
            return

        self.overlay.set_state("speaking", subtitle=reply_text, title=f"{self.name} · Speaking")

        if viewer.is_page_open(max_age=3.5):
            done_evt = threading.Event()

            def _animate_from_pcm():
                t0 = time.monotonic()
                win = int(sr * 0.04)
                while not done_evt.is_set() and not self._playback_abort.is_set():
                    idx = int((time.monotonic() - t0) * sr)
                    if idx >= total_samples:
                        break
                    seg = mono[idx : min(total_samples, idx + win)]
                    self.overlay.set_audio_bands(*_compute_spectral_bands(seg, sr))
                    time.sleep(0.03)
                self.overlay.set_audio_bands(0, 0, 0, 0)

            anim_t = threading.Thread(target=_animate_from_pcm, daemon=True)
            anim_t.start()
            viewer.play(wav_path)
            done_evt.set()
            anim_t.join(timeout=0.5)
            return

        cursor = [0]
        finished = threading.Event()
        channels = data.shape[1]

        def _out_callback(outdata, frames, _time_info, _status):
            if self._playback_abort.is_set():
                outdata.fill(0)
                finished.set()
                raise sd.CallbackStop()

            start = cursor[0]
            end = min(total_samples, start + frames)
            n = end - start
            if n <= 0:
                outdata.fill(0)
                finished.set()
                raise sd.CallbackStop()

            outdata[:n] = data[start:end]
            if n < frames:
                outdata[n:].fill(0)

            seg = mono[start:end]
            self.overlay.set_audio_bands(*_compute_spectral_bands(seg, sr))
            cursor[0] = end
            if end >= total_samples:
                finished.set()
                raise sd.CallbackStop()

        try:
            with sd.OutputStream(samplerate=sr, channels=channels, dtype="float32", blocksize=1024, callback=_out_callback):
                finished.wait(timeout=(total_samples / sr) + 3.0)
        except Exception as err:
            print(f"[audio] Speaker output error: {err}")
        finally:
            self.overlay.set_audio_bands(0, 0, 0, 0)

    # ── Polite Proactive Initiative Loop (Inner Emotions: Boredom / Care / Late-Night Check-in) ──

    def _proactive_loop(self):
        if self.stop_event.wait(35.0):
            return
        while not self.stop_event.is_set():
            if not self._is_actively_interacting:
                should_speak, pro_prompt, pro_hist = affect.check_proactive_opportunity(self.cfg)
                if should_speak:
                    print("[affect] Initiating polite proactive check-in...")
                    viewer.push_input(
                        "event",
                        {"type": "proactive", "prompt": pro_prompt, "history_note": pro_hist},
                    )
            if self.stop_event.wait(30.0):
                break

    # ── Unified Conversation Turn Worker (Wake-Word + Follow-Up + Hotkey + Proactive + 3D Browser) ──

    def _turn_loop(self, avatar_profile):
        last_reply = ""
        explored_topics = set()

        while not self.stop_event.is_set():
            viewer.set_status("ready")
            item = viewer.try_receive(timeout=0.3)
            if not item:
                continue

            kind, payload = item
            self._busy_turn.set()
            try:
                label = None
                history_note = None
                pose = None
                source = "chat"
                extra_context = ""
                close_followup = False
                open_followup_after = False

                if kind == "event":
                    ev_type = payload["type"]
                    source = f"event:{ev_type}"
                    if ev_type == "proactive":
                        label = f"({self.name} checks in on you)"
                        text = payload["prompt"]
                        history_note = payload["history_note"]
                        viewer.set_status("thinking", user_text=label, reply_text="")
                        open_followup_after = self.hands_free_enabled
                    elif ev_type == "curious":
                        label, text, history_note, pose = pick_curiosity_topic(
                            avatar_profile, explored_topics, last_reply=last_reply
                        )
                        viewer.set_status("thinking", user_text=label, reply_text="", mood="curious", pose=pose)
                        pose = None
                    elif ev_type == "flip":
                        affect.on_user_interaction("happy", kind="flip")
                        label, text, history_note = build_flip_prompt(payload, last_reply=last_reply)
                        viewer.set_status("thinking", user_text=label, reply_text="")
                    elif ev_type == "pat":
                        affect.on_user_interaction("happy", kind="pat")
                        label, text, history_note = build_pat_prompt(payload, last_reply=last_reply)
                        viewer.set_status("thinking", user_text=label, reply_text="")
                    else:
                        affect.on_user_interaction("calm", kind="hand")
                        label, text, history_note = build_hand_prompt(payload, last_reply=last_reply)
                        viewer.set_status("thinking", user_text=label, reply_text="")
                    self.overlay.set_state("thinking", subtitle=label or "", title=f"{self.name} · Thinking...")
                elif kind == "voice_turn":
                    wav_bytes = payload["wav"]
                    pcm = payload.get("pcm")
                    text = payload.get("pre_text")
                    if not text:
                        viewer.set_status("transcribing")
                        self.overlay.set_state("thinking", subtitle="Transcribing voice...", title=f"{self.name} · Listening...")
                        text = asr.transcribe(wav_bytes, self.cfg)
                    if text:
                        mood_res = prosody.analyze_user_mood(pcm, text, sample_rate=asr.SAMPLE_RATE)
                        extra_context = mood_res["prompt_hint"]
                        affect.on_user_interaction(mood_res["mood"], kind="chat")
                        if mood_res["mood"] != "calm":
                            print(f"[prosody] Detected user mood={mood_res['mood']} (conf={mood_res['confidence']}, cues={mood_res['cues']})")
                    open_followup_after = self.hands_free_enabled
                else:
                    if not payload:
                        continue
                    viewer.set_status("transcribing")
                    self.overlay.set_state("thinking", subtitle="Transcribing voice...", title=f"{self.name} · Listening...")
                    text = asr.transcribe(payload, self.cfg)
                    if text:
                        pcm = asr.wav_bytes_to_pcm(payload)
                        mood_res = prosody.analyze_user_mood(pcm, text, sample_rate=asr.SAMPLE_RATE)
                        extra_context = mood_res["prompt_hint"]
                        affect.on_user_interaction(mood_res["mood"], kind="chat")

                if not text:
                    viewer.set_status("ready", user_text="", reply_text="(heard nothing, try again)")
                    self.overlay.set_state("idle", subtitle="", auto_hide_sec=0.3)
                    continue

                if kind != "event":
                    if wake.detect_quiet_command(text):
                        affect.set_dnd(60)
                        close_followup = True
                        extra_context += (
                            "\n[User just asked for quiet / Do Not Disturb—acknowledge warmly in 1 short sentence "
                            "and promise to stay quietly in the background until they call your name.]"
                        )
                    elif wake.is_conversation_signoff(text):
                        close_followup = True

                print(f"You:  {label or text}")
                viewer.set_status("thinking", user_text=label or text, reply_text="")
                self.overlay.set_state("thinking", subtitle=f"You: {label or text}", title=f"{self.name} · Thinking...")

                def _on_llm_status(st_mode: str, detail: str):
                    if st_mode == "searching":
                        viewer.set_status("thinking", user_text=label or text, reply_text=f"({detail})")
                        self.overlay.set_state("searching", subtitle=detail, title=f"{self.name} · Searching Internet...")

                answer, mood = llm.reply_with_mood(
                    text,
                    self.cfg,
                    history_user_text=history_note,
                    source=source,
                    extra_context=extra_context,
                    on_status=_on_llm_status,
                )
                last_reply = answer
                if kind != "event":
                    pose = infer_pose_from_dialogue(text, answer)
                print(f"{self.name} [{mood}]: {answer}")

                viewer.set_status("voicing", user_text=label or text, reply_text=answer, mood=mood)
                self.overlay.set_state("voicing", subtitle=answer, title=f"{self.name} · Preparing voice...")

                wav_path = tts.speak(answer, self.cfg)
                viewer.set_status("speaking", pose=pose)
                self._play_voice_with_linewave(wav_path, answer)

                # Guard against Aiko's own speaker reverb re-triggering the mic
                self._post_speak_mute_until = time.monotonic() + 0.38

                if open_followup_after and not close_followup and not self._playback_abort.is_set() and not self._pending_manual_summon:
                    self._followup_until = time.monotonic() + self.followup_window_sec
                    self.overlay.set_state(
                        "followup",
                        subtitle=answer,
                        title=f"{self.name} · Listening for reply ({int(self.followup_window_sec)}s)",
                    )
                else:
                    self._followup_until = 0.0
                    self.overlay.set_state("idle", subtitle=answer, auto_hide_sec=1.7)
            except Exception as err:
                print(f"[error] {type(err).__name__}: {err}")
                viewer.set_status("ready", reply_text=f"[error] {type(err).__name__}: {err}")
                self.overlay.flash_notice(f"{self.name} · Error", f"{type(err).__name__}: {err}", duration=3.5)
            finally:
                self._busy_turn.clear()

    # ── Global Windows Hotkeys (Alt+Space & Ctrl+Shift+A, zero admin required) ──

    def _hotkey_loop(self):
        if os.name != "nt":
            return
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = ctypes.c_int

        self._hotkey_thread_id = kernel32.GetCurrentThreadId()

        bindings = [
            (1, MOD_ALT | MOD_NOREPEAT, VK_SPACE, "Alt+Space"),
            (2, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_SPACE, "Ctrl+Shift+Space"),
            (3, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_A, "Ctrl+Shift+A"),
        ]
        for hk_id, mods, vk, label in bindings:
            if user32.RegisterHotKey(None, hk_id, mods, vk):
                self._active_hotkeys.append(label)
                print(f"[hotkey] Registered global shortcut: {label}")
            else:
                print(f"[hotkey] Shortcut {label} is in use by another app (err={ctypes.get_last_error()})")

        if self.tray_icon and self._active_hotkeys:
            wake_tag = "Say 'Aiko' or " if self.hands_free_enabled else ""
            self.tray_icon.title = f"{self.name} 24/7 ({wake_tag}{self._active_hotkeys[0]})"

        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                print(f"[hotkey] Triggered hotkey id={msg.wParam}")
                self.toggle_listen()
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        for hk_id, *_ in bindings:
            user32.UnregisterHotKey(None, hk_id)

    # ── Windows System Tray Icon & Menu ──

    def _start_tray(self):
        def _on_talk(_icon, _item):
            self.toggle_listen()

        def _on_test_wave(_icon, _item):
            st = affect.tick_affect()
            counts = memory.get_memory_counts()
            v = st.get("valence", 0.2)
            b = st.get("boredom", 0.0)
            mood_word = "happy & lively" if v >= 0.45 else ("a bit bored" if b >= 0.5 else "attentive & content")
            self.overlay.flash_notice(
                f"{self.name} 24/7 · Feeling {mood_word}",
                f"Memory: {counts['messages']} msgs · {counts['facts']} facts · {counts['knowledge']} web/learned topics",
                duration=3.6,
            )

        def _on_reflect_now(_icon, _item):
            def _job():
                self.overlay.flash_notice(f"{self.name} · Self-Learning", "Reflecting on recent chats & updating memory...", duration=2.4)
                ok = learner.run_reflection_now(self.cfg, llm.call_llm_plain)
                counts = memory.get_memory_counts()
                msg = (
                    f"Learned! Now holding {counts['facts']} user facts & {counts['knowledge']} knowledge topics."
                    if ok
                    else f"Memory up to date ({counts['facts']} facts, {counts['knowledge']} topics)."
                )
                memory.backup_now(reason="reflection")
                self.overlay.flash_notice(f"{self.name} · Memory Consolidated", msg, duration=3.2)
            threading.Thread(target=_job, daemon=True).start()

        def _on_toggle_wake(_icon, _item):
            self.hands_free_enabled = not self.hands_free_enabled
            if not self.hands_free_enabled:
                self._followup_until = 0.0
            self._save_prefs()
            state_txt = "ON (just call 'Aiko'!)" if self.hands_free_enabled else "OFF (use Alt+Space)"
            self.overlay.flash_notice(f"{self.name} · Hands-Free Wake", f"Voice wake: {state_txt}", duration=2.6)

        def _on_toggle_dnd(_icon, _item):
            now_dnd = not affect.is_dnd_active()
            affect.set_dnd(120 if now_dnd else 0)
            msg = "Do Not Disturb ON (2 hours — no proactive chatter)" if now_dnd else "Proactive check-ins enabled"
            self.overlay.flash_notice(f"{self.name} · Quiet Etiquette", msg, duration=2.6)

        def _on_open_3d(_icon, _item):
            webbrowser.open("http://127.0.0.1:8080")

        def _on_backup(_icon, _item):
            def _job():
                paths = memory.backup_now(reason="manual")
                dest = paths[0] if paths else "no backup path"
                self.overlay.flash_notice(f"{self.name} · Memory Backed Up", f"Saved to {dest}", duration=3.0)
            threading.Thread(target=_job, daemon=True).start()

        def _on_check_updates(_icon, _item):
            threading.Thread(target=self._check_ota_once, args=(True,), daemon=True).start()

        def _on_toggle_autostart(_icon, _item):
            new_state = not is_autostart_enabled()
            set_autostart(new_state)
            state_label = "Enabled" if new_state else "Disabled"
            self.overlay.flash_notice(f"{self.name} · 24/7 Startup", f"Start with Windows: {state_label}", duration=2.5)

        def _on_quit(_icon, _item):
            self.shutdown()

        menu = pystray.Menu(
            pystray.MenuItem("Talk to Aiko (Say 'Aiko' / Alt+Space)", _on_talk, default=True),
            pystray.MenuItem("Show Inner Mood & Status Wave", _on_test_wave),
            pystray.MenuItem("Open 3D VRM Avatar", _on_open_3d),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Hands-Free Wake ('Aiko')",
                _on_toggle_wake,
                checked=lambda _item: self.hands_free_enabled,
            ),
            pystray.MenuItem(
                "Do Not Disturb (Mute Proactive Chat)",
                _on_toggle_dnd,
                checked=lambda _item: affect.is_dnd_active(),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Reflect & Consolidate Memory Now", _on_reflect_now),
            pystray.MenuItem("Check for Updates Now (Codespaces)", _on_check_updates),
            pystray.MenuItem("Backup Memory to Google Drive Now", _on_backup),
            pystray.MenuItem(
                "Start 24/7 with Windows",
                _on_toggle_autostart,
                checked=lambda _item: is_autostart_enabled(),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit Aiko", _on_quit),
        )
        self.tray_icon = pystray.Icon("Aiko247", _make_tray_icon_image(), f"{self.name} 24/7 (Say 'Aiko' / Alt+Space)", menu)
        threading.Thread(target=self.tray_icon.run, name="aiko-tray", daemon=True).start()

    def _release_mutex(self):
        if self._mutex_handle and os.name == "nt":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                k32.CloseHandle.restype = wintypes.BOOL
                k32.CloseHandle(self._mutex_handle)
            except Exception:
                pass
            self._mutex_handle = None

    def _check_ota_once(self, manual=False):
        if manual:
            self.overlay.flash_notice(f"{self.name} · Checking Updates", "Checking GitHub main branch...", duration=2.0)
        res = updater.check_and_apply_update(force=False)
        status = res.get("status")
        if status == "updated":
            short_sha = res.get("short_sha", "new")
            while not self.stop_event.is_set() and self._is_actively_interacting:
                time.sleep(0.5)
            if self.stop_event.is_set():
                return
            self.overlay.flash_notice(
                f"{self.name} · Updating ({short_sha})",
                "Applying new patch from Codespaces & restarting...",
                duration=1.6,
            )
            time.sleep(1.2)
            self._restart_into_updated(short_sha)
        elif manual:
            if status == "up_to_date":
                sha = res.get("short_sha", "latest")
                self.overlay.flash_notice(f"{self.name} · Up to Date", f"Already on latest commit ({sha}).", duration=2.6)
            elif status == "error":
                self.overlay.flash_notice(f"{self.name} · Update Error", str(res.get("detail", "")), duration=3.5)

    def _ota_poll_loop(self):
        if self.stop_event.wait(20.0):
            return
        while not self.stop_event.is_set():
            self._check_ota_once(manual=False)
            if self.stop_event.wait(300.0):
                break

    def _restart_into_updated(self, short_sha: str):
        if self.stop_event.is_set():
            return
        print(f"[updater] Restarting Aiko into updated commit {short_sha}...")
        self.stop_event.set()
        self.cancel_current_action()
        viewer.stop()
        self._release_mutex()
        if self._hotkey_thread_id and os.name == "nt":
            ctypes.windll.user32.PostThreadMessageW(self._hotkey_thread_id, WM_QUIT, 0, 0)
        if self.tray_icon:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        pyw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
        exe = str(pyw) if pyw.exists() else sys.executable
        subprocess.Popen(
            [exe, str(ROOT / "desktop_main.py"), "--restarting", "--updated", short_sha],
            cwd=str(ROOT),
            close_fds=True,
        )
        self.overlay.request_quit()

    def shutdown(self):
        if self.stop_event.is_set():
            return
        print("[aiko] Shutting down and saving memory snapshot...")
        self.stop_event.set()
        self.cancel_current_action()
        memory.backup_now(reason="shutdown")
        viewer.stop()
        self._release_mutex()
        if self._hotkey_thread_id and os.name == "nt":
            ctypes.windll.user32.PostThreadMessageW(self._hotkey_thread_id, WM_QUIT, 0, 0)
        if self.tray_icon:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        self.overlay.request_quit()

    def run(self):
        desk_name = _current_win32_desktop_name()
        print(f"[desktop] Active Win32 desktop: {desk_name}")
        avatar_profile = vrm_inspect.inspect_avatar(ROOT / self.cfg["vrm_model"])
        self.cfg["avatar_context"] = avatar_profile["summary"]

        memory.init_memory(self.cfg)
        self._load_prefs()
        affect.tick_affect()
        memory.start_auto_backup(interval_sec=600)
        llm.check(self.cfg)
        asr.check(self.cfg)
        tts.check(self.cfg)
        viewer.start(self.cfg)

        self._start_tray()
        threading.Thread(target=self._hotkey_loop, name="aiko-hotkeys", daemon=True).start()
        threading.Thread(target=self._turn_loop, args=(avatar_profile,), name="aiko-turns", daemon=True).start()
        threading.Thread(target=self._always_on_mic_loop, name="aiko-wake-mic", daemon=True).start()
        threading.Thread(target=self._proactive_loop, name="aiko-proactive", daemon=True).start()
        threading.Thread(target=self._ota_poll_loop, name="aiko-ota-updater", daemon=True).start()

        if self.updated_sha:
            st = updater.get_installed_state()
            msg = st.get("message") or "Synced latest patch to D:\\Aiko & Google Drive!"
            self.overlay.flash_notice(
                f"{self.name} · Updated ({self.updated_sha})",
                msg,
                duration=3.6,
            )
        elif self.show_startup_wave:
            wake_msg = "Just call 'Aiko' (or press Alt+Space) anytime to talk!" if self.hands_free_enabled else "Press Alt+Space anytime to talk!"
            self.overlay.flash_notice(
                f"{self.name} 24/7 Active in System Tray",
                wake_msg,
                duration=3.4,
            )

        print(
            f"[ready] {self.name} 24/7 active (hands_free_wake={self.hands_free_enabled}, "
            f"followup={self.followup_window_sec}s)."
        )
        self.overlay.run_mainloop()


def _acquire_single_instance_mutex(wait_sec: float = 0.0):
    if os.name != "nt":
        return True
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    ERROR_ALREADY_EXISTS = 183

    deadline = time.monotonic() + max(0.0, wait_sec)
    while True:
        ctypes.set_last_error(0)
        mutex = k32.CreateMutexW(None, False, "Local\\AikoDesktop247Mutex")
        if mutex and ctypes.get_last_error() != ERROR_ALREADY_EXISTS:
            return mutex
        if mutex:
            k32.CloseHandle(mutex)
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description="Run Aiko 24/7 in the Windows System Tray with popup Line Wave.")
    parser.add_argument("--asr", choices=["local", "groq"], help="override speech-to-text backend")
    parser.add_argument("--tts", choices=["edge", "sovits", "fish"], help="override voice backend")
    parser.add_argument("--quiet-start", action="store_true", help="start hidden in tray without 3s welcome wave")
    parser.add_argument("--enable-autostart", action="store_true", help="register Aiko in Windows Startup and exit")
    parser.add_argument("--restarting", action="store_true", help="wait up to 6s for previous instance to release mutex")
    parser.add_argument("--updated", default="", help="short commit SHA just applied by OTA updater")
    args = parser.parse_args()

    if args.enable_autostart:
        set_autostart(True)
        print("[autostart] Registered Aiko 24/7 in Windows Startup (HKCU\\...\\Run).")
        return

    mutex = _acquire_single_instance_mutex(wait_sec=6.0 if args.restarting else 0.0)
    if not mutex:
        print("[aiko] Aiko 24/7 is already running in the System Tray.")
        return

    cfg = load_config()
    cfg["asr"] = args.asr or cfg["asr"]
    cfg["tts"] = args.tts or cfg["tts"]

    daemon = AikoDesktopDaemon(
        cfg,
        show_startup_wave=not args.quiet_start,
        updated_sha=args.updated,
        mutex_handle=mutex,
    )
    try:
        daemon.run()
    except KeyboardInterrupt:
        daemon.shutdown()


if __name__ == "__main__":
    main()
