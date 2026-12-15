"""Her ears: turn microphone or browser-recorded audio into text.

asr: groq  -> Groq Whisper large-v3-turbo (fast, multilingual VI/EN, 0 MB idle RAM, auto-fallback to local)
asr: local -> Faster-Whisper on CPU/GPU
"""
import io
import os

import av
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from openai import OpenAI

from riko.config import need_key

SAMPLE_RATE = 16000
WHISPER_MODEL = "base"             # multilingual (Vietnamese + English)
WHISPER_DEVICE = "cpu"
GROQ_MODEL = "whisper-large-v3-turbo"

_whisper = None


def _ensure_local_whisper():
    global _whisper
    if _whisper is None:
        print(f"[asr] loading local Faster-Whisper ({WHISPER_MODEL}) on {WHISPER_DEVICE}...")
        _whisper = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type="int8")
    return _whisper


def check(cfg):
    mode = cfg.get("asr", "groq")
    if mode == "groq":
        if (os.getenv("GROQ_API_KEY") or "").strip():
            print(f"[setup] GROQ_API_KEY found (asr: groq / {GROQ_MODEL}, multilingual VI+EN)")
            return
        print("[setup] GROQ_API_KEY missing for asr: groq — falling back to local Faster-Whisper")
        _ensure_local_whisper()
    else:
        _ensure_local_whisper()


def _to_wav_bytes(audio_bytes):
    """Normalize uploaded audio (WebM/Opus, OGG, MP4, WAV) into 16kHz mono WAV bytes."""
    if not audio_bytes:
        return None
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return audio_bytes

    with av.open(io.BytesIO(audio_bytes)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(audio_streams[0]):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))

    if not chunks:
        return None
    pcm = np.concatenate(chunks)
    if len(pcm) == 0:
        return None

    print(f"[asr] received {len(pcm) / SAMPLE_RATE:.1f}s of audio")
    wav = io.BytesIO()
    sf.write(wav, pcm, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return wav.getvalue()


def pcm_to_wav_bytes(pcm_float32, sample_rate=SAMPLE_RATE):
    """Convert a 1D float32 numpy array (-1..1) directly into 16kHz PCM_16 WAV bytes."""
    if pcm_float32 is None or len(pcm_float32) == 0:
        return None
    buf = io.BytesIO()
    clipped = np.clip(pcm_float32, -1.0, 1.0)
    sf.write(buf, clipped, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def wav_bytes_to_pcm(audio_bytes):
    """Decode uploaded audio bytes into a 16kHz mono float32 numpy array for prosody analysis."""
    wav_bytes = _to_wav_bytes(audio_bytes)
    if not wav_bytes:
        return None
    try:
        data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        if sr != SAMPLE_RATE and len(mono) > 0:
            duration = len(mono) / sr
            target_len = max(1, int(round(duration * SAMPLE_RATE)))
            mono = np.interp(
                np.linspace(0.0, len(mono) - 1, target_len),
                np.arange(len(mono)),
                mono,
            ).astype(np.float32)
        return mono
    except Exception:
        return None


def transcribe(audio_bytes, cfg):
    wav_bytes = _to_wav_bytes(audio_bytes)
    if not wav_bytes:
        return ""
    if cfg.get("asr", "groq") == "groq" and (os.getenv("GROQ_API_KEY") or "").strip():
        try:
            groq = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1")
            text = groq.audio.transcriptions.create(model=GROQ_MODEL, file=("you.wav", wav_bytes)).text
            return text.strip()
        except Exception as err:
            print(f"[asr] Groq Whisper failed ({type(err).__name__}: {err}); falling back to local Faster-Whisper")

    model = _ensure_local_whisper()
    segments, _ = model.transcribe(io.BytesIO(wav_bytes))
    return "".join(s.text for s in segments).strip()
