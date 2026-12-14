"""Her voice: turn her reply into a WAV file.

tts: edge   -> Microsoft Edge TTS (free, online)
tts: sovits -> GPT-SoVITS API running on your PC
tts: fish   -> Fish Audio online
"""
import asyncio
import io
import os
import re
import sys
import unicodedata

import edge_tts
import requests
import soundfile as sf

from riko.config import ROOT, need_key

VOICE_FILE = ROOT / "client" / "audio" / "riko.wav"  # inside client/ so the avatar page can load it
DEFAULT_EDGE_VOICE = "en-US-JennyNeural"
DEFAULT_EDGE_VI_VOICE = "vi-VN-HoaiMyNeural"
_VI_CHARS_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")


def _clean_for_tts(text):
    """Strip emojis and markdown symbols so TTS does not read icon names aloud."""
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "So" or ch in ("‍", "⃣", "︎", "️"):
            continue
        if 0x1F000 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF:
            continue
        kept.append(ch)
    cleaned = "".join(kept)
    cleaned = re.sub(r"[*_`~#]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or text.strip()


def check(cfg):
    mode = cfg["tts"]
    if mode == "edge":
        edge_cfg = cfg.get("edge", {})
        voice = edge_cfg.get("voice", DEFAULT_EDGE_VOICE)
        print(f"[setup] edge-tts ready (voice: {voice})")
        return
    if mode == "fish":
        need_key("FISH_API_KEY", "tts: fish")
        return
    ref_audio = ROOT / cfg["sovits"]["ref_audio_path"]
    if not ref_audio.exists():
        sys.exit(f"[setup] Voice sample not found: {ref_audio}")
    try:
        requests.head(cfg["sovits"]["url"], timeout=3)  # any answer means it is running
    except requests.ConnectionError:
        sys.exit(f"[setup] GPT-SoVITS is not running at {cfg['sovits']['url']}. "
                 "Start its API first (python api_v2.py in your GPT-SoVITS folder), or use --tts edge.")
    print(f"[setup] GPT-SoVITS is running at {cfg['sovits']['url']}")


def _decode_audio(audio_bytes):
    data, sample_rate = sf.read(io.BytesIO(audio_bytes))
    if len(data) == 0:
        raise RuntimeError("TTS returned empty audio")
    return data, sample_rate


def speak(text, cfg):
    """Make her say `text`. Returns the path of the WAV file."""
    spoken_text = _clean_for_tts(text)
    mode = cfg["tts"]
    used_mode = mode
    if mode == "edge":
        data, sample_rate = _decode_audio(_edge(spoken_text, cfg.get("edge", {})))
    elif mode == "fish":
        try:
            data, sample_rate = _decode_audio(_fish(spoken_text, cfg["fish"]))
        except Exception as err:
            print(f"[tts] fish failed/timed out ({type(err).__name__}: {err}); falling back to edge-tts")
            data, sample_rate = _decode_audio(_edge(spoken_text, cfg.get("edge", {})))
            used_mode = "edge-fallback"
    else:
        data, sample_rate = _decode_audio(_sovits(spoken_text, cfg["sovits"]))

    # Re-save atomically through soundfile as WAV so browsers never read a partial file
    # and always fire "ended" reliably.
    VOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = VOICE_FILE.with_suffix(".tmp.wav")
    sf.write(tmp_file, data, sample_rate)
    tmp_file.replace(VOICE_FILE)
    print(f"[tts] {used_mode}: {len(data) / sample_rate:.1f}s of audio")
    return VOICE_FILE


async def _edge_async(text, voice, rate, pitch):
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    buf = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    if not buf:
        raise RuntimeError("edge-tts returned no audio")
    return bytes(buf)


def _edge(text, e):
    is_vi = bool(_VI_CHARS_RE.search(text))
    voice = e.get("vi_voice", DEFAULT_EDGE_VI_VOICE) if is_vi else e.get("voice", DEFAULT_EDGE_VOICE)
    rate = e.get("rate", "+0%")
    pitch = e.get("pitch", "+0Hz")
    return asyncio.run(_edge_async(text, voice, rate, pitch))


def _sovits(text, s):
    response = requests.post(s["url"], json={
        "text": text,
        "text_lang": s["text_lang"],
        "ref_audio_path": str(ROOT / s["ref_audio_path"]),  # GPT-SoVITS needs the full path
        "prompt_text": s["prompt_text"],
        "prompt_lang": s["prompt_lang"],
    }, timeout=120)
    response.raise_for_status()
    return response.content


def _fish(text, f):
    body = {"text": text, "format": "wav"}
    if f["voice_id"]:
        body["reference_id"] = f["voice_id"]
    timeout_sec = float(f.get("timeout", 15))
    response = requests.post(
        "https://api.fish.audio/v1/tts",
        headers={"Authorization": f"Bearer {os.getenv('FISH_API_KEY')}", "model": f["model"]},
        json=body,
        timeout=(5, timeout_sec),
    )
    response.raise_for_status()
    return response.content


if __name__ == "__main__":
    # Test her voice on its own: uv run python -m riko.tts   (add --fish or --sovits to override)
    from riko.config import load_config
    cfg = load_config()
    if "--fish" in sys.argv:
        cfg["tts"] = "fish"
    elif "--sovits" in sys.argv:
        cfg["tts"] = "sovits"
    elif "--edge" in sys.argv:
        cfg["tts"] = "edge"
    check(cfg)
    print("Wrote", speak("If you can hear this, my voice is set up correctly.", cfg))
