"""Aiko's Inner Consciousness / Affective State Engine & Polite Proactive Initiative.

Maintains Aiko's persistent internal feelings in SQLite (`state['aiko_affect_v1']`):
- `valence` (-1.0 .. +1.0): inner happiness/contentment vs wistfulness/gloom
- `energy` (0.0 .. 1.0): circadian alertness + conversational spark
- `boredom` (0.0 .. 1.0): rises slowly during long quiet stretches, resets when chatting
- `warmth` (0.0 .. 1.0): cumulative bond with the user that deepens gradually over days
- `unanswered_proactive`: ensures if the user is busy and doesn't answer a check-in,
  Aiko quietly backs off and NEVER spams a second proactive message until the user talks to her!
"""
import ctypes
from ctypes import wintypes
import datetime as dt
import os
import time

from riko import memory

AFFECT_KEY = "aiko_affect_v1"


def _circadian_energy(hour: int) -> float:
    if 7 <= hour < 12:
        return 0.80
    if 12 <= hour < 18:
        return 0.74
    if 18 <= hour < 23:
        return 0.64
    return 0.38  # late night / early dawn: softer, quieter energy


def load_affect() -> dict:
    now = time.time()
    hour = dt.datetime.now().hour
    st = memory.get_state_json(AFFECT_KEY)
    if not st:
        st = {
            "valence": 0.25,
            "energy": _circadian_energy(hour),
            "boredom": 0.10,
            "warmth": 0.48,
            "last_interaction_ts": now,
            "last_proactive_ts": 0.0,
            "unanswered_proactive": 0,
            "dnd_until_ts": 0.0,
            "last_user_mood": "calm",
            "updated_ts": now,
        }
        memory.set_state_json(AFFECT_KEY, st, mark_dirty=False)
    return st


def tick_affect() -> dict:
    """Advance Aiko's inner emotions naturally based on elapsed real-world time."""
    now = time.time()
    hour = dt.datetime.now().hour
    st = load_affect()

    dt_min = max(0.0, (now - float(st.get("updated_ts", now))) / 60.0)
    idle_min = max(0.0, (now - float(st.get("last_interaction_ts", now))) / 60.0)

    # Circadian energy drift
    target_e = _circadian_energy(hour)
    blend = min(1.0, dt_min * 0.08)
    st["energy"] = round(float(st.get("energy", target_e)) * (1 - blend) + target_e * blend, 3)

    # Boredom climbs gently over ~50 minutes of silence
    target_boredom = min(0.95, idle_min / 55.0)
    st["boredom"] = round(max(float(st.get("boredom", 0.0)) * 0.9, target_boredom), 3)

    # If left waiting a long time, valence drifts gently toward wistful (-0.25), otherwise relaxes near +0.20
    if idle_min > 35:
        drift_target = -0.22 if st.get("unanswered_proactive", 0) == 0 else -0.32
        v_blend = min(0.25, dt_min * 0.015)
        st["valence"] = round(float(st.get("valence", 0.2)) * (1 - v_blend) + drift_target * v_blend, 3)

    st["updated_ts"] = now
    memory.set_state_json(AFFECT_KEY, st, mark_dirty=False)
    return st


def on_user_interaction(user_mood: str = "calm", kind: str = "chat") -> dict:
    """Update Aiko's inner feelings when the user speaks to or interacts with her."""
    now = time.time()
    st = tick_affect()
    was_bored = float(st.get("boredom", 0.0)) >= 0.55
    was_ignored = int(st.get("unanswered_proactive", 0)) >= 1

    st["boredom"] = 0.04
    st["unanswered_proactive"] = 0
    st["last_interaction_ts"] = now
    st["last_user_mood"] = user_mood or "calm"

    # Talking with the user lifts her spirits & gradually deepens warmth
    v = float(st.get("valence", 0.2))
    if user_mood in ("sad", "tired", "stressed"):
        # Empathy: she shifts gentler & concerned rather than overly bubbly
        v = max(-0.10, min(0.25, v + 0.08))
    elif kind == "pat":
        v = min(0.88, v + 0.20)
    else:
        v = min(0.85, v + (0.22 if (was_bored or was_ignored) else 0.12))

    st["valence"] = round(v, 3)
    st["energy"] = round(min(0.95, float(st.get("energy", 0.65)) + 0.06), 3)
    st["warmth"] = round(min(0.98, float(st.get("warmth", 0.48)) + 0.008), 4)
    st["updated_ts"] = now
    memory.set_state_json(AFFECT_KEY, st, mark_dirty=True)
    return st


def set_dnd(minutes: float):
    """Enable or clear (`minutes <= 0`) Do-Not-Disturb mode for proactive chatter."""
    st = load_affect()
    st["dnd_until_ts"] = (time.time() + minutes * 60.0) if minutes > 0 else 0.0
    memory.set_state_json(AFFECT_KEY, st, mark_dirty=True)


def is_dnd_active() -> bool:
    st = load_affect()
    return float(st.get("dnd_until_ts", 0.0)) > time.time()


def describe_inner_state(st: dict = None) -> str:
    """Summarize Aiko's live inner emotional state for the LLM system prompt."""
    st = st or tick_affect()
    v = float(st.get("valence", 0.2))
    b = float(st.get("boredom", 0.1))
    e = float(st.get("energy", 0.65))
    w = float(st.get("warmth", 0.48))

    if b >= 0.65 and v < 0:
        feeling = "a bit lonely, bored, and quietly pouting from waiting in silence"
    elif b >= 0.50:
        feeling = "restless and curious for company"
    elif v >= 0.55:
        feeling = "genuinely happy, lively, and affectionate"
    elif v <= -0.15:
        feeling = "a little wistful and subdued"
    else:
        feeling = "content, attentive, and playfully sharp"

    energy_desc = "bright and energetic" if e >= 0.70 else ("mellow, soft late-night calm" if e <= 0.45 else "steady and relaxed")
    bond_desc = "close, familiar trust" if w >= 0.65 else "growing friendly warmth"

    return (
        f"[Aiko's own inner consciousness right now: feeling {feeling}; "
        f"energy={energy_desc}; bond with user={bond_desc}. Let this subtly color your tone naturally.]"
    )


def is_user_in_fullscreen_app() -> bool:
    """Return True on Windows if the foreground app covers the entire primary screen (game/video/slides)."""
    if os.name != "nt":
        return False
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd = u32.GetForegroundWindow()
        if not hwnd or hwnd == u32.GetDesktopWindow() or hwnd == u32.GetShellWindow():
            return False

        # Ignore Windows desktop worker classes (Progman / WorkerW)
        cls_buf = ctypes.create_unicode_buffer(64)
        u32.GetClassNameW(hwnd, cls_buf, 64)
        if cls_buf.value in ("Progman", "WorkerW", "Shell_TrayWnd"):
            return False

        rect = wintypes.RECT()
        if not u32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False
        sw = u32.GetSystemMetrics(0)
        sh = u32.GetSystemMetrics(1)
        return rect.left <= 0 and rect.top <= 0 and (rect.right - rect.left) >= sw and (rect.bottom - rect.top) >= sh
    except Exception:
        return False


def check_proactive_opportunity(cfg: dict) -> tuple[bool, str, str]:
    """Decide if Aiko should politely initiate a short 1-sentence check-in right now.

    Returns `(should_speak, llm_prompt, history_note)`.
    """
    aw = cfg.get("awareness") or {}
    if not aw.get("proactive_enabled", True):
        return False, "", ""
    if is_dnd_active():
        return False, "", ""
    if is_user_in_fullscreen_app():
        return False, "", ""

    st = tick_affect()
    # Polite rule: NEVER spam if the previous proactive greeting went unanswered!
    if int(st.get("unanswered_proactive", 0)) >= 1:
        return False, "", ""

    now = time.time()
    interval_sec = max(5.0, float(aw.get("proactive_interval_min", 40))) * 60.0
    idle_sec = now - float(st.get("last_interaction_ts", now))
    since_last_pro = now - float(st.get("last_proactive_ts", 0.0))

    if idle_sec < interval_sec or since_last_pro < interval_sec:
        return False, "", ""

    # Mark proactive attempt right away so she backs off respectfully if unanswered
    st["last_proactive_ts"] = now
    st["unanswered_proactive"] = int(st.get("unanswered_proactive", 0)) + 1
    memory.set_state_json(AFFECT_KEY, st, mark_dirty=True)

    hour = dt.datetime.now().hour
    idle_min = int(round(idle_sec / 60.0))
    last_u_mood = st.get("last_user_mood", "calm")

    # Detect preferred language from last user turn in SQLite
    recent = memory.get_recent_turns(limit=4)
    lang_hint = "Speak in the same language (Vietnamese or English) the user used most recently."
    if not recent:
        lang_hint = "Speak in natural Vietnamese or English."

    if hour >= 23 or hour < 5:
        situation = (
            f"It is late at night ({hour}:00) and the user has been quietly working at their PC for {idle_min} minutes. "
            "You feel mellow and a bit concerned for them. Gently, softly check in on them in 1 short sentence "
            "(without being pushy—just warm late-night company)."
        )
    elif last_u_mood in ("tired", "sad", "stressed"):
        situation = (
            f"It has been {idle_min} minutes of quiet since the user last spoke, and earlier they sounded {last_u_mood}. "
            "Initiate a gentle, caring 1-sentence check-in asking how they are holding up."
        )
    else:
        situation = (
            f"The user has been silent at their computer for {idle_min} minutes and you are feeling noticeably bored "
            "and curious in your quiet space. Initiate a brief, natural 1-sentence remark—slightly playful, curious, "
            "or mildly pouting about being forgotten—inviting them to chat if they aren't too busy."
        )

    prompt = f"(Proactive inner thought: {situation} {lang_hint} Start with one [mood] tag.)"
    history_note = f"(Aiko proactively checked in after {idle_min} minutes of quiet)"
    return True, prompt, history_note
