"""Talk to Aiko: speak into the browser mic, touch her hands/head, or watch her curiosity.

    browser mic / touch / curiosity -> viewer.py -> asr.py -> llm.py -> tts.py -> viewer.py -> avatar

Run:  uv run main.py                 (uses asr / tts from character_config.yaml)
      uv run main.py --tts edge      (override the voice)
      uv run main.py --asr groq      (override the ears)
"""
import argparse

from riko import asr, llm, memory, tts, viewer, vrm_inspect
from riko.config import ROOT, load_config

ZONE_DESCRIPTIONS = {
    "chest": "up close in front of your chest",
    "high": "lifted high near your shoulder",
    "across": "pulled slightly across in front of you",
    "front": "out in front of you",
    "side": "down by your side",
}


def build_hand_prompt(ev, last_reply=""):
    """Turn structured hand interaction telemetry into (caption_label, llm_prompt, history_note)."""
    hand = ev["hand"]
    gesture = ev["gesture"]
    zone_desc = ZONE_DESCRIPTIONS.get(ev["zone"], "out in front of you")

    if gesture == "yank":
        label = f"(you pulled her {hand} arm too far!)"
        history_note = f"(Action: yanked Aiko's {hand} arm too hard, so she pulled her hand free)"
        situation = (
            f"The user suddenly pulled your {hand} arm way past a comfortable human angle, "
            "so you just yanked your hand free and pulled it back to your chest! "
            "Scold them or react with sharp annoyance/surprise."
        )
    elif gesture == "brush":
        label = f"(you briefly touched her {hand} hand)"
        history_note = f"(Action: briefly brushed Aiko's {hand} hand and let go)"
        situation = (
            f"The user lightly touched your {hand} hand for just a split second and immediately let go. "
            "React with curiosity or playful teasing about them being shy or hesitant."
        )
    elif gesture == "swing":
        label = f"(you sway her {hand} hand playfully)"
        history_note = f"(Action: held Aiko's {hand} hand and swayed it back and forth)"
        situation = (
            f"The user is holding your {hand} hand {zone_desc} and swinging it back and forth playfully. "
            "React with lively banter, amusement, or playful protest."
        )
    elif gesture == "move":
        label = f"(you guide her {hand} hand)"
        history_note = f"(Action: took Aiko's {hand} hand and guided it {zone_desc})"
        situation = (
            f"The user took your {hand} hand and gently guided it {zone_desc}. "
            "React naturally to where they moved your hand."
        )
    elif gesture == "linger":
        label = f"(you keep holding her {hand} hand)"
        history_note = f"(Action: kept holding Aiko's {hand} hand warmly without letting go)"
        situation = (
            f"The user is STILL holding onto your {hand} hand {zone_desc} and hasn't let go for a while now. "
            "React with flustered shyness, quiet warmth, or tsundere embarrassment."
        )
    else:
        label = f"(you hold her {hand} hand)"
        history_note = f"(Action: gently held Aiko's {hand} hand {zone_desc})"
        situation = (
            f"The user gently took hold of your {hand} hand {zone_desc}. "
            "React naturally in character."
        )

    if ev.get("repeats", 1) >= 3:
        situation += " They keep grabbing your hand repeatedly—call out how persistent or clingy they're being."
    if last_reply:
        situation += f" Use fresh wording completely different from your last line ({last_reply!r})."

    prompt = f"(Physical interaction: {situation} Remember to start with one [mood] tag.)"
    return label, prompt, history_note


def build_pat_prompt(ev, last_reply=""):
    """Turn structured head-pat telemetry into (caption_label, llm_prompt, history_note)."""
    gesture = ev["gesture"]
    if gesture == "ruffle":
        label = "(you ruffle her hair roughly!)"
        history_note = "(Action: ruffled Aiko's hair roughly and messed it up)"
        situation = (
            "The user is scrubbing and ruffling your hair way too fast and messing it all up! "
            "Complain indignantly or tell them to stop ruining your hair."
        )
    elif gesture == "tap":
        label = "(you tap her head)"
        history_note = "(Action: lightly tapped the top of Aiko's head)"
        situation = (
            "The user just gave the top of your head a quick, light tap and pulled their hand back. "
            "Tease them or ask what that little boop was supposed to mean."
        )
    elif gesture == "stroke":
        label = "(you gently stroke her hair)"
        history_note = "(Action: gently stroked Aiko's head and hair)"
        situation = (
            "The user is gently stroking your hair and patting your head. "
            "React with flustered shyness, reluctant enjoyment, or soft tsundere warmth."
        )
    elif gesture == "linger":
        label = "(you keep patting her head)"
        history_note = "(Action: kept gently patting Aiko's head for a long time)"
        situation = (
            "The user has been continuously patting and stroking your head for quite a while without stopping. "
            "Let your tough act slip—react with shy warmth or flustered embarrassment."
        )
    else:
        label = "(you rest your hand on her head)"
        history_note = "(Action: rested a warm hand gently on top of Aiko's head)"
        situation = (
            "The user gently placed their warm palm on top of your head and is holding it there. "
            "React naturally—slightly flustered, protesting being treated like a kid, or quietly comforted."
        )

    if ev.get("repeats", 1) >= 3:
        situation += " They keep patting your head over and over—comment on how obsessed they are with patting you."
    if last_reply:
        situation += f" Use fresh wording completely different from your last line ({last_reply!r})."

    prompt = f"(Physical interaction: {situation} Remember to start with one [mood] tag.)"
    return label, prompt, history_note


def build_flip_prompt(ev, last_reply=""):
    """Turn backflip event telemetry into (caption_label, llm_prompt, history_note)."""
    label = "(she does a backflip!)"
    history_note = "(Action: Aiko just performed an athletic standing backflip, absorbed the heavy landing impact, and caught her breath)"
    repeats = ev.get("repeats", 1)
    if repeats >= 3:
        situation = (
            "You just forced your legs through yet another high-impact standing backflip—dropping into a deep squat, "
            "whipping into the air, and slamming down hard on your boots and knees while grabbing your slipping glasses "
            "and panting for air! React breathlessly with [pout] or [angry], complaining that your quads and ankles are burning "
            "and you are not a tireless gymnastics machine."
        )
    elif repeats == 2:
        situation = (
            "You just landed a second standing backflip in under a minute—absorbing the heavy shockwave deep in your knees "
            "and ankles, catching your breath, and pushing your white-rimmed glasses back up your nose! "
            "React slightly winded with playful teasing or smug pride, noting how heavy that second landing felt on your legs."
        )
    else:
        situation = (
            "You just coiled deep into a countermovement squat, whipped upward into an explosive standing backflip, "
            "and absorbed a heavy high-G landing crunch through your boots and knees—catching a quick breath and nudging "
            "your slightly slipped glasses back into place as your coat settles! "
            "React slightly winded with proud, sporty smugness or excitement that genuinely feels the physical rush and impact."
        )
    if last_reply:
        situation += f" Use fresh wording completely different from your last line ({last_reply!r})."
    prompt = f"(Physical interaction: {situation} Remember to start with one [mood] tag.)"
    return label, prompt, history_note


def infer_pose_from_dialogue(user_text, reply_text):
    """Pick an accompanying pose when voice chat mentions a backflip, her look, or surroundings."""
    user_lower = (user_text or "").lower()
    if any(w in user_lower for w in ("backflip", "back flip", "do a flip", "lộn ngược")):
        return "backflip"
    combined = f"{user_text} {reply_text}".lower()
    if any(w in combined for w in ("hair", "glasses", "face", "eye", "eyes")):
        return "touch_hair"
    if any(w in combined for w in ("wear", "outfit", "clothes", "shirt", "top", "shoe", "shoes", "dress")):
        return "inspect_outfit"
    if any(w in combined for w in ("hand", "hands", "finger", "fingers", "palm")):
        return "inspect_hand"
    if any(w in combined for w in ("room", "white", "where", "around", "void", "mirror")):
        return "look_around"
    return None


def pick_curiosity_topic(avatar_profile, explored_topics, last_reply=""):
    """Select the next unexplored self-curiosity topic and return (label, prompt, history_note, pose)."""
    topics = avatar_profile["topics"]
    remaining = [t for t in topics if t["id"] not in explored_topics]
    if not remaining:
        explored_topics.clear()
        remaining = topics
    topic = remaining[0]
    explored_topics.add(topic["id"])
    prompt = topic["prompt"]
    if last_reply:
        prompt += f" Use fresh wording different from ({last_reply!r})."
    return topic["label"], prompt, topic["history_note"], topic["pose"]


def main():
    parser = argparse.ArgumentParser(description="Talk to Aiko.")
    parser.add_argument("--asr", choices=["local", "groq"], help="speech to text (overrides the config)")
    parser.add_argument("--tts", choices=["edge", "sovits", "fish"], help="her voice (overrides the config)")
    args = parser.parse_args()

    cfg = load_config()
    cfg["asr"] = args.asr or cfg["asr"]
    cfg["tts"] = args.tts or cfg["tts"]
    name = cfg.get("name", "Aiko")

    avatar_profile = vrm_inspect.inspect_avatar(ROOT / cfg["vrm_model"])
    cfg["avatar_context"] = avatar_profile["summary"]
    traits = avatar_profile.get("traits", {})

    print(f"\n=== {name}  |  model: {cfg['model']}  |  ears: {cfg['asr']}  |  voice: {cfg['tts']} ===")
    if traits:
        print(
            f"[avatar] hair={traits.get('hair')} | eyes={traits.get('eyes')} | "
            f"glasses={traits.get('glasses') or 'none'} | top={traits.get('top')} | ~{traits.get('height_cm')}cm"
        )
    memory.init_memory(cfg)
    memory.start_auto_backup()
    llm.check(cfg)
    asr.check(cfg)
    tts.check(cfg)
    viewer.start(cfg)
    print("[ready] Waiting for browser audio on /audio...")

    last_reply = ""
    explored_topics = set()
    while True:
        try:
            viewer.set_status("ready")
            kind, payload = viewer.receive()
            label = None
            history_note = None
            pose = None
            if kind == "event":
                if payload["type"] == "curious":
                    label, text, history_note, pose = pick_curiosity_topic(
                        avatar_profile, explored_topics, last_reply=last_reply
                    )
                    print(f"[curious] {payload['trigger']} -> {pose}")
                    viewer.set_status("thinking", user_text=label, reply_text="", mood="curious", pose=pose)
                    pose = None
                elif payload["type"] == "flip":
                    label, text, history_note = build_flip_prompt(payload, last_reply=last_reply)
                    print(f"[flip] backflip (repeats={payload['repeats']})")
                    viewer.set_status("thinking", user_text=label, reply_text="")
                elif payload["type"] == "pat":
                    label, text, history_note = build_pat_prompt(payload, last_reply=last_reply)
                    print(f"[touch] pat {payload['gesture']} (repeats={payload['repeats']})")
                    viewer.set_status("thinking", user_text=label, reply_text="")
                else:
                    label, text, history_note = build_hand_prompt(payload, last_reply=last_reply)
                    print(f"[touch] {payload['hand']} {payload['gesture']} ({payload['zone']}, repeats={payload['repeats']})")
                    viewer.set_status("thinking", user_text=label, reply_text="")
            else:
                if not payload:
                    continue
                viewer.set_status("transcribing")
                text = asr.transcribe(payload, cfg)
            if not text:
                print("(heard nothing, try again)")
                viewer.set_status("ready", user_text="", reply_text="(heard nothing, try again)")
                continue
            print(f"You:  {label or text}")
            viewer.set_status("thinking", user_text=label or text, reply_text="")
            answer, mood = llm.reply_with_mood(
                text,
                cfg,
                history_user_text=history_note,
                on_status=lambda st, detail: viewer.set_status("thinking", user_text=label or text, reply_text=f"({detail})") if st == "searching" else None,
            )
            last_reply = answer
            if kind != "event":
                pose = infer_pose_from_dialogue(text, answer)
            print(f"{name} [{mood}]: {answer}")
            viewer.set_status("voicing", user_text=label or text, reply_text=answer, mood=mood)
            wav_path = tts.speak(answer, cfg)
            viewer.set_status("speaking", pose=pose)
            viewer.play(wav_path)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            return
        except Exception as e:  # one bad turn should not end the chat
            print(f"[error] {type(e).__name__}: {e}")
            viewer.set_status("ready", reply_text=f"[error] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
