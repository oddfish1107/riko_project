"""Her brain: Gemini 2.5 primary (with automatic Groq fallback) + persistent SQLite memory."""
import os
import re

from google import genai
from google.genai import types
from openai import OpenAI

from riko import affect, memory
from riko.config import need_key

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

VALID_MOODS = (
    "happy", "shy", "surprised", "angry", "relaxed", "sad",
    "curious", "puzzled", "smug", "pout", "wink", "shocked", "neutral",
)
MOOD_ALIASES = {
    "confused": "puzzled", "flustered": "shy", "embarrassed": "shy",
    "teasing": "smug", "annoyed": "pout", "sulky": "pout",
    "amazed": "curious", "wonder": "curious", "deadpan": "shocked",
}
_MOOD_RE = re.compile(r"\[([^\]]+)\]")
_META_HINTS = ("prompt", "choose", "mood", "default", "let's go with", "infer", "tag")
_CUTOFF_WORDS = ("you're", "i'm", "it's", "that's", "what", "who", "why")
_warned_missing_gemini = False


def _provider(cfg):
    return (cfg.get("llm") or "gemini").strip().lower()


def _extract_mood(tag_text):
    lower = tag_text.lower()
    for valid in VALID_MOODS:
        if re.search(rf"\b{valid}\b", lower):
            return valid
    for alias, mapped in MOOD_ALIASES.items():
        if re.search(rf"\b{alias}\b", lower):
            return mapped
    return None


def parse_mood(raw_text):
    """Strip <think> blocks, leaked meta-reasoning, stage directions, and extract [mood]."""
    text = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^.*?</think>\s*", "", text, flags=re.DOTALL | re.IGNORECASE)

    matches = [m for m in _MOOD_RE.finditer(text) if _extract_mood(m.group(1))]
    if matches and matches[-1].start() > 0:
        prefix = text[:matches[-1].start()].lower()
        if "]" in prefix or any(h in prefix for h in _META_HINTS):
            text = text[matches[-1].start():]

    mood = "neutral"
    match = re.match(r"^\s*\[([^\]]+)\]\s*", text)
    if match:
        found = _extract_mood(match.group(1))
        if found:
            mood = found
        text = text[match.end():]

    text = re.sub(r"^\s*\[[^\]]+\]\s*", "", text)
    text = re.sub(r"^\s*\([^)]{3,200}\)\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    return text, mood


def _is_truncated(text):
    """Detect empty or mid-sentence cutoffs lacking terminal punctuation."""
    t = (text or "").strip().rstrip("\"'”’")
    if not t:
        return True
    if len(t.split()) <= 1 and t.lower().rstrip(".!?…~") in _CUTOFF_WORDS:
        return True
    return t[-1] not in ".!?…~"


def check(cfg):
    provider = _provider(cfg)
    if provider == "gemini":
        gem_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        if gem_key:
            print(f"[setup] GEMINI_API_KEY found (Gemini primary: {cfg.get('model', DEFAULT_GEMINI_MODEL)})")
            if groq_key:
                print(f"[setup] GROQ_API_KEY standby fallback ready ({cfg.get('groq_fallback_model', DEFAULT_GROQ_MODEL)})")
            return
        if groq_key:
            print(
                f"[setup] GEMINI_API_KEY not set in .env yet — running on Groq fallback "
                f"({cfg.get('groq_fallback_model', DEFAULT_GROQ_MODEL)}) until you paste GEMINI_API_KEY"
            )
            return
        need_key("GEMINI_API_KEY", f"the LLM (gemini), model {cfg.get('model', DEFAULT_GEMINI_MODEL)}")
    elif provider == "groq":
        need_key("GROQ_API_KEY", f"the LLM (groq), model {cfg['model']}")
    else:
        need_key("OPENAI_API_KEY", f"the LLM (openai), model {cfg['model']}")


def _build_recent_messages(turns):
    recent = []
    skip_next = False
    for i, item in enumerate(turns):
        if skip_next:
            skip_next = False
            continue
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role == "user":
            if i + 1 < len(turns) and turns[i + 1].get("role") == "assistant" and not (turns[i + 1].get("content") or "").strip():
                skip_next = True
                continue
            if content:
                recent.append({"role": "user", "content": content})
        elif role == "assistant":
            if not content:
                continue
            mood = item.get("mood") or "neutral"
            recent.append({"role": "assistant", "content": f"[{mood}] {content}"})
    return recent


def _call_gemini(model_name, system_prompt, messages):
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    client = genai.Client(api_key=api_key)
    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.85,
            max_output_tokens=1024,
        ),
    )
    return response.text or ""


def _call_groq(model_name, system_prompt, messages):
    client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)
    msgs = [{"role": "system", "content": system_prompt}, *messages]
    try:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.85,
            max_completion_tokens=1024,
            messages=msgs,
            extra_body={"reasoning_format": "hidden"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.85,
            max_completion_tokens=1024,
            messages=msgs,
        )
    return response.choices[0].message.content or ""


def _call_llm(cfg, system_prompt, messages):
    global _warned_missing_gemini
    provider = _provider(cfg)
    if provider == "gemini":
        gem_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        gem_model = cfg.get("model") or DEFAULT_GEMINI_MODEL
        groq_model = cfg.get("groq_fallback_model") or DEFAULT_GROQ_MODEL
        if gem_key:
            try:
                return _call_gemini(gem_model, system_prompt, messages)
            except Exception as err:
                if groq_key:
                    print(f"[llm] Gemini error ({type(err).__name__}: {err}); falling back to Groq ({groq_model})")
                    return _call_groq(groq_model, system_prompt, messages)
                raise
        if groq_key:
            if not _warned_missing_gemini:
                _warned_missing_gemini = True
                print(f"[llm] Using Groq ({groq_model}) — paste GEMINI_API_KEY in .env anytime to switch to {gem_model}")
            return _call_groq(groq_model, system_prompt, messages)
        raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured in .env")

    if provider == "groq":
        return _call_groq(cfg["model"], system_prompt, messages)

    response = OpenAI().responses.create(
        model=cfg["model"],
        instructions=system_prompt,
        input=messages,
    )
    return response.output_text


def reply_with_mood(user_text, cfg, history_user_text=None, source="chat", extra_context=""):
    """Get (answer, mood) from Gemini/Groq and persist to SQLite + chat_history.json."""
    turns = memory.get_recent_turns(limit=16)
    recent = _build_recent_messages(turns)

    system_prompt = cfg["system_prompt"].rstrip()
    if cfg.get("avatar_context"):
        system_prompt += "\n\n" + cfg["avatar_context"].strip()
    facts_summary = memory.get_facts_summary()
    if facts_summary:
        system_prompt += "\n\n" + facts_summary
    inner_state = affect.describe_inner_state()
    if inner_state:
        system_prompt += "\n\n" + inner_state
    if extra_context:
        system_prompt += "\n" + extra_context.strip()

    answer, mood = "", "neutral"
    for attempt in range(2):
        prompt = user_text if attempt == 0 else (
            user_text + " (Important: reply in 1-2 complete, finished sentences ending with . ! or ?)"
        )
        raw_answer = _call_llm(cfg, system_prompt, recent + [{"role": "user", "content": prompt}])
        answer, mood = parse_mood(raw_answer)
        if not _is_truncated(answer):
            break

    if not answer:
        return "Sorry, I lost my train of thought—say that again?", "puzzled"

    memory.record_turn(
        history_user_text or user_text,
        answer,
        mood=mood,
        source=source,
        history_file=cfg.get("history_file", "chat_history.json"),
    )
    return answer, mood


def reply(user_text, cfg):
    return reply_with_mood(user_text, cfg)[0]


if __name__ == "__main__":
    from riko.config import load_config
    cfg = load_config()
    memory.init_memory(cfg)
    check(cfg)
    print(f"{cfg.get('name', 'Aiko')}:", reply("Hi! Say something short.", cfg))
