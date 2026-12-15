"""Her brain (Phase 2): Gemini 2.5 + Groq fallback, Live Internet Tool-Calling,
3-Layer Semantic Memory Recall, and Asynchronous Self-Learning / Anti-Stagnation.
"""
import datetime as dt
import json
import os
import re

from google import genai
from google.genai import types
from openai import OpenAI

from riko import affect, learner, memory, web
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

OPENAI_WEB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live internet and current news for real-time facts, weather, news, "
                "prices, recent events, technical releases, or topics you are unsure about."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search query in Vietnamese or English.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_webpage",
            "description": "Fetch and read the clean text content of a specific public webpage URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full http:// or https:// URL to read.",
                    }
                },
                "required": ["url"],
            },
        },
    },
]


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


def _run_web_tool(name: str, args: dict, web_events: list, on_status=None, gem_key: str = "", gem_model: str = "") -> str:
    if name == "web_search":
        q = str((args or {}).get("query") or "").strip()
        if not q:
            return "Empty query."
        if on_status:
            on_status("searching", f"Searching web: {q[:52]}")
        print(f"[web] Searching internet for: {q!r}")
        res = web.web_search(q, max_results=5)
        # If multi-source search found nothing AND Gemini key is available, use Gemini Google Search grounding!
        if not res["results"] and gem_key:
            try:
                client = genai.Client(api_key=gem_key)
                g_resp = client.models.generate_content(
                    model=gem_model or DEFAULT_GEMINI_MODEL,
                    contents=f"Search Google and summarize the key current facts for: {q}",
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.2,
                        max_output_tokens=400,
                    ),
                )
                if g_resp.text:
                    res["results"] = [{"source": "google_grounding", "title": q, "url": "", "snippet": g_resp.text[:350]}]
                    res["formatted"] = f"[Google Search Grounded Summary for {q!r}]:\n{g_resp.text}"
            except Exception:
                pass
        web_events.append({"kind": "search", "query": q, "results": res["results"]})
        return res["formatted"]

    if name == "read_webpage":
        url = str((args or {}).get("url") or "").strip()
        if on_status:
            on_status("searching", f"Reading webpage: {url[:48]}")
        print(f"[web] Reading webpage: {url}")
        page = web.fetch_webpage_text(url, max_chars=3000)
        if page["error"]:
            return f"Could not read {url}: {page['error']}"
        web_events.append({"kind": "page", "url": url, "title": page["title"], "text": page["text"]})
        return f"[Webpage {page['title']!r} ({url})]:\n{page['text']}"

    return f"Unknown tool: {name}"


def _call_gemini(model_name, system_prompt, messages, allow_tools=False, web_events=None, on_status=None):
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    client = genai.Client(api_key=api_key)
    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

    gem_tools = None
    if allow_tools:
        gem_tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="web_search",
                        description=OPENAI_WEB_TOOLS[0]["function"]["description"],
                        parameters=OPENAI_WEB_TOOLS[0]["function"]["parameters"],
                    ),
                    types.FunctionDeclaration(
                        name="read_webpage",
                        description=OPENAI_WEB_TOOLS[1]["function"]["description"],
                        parameters=OPENAI_WEB_TOOLS[1]["function"]["parameters"],
                    ),
                ]
            )
        ]

    for _ in range(3):
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.85,
                max_output_tokens=1024,
                tools=gem_tools,
            ),
        )
        fcalls = getattr(response, "function_calls", None)
        if not allow_tools or not fcalls:
            return response.text or ""

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)
        tool_parts = []
        for fc in fcalls[:2]:
            out_txt = _run_web_tool(
                fc.name,
                dict(fc.args or {}),
                web_events if web_events is not None else [],
                on_status=on_status,
                gem_key=api_key,
                gem_model=model_name,
            )
            tool_parts.append(types.Part.from_function_response(name=fc.name, response={"result": out_txt}))
        contents.append(types.Content(role="user", parts=tool_parts))
        gem_tools = None  # synthesize final spoken answer after tool round

    return ""


def _recover_groq_failed_tool_gen(err) -> tuple[str, dict] | None:
    """If Groq's gpt-oss model emits extra args in a tool call (`tool_use_failed`), parse its query gracefully."""
    body = getattr(err, "body", None)
    if not isinstance(body, dict):
        return None
    err_obj = body.get("error") or {}
    failed_gen = err_obj.get("failed_generation") or ""
    if not failed_gen:
        return None
    m = re.search(r"\{.*\}", failed_gen, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        name = obj.get("name") or ""
        args = obj.get("arguments") or obj.get("parameters") or {}
        if isinstance(args, str):
            args = json.loads(args)
        if name in ("web_search", "read_webpage") and isinstance(args, dict):
            return name, args
    except Exception:
        pass
    return None


def _call_groq(model_name, system_prompt, messages, allow_tools=False, web_events=None, on_status=None):
    client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)
    no_tool_suffix = "\n\n(Respond directly in plain spoken text starting with [mood]. Do NOT invoke any function or tool call.)"
    msgs = [{"role": "system", "content": system_prompt if allow_tools else (system_prompt + no_tool_suffix)}, *messages]

    if allow_tools:
        try:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.80,
                max_completion_tokens=1024,
                messages=msgs,
                tools=OPENAI_WEB_TOOLS,
                tool_choice="auto",
            )
            choice_msg = resp.choices[0].message
            tcalls = getattr(choice_msg, "tool_calls", None)
            if tcalls:
                tool_blocks = []
                for tc in tcalls[:2]:
                    try:
                        parsed_args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        parsed_args = {}
                    tool_blocks.append(
                        _run_web_tool(
                            tc.function.name,
                            parsed_args,
                            web_events if web_events is not None else [],
                            on_status=on_status,
                        )
                    )
                enriched_sys = (
                    system_prompt
                    + "\n\nFresh Internet results:\n"
                    + "\n\n".join(tool_blocks)
                    + no_tool_suffix
                )
                final_resp = client.chat.completions.create(
                    model=model_name,
                    temperature=0.82,
                    max_completion_tokens=1024,
                    messages=[{"role": "system", "content": enriched_sys}, *messages],
                    tool_choice="none",
                )
                return final_resp.choices[0].message.content or ""
            if choice_msg.content:
                return choice_msg.content
        except Exception as err:
            recovered = _recover_groq_failed_tool_gen(err)
            if recovered:
                t_name, t_args = recovered
                out_txt = _run_web_tool(
                    t_name, t_args, web_events if web_events is not None else [], on_status=on_status
                )
                system_prompt = system_prompt + "\n\nFresh Internet results:\n" + out_txt
            else:
                print(f"[llm] Groq tool-call fallback ({type(err).__name__}: {err})")

    plain_msgs = [{"role": "system", "content": system_prompt + no_tool_suffix}, *messages]
    try:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.85,
            max_completion_tokens=1024,
            messages=plain_msgs,
            extra_body={"reasoning_format": "hidden"},
        )
        return response.choices[0].message.content or ""
    except Exception as err:
        recovered = _recover_groq_failed_tool_gen(err)
        if recovered:
            t_name, t_args = recovered
            if not web_events:
                out_txt = _run_web_tool(
                    t_name, t_args, web_events if web_events is not None else [], on_status=on_status
                )
                plain_msgs[0]["content"] = system_prompt + "\n\nFresh Internet results:\n" + out_txt + no_tool_suffix
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.75,
            max_completion_tokens=1024,
            messages=plain_msgs,
        )
        return response.choices[0].message.content or ""


def call_llm_plain(cfg, system_prompt, messages):
    """Plain text/JSON completion helper without tools (used by background reflection)."""
    provider = _provider(cfg)
    gem_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if provider == "gemini" and gem_key:
        try:
            return _call_gemini(cfg.get("model") or DEFAULT_GEMINI_MODEL, system_prompt, messages, allow_tools=False)
        except Exception:
            if not groq_key:
                raise
    model_name = (cfg.get("groq_fallback_model") or DEFAULT_GROQ_MODEL) if provider == "gemini" else cfg["model"]
    client = OpenAI(api_key=groq_key, base_url=GROQ_BASE_URL)
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.4,
        max_completion_tokens=1024,
        messages=[{"role": "system", "content": system_prompt}, *messages],
    )
    return resp.choices[0].message.content or ""


def _call_llm(cfg, system_prompt, messages, allow_tools=False, web_events=None, on_status=None):
    global _warned_missing_gemini
    provider = _provider(cfg)
    if provider == "gemini":
        gem_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        gem_model = cfg.get("model") or DEFAULT_GEMINI_MODEL
        groq_model = cfg.get("groq_fallback_model") or DEFAULT_GROQ_MODEL
        if gem_key:
            try:
                return _call_gemini(
                    gem_model, system_prompt, messages, allow_tools=allow_tools, web_events=web_events, on_status=on_status
                )
            except Exception as err:
                if groq_key:
                    print(f"[llm] Gemini error ({type(err).__name__}: {err}); falling back to Groq ({groq_model})")
                    return _call_groq(
                        groq_model, system_prompt, messages, allow_tools=allow_tools, web_events=web_events, on_status=on_status
                    )
                raise
        if groq_key:
            if not _warned_missing_gemini:
                _warned_missing_gemini = True
                print(f"[llm] Using Groq ({groq_model}) — paste GEMINI_API_KEY in .env anytime to switch to {gem_model}")
            return _call_groq(
                groq_model, system_prompt, messages, allow_tools=allow_tools, web_events=web_events, on_status=on_status
            )
        raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured in .env")

    if provider == "groq":
        return _call_groq(
            cfg["model"], system_prompt, messages, allow_tools=allow_tools, web_events=web_events, on_status=on_status
        )

    response = OpenAI().responses.create(
        model=cfg["model"],
        instructions=system_prompt,
        input=messages,
    )
    return response.output_text


def reply_with_mood(user_text, cfg, history_user_text=None, source="chat", extra_context="", on_status=None):
    """Get (answer, mood) using 3-layer semantic memory + live Internet tools, then enqueue background learning."""
    turns = memory.get_recent_turns(limit=16)
    recent = _build_recent_messages(turns)
    recent_assistant_lines = [t["content"] for t in turns if t.get("role") == "assistant"]

    now_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M (%A)")
    system_prompt = cfg["system_prompt"].rstrip()
    system_prompt += f"\n\n[Current real-world local date & time: {now_str}]"

    if cfg.get("avatar_context"):
        system_prompt += "\n\n" + cfg["avatar_context"].strip()

    facts_summary = memory.get_facts_summary()
    if facts_summary:
        system_prompt += "\n\n" + facts_summary

    # Semantic recall from learned knowledge vault & past episodic reflections
    is_chat_turn = not source.startswith("event:")
    if is_chat_turn:
        recalled = memory.search_relevant_context(user_text)
        if recalled:
            system_prompt += "\n\n" + recalled

    spark_hint = learner.get_persona_spark_hint(recent_assistant_lines)
    if spark_hint:
        system_prompt += "\n\n" + spark_hint

    inner_state = affect.describe_inner_state()
    if inner_state:
        system_prompt += "\n\n" + inner_state
    if extra_context:
        system_prompt += "\n" + extra_context.strip()

    web_cfg = cfg.get("internet") or {}
    web_enabled = bool(web_cfg.get("enabled", True)) and is_chat_turn
    web_events: list[dict] = []
    prefetched_blocks: list[str] = []

    # Fast-path 1: If user included explicit URL(s), read the webpage right away
    if web_enabled:
        urls = web.extract_urls(user_text)
        for u in urls[:1]:
            prefetched_blocks.append(_run_web_tool("read_webpage", {"url": u}, web_events, on_status=on_status))

        # Fast-path 2: If user explicitly asked for live news/weather/prices/web search, fetch in 1 pass
        if not prefetched_blocks:
            auto_ok, auto_q = web.should_auto_search(user_text)
            if auto_ok:
                gem_key = (os.getenv("GEMINI_API_KEY") or "").strip()
                gem_model = cfg.get("model") or DEFAULT_GEMINI_MODEL
                prefetched_blocks.append(
                    _run_web_tool("web_search", {"query": auto_q}, web_events, on_status=on_status, gem_key=gem_key, gem_model=gem_model)
                )

    if prefetched_blocks:
        system_prompt += (
            "\n\nUse the fresh Internet information below naturally in your spoken reply "
            "(summarize the key answer conversationally in 1-2 short sentences—NEVER read raw URLs aloud):\n"
            + "\n\n".join(prefetched_blocks)
        )

    # Allow autonomous tool-calling if web is enabled and we haven't already pre-fetched
    allow_tools = web_enabled and not prefetched_blocks

    answer, mood = "", "neutral"
    for attempt in range(2):
        prompt = user_text if attempt == 0 else (
            user_text + " (Important: reply in 1-2 complete, finished sentences ending with . ! or ?)"
        )
        raw_answer = _call_llm(
            cfg,
            system_prompt,
            recent + [{"role": "user", "content": prompt}],
            allow_tools=(allow_tools and attempt == 0),
            web_events=web_events,
            on_status=on_status,
        )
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

    # Asynchronous post-turn knowledge retention & periodic reflection (0ms added latency)
    if is_chat_turn:
        learner.enqueue_post_turn_learning(cfg, call_llm_plain, web_events=web_events, assistant_answer=answer)

    return answer, mood


def reply(user_text, cfg):
    return reply_with_mood(user_text, cfg)[0]


if __name__ == "__main__":
    from riko.config import load_config
    cfg = load_config()
    memory.init_memory(cfg)
    check(cfg)
    print(f"{cfg.get('name', 'Aiko')}:", reply("Hi! Say something short.", cfg))
