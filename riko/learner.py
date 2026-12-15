"""Asynchronous Self-Learning, Fact Extraction & Anti-Stagnation Reflection Engine (Phase 2).

Runs strictly in a background daemon worker *after* Aiko finishes speaking so live voice
latency stays 0ms:
1. Immediate Web-Research Retention: distills internet search / webpage findings into
   `knowledge` in SQLite (`aiko_memory.db` -> auto-synced to Google Drive).
2. Periodic Deep Reflection (every 6 user turns or during quiet breaks):
   - Extracts durable facts/preferences/projects about the user into `facts`.
   - Extracts new domain knowledge discussed with the user into `knowledge`.
   - Writes an episodic summary (`episodes`) with natural follow-up threads.
   - Refreshes `persona_spark_v1` (curiosity angle + anti-repetition guard) so Aiko's
     thinking and phrasing continuously evolve instead of becoming rigid!
"""
import json
import queue
import re
import threading
import time

from riko import memory

REFLECT_STATE_KEY = "learner_state_v1"
SPARK_STATE_KEY = "persona_spark_v1"

_learn_queue: queue.Queue = queue.Queue()
_worker_started = False


def get_persona_spark_hint(recent_assistant_lines: list[str] = None) -> str:
    """Return dynamic anti-rigidity & curiosity guidance for the LLM system prompt."""
    parts = []
    spark = memory.get_state_json(SPARK_STATE_KEY)
    if isinstance(spark, dict):
        angle = (spark.get("curiosity_angle") or "").strip()
        style = (spark.get("style_refresh") or "").strip()
        if angle or style:
            parts.append(
                f"[Evolving mindset note: {style} Current curiosity thread: {angle}]".strip()
            )

    if recent_assistant_lines:
        openers = []
        for line in recent_assistant_lines[-3:]:
            words = (line or "").strip().split()
            if len(words) >= 2:
                openers.append(" ".join(words[:3]))
        if openers:
            parts.append(
                f"[Anti-repetition guard: vary your sentence structure and do NOT start with the same opening words as your recent lines: {openers}.]"
            )
    return "\n".join(parts)


def record_web_learning(query: str, search_results: list[dict], assistant_answer: str):
    """Immediately retain useful web-researched knowledge in SQLite."""
    q = (query or "").strip()
    ans = (assistant_answer or "").strip()
    if not q or not ans or not search_results:
        return
    top = search_results[0]
    url = top.get("url", "")
    snippets = " | ".join(r.get("snippet", "")[:140] for r in search_results[:2] if r.get("snippet"))
    summary = f"{ans} (Key facts: {snippets})"[:1100] if snippets else ans
    memory.upsert_knowledge(topic=q[:150], summary=summary, source_url=url, tags="web_research")
    print(f"[learner] Retained web knowledge on topic: {q[:60]!r}")


def _extract_json_obj(raw_text: str) -> dict | None:
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_reflection_now(cfg: dict, raw_llm_fn) -> bool:
    """Analyze unreflected conversation turns to learn user facts, knowledge, episodes & refresh persona."""
    st = memory.get_state_json(REFLECT_STATE_KEY, default={"last_reflected_id": 0, "last_reflect_ts": 0.0})
    last_id = int(st.get("last_reflected_id", 0))
    latest_id = memory.get_latest_turn_id()

    # On very first run with 200+ imported historical messages, jump near the recent tail
    if last_id == 0 and latest_id > 20:
        last_id = latest_id - 16

    new_turns = memory.get_turns_since_id(last_id, limit=24)
    if len(new_turns) < 4:
        return False

    convo_lines = []
    for t in new_turns:
        role = "User" if t["role"] == "user" else "Aiko"
        convo_lines.append(f"{role}: {t['content']}")
    transcript = "\n".join(convo_lines)
    existing_facts = memory.get_facts_summary(max_facts=15)

    sys_prompt = (
        "You are Aiko's background memory consolidation & self-reflection engine. "
        "Analyze the recent dialogue between User and Aiko, and output ONLY a valid JSON object (no markdown, no extra text) with this exact schema:\n"
        "{\n"
        '  "user_facts": [{"category": "study_work|interests|preferences|identity|habits|goals", "key": "short_snake_key", "value": "concise durable fact learned about the user"}],\n'
        '  "learned_knowledge": [{"topic": "specific subject", "summary": "useful factual takeaway to remember", "tags": "comma,tags"}],\n'
        '  "episode": {"summary": "1-2 sentence summary of what happened in this conversation", "topics": "main topics", "follow_up": "optional thoughtful question/topic Aiko could ask about next time"},\n'
        '  "persona_spark": {"style_refresh": "1 short tip to keep Aiko\'s replies fresh, natural, and non-repetitive based on how she talked above", "curiosity_angle": "1 genuine thing Aiko is currently curious about regarding the user or the world"}\n'
        "}\n"
        "Rules: Only include genuinely true, durable `user_facts` (empty list [] if nothing new). Keep every string concise."
    )
    user_msg = f"{existing_facts}\n\nRecent conversation turns to reflect on:\n{transcript}"

    try:
        raw = raw_llm_fn(cfg, sys_prompt, [{"role": "user", "content": user_msg}])
        data = _extract_json_obj(raw)
        if not data:
            return False

        facts_added = 0
        for f in (data.get("user_facts") or [])[:6]:
            if isinstance(f, dict) and f.get("key") and f.get("value"):
                cat = str(f.get("category") or "preferences")[:40]
                memory.upsert_fact(cat, str(f["key"])[:60], str(f["value"])[:220])
                facts_added += 1

        know_added = 0
        for k in (data.get("learned_knowledge") or [])[:4]:
            if isinstance(k, dict) and k.get("topic") and k.get("summary"):
                memory.upsert_knowledge(
                    topic=str(k["topic"]),
                    summary=str(k["summary"]),
                    tags=str(k.get("tags") or "conversation"),
                )
                know_added += 1

        ep = data.get("episode")
        if isinstance(ep, dict) and ep.get("summary"):
            memory.add_episode(
                summary=str(ep["summary"]),
                topics=str(ep.get("topics") or ""),
                follow_up=str(ep.get("follow_up") or ""),
            )

        sp = data.get("persona_spark")
        if isinstance(sp, dict) and (sp.get("style_refresh") or sp.get("curiosity_angle")):
            memory.set_state_json(
                SPARK_STATE_KEY,
                {
                    "style_refresh": str(sp.get("style_refresh") or "")[:200],
                    "curiosity_angle": str(sp.get("curiosity_angle") or "")[:200],
                    "updated_ts": time.time(),
                },
                mark_dirty=True,
            )

        st["last_reflected_id"] = int(new_turns[-1]["id"])
        st["last_reflect_ts"] = time.time()
        memory.set_state_json(REFLECT_STATE_KEY, st, mark_dirty=True)
        print(f"[learner] Reflection complete (+{facts_added} user facts, +{know_added} knowledge items, +1 episode)")
        return True
    except Exception as err:
        print(f"[learner] Reflection skipped ({type(err).__name__}: {err})")
        return False


def enqueue_post_turn_learning(cfg: dict, raw_llm_fn, web_events: list[dict] = None, assistant_answer: str = ""):
    """Schedule non-blocking post-turn knowledge retention & periodic reflection."""
    _ensure_worker()
    _learn_queue.put((cfg, raw_llm_fn, web_events or [], assistant_answer))


def _ensure_worker():
    global _worker_started
    if _worker_started:
        return
    _worker_started = True

    def _loop():
        while True:
            cfg, raw_llm_fn, web_events, assistant_answer = _learn_queue.get()
            try:
                for ev in web_events:
                    if ev.get("kind") == "search" and ev.get("results"):
                        record_web_learning(ev["query"], ev["results"], assistant_answer)
                    elif ev.get("kind") == "page" and ev.get("text"):
                        memory.upsert_knowledge(
                            topic=ev.get("title") or ev.get("url", "Webpage"),
                            summary=f"{assistant_answer} (Source excerpt: {ev['text'][:350]})",
                            source_url=ev.get("url", ""),
                            tags="webpage_read",
                        )

                # Trigger deep reflection every >= 12 new messages (~6 user-assistant exchanges)
                st = memory.get_state_json(REFLECT_STATE_KEY, default={"last_reflected_id": 0, "last_reflect_ts": 0.0})
                last_id = int(st.get("last_reflected_id", 0))
                latest_id = memory.get_latest_turn_id()
                unreflected = (latest_id - last_id) if last_id > 0 else min(latest_id, 16)
                if unreflected >= 12:
                    run_reflection_now(cfg, raw_llm_fn)
            except Exception as err:
                print(f"[learner] Background worker error: {err}")
            finally:
                _learn_queue.task_done()

    threading.Thread(target=_loop, name="aiko-self-learner", daemon=True).start()
