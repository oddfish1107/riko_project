"""Persistent SQLite memory for Aiko + automatic Google Drive & D: drive snapshots.

Protects Aiko's conversation history, learned user facts, and relationship state
across 3-month Windows resets without risking SQLite file-lock corruption on cloud sync folders.
"""
import atexit
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import string
import threading
import time
import unicodedata
import zlib
from pathlib import Path

import numpy as np

from riko.config import ROOT

VEC_DIM = 384
_STOP_TOKENS = {
    "the", "and", "for", "that", "this", "with", "you", "are", "was", "have", "from", "what", "how",
    "cua", "va", "la", "cho", "nay", "voi", "ban", "toi", "minh", "nhung", "mot", "cac", "trong", "khong",
    "aiko", "hey", "oi", "nhe", "nha",
}


def _fold_text(text: str) -> str:
    if not text:
        return ""
    s = text.lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def text_to_vector(text: str, dim: int = VEC_DIM) -> np.ndarray:
    """Deterministic multilingual (VI + EN) signed feature-hashing vector (L2-normalized float32).

    Uses `zlib.crc32` (never Python's randomized `hash()`) so vectors remain 100% consistent
    across reboots, OS resets, and Google Drive restores, with < 0.2ms compute and 0 extra RAM.
    """
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec

    raw_lower = re.sub(r"[^\w\s]", " ", text.lower())
    raw_words = [w for w in raw_lower.split() if len(w) >= 2 and w not in _STOP_TOKENS]
    folded = _fold_text(text)
    folded_words = [w for w in folded.split() if len(w) >= 2 and w not in _STOP_TOKENS]

    features: list[tuple[str, float]] = []
    # 1. Exact words (preserves Vietnamese tonal distinctions)
    for w in raw_words:
        features.append((f"w:{w}", 0.80))
    # 2. Diacritic-folded words & word bigrams (matches VI with/without accents & EN stems)
    for idx, w in enumerate(folded_words):
        features.append((f"f:{w}", 1.65))
        if idx + 1 < len(folded_words):
            features.append((f"b:{w}_{folded_words[idx + 1]}", 1.35))
        # 3. Character 4-grams inside content words (handles inflections & fuzzy typos)
        if len(w) >= 4:
            padded = f"^{w}$"
            for k in range(len(padded) - 3):
                features.append((f"c:{padded[k:k+4]}", 0.35))

    if not features:
        return vec

    counts: dict[str, float] = {}
    for feat, weight in features:
        counts[feat] = counts.get(feat, 0.0) + weight

    for feat, tf in counts.items():
        h = zlib.crc32(feat.encode("utf-8")) & 0xFFFFFFFF
        bucket = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * (1.0 + math.log1p(tf))

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _keyword_set(text: str) -> set[str]:
    return {w for w in _fold_text(text).split() if len(w) >= 3 and w not in _STOP_TOKENS}

MEMORY_DIR = ROOT / "memory"
DB_PATH = MEMORY_DIR / "aiko_memory.db"
LOCAL_BACKUP_DIR = Path("D:/Aiko_Memory_Backup") if Path("D:/").exists() else (ROOT / "backups")

_db_lock = threading.RLock()
_dirty = False
_last_backup_mono = 0.0
_last_known_gdrive = None
_backup_thread_started = False


def discover_google_drive_dir():
    """Locate Google Drive for Desktop's synced folder on Windows (if mounted or configured)."""
    override = (os.getenv("AIKO_GDRIVE_DIR") or "").strip()
    if override:
        p = Path(override).expanduser()
        return p if p.name.lower() == "aiko_memory" else (p / "Aiko_Memory")

    candidates = []
    # Check mounted Google Drive letters (G: is default for Google Drive for Desktop)
    drive_letters = ["G", "H", "I", "J", "K", *[c for c in string.ascii_uppercase if c not in "ABCGHIJK"]]
    subnames = ("My Drive", "Drive của tôi", "Google Drive")
    for letter in drive_letters:
        root = Path(f"{letter}:/")
        if not root.exists():
            continue
        for sub in subnames:
            cand = root / sub
            if cand.exists() and cand.is_dir():
                candidates.append(cand / "Aiko_Memory")

    user_home = Path.home()
    for sub in ("Google Drive", "My Drive", "GoogleDrive"):
        cand = user_home / sub
        if cand.exists() and cand.is_dir():
            candidates.append(cand / "Aiko_Memory")

    return candidates[0] if candidates else None


def _connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _init_schema(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            mood TEXT DEFAULT '',
            source TEXT DEFAULT 'chat'
        );
        CREATE INDEX IF NOT EXISTS idx_conv_ts ON conversations(ts);

        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            confidence REAL DEFAULT 1.0,
            updated_at REAL NOT NULL,
            UNIQUE(category, key)
        );

        CREATE TABLE IF NOT EXISTS state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mood_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            detected_mood TEXT NOT NULL,
            confidence REAL NOT NULL,
            pitch_hz REAL DEFAULT 0.0,
            energy_rms REAL DEFAULT 0.0,
            tempo_hz REAL DEFAULT 0.0,
            note TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_mood_obs_ts ON mood_observations(ts);

        CREATE TABLE IF NOT EXISTS knowledge (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            summary TEXT NOT NULL,
            source_url TEXT DEFAULT '',
            tags TEXT DEFAULT '',
            vec BLOB,
            hit_count INTEGER DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            UNIQUE(topic)
        );
        CREATE INDEX IF NOT EXISTS idx_knowledge_updated ON knowledge(updated_at);

        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            summary TEXT NOT NULL,
            topics TEXT DEFAULT '',
            user_mood TEXT DEFAULT 'calm',
            follow_up TEXT DEFAULT '',
            vec BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts);
        """
    )
    conn.commit()


def _restore_if_missing():
    """If local DB is absent (e.g., after a Windows reset), restore from Google Drive or D: backup."""
    if DB_PATH.exists() and DB_PATH.stat().st_size > 4096:
        return False

    sources = []
    gdrive = discover_google_drive_dir()
    if gdrive:
        sources.append(gdrive / "aiko_memory_latest.db")
    sources.append(LOCAL_BACKUP_DIR / "aiko_memory_latest.db")

    existing = [p for p in sources if p.exists() and p.stat().st_size > 4096]
    if not existing:
        return False

    # Pick newest snapshot by modification time
    newest = max(existing, key=lambda p: p.stat().st_mtime)
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(newest, DB_PATH)
    print(f"[memory] Restored Aiko memory snapshot from {newest}")

    hist_backup = newest.parent / "chat_history.json"
    local_hist = ROOT / "chat_history.json"
    if hist_backup.exists() and not local_hist.exists():
        shutil.copy2(hist_backup, local_hist)
    return True


def init_memory(cfg=None):
    """Initialize SQLite memory, auto-restore from cloud/D: if needed, and import legacy chat_history.json."""
    global _dirty, _last_known_gdrive
    with _db_lock:
        _restore_if_missing()
        with _connect() as conn:
            _init_schema(conn)
            count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            hist_name = (cfg or {}).get("history_file", "chat_history.json")
            hist_path = ROOT / hist_name
            if count == 0 and hist_path.exists():
                try:
                    items = json.loads(hist_path.read_text(encoding="utf-8"))
                    now = time.time()
                    base_ts = now - len(items) * 5.0
                    rows = []
                    for idx, item in enumerate(items):
                        role = (item.get("role") or "").strip()
                        content = (item.get("content") or "").strip()
                        if role in ("user", "assistant") and content:
                            rows.append((base_ts + idx * 5.0, role, content, item.get("mood") or "", "imported"))
                    if rows:
                        conn.executemany(
                            "INSERT INTO conversations(ts, role, content, mood, source) VALUES (?, ?, ?, ?, ?)",
                            rows,
                        )
                        conn.commit()
                        _dirty = True
                        print(f"[memory] Imported {len(rows)} historical messages into SQLite memory")
                except Exception as err:
                    print(f"[memory] Could not import {hist_name}: {err}")

            total = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            facts_n = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]

    _last_known_gdrive = discover_google_drive_dir()
    if _last_known_gdrive:
        print(f"[memory] Google Drive sync folder: {_last_known_gdrive} ({total} msgs, {facts_n} facts)")
    else:
        print(
            f"[memory] SQLite ready ({total} msgs, {facts_n} facts) | "
            f"Local backup: {LOCAL_BACKUP_DIR} (Google Drive folder will auto-attach once signed in)"
        )

    # Take an initial baseline snapshot if none exists yet
    if not (LOCAL_BACKUP_DIR / "aiko_memory_latest.db").exists() or _dirty:
        backup_now(reason="startup")


def get_recent_turns(limit=16):
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, mood FROM conversations ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"], "mood": r["mood"]} for r in reversed(rows)]


def get_turns_since_id(after_id: int, limit: int = 30) -> list[dict]:
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT id, ts, role, content, mood, source FROM conversations WHERE id > ? ORDER BY id ASC LIMIT ?",
            (int(after_id), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def get_latest_turn_id() -> int:
    with _db_lock, _connect() as conn:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM conversations").fetchone()
    return int(row["m"]) if row else 0


def record_turn(user_text, assistant_text, mood="neutral", source="chat", history_file="chat_history.json"):
    """Save a completed user/assistant exchange to SQLite and mirror to chat_history.json."""
    global _dirty
    now = time.time()
    with _db_lock:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO conversations(ts, role, content, mood, source) VALUES (?, 'user', ?, '', ?)",
                (now, user_text, source),
            )
            conn.execute(
                "INSERT INTO conversations(ts, role, content, mood, source) VALUES (?, 'assistant', ?, ?, ?)",
                (now + 0.001, assistant_text, mood, source),
            )
            conn.execute(
                """
                INSERT INTO state(key, value, updated_at) VALUES ('total_turns', '1', ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = CAST(CAST(state.value AS INTEGER) + 1 AS TEXT),
                    updated_at = excluded.updated_at
                """,
                (now,),
            )
            conn.commit()

        # Keep chat_history.json mirrored so any existing scripts/tools stay compatible
        hist_path = ROOT / history_file
        try:
            history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
        except Exception:
            history = []
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text, "mood": mood})
        tmp_hist = hist_path.with_suffix(".tmp.json")
        tmp_hist.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_hist.replace(hist_path)
        _dirty = True


def upsert_fact(category, key, value, confidence=1.0):
    global _dirty
    now = time.time()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO facts(category, key, value, confidence, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(category, key) DO UPDATE SET
                value = excluded.value,
                confidence = excluded.confidence,
                updated_at = excluded.updated_at
            """,
            (category.strip(), key.strip(), value.strip(), float(confidence), now),
        )
        conn.commit()
        _dirty = True


def get_facts_summary(max_facts=25):
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT category, key, value FROM facts ORDER BY updated_at DESC LIMIT ?",
            (max_facts,),
        ).fetchall()
    if not rows:
        return ""
    lines = ["Known long-term facts & preferences about the user:"]
    for r in rows:
        lines.append(f"- [{r['category']}] {r['key']}: {r['value']}")
    return "\n".join(lines)


def get_state_json(key: str, default=None):
    with _db_lock, _connect() as conn:
        row = conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return default


def set_state_json(key: str, obj, mark_dirty: bool = True):
    global _dirty
    now = time.time()
    raw = json.dumps(obj, ensure_ascii=False)
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO state(key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, raw, now),
        )
        conn.commit()
        if mark_dirty:
            _dirty = True


def record_mood_observation(detected_mood: str, confidence: float, pitch_hz: float = 0.0, energy_rms: float = 0.0, tempo_hz: float = 0.0, note: str = ""):
    global _dirty
    now = time.time()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO mood_observations(ts, detected_mood, confidence, pitch_hz, energy_rms, tempo_hz, note)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (now, detected_mood, float(confidence), float(pitch_hz), float(energy_rms), float(tempo_hz), (note or "")[:200]),
        )
        conn.commit()
        _dirty = True


def get_recent_mood_observations(limit: int = 6) -> list[dict]:
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT ts, detected_mood, confidence, note FROM mood_observations ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def upsert_knowledge(topic: str, summary: str, source_url: str = "", tags: str = ""):
    """Store or update a learned knowledge item with its semantic search vector."""
    global _dirty
    topic_clean = (topic or "").strip()[:160]
    summary_clean = (summary or "").strip()[:1200]
    if not topic_clean or not summary_clean:
        return
    now = time.time()
    embed_bytes = text_to_vector(f"{topic_clean} {tags} {summary_clean}").tobytes()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO knowledge(topic, summary, source_url, tags, vec, hit_count, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            ON CONFLICT(topic) DO UPDATE SET
                summary = excluded.summary,
                source_url = CASE WHEN excluded.source_url != '' THEN excluded.source_url ELSE knowledge.source_url END,
                tags = CASE WHEN excluded.tags != '' THEN excluded.tags ELSE knowledge.tags END,
                vec = excluded.vec,
                updated_at = excluded.updated_at
            """,
            (topic_clean, summary_clean, (source_url or "").strip()[:300], (tags or "").strip()[:160], embed_bytes, now, now),
        )
        conn.commit()
        _dirty = True


def add_episode(summary: str, topics: str = "", user_mood: str = "calm", follow_up: str = ""):
    """Record a reflected episodic memory summary of a conversation session."""
    global _dirty
    summary_clean = (summary or "").strip()[:900]
    if not summary_clean:
        return
    now = time.time()
    embed_bytes = text_to_vector(f"{topics} {summary_clean} {follow_up}").tobytes()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO episodes(ts, summary, topics, user_mood, follow_up, vec)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, summary_clean, (topics or "").strip()[:200], (user_mood or "calm")[:40], (follow_up or "").strip()[:240], embed_bytes),
        )
        conn.commit()
        _dirty = True


def search_relevant_context(query: str, top_k_knowledge: int = 3, top_k_episodes: int = 2, min_score: float = 0.19) -> str:
    """Hybrid semantic-vector + keyword recall across learned knowledge and past episodic reflections."""
    q = (query or "").strip()
    if len(q) < 3:
        return ""
    q_vec = text_to_vector(q)
    if float(np.linalg.norm(q_vec)) < 1e-6:
        return ""
    q_kw = _keyword_set(q)

    matched_k = []
    matched_e = []
    hit_ids = []

    with _db_lock, _connect() as conn:
        k_rows = conn.execute(
            "SELECT id, topic, summary, source_url, tags, vec FROM knowledge ORDER BY updated_at DESC LIMIT 400"
        ).fetchall()
        for r in k_rows:
            blob = r["vec"]
            if not blob or len(blob) != VEC_DIM * 4:
                r_vec = text_to_vector(f"{r['topic']} {r['tags']} {r['summary']}")
            else:
                r_vec = np.frombuffer(blob, dtype=np.float32)
            cos = float(np.dot(q_vec, r_vec))
            kw_overlap = 0.0
            if q_kw:
                doc_kw = _keyword_set(f"{r['topic']} {r['tags']} {r['summary']}")
                if doc_kw:
                    kw_overlap = len(q_kw & doc_kw) / max(1, min(len(q_kw), 5))
            score = 0.76 * cos + 0.24 * kw_overlap
            if score >= min_score:
                matched_k.append((score, r))

        e_rows = conn.execute(
            "SELECT id, ts, summary, topics, follow_up, vec FROM episodes ORDER BY id DESC LIMIT 250"
        ).fetchall()
        for r in e_rows:
            blob = r["vec"]
            if not blob or len(blob) != VEC_DIM * 4:
                r_vec = text_to_vector(f"{r['topics']} {r['summary']} {r['follow_up']}")
            else:
                r_vec = np.frombuffer(blob, dtype=np.float32)
            cos = float(np.dot(q_vec, r_vec))
            kw_overlap = 0.0
            if q_kw:
                doc_kw = _keyword_set(f"{r['topics']} {r['summary']}")
                if doc_kw:
                    kw_overlap = len(q_kw & doc_kw) / max(1, min(len(q_kw), 5))
            score = 0.76 * cos + 0.24 * kw_overlap
            if score >= min_score:
                matched_e.append((score, r))

        matched_k.sort(key=lambda x: x[0], reverse=True)
        matched_e.sort(key=lambda x: x[0], reverse=True)
        top_k = matched_k[:top_k_knowledge]
        top_e = matched_e[:top_k_episodes]

        for _, r in top_k:
            hit_ids.append((r["id"],))
        if hit_ids:
            conn.executemany("UPDATE knowledge SET hit_count = hit_count + 1 WHERE id = ?", hit_ids)
            conn.commit()

    sections = []
    if top_k:
        lines = ["Relevant knowledge Aiko previously researched & learned:"]
        for _, r in top_k:
            lines.append(f"- {r['topic']}: {r['summary']}")
        sections.append("\n".join(lines))
    if top_e:
        lines = ["Relevant past conversation memories with the user:"]
        for _, r in top_e:
            date_str = dt.datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d")
            fu = f" (Follow-up thread: {r['follow_up']})" if r["follow_up"] else ""
            lines.append(f"- [{date_str}] {r['summary']}{fu}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _snapshot_to_dir(target_dir: Path, reason: str, msg_count: int, fact_count: int, know_count: int = 0, ep_count: int = 0):
    target_dir.mkdir(parents=True, exist_ok=True)
    snaps_dir = target_dir / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)

    tmp_db = target_dir / ".aiko_memory_snapshot.tmp.db"
    if tmp_db.exists():
        tmp_db.unlink()

    with _connect(DB_PATH) as src_conn:
        dst_conn = sqlite3.connect(str(tmp_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()

    latest_db = target_dir / "aiko_memory_latest.db"
    tmp_db.replace(latest_db)

    today_str = dt.date.today().isoformat()
    daily_db = snaps_dir / f"aiko_memory_{today_str}.db"
    if not daily_db.exists() or reason in ("manual", "shutdown"):
        shutil.copy2(latest_db, daily_db)

    # Prune daily snapshots older than 14 days
    daily_files = sorted(snaps_dir.glob("aiko_memory_*.db"))
    for old in daily_files[:-14]:
        try:
            old.unlink()
        except OSError:
            pass

    # Mirror non-secret config, history & restore script (NEVER copy .env API secrets)
    for fname in ("chat_history.json", "character_config.yaml", "PATCH_NOTES.txt", "restore_aiko.ps1"):
        src_f = ROOT / fname
        if src_f.exists():
            try:
                shutil.copy2(src_f, target_dir / fname)
            except OSError:
                pass

    meta = {
        "last_backup_iso": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "reason": reason,
        "messages": msg_count,
        "facts": fact_count,
        "knowledge_items": know_count,
        "episodes": ep_count,
        "host": platform.node(),
        "project_root": str(ROOT),
    }
    (target_dir / "snapshot_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def backup_now(reason="manual"):
    """Create atomic SQLite snapshots in Google Drive (if mounted) and D:/Aiko_Memory_Backup."""
    global _dirty, _last_backup_mono, _last_known_gdrive
    if not DB_PATH.exists():
        return []

    written = []
    with _db_lock:
        with _connect() as conn:
            msg_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            fact_count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            know_count = conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
            ep_count = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]

        targets = [LOCAL_BACKUP_DIR]
        gdrive = discover_google_drive_dir()
        _last_known_gdrive = gdrive
        if gdrive and gdrive.resolve() != LOCAL_BACKUP_DIR.resolve():
            targets.insert(0, gdrive)

        for target in targets:
            try:
                _snapshot_to_dir(target, reason, msg_count, fact_count, know_count, ep_count)
                written.append(str(target))
            except Exception as err:
                print(f"[memory] Snapshot to {target} failed: {err}")

        _dirty = False
        _last_backup_mono = time.monotonic()

    if written:
        print(f"[memory] Snapshot ({reason}) saved -> {', '.join(written)}")
    return written


def get_memory_counts() -> dict:
    with _db_lock, _connect() as conn:
        return {
            "messages": conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
            "facts": conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
            "knowledge": conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0],
            "episodes": conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
        }


def start_auto_backup(interval_sec=600):
    """Run periodic background snapshots every `interval_sec` when new turns occur or Google Drive mounts."""
    global _backup_thread_started
    if _backup_thread_started:
        return
    _backup_thread_started = True

    atexit.register(lambda: backup_now("shutdown") if _dirty else None)

    def _worker():
        global _last_known_gdrive
        while True:
            time.sleep(45)
            gdrive_now = discover_google_drive_dir()
            newly_mounted = gdrive_now is not None and _last_known_gdrive is None
            due = _dirty and (time.monotonic() - _last_backup_mono >= interval_sec)
            if newly_mounted or due:
                backup_now(reason="gdrive-attached" if newly_mounted else "periodic")

    threading.Thread(target=_worker, name="aiko-memory-sync", daemon=True).start()

