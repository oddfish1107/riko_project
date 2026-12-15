"""Persistent SQLite memory for Aiko + automatic Google Drive & D: drive snapshots.

Protects Aiko's conversation history, learned user facts, and relationship state
across 3-month Windows resets without risking SQLite file-lock corruption on cloud sync folders.
"""
import atexit
import datetime as dt
import json
import os
import platform
import shutil
import sqlite3
import string
import threading
import time
from pathlib import Path

from riko.config import ROOT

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


def _snapshot_to_dir(target_dir: Path, reason: str, msg_count: int, fact_count: int):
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

        targets = [LOCAL_BACKUP_DIR]
        gdrive = discover_google_drive_dir()
        _last_known_gdrive = gdrive
        if gdrive and gdrive.resolve() != LOCAL_BACKUP_DIR.resolve():
            targets.insert(0, gdrive)

        for target in targets:
            try:
                _snapshot_to_dir(target, reason, msg_count, fact_count)
                written.append(str(target))
            except Exception as err:
                print(f"[memory] Snapshot to {target} failed: {err}")

        _dirty = False
        _last_backup_mono = time.monotonic()

    if written:
        print(f"[memory] Snapshot ({reason}) saved -> {', '.join(written)}")
    return written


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
