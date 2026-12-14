"""Over-The-Air (OTA) Auto-Updater for Aiko Desktop (Codespaces -> GitHub -> D:\\Aiko -> Google Drive).

Polls the GitHub repository (`oddfish1107/riko_project` branch `main`) without needing `git`
installed on Windows:
1. Checks latest commit SHA on GitHub (attaches `gh auth token` automatically if GitHub CLI is signed in).
2. Backs up current working code into `memory/rollback_last_good.zip`.
3. Downloads & AST-validates the new commit zipball in a staging folder.
4. Atomically updates code/assets in `D:\\Aiko` while strictly preserving `.env`, `.venv`, `memory/`,
   and `chat_history.json`.
5. Runs `uv sync` silently if `pyproject.toml` or `uv.lock` changed (with automatic rollback on failure).
6. Triggers an immediate snapshot sync to Google Drive (`G:\\My Drive\\Aiko_Memory`) + `D:\\Aiko_Memory_Backup`.
"""
import ast
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import requests

from riko import memory
from riko.config import ROOT

DEFAULT_REPO = "oddfish1107/riko_project"
DEFAULT_BRANCH = "main"

STATE_FILE = ROOT / "memory" / "installed_commit.json"
ROLLBACK_ZIP = ROOT / "memory" / "rollback_last_good.zip"
STAGING_DIR = ROOT / "memory" / ".ota_staging"

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# Paths inside D:\Aiko that belong to the local machine/user and MUST NEVER be overwritten by OTA updates
PROTECTED_TOP_NAMES = {
    ".env",
    ".venv",
    ".git",
    "memory",
    "backups",
    "chat_history.json",
    "__pycache__",
}
PROTECTED_REL_PREFIXES = (
    "client/audio/",
)

_update_lock = threading.Lock()


def _repo_and_branch():
    repo = (os.getenv("AIKO_UPDATE_REPO") or DEFAULT_REPO).strip()
    branch = (os.getenv("AIKO_UPDATE_BRANCH") or DEFAULT_BRANCH).strip()
    return repo, branch


def _github_headers():
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AikoDesktopUpdater/1.1",
    }
    token = (os.getenv("GITHUB_TOKEN") or "").strip()
    if not token and os.name == "nt":
        gh_exe = Path(r"C:\Program Files\GitHub CLI\gh.exe")
        if gh_exe.exists():
            try:
                res = subprocess.run(
                    [str(gh_exe), "auth", "token"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    creationflags=CREATE_NO_WINDOW,
                )
                if res.returncode == 0 and res.stdout.strip():
                    token = res.stdout.strip()
            except Exception:
                pass
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _is_protected(rel_posix: str) -> bool:
    if not rel_posix or rel_posix == ".":
        return True
    parts = rel_posix.split("/")
    top = parts[0]
    if top in PROTECTED_TOP_NAMES or top.startswith(".env") and top != ".env.example":
        return True
    if "__pycache__" in parts or rel_posix.endswith((".pyc", ".log", ".db", ".db-wal", ".db-shm")):
        return True
    for pref in PROTECTED_REL_PREFIXES:
        if rel_posix.startswith(pref) or rel_posix == pref.rstrip("/"):
            return True
    return False


def _sha256_bytes(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_installed_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_installed_state(sha: str, message: str = "", failed_sha: str = ""):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    cur = get_installed_state()
    if sha:
        cur["sha"] = sha
        cur["short_sha"] = sha[:7]
        cur["message"] = (message or "").splitlines()[0][:120]
        cur["updated_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if failed_sha is not None:
        cur["failed_sha"] = failed_sha
    STATE_FILE.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch_remote_head() -> dict:
    """Return {'sha': ..., 'message': ...} for the latest commit on GitHub."""
    repo, branch = _repo_and_branch()
    url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    resp = requests.get(url, headers=_github_headers(), timeout=10)
    resp.raise_for_status()
    data = resp.json()
    sha = data["sha"]
    msg = ((data.get("commit") or {}).get("message") or "").strip()
    return {"sha": sha, "short_sha": sha[:7], "message": msg, "repo": repo, "branch": branch}


def _create_rollback_zip():
    ROLLBACK_ZIP.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = ROLLBACK_ZIP.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in ROOT.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if _is_protected(rel) or rel.startswith("character_files/"):
                continue
            zf.write(p, rel)
    tmp_zip.replace(ROLLBACK_ZIP)


def _restore_rollback_zip():
    if not ROLLBACK_ZIP.exists():
        return
    with zipfile.ZipFile(ROLLBACK_ZIP, "r") as zf:
        for member in zf.namelist():
            if _is_protected(member):
                continue
            dest = ROOT / Path(member)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))


def _validate_staged_python(extracted_root: Path):
    for py_file in extracted_root.rglob("*.py"):
        rel = py_file.relative_to(extracted_root).as_posix()
        if _is_protected(rel):
            continue
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=rel)


def _run_uv_sync_and_healthcheck() -> tuple[bool, str]:
    uv_exe = Path.home() / ".local" / "bin" / ("uv.exe" if os.name == "nt" else "uv")
    if uv_exe.exists():
        res = subprocess.run(
            [str(uv_exe), "sync"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            return False, f"uv sync failed: {res.stderr.strip()[:240]}"

    py_exe = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if py_exe.exists():
        chk = subprocess.run(
            [str(py_exe), "-c", "import main, desktop_main; print('HEALTH_OK')"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=25,
            creationflags=CREATE_NO_WINDOW,
        )
        if chk.returncode != 0 or "HEALTH_OK" not in chk.stdout:
            return False, f"health check failed: {(chk.stderr or chk.stdout).strip()[:240]}"
    return True, "ok"


def check_and_apply_update(force: bool = False) -> dict:
    """Check GitHub for a newer commit; if found, apply update to D:\\Aiko and sync Google Drive.

    Returns dict:
      {'status': 'up_to_date' | 'updated' | 'error', 'sha': ..., 'short_sha': ..., 'message': ..., 'detail': ...}
    """
    if not _update_lock.acquire(blocking=False):
        return {"status": "busy", "detail": "Update check already in progress"}

    try:
        remote = fetch_remote_head()
        r_sha = remote["sha"]
        r_short = remote["short_sha"]
        r_msg = remote["message"].splitlines()[0] if remote["message"] else ""

        state = get_installed_state()
        local_sha = state.get("sha", "")
        if not force and local_sha == r_sha:
            return {"status": "up_to_date", "sha": r_sha, "short_sha": r_short, "message": r_msg}

        if not force and state.get("failed_sha") == r_sha:
            return {
                "status": "skipped_failed",
                "sha": r_sha,
                "short_sha": r_short,
                "detail": "Previously failed healthcheck for this commit",
            }

        print(f"[updater] New commit detected on {remote['repo']}@{remote['branch']}: {r_short} ({r_msg})")

        old_pyproject_hash = _sha256_bytes(ROOT / "pyproject.toml") + _sha256_bytes(ROOT / "uv.lock")
        _create_rollback_zip()

        if STAGING_DIR.exists():
            shutil.rmtree(STAGING_DIR, ignore_errors=True)
        STAGING_DIR.mkdir(parents=True, exist_ok=True)

        zip_url = f"https://api.github.com/repos/{remote['repo']}/zipball/{r_sha}"
        zip_path = STAGING_DIR / "release.zip"
        with requests.get(zip_url, headers=_github_headers(), stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

        extract_dir = STAGING_DIR / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
        if not subdirs:
            raise RuntimeError("Downloaded GitHub archive had no root folder")
        staged_root = subdirs[0]

        # Pre-flight syntax check before touching D:\Aiko
        _validate_staged_python(staged_root)

        updated_files = 0
        for src_file in staged_root.rglob("*"):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(staged_root).as_posix()
            if _is_protected(rel):
                continue
            dest_file = ROOT / Path(rel)
            if dest_file.exists() and _sha256_bytes(dest_file) == _sha256_bytes(src_file):
                continue
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = dest_file.with_name(dest_file.name + ".ota_tmp")
            shutil.copy2(src_file, tmp_dest)
            tmp_dest.replace(dest_file)
            updated_files += 1

        new_pyproject_hash = _sha256_bytes(ROOT / "pyproject.toml") + _sha256_bytes(ROOT / "uv.lock")
        if new_pyproject_hash != old_pyproject_hash:
            print("[updater] pyproject.toml/uv.lock changed — running uv sync...")
        ok, detail = _run_uv_sync_and_healthcheck()
        if not ok:
            print(f"[updater] Healthcheck failed ({detail}); rolling back to last good version!")
            _restore_rollback_zip()
            save_installed_state(local_sha, state.get("message", ""), failed_sha=r_sha)
            return {"status": "error", "sha": r_sha, "short_sha": r_short, "detail": detail}

        save_installed_state(r_sha, r_msg, failed_sha="")
        shutil.rmtree(STAGING_DIR, ignore_errors=True)

        # Immediately mirror latest memory + updated PATCH_NOTES.txt & restore_aiko.ps1 to Google Drive & D:\
        memory.backup_now(reason=f"ota-{r_short}")
        print(f"[updater] Applied {updated_files} updated files ({r_short}) & synced Google Drive.")
        return {
            "status": "updated",
            "sha": r_sha,
            "short_sha": r_short,
            "message": r_msg,
            "updated_files": updated_files,
        }
    except Exception as err:
        print(f"[updater] Update check failed ({type(err).__name__}: {err})")
        return {"status": "error", "detail": f"{type(err).__name__}: {err}"}
    finally:
        if STAGING_DIR.exists():
            shutil.rmtree(STAGING_DIR, ignore_errors=True)
        _update_lock.release()
