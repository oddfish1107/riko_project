"""One-command publisher for GitHub Codespaces (/workspaces/riko_project).

Usage on Codespaces:
    uv run python publish.py "Patch 1.2: Added Google Search & screen vision"

Runs syntax checks on Python, YAML, and client/index.html JS, verifies no secrets
or personal chat history are staged, then commits and pushes to `origin main` so
`D:\\Aiko` on Windows and Google Drive auto-update automatically.
"""
import ast
import base64
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FORBIDDEN_STAGED = {".env", "chat_history.json", "memory/aiko_memory.db"}


def _ensure_codespaces_git_env():
    """Load Codespaces git credential env vars when invoked over non-login SSH."""
    secrets_file = Path("/workspaces/.codespaces/shared/.env-secrets")
    if not os.environ.get("GITHUB_TOKEN") and secrets_file.exists():
        for raw in secrets_file.read_text(encoding="utf-8").splitlines():
            if "=" not in raw:
                continue
            k, v = raw.split("=", 1)
            k = k.strip()
            if k in ("GITHUB_TOKEN", "GITHUB_SERVER_URL", "GITHUB_API_URL") and not os.environ.get(k):
                try:
                    os.environ[k] = base64.b64decode(v.strip()).decode("utf-8")
                except Exception:
                    pass
    os.environ.setdefault("GITHUB_SERVER_URL", "https://github.com")


def _run(cmd, check=True, capture=False):
    return subprocess.run(cmd, cwd=str(ROOT), check=check, text=True, capture_output=capture)


def verify_project():
    for py_f in [ROOT / "main.py", ROOT / "desktop_main.py", ROOT / "publish.py", *sorted((ROOT / "riko").glob("*.py"))]:
        if py_f.exists():
            ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f.name))
    yaml.safe_load((ROOT / "character_config.yaml").read_text(encoding="utf-8"))
    html_path = ROOT / "client" / "index.html"
    if html_path.exists() and shutil.which("node"):
        m = re.search(r'<script type="module">(.*?)</script>', html_path.read_text(encoding="utf-8"), re.S)
        if m:
            with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
                tf.write(m.group(1))
                tmp_js = Path(tf.name)
            try:
                subprocess.run(["node", "--check", str(tmp_js)], check=True)
            finally:
                tmp_js.unlink(missing_ok=True)
    print("[publish] Syntax verification passed (Python + YAML + JS).")


def main():
    _ensure_codespaces_git_env()
    msg = " ".join(sys.argv[1:]).strip() or "Update Aiko from GitHub Codespaces"
    verify_project()

    _run(["git", "add", "-A"])
    staged = _run(["git", "diff", "--cached", "--name-only"], capture=True).stdout.splitlines()

    for f in staged:
        norm = f.strip().replace("\\", "/")
        if norm in FORBIDDEN_STAGED or norm.startswith(("memory/", "backups/", "client/audio/")) or (
            norm.startswith(".env") and norm != ".env.example"
        ):
            _run(["git", "reset"])
            sys.exit(f"[publish] ABORTED: refusing to stage private/runtime file: {norm}")

    if staged:
        print(f"[publish] Staging {len(staged)} files:")
        for f in staged:
            print(f"  + {f}")
        _run(["git", "commit", "-m", msg])
    else:
        print("[publish] Working tree clean; pushing any unpushed commits...")

    _run(["git", "push", "origin", "main"])
    sha = _run(["git", "rev-parse", "--short", "HEAD"], capture=True).stdout.strip()
    print(f"\n[publish] Pushed {sha} to origin/main! D:\\Aiko will auto-pull & sync to Google Drive.")


if __name__ == "__main__":
    main()

