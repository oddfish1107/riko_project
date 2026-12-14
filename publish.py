"""One-command publisher for GitHub Codespaces (/workspaces/riko_project).

Usage on Codespaces:
    uv run python publish.py "Patch 1.2: Added Google Search & screen vision"

Runs syntax checks on Python, YAML, and client/index.html JS, verifies no secrets
or personal chat history are staged, then commits and pushes to `origin main` so
`D:\\Aiko` on Windows and Google Drive auto-update automatically.
"""
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FORBIDDEN_STAGED = {".env", "chat_history.json", "memory/aiko_memory.db"}


def _run(cmd, check=True, capture=False):
    return subprocess.run(cmd, cwd=str(ROOT), check=check, text=True, capture_output=capture)


def verify_project():
    # 1. Python syntax
    for py_f in [ROOT / "main.py", ROOT / "desktop_main.py", ROOT / "publish.py", *sorted((ROOT / "riko").glob("*.py"))]:
        if py_f.exists():
            ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f.name))
    # 2. YAML config
    yaml.safe_load((ROOT / "character_config.yaml").read_text(encoding="utf-8"))
    # 3. Client inline module JS syntax (if node is installed)
    html_path = ROOT / "client" / "index.html"
    if html_path.exists() and shutil_which("node"):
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


def shutil_which(cmd):
    import shutil
    return shutil.which(cmd)


def main():
    msg = " ".join(sys.argv[1:]).strip() or "Update Aiko from GitHub Codespaces"
    verify_project()

    _run(["git", "add", "-A"])
    staged = _run(["git", "diff", "--cached", "--name-only"], capture=True).stdout.splitlines()
    if not staged:
        print("[publish] Nothing new to commit — already up to date with working tree.")
        return

    for f in staged:
        norm = f.strip().replace("\\", "/")
        if norm in FORBIDDEN_STAGED or norm.startswith(("memory/", "backups/", "client/audio/")) or (
            norm.startswith(".env") and norm != ".env.example"
        ):
            _run(["git", "reset"])
            sys.exit(f"[publish] ABORTED: refusing to stage private/runtime file: {norm}")

    print(f"[publish] Staging {len(staged)} files:")
    for f in staged:
        print(f"  + {f}")

    _run(["git", "commit", "-m", msg])
    _run(["git", "push", "origin", "main"])
    sha = _run(["git", "rev-parse", "--short", "HEAD"], capture=True).stdout.strip()
    print(f"\n[publish] Pushed {sha} to origin/main! D:\\Aiko will auto-pull & sync to Google Drive.")


if __name__ == "__main__":
    main()
