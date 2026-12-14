"""Her body: web server for the avatar page (client/index.html), mic upload, and touch events.

The page records the user's microphone (POST /audio) and sends structured hand
touch events (POST /event). It polls /next four times a second for voice clips,
status, and facial mood.
"""
import json
import queue
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import soundfile as sf

from riko.config import ROOT

HOST, PORT = "0.0.0.0", 8080
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
HAND_GESTURES = ("brush", "hold", "move", "swing", "yank", "linger")
HAND_ZONES = ("side", "front", "chest", "high", "across")
PAT_GESTURES = ("tap", "hold", "stroke", "ruffle", "linger")

_clips = queue.Queue()          # voice clips waiting for the page
_recordings = queue.Queue()     # ("audio", bytes) or ("event", dict)
_finished = threading.Event()   # set when the page says a clip ended
_page_last_seen = float("-inf") # when the page last talked to the server (time.monotonic)
_avatar = None                  # the .vrm file named in character_config.yaml
_server = None

_state_lock = threading.Lock()
_state = {
    "status": "ready",
    "user_text": "",
    "reply_text": "",
    "mood": "neutral",
    "mood_seq": 0,
    "pose": "none",
    "pose_seq": 0,
}


def set_status(status, user_text=None, reply_text=None, mood=None, pose=None):
    with _state_lock:
        _state["status"] = status
        if user_text is not None:
            _state["user_text"] = user_text
        if reply_text is not None:
            _state["reply_text"] = reply_text
        if mood is not None:
            _state["mood"] = mood
            _state["mood_seq"] += 1
        if pose is not None:
            _state["pose"] = pose
            _state["pose_seq"] += 1


def _safe_repeats(val):
    try:
        return max(1, min(99, int(val)))
    except (ValueError, TypeError):
        return 1


def _normalize_event(data):
    if not isinstance(data, dict):
        return None
    kind = data.get("type")
    if kind == "grab":
        return {"type": "hand", "hand": "right", "gesture": "hold", "zone": "front", "repeats": 1}
    if kind == "pat":
        gesture = data.get("gesture") if data.get("gesture") in PAT_GESTURES else "stroke"
        return {"type": "pat", "gesture": gesture, "repeats": _safe_repeats(data.get("repeats", 1))}
    if kind == "curious":
        trigger = data.get("trigger") if data.get("trigger") in ("idle", "button") else "idle"
        return {"type": "curious", "trigger": trigger}
    if kind == "flip":
        return {"type": "flip", "repeats": _safe_repeats(data.get("repeats", 1))}
    if kind != "hand":
        return None
    hand = "left" if data.get("hand") == "left" else "right"
    gesture = data.get("gesture") if data.get("gesture") in HAND_GESTURES else "hold"
    zone = data.get("zone") if data.get("zone") in HAND_ZONES else "front"
    return {"type": "hand", "hand": hand, "gesture": gesture, "zone": zone, "repeats": _safe_repeats(data.get("repeats", 1))}


class _Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        global _page_last_seen
        path = self.path.split("?", 1)[0]
        if path == "/avatar.vrm":
            return self._send(_avatar.read_bytes(), "application/octet-stream")
        if path != "/next":
            return super().do_GET()  # the page and the voice clip, from client/
        _page_last_seen = time.monotonic()
        try:
            clip = _clips.get_nowait()
        except queue.Empty:
            clip = None
        with _state_lock:
            payload = {"audio": clip, **_state}
        self._send(json.dumps(payload).encode(), "application/json")

    def do_POST(self):
        global _page_last_seen
        path = self.path.split("?", 1)[0]
        if path == "/done":
            _page_last_seen = time.monotonic()
            _finished.set()
            return self._send(b"{}", "application/json")
        if path == "/audio":
            _page_last_seen = time.monotonic()
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                return self._send(b'{"error":"invalid audio size"}', "application/json", status=400)
            body = self.rfile.read(length)
            if not body:
                return self._send(b'{"error":"empty audio"}', "application/json", status=400)
            _recordings.put(("audio", body))
            return self._send(b'{"ok":true}', "application/json")
        if path == "/event":
            _page_last_seen = time.monotonic()
            length = int(self.headers.get("Content-Length", "0"))
            try:
                raw = json.loads(self.rfile.read(min(max(length, 0), 2048)) or b"{}")
            except ValueError:
                raw = None
            event_obj = _normalize_event(raw)
            if not event_obj:
                return self._send(b'{"error":"unknown event"}', "application/json", status=400)
            with _state_lock:
                busy = _state["status"] != "ready" or not _recordings.empty()
                if not busy:
                    _state["status"] = "thinking"  # claim the turn so duplicates are ignored
            if busy:
                return self._send(b'{"ok":false,"busy":true}', "application/json")
            _recordings.put(("event", event_obj))
            return self._send(b'{"ok":true}', "application/json")
        self._send(b'{"error":"not found"}', "application/json", status=404)

    def _send(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # keep the terminal readable


class _ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def start(cfg):
    global _avatar, _server
    _state["name"] = cfg.get("name", "Aiko")
    _avatar = ROOT / cfg["vrm_model"]
    if not _avatar.exists():
        sys.exit(f"[setup] Avatar not found: {_avatar}. Check vrm_model in character_config.yaml.")
    last_err = None
    for _ in range(8):
        try:
            _server = _ReuseHTTPServer((HOST, PORT), partial(_Handler, directory=str(ROOT / "client")))
            break
        except OSError as err:
            last_err = err
            time.sleep(0.35)
    else:
        sys.exit(f"[setup] Port {PORT} is busy ({last_err}). Close existing Aiko instance or change PORT in riko/viewer.py.")
    threading.Thread(target=_server.serve_forever, daemon=True).start()
    print(f"[viewer] avatar: {cfg['vrm_model']}")
    print(f"[viewer] avatar page: http://127.0.0.1:{PORT}  (open it, allow mic, and talk!)")


def stop():
    global _server
    srv = _server
    _server = None
    if srv is not None:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass


def receive():
    """Wait for the next thing from the browser: ("audio", bytes) or ("event", dict)."""
    while True:
        try:
            return _recordings.get(timeout=0.5)
        except queue.Empty:
            continue


def try_receive(timeout=0.25):
    """Non-blocking/timeout receive used by the 24/7 desktop daemon."""
    try:
        return _recordings.get(timeout=timeout)
    except queue.Empty:
        return None


def push_input(kind, payload):
    """Inject native desktop microphone audio or events into the unified turn queue."""
    _recordings.put((kind, payload))


def is_page_open(max_age=3.5):
    """Return True if a 3D VRM browser tab polled /next within `max_age` seconds."""
    return (time.monotonic() - _page_last_seen) < max_age


def play(wav_path):
    """Play her voice on the avatar page. Returns when she is done."""
    duration = sf.info(wav_path).duration
    if time.monotonic() - _page_last_seen < 5:
        _finished.clear()
        _clips.put(f"audio/{wav_path.name}?v={time.time()}")  # ?v= so the browser never replays the old clip
        if not _finished.wait(timeout=duration + 10):
            print("[viewer] the page never said the clip ended; carrying on")
    else:
        print("[viewer] no avatar page open; skipping playback")
