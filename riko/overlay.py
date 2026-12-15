"""Frameless Windows Line-Wave overlay for Aiko 24/7 mode.

Stays completely hidden (0% CPU, no taskbar icon) in the System Tray while idle,
and glides onto screen with a 60 FPS audio-reactive multi-harmonic Line Wave
whenever the user summons Aiko or when Aiko speaks.
"""
import ctypes
from ctypes import wintypes
import math
import threading
import time
import tkinter as tk
import webbrowser


class LineWaveOverlay:
    WIDTH = 500
    HEIGHT = 96
    TARGET_ALPHA = 0.93

    PALETTES = {
        "listening": {
            "border": "#0284c7",
            "dot": "#38bdf8",
            "glow": "#0369a1",
            "mid": "#06b6d4",
            "high": "#818cf8",
            "core": "#e0f2fe",
            "title": "Listening... (speak now · Alt+Space to send)",
        },
        "followup": {
            "border": "#0d9488",
            "dot": "#2dd4bf",
            "glow": "#115e59",
            "mid": "#14b8a6",
            "high": "#5eead4",
            "core": "#ccfbf1",
            "title": "Aiko · Listening for follow-up...",
        },
        "thinking": {
            "border": "#7e22ce",
            "dot": "#c084fc",
            "glow": "#6b21a8",
            "mid": "#a855f7",
            "high": "#f472b6",
            "core": "#f3e8ff",
            "title": "Aiko · Thinking...",
        },
        "searching": {
            "border": "#d97706",
            "dot": "#fbbf24",
            "glow": "#92400e",
            "mid": "#f59e0b",
            "high": "#fde68a",
            "core": "#fffbeb",
            "title": "Aiko · Searching the Internet...",
        },
        "voicing": {
            "border": "#be185d",
            "dot": "#f472b6",
            "glow": "#831843",
            "mid": "#ec4899",
            "high": "#fb7185",
            "core": "#fce7f3",
            "title": "Aiko · Preparing voice...",
        },
        "speaking": {
            "border": "#e11d48",
            "dot": "#fb7185",
            "glow": "#9f1239",
            "mid": "#f43f5e",
            "high": "#fda4af",
            "core": "#fff1f2",
            "title": "Aiko",
        },
        "idle": {
            "border": "#1e293b",
            "dot": "#64748b",
            "glow": "#1e293b",
            "mid": "#334155",
            "high": "#475569",
            "core": "#94a3b8",
            "title": "Aiko 24/7",
        },
    }

    def __init__(self, on_cancel=None, avatar_url="http://127.0.0.1:8080"):
        self.on_cancel = on_cancel
        self.avatar_url = avatar_url

        self._lock = threading.Lock()
        self._mode = "idle"
        self._subtitle = ""
        self._custom_title = ""
        self._hide_after_mono = 0.0
        self._should_quit = False

        # Live audio spectral bands (0..1) fed from microphone or speaker stream
        self._target_rms = 0.0
        self._target_low = 0.0
        self._target_mid = 0.0
        self._target_high = 0.0

        self._rms = 0.0
        self._low = 0.0
        self._mid = 0.0
        self._high = 0.0

        self._visible = False
        self._alpha = 0.0
        self._phase = 0.0
        self._drag_x = 0
        self._drag_y = 0
        self._pos_initialized = False
        self._styled_once = False

        self.root = None
        self.canvas = None

    # ── Thread-safe external controls (callable from any background thread) ──

    def set_state(self, mode: str, subtitle: str = None, title: str = "", auto_hide_sec: float = None):
        with self._lock:
            self._mode = mode
            if subtitle is not None:
                self._subtitle = subtitle
            self._custom_title = title or ""
            if mode == "idle":
                delay = 1.75 if auto_hide_sec is None else max(0.0, float(auto_hide_sec))
                self._hide_after_mono = time.monotonic() + delay
                self._target_rms = 0.0
                self._target_low = 0.0
                self._target_mid = 0.0
                self._target_high = 0.0
            else:
                self._hide_after_mono = 0.0

    def hide_immediately(self):
        with self._lock:
            self._mode = "idle"
            self._hide_after_mono = time.monotonic() - 1.0
            self._target_rms = self._target_low = self._target_mid = self._target_high = 0.0

    def flash_notice(self, title: str, subtitle: str, duration: float = 2.8):
        with self._lock:
            self._mode = "idle"
            self._custom_title = title
            self._subtitle = subtitle
            self._hide_after_mono = time.monotonic() + duration

    def set_audio_bands(self, rms: float, low: float, mid: float, high: float):
        with self._lock:
            self._target_rms = max(0.0, min(1.5, float(rms)))
            self._target_low = max(0.0, min(1.5, float(low)))
            self._target_mid = max(0.0, min(1.5, float(mid)))
            self._target_high = max(0.0, min(1.5, float(high)))

    def request_quit(self):
        with self._lock:
            self._should_quit = True

    # ── Tkinter UI setup & 60 FPS render loop (runs on main thread) ──

    def _apply_win32_pill_style(self):
        if self._styled_once:
            return
        try:
            self.root.update_idletasks()
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
            dwm = ctypes.WinDLL("dwmapi", use_last_error=True)

            u32.GetParent.argtypes = [wintypes.HWND]
            u32.GetParent.restype = wintypes.HWND
            hwnd = u32.GetParent(self.root.winfo_id()) or self.root.winfo_id()

            # Prefer Windows 11 hardware anti-aliased rounded corners (DWMWA_WINDOW_CORNER_PREFERENCE=33, DWMWCP_ROUND=2)
            dwm.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, wintypes.LPCVOID, wintypes.DWORD]
            dwm.DwmSetWindowAttribute.restype = ctypes.c_long
            pref = ctypes.c_int(2)
            hr = dwm.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref))
            if hr != 0:
                # Windows 10 fallback: GDI rounded region (applied once)
                gdi32.CreateRoundRectRgn.argtypes = [ctypes.c_int] * 6
                gdi32.CreateRoundRectRgn.restype = wintypes.HANDLE
                u32.SetWindowRgn.argtypes = [wintypes.HWND, wintypes.HANDLE, wintypes.BOOL]
                u32.SetWindowRgn.restype = ctypes.c_int
                rgn = gdi32.CreateRoundRectRgn(0, 0, self.WIDTH + 1, self.HEIGHT + 1, 28, 28)
                if rgn:
                    u32.SetWindowRgn(hwnd, rgn, True)
            self._styled_once = True
        except Exception:
            pass

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")

    def _handle_close_click(self, _event=None):
        if self.on_cancel:
            self.on_cancel()
        self.hide_immediately()

    def _handle_3d_click(self, _event=None):
        webbrowser.open(self.avatar_url)

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("Aiko Line Wave")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.0)
        self.root.configure(bg="#090d16")

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = (sw - self.WIDTH) // 2
        y = sh - self.HEIGHT - 64
        self.root.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")
        self._pos_initialized = True

        self.canvas = tk.Canvas(
            self.root,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg="#090d16",
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(fill="both", expand=True)

        # Rounded border & header items
        self._border_id = self.canvas.create_rectangle(
            2, 2, self.WIDTH - 2, self.HEIGHT - 2, outline="#1e293b", width=2
        )
        self._dot_id = self.canvas.create_oval(16, 11, 24, 19, fill="#38bdf8", outline="")
        self._title_id = self.canvas.create_text(
            32, 15, text="Aiko", anchor="w", fill="#cbd5e1", font=("Segoe UI Semibold", 9)
        )

        # Mini [3D] and [x] actions at top-right
        self._btn3d_id = self.canvas.create_text(
            self.WIDTH - 46, 15, text="3D", anchor="center", fill="#94a3b8", font=("Segoe UI Semibold", 8)
        )
        self._btnx_id = self.canvas.create_text(
            self.WIDTH - 20, 15, text="✕", anchor="center", fill="#64748b", font=("Segoe UI", 9)
        )
        self.canvas.tag_bind(self._btn3d_id, "<Button-1>", self._handle_3d_click)
        self.canvas.tag_bind(self._btnx_id, "<Button-1>", self._handle_close_click)

        # 4 layered multi-harmonic Line Wave ribbons
        flat = [18, 48, self.WIDTH - 18, 48]
        self._wave_glow = self.canvas.create_line(*flat, fill="#9f1239", width=5, smooth=True, capstyle="round")
        self._wave_mid = self.canvas.create_line(*flat, fill="#f43f5e", width=2.6, smooth=True, capstyle="round")
        self._wave_high = self.canvas.create_line(*flat, fill="#fda4af", width=1.4, smooth=True, capstyle="round")
        self._wave_core = self.canvas.create_line(*flat, fill="#fff1f2", width=2.0, smooth=True, capstyle="round")

        # Subtitle caption below the wave
        self._sub_id = self.canvas.create_text(
            self.WIDTH // 2,
            80,
            text="",
            anchor="center",
            fill="#e2e8f0",
            font=("Segoe UI", 9),
            width=self.WIDTH - 36,
        )

        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.root.bind("<Escape>", self._handle_close_click)

        self._apply_win32_pill_style()
        self.root.withdraw()
        self._visible = False

    def _compute_wave_coords(self, mode: str, amp_scale: float, freq1: float, freq2: float, phase_shift: float):
        x0, x1 = 20.0, self.WIDTH - 20.0
        span = x1 - x0
        cy = 48.0
        n_pts = 64
        coords = []

        if mode in ("thinking", "voicing", "searching"):
            base_amp = (9.0 if mode == "searching" else 6.5) * amp_scale
            speed = 2.1 if mode == "searching" else 1.4
            for i in range(n_pts + 1):
                u = i / n_pts
                env = math.sin(math.pi * u) ** 1.6
                y = cy + env * base_amp * (
                    0.7 * math.sin(u * math.tau * 2.4 - self._phase * speed + phase_shift)
                    + 0.35 * math.sin(u * math.tau * 4.8 + self._phase * (speed * 0.7))
                )
                coords.extend((x0 + u * span, y))
            return coords

        # Audio-reactive wave (listening, followup, or speaking)
        energy = self._rms
        idle_breath = 1.6 if mode in ("listening", "speaking") else (1.15 if mode == "followup" else 0.7)
        a_low = (idle_breath + 22.0 * self._low + 10.0 * energy) * amp_scale
        a_mid = (0.6 + 16.0 * self._mid + 7.0 * energy) * amp_scale
        a_high = (11.0 * self._high) * amp_scale

        for i in range(n_pts + 1):
            u = i / n_pts
            env = math.sin(math.pi * u) ** 1.55
            w1 = a_low * math.sin(u * math.tau * freq1 - self._phase * 1.65 + phase_shift)
            w2 = a_mid * math.sin(u * math.tau * freq2 + self._phase * 2.35 - phase_shift * 0.7)
            w3 = a_high * math.sin(u * math.tau * 9.5 - self._phase * 3.8 + phase_shift * 1.3)
            dy = max(-26.0, min(26.0, env * (w1 * 0.55 + w2 * 0.32 + w3 * 0.22)))
            coords.extend((x0 + u * span, cy + dy))
        return coords

    def _tick(self):
        with self._lock:
            if self._should_quit:
                self.root.destroy()
                return
            mode = self._mode
            subtitle = self._subtitle
            custom_title = self._custom_title
            hide_after = self._hide_after_mono
            t_rms, t_low, t_mid, t_high = self._target_rms, self._target_low, self._target_mid, self._target_high

        now = time.monotonic()
        want_visible = (mode != "idle") or (hide_after > now)

        # Idle & hidden -> poll slowly at 12 Hz so CPU stays at 0.0%
        if not want_visible and not self._visible:
            self.root.after(80, self._tick)
            return

        if want_visible and not self._visible:
            self.root.deiconify()
            self.root.lift()
            self.root.attributes("-topmost", True)
            self._apply_win32_pill_style()
            self._visible = True

        # Smooth fade-in / fade-out
        if want_visible:
            self._alpha = min(self.TARGET_ALPHA, self._alpha + 0.14)
        else:
            self._alpha = max(0.0, self._alpha - 0.08)
            if self._alpha <= 0.01:
                self.root.attributes("-alpha", 0.0)
                self.root.withdraw()
                self._visible = False
                self.root.after(80, self._tick)
                return

        self.root.attributes("-alpha", self._alpha)

        # Smooth spectral envelope (fast attack, natural decay)
        for attr, target in (("_rms", t_rms), ("_low", t_low), ("_mid", t_mid), ("_high", t_high)):
            cur = getattr(self, attr)
            k = 0.56 if target > cur else 0.18
            setattr(self, attr, cur + (target - cur) * k)

        self._phase += 0.14 + 0.20 * min(1.0, self._rms)

        pal = self.PALETTES.get(mode, self.PALETTES["idle"])
        title_txt = custom_title or pal["title"]
        sub_one_line = (subtitle or "").replace("\n", " ").strip()
        if len(sub_one_line) > 74:
            sub_one_line = sub_one_line[:72].rstrip() + "…"

        self.canvas.itemconfigure(self._border_id, outline=pal["border"])
        self.canvas.itemconfigure(self._dot_id, fill=pal["dot"])
        self.canvas.itemconfigure(self._title_id, text=title_txt)
        self.canvas.itemconfigure(self._sub_id, text=sub_one_line)

        self.canvas.itemconfigure(self._wave_glow, fill=pal["glow"])
        self.canvas.itemconfigure(self._wave_mid, fill=pal["mid"])
        self.canvas.itemconfigure(self._wave_high, fill=pal["high"])
        self.canvas.itemconfigure(self._wave_core, fill=pal["core"])

        self.canvas.coords(self._wave_glow, *self._compute_wave_coords(mode, 1.08, 1.8, 3.6, -0.65))
        self.canvas.coords(self._wave_mid, *self._compute_wave_coords(mode, 0.92, 2.5, 5.1, 0.85))
        self.canvas.coords(self._wave_high, *self._compute_wave_coords(mode, 0.75, 3.4, 7.2, 1.70))
        self.canvas.coords(self._wave_core, *self._compute_wave_coords(mode, 1.00, 2.2, 4.4, 0.0))

        # 60 FPS while visible
        self.root.after(16, self._tick)

    def run_mainloop(self):
        self._build_ui()
        self.root.after(30, self._tick)
        self.root.mainloop()
