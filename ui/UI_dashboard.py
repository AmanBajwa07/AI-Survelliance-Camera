import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import threading
import time
import numpy as np
from collections import deque

from config import *
from core.detector import Detector
from core.tracker import Tracker
from core.cameras import CameraManager
from alerts.alert_manager import AlertManager
from core.fight_detector import FightDetector

# ── Colour palette (matches total.py) ───────────────────────────────────────
BG      = "#0a0e1a"
PANEL   = "#111827"
CARD    = "#1a2235"
BORDER  = "#1e2d45"
ACCENT  = "#00d4ff"
ACCENT2 = "#ff4757"
ACCENT3 = "#2ed573"
ACCENT4 = "#ffa502"
TEXT    = "#e8eaf6"
TEXT_DIM = "#64748b"
ALERT_COLOR = {
    "LOITERING": ACCENT4,
    "INTRUSION":  ACCENT2,
    "FIGHT":      ACCENT2,
    "CROWD":      "#ff6b81",
    "WEAPON":     ACCENT2,
}

# ── Helper widgets ────────────────────────────────────────────────────────────
def _section_label(parent, text):
    tk.Label(parent, text=text, bg=BG, fg=TEXT_DIM,
             font=("Courier New", 8, "bold")).pack(anchor="w", pady=(6, 2), padx=2)

def _make_btn(parent, text, color, cmd, state="normal"):
    return tk.Button(
        parent, text=text, bg=CARD, fg=color,
        activebackground=BORDER, activeforeground=color,
        font=("Courier New", 9, "bold"), bd=0, cursor="hand2",
        relief="flat", command=cmd, state=state,          # type: ignore
        highlightthickness=1, highlightbackground=color,
    )

def _slider_row(parent, label, var, lo, hi):
    row = tk.Frame(parent, bg=CARD)
    row.pack(fill="x", padx=10, pady=2)
    tk.Label(row, text=label, bg=CARD, fg=TEXT_DIM,
             font=("Courier New", 8), width=13, anchor="w").pack(side="left")
    val_lbl = tk.Label(row, text=str(var.get()), bg=CARD, fg=ACCENT,
                       font=("Courier New", 8), width=5)
    val_lbl.pack(side="right")

    def _on_change(v, lbl=val_lbl, variable=var):
        lbl.config(
            text=f"{float(v):.2f}" if isinstance(variable.get(), float)
            else str(int(float(v)))
        )

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Horizontal.TScale", background=CARD,
                    troughcolor=BORDER, sliderlength=12, sliderrelief="flat")
    ttk.Scale(row, from_=lo, to=hi, variable=var,
              orient="horizontal", command=_on_change).pack(
        side="left", fill="x", expand=True, padx=6)


# ── Main Dashboard ────────────────────────────────────────────────────────────
class Dashboard:
    def __init__(self, root, sources=None):
        if sources is None:
            sources = [0]

        self.root    = root
        self.sources = sources
        self.n_cams  = len(sources)

        self.root.title("Guardian — AI Surveillance Dashboard")
        self.root.configure(bg=BG)
        self.root.geometry("1280x780")
        self.root.minsize(1100, 680)

        # ── Runtime state ────────────────────────────────────────────────────
        self.running        = False
        self.cameras        = None
        self.alerts         = AlertManager()
        self.fight_detectors = [FightDetector() for _ in sources]

        self.roi            = [[] for _ in sources]   # per-camera ROI
        self.drawing_roi    = [False] * len(sources)
        self.roi_start      = [None]  * len(sources)
        self._frame_sizes   = [None] * self.n_cams   # (w,h) per camera

        self.person_counts  = [0] * self.n_cams
        self.fps_vals       = [0] * self.n_cams
        self.fps_histories  = [deque(maxlen=60) for _ in sources]
        self.prev_times     = [0.0] * self.n_cams

        self.alert_counts   = {"LOITERING": 0, "INTRUSION": 0,
                               "FIGHT": 0, "CROWD": 0, "WEAPON": 0}
        self.last_alert_time = {}

        # ── Threshold vars (live sliders) ────────────────────────────────────
        self.vars = {
            "LOITER_TIME":   tk.IntVar(value=60),
            "MOTION_THRESH": tk.DoubleVar(value=3.5),
            "CONF_THRESH":   tk.DoubleVar(value=0.7),
            "CROWD_THRESH":  tk.IntVar(value=5),
            "COOLDOWN":      tk.IntVar(value=5),
        }

        # ── Per-camera detector / tracker (created on start) ─────────────────
        self.detectors = []
        self.trackers  = []

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ═══════════════════════════════════════════════════════════════════════════
    #  UI CONSTRUCTION
    # ═══════════════════════════════════════════════════════════════════════════
    def _build_ui(self):
        # ── Top bar ──────────────────────────────────────────────────────────
        topbar = tk.Frame(self.root, bg=PANEL, height=56)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        tk.Label(topbar, text="⬡  GUARDIAN", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 16, "bold")).pack(side="left", padx=20, pady=12)
        tk.Label(topbar, text="AI Surveillance Dashboard", bg=PANEL, fg=TEXT_DIM,
                 font=("Courier New", 10)).pack(side="left", pady=12)

        self.status_dot = tk.Label(topbar, text="●", bg=PANEL, fg=ACCENT2,
                                   font=("Courier New", 14))
        self.status_dot.pack(side="right", padx=6, pady=12)
        self.status_lbl = tk.Label(topbar, text="OFFLINE", bg=PANEL, fg=ACCENT2,
                                   font=("Courier New", 10, "bold"))
        self.status_lbl.pack(side="right", padx=2, pady=12)

        # ── Body ─────────────────────────────────────────────────────────────
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=(6, 10))

        # Left column: feeds + stat row
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        self._build_feed_area(left)
        self._build_stat_row(left)

        # Right column: controls
        self._build_right_panel(body)

    # ── Feed grid ─────────────────────────────────────────────────────────────
    def _build_feed_area(self, parent):
        feed_card = tk.Frame(parent, bg=CARD, bd=0,
                             highlightthickness=1, highlightbackground=BORDER)
        feed_card.pack(fill="both", expand=True)

        # Header bar per camera (or single shared)
        hdr = tk.Frame(feed_card, bg=CARD, height=32)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="◉  LIVE FEED", bg=CARD, fg=ACCENT,
                 font=("Courier New", 9, "bold")).pack(side="left", padx=12, pady=6)

        # Per-camera FPS / PERSONS labels (only first cam shown in header for cleanliness)
        self.fps_lbl    = tk.Label(hdr, text="FPS: --", bg=CARD, fg=TEXT_DIM,
                                   font=("Courier New", 9))
        self.fps_lbl.pack(side="right", padx=12)
        self.person_lbl = tk.Label(hdr, text="PERSONS: 0", bg=CARD, fg=ACCENT3,
                                   font=("Courier New", 9, "bold"))
        self.person_lbl.pack(side="right", padx=12)

        # Canvas grid
        grid = tk.Frame(feed_card, bg=CARD)
        grid.pack(fill="both", expand=True, padx=2, pady=2)

        cols = 1 if self.n_cams == 1 else 2
        rows = 1 if self.n_cams <= 2 else 2
        for i in range(rows):
            grid.rowconfigure(i, weight=1)
        for j in range(cols):
            grid.columnconfigure(j, weight=1)

        self.canvases = []
        for i in range(self.n_cams):
            # Wrapper with label for multi-cam
            wrapper = tk.Frame(grid, bg=BORDER)
            wrapper.grid(row=i // cols, column=i % cols,
                         padx=3, pady=3, sticky="nsew")

            if self.n_cams > 1:
                tk.Label(wrapper, text=f"CAM {i+1}", bg=BORDER, fg=TEXT_DIM,
                         font=("Courier New", 7, "bold")).pack(anchor="nw", padx=4)

            c = tk.Canvas(wrapper, bg="#000", cursor="crosshair",
                          highlightthickness=0)
            c.pack(fill="both", expand=True)
            self.canvases.append(c)

        # ROI drawing on all cameras
        for _ci, _c in enumerate(self.canvases):
            _c.bind("<ButtonPress-1>",  lambda e, ci=_ci: self._roi_press(e, ci))
            _c.bind("<B1-Motion>",       lambda e, ci=_ci: self._roi_drag(e, ci))
            _c.bind("<ButtonRelease-1>", lambda e, ci=_ci: self._roi_release(e, ci))

        self._show_placeholder()

    # ── Bottom stat row ────────────────────────────────────────────────────────
    def _build_stat_row(self, parent):
        stat_row = tk.Frame(parent, bg=BG, height=68)
        stat_row.pack(fill="x", pady=(6, 0))
        stat_row.pack_propagate(False)

        self.stat_widgets = {}
        entries = [
            ("LOITERING", "LOITER",    ACCENT4),
            ("INTRUSION", "INTRUSION", ACCENT2),
            ("FIGHT",     "FIGHT",     ACCENT2),
            ("CROWD",     "CROWD",     "#ff6b81"),
            ("WEAPON",    "WEAPON",    ACCENT2),
        ]
        for key, label, color in entries:
            f = tk.Frame(stat_row, bg=CARD, bd=0,
                         highlightthickness=1, highlightbackground=BORDER)
            f.pack(side="left", fill="both", expand=True, padx=3)
            tk.Label(f, text=label, bg=CARD, fg=TEXT_DIM,
                     font=("Courier New", 7, "bold")).pack(pady=(6, 0))
            n = tk.Label(f, text="0", bg=CARD, fg=color,
                         font=("Courier New", 18, "bold"))
            n.pack()
            self.stat_widgets[key] = n

    # ── Right control panel ────────────────────────────────────────────────────
    def _build_right_panel(self, parent):
        right = tk.Frame(parent, bg=BG, width=310)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)

        # Controls card
        _section_label(right, "CONTROLS")
        ctrl = tk.Frame(right, bg=CARD, bd=0,
                        highlightthickness=1, highlightbackground=BORDER)
        ctrl.pack(fill="x", pady=(0, 8))

        self.start_btn = _make_btn(ctrl, "▶  START CAMERA", ACCENT3, self.start)
        self.start_btn.pack(fill="x", padx=10, pady=(10, 4))

        self.stop_btn = _make_btn(ctrl, "■  STOP CAMERA", ACCENT2, self.stop,
                                  state="disabled")
        self.stop_btn.pack(fill="x", padx=10, pady=(0, 4))

        _make_btn(ctrl, "⊘  CLEAR ROI", ACCENT4, self._clear_roi).pack(
            fill="x", padx=10, pady=(0, 10))

        # Camera source info
        _section_label(right, "CAMERA SOURCES")
        src_card = tk.Frame(right, bg=CARD, bd=0,
                            highlightthickness=1, highlightbackground=BORDER)
        src_card.pack(fill="x", pady=(0, 8))
        for i, s in enumerate(self.sources):
            lbl = f"CAM {i+1}: {'Webcam' if s == 0 else f'Source {s}'}"
            tk.Label(src_card, text=lbl, bg=CARD, fg=TEXT_DIM,
                     font=("Courier New", 8)).pack(anchor="w", padx=10, pady=2)

        # Thresholds
        _section_label(right, "THRESHOLDS")
        sett = tk.Frame(right, bg=CARD, bd=0,
                        highlightthickness=1, highlightbackground=BORDER)
        sett.pack(fill="x", pady=(0, 8))

        sliders = [
            ("Loiter (s)",   self.vars["LOITER_TIME"],    5,   300),
            ("Motion",       self.vars["MOTION_THRESH"],  1.0, 20.0),
            ("Confidence",   self.vars["CONF_THRESH"],    0.3, 1.0),
            ("Crowd count",  self.vars["CROWD_THRESH"],   2,   20),
            ("Cooldown (s)", self.vars["COOLDOWN"],       1,   30),
        ]
        for label, var, lo, hi in sliders:
            _slider_row(sett, label, var, lo, hi)

        # Alert log
        _section_label(right, "RECENT ALERTS")
        log_frame = tk.Frame(right, bg=CARD, bd=0,
                             highlightthickness=1, highlightbackground=BORDER)
        log_frame.pack(fill="both", expand=True)

        self.alert_list = tk.Listbox(
            log_frame, bg=CARD, fg=TEXT, bd=0, highlightthickness=0,
            selectbackground=BORDER, font=("Courier New", 8), activestyle="none",
        )
        self.alert_list.pack(fill="both", expand=True, padx=6, pady=6)

        sb = tk.Scrollbar(log_frame, command=self.alert_list.yview, bg=PANEL)
        self.alert_list.configure(yscrollcommand=sb.set)

    # ═══════════════════════════════════════════════════════════════════════════
    #  PLACEHOLDER
    # ═══════════════════════════════════════════════════════════════════════════
    def _show_placeholder(self):
        for c in self.canvases:
            c.update_idletasks()
            w = c.winfo_width()  or 400
            h = c.winfo_height() or 300
            c.delete("placeholder")
            c.create_rectangle(0, 0, w, h, fill="#000", outline="",
                               tags="placeholder")
            c.create_text(w // 2, h // 2 - 14, text="⬡", fill=BORDER,
                          font=("Courier New", 40), tags="placeholder")
            c.create_text(w // 2, h // 2 + 30,
                          text="NO FEED — PRESS START",
                          fill=TEXT_DIM, font=("Courier New", 11, "bold"),
                          tags="placeholder")

    # ═══════════════════════════════════════════════════════════════════════════
    #  ROI — per camera, draw on any feed
    # ═══════════════════════════════════════════════════════════════════════════
    def _roi_press(self, e, ci):
        self.roi_start[ci]   = (e.x, e.y)
        self.drawing_roi[ci] = True
        self.roi[ci]         = []

    def _roi_drag(self, e, ci):
        if not self.drawing_roi[ci]:
            return
        self.canvases[ci].delete("roi_preview")
        self.canvases[ci].create_rectangle(
            self.roi_start[ci][0], self.roi_start[ci][1], e.x, e.y,
            outline=ACCENT2, width=2, dash=(4, 4), tags="roi_preview",
        )

    def _roi_release(self, e, ci):
        if not self.drawing_roi[ci]:
            return
        x1, y1 = self.roi_start[ci]
        x2, y2 = e.x, e.y
        cw = self.canvases[ci].winfo_width()
        ch = self.canvases[ci].winfo_height()
        if self._frame_sizes[ci]:
            fw, fh = self._frame_sizes[ci]
            sx, sy = fw / cw, fh / ch
            self.roi[ci] = [
                (int(min(x1, x2) * sx), int(min(y1, y2) * sy)),
                (int(max(x1, x2) * sx), int(max(y1, y2) * sy)),
            ]
        else:
            self.roi[ci] = [(min(x1, x2), min(y1, y2)),
                            (max(x1, x2), max(y1, y2))]
        self.drawing_roi[ci] = False

    def _clear_roi(self):
        for ci in range(self.n_cams):
            self.roi[ci] = []
            self.canvases[ci].delete("roi_preview")

    # ═══════════════════════════════════════════════════════════════════════════
    #  CAMERA CONTROL
    # ═══════════════════════════════════════════════════════════════════════════
    def start(self):
        if self.running:
            return

        self.detectors = [Detector() for _ in self.sources]
        self.trackers  = [Tracker()  for _ in self.sources]
        self.fight_detectors = [FightDetector() for _ in self.sources]
        self._frame_sizes    = [None] * self.n_cams

        self.cameras = CameraManager(self.sources)
        self.running = True

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_lbl.config(text="LIVE",    fg=ACCENT3)
        self.status_dot.config(fg=ACCENT3)

        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        if self.cameras:
            self.cameras.release()
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_lbl.config(text="OFFLINE", fg=ACCENT2)
        self.status_dot.config(fg=ACCENT2)
        self._show_placeholder()

    # ═══════════════════════════════════════════════════════════════════════════
    #  MAIN LOOP
    # ═══════════════════════════════════════════════════════════════════════════
    def _loop(self):
        while self.running:
            frames = self.cameras.read_frames() # type: ignore

            for i, frame in enumerate(frames):
                now = time.time()

                # FPS
                if self.prev_times[i]:
                    fps = int(1 / max(now - self.prev_times[i], 1e-6))
                    self.fps_histories[i].append(fps)
                    self.fps_vals[i] = int(np.mean(self.fps_histories[i]))
                self.prev_times[i] = now

                # Detection & tracking
                # Resize to 416px for faster YOLO inference
                h, w = frame.shape[:2]
                self._frame_sizes[i] = (w, h) # type: ignore
                scale = 416 / w
                small = cv2.resize(frame, (416, int(h * scale)))
                conf  = self.vars["CONF_THRESH"].get()
                detections_small = self.detectors[i].detect(small, conf)
                # Scale boxes back to full resolution
                detections = []
                for d in detections_small:
                    x1, y1, x2, y2 = d["box"]
                    d["box"] = [int(x1/scale), int(y1/scale),
                                int(x2/scale), int(y2/scale)]
                    detections.append(d)
                tracks = self.trackers[i].update(detections, frame)

                person_count = 0
                loiter_thresh = self.vars["LOITER_TIME"].get()

                # ── Draw detections ──────────────────────────────────────────
                # Person boxes are drawn via tracks (to show ID + elapsed).
                # Here we only count persons and handle weapon detection.
                for det in detections:
                    x1, y1, x2, y2 = det["box"]
                    label = det["label"]

                    if label == "person":
                        person_count += 1
                        # ── NO box drawn here — tracker draws it below ──

                    elif label == "weapon":
                        sublabel = det.get("sublabel", "Weapon")
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, f"WEAPON DETECTED",
                                    (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                    (0, 0, 255), 2)
                        self._fire_alert(frame, "WEAPON", person_count)

                self.person_counts[i] = person_count

                # ── ROI rectangle per camera (draw early so it appears in snapshots) ──
                if len(self.roi[i]) == 2:
                    (rx1, ry1), (rx2, ry2) = self.roi[i]
                    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 80, 255), 2)
                    cv2.putText(frame, "RESTRICTED", (rx1, ry1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 1)

                # ── Loiter zones keyed by centroid (survives DeepSort ID changes) ──
                # Per-camera loiter state
                if not hasattr(self, "_loiter_tracks"):
                    self._loiter_tracks   = [{} for _ in self.sources]
                    self._loiter_tid_centroid = [{} for _ in self.sources]
                ZONE = 180  # px — centroid match radius for ID-change recovery

                lt  = self._loiter_tracks[i]
                ltc = self._loiter_tid_centroid[i]

                def _get_loiter_elapsed(tid, cx, cy, now):
                    # 1) Known ID — just keep counting, update centroid
                    if tid in lt:
                        ltc[tid] = (cx, cy)
                        return now - lt[tid], tid

                    # 2) Unknown ID — try to match by centroid (ID reassignment)
                    for existing_tid, (ox, oy) in list(ltc.items()):
                        if ((cx-ox)**2 + (cy-oy)**2) ** 0.5 < ZONE:
                            t0 = lt.pop(existing_tid)
                            ltc.pop(existing_tid)
                            lt[tid] = t0
                            ltc[tid] = (cx, cy)
                            return now - t0, tid

                    # 3) Genuinely new person
                    lt[tid] = now
                    ltc[tid] = (cx, cy)
                    return 0.0, tid

                active_tids = set()

                # ── Tracks: loitering + intrusion ────────────────────────────────────────────
                for tr in tracks:
                    x1, y1, x2, y2 = tr["box"]
                    tid = tr["id"]
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    color  = (0, 230, 80)
                    labels = []

                    # Loitering — zone-based, immune to ID reassignment
                    elapsed, zkey = _get_loiter_elapsed(tid, cx, cy, now)
                    active_tids.add(tid)

                    if elapsed > loiter_thresh:
                        labels.append("LOITERING")
                        color = (0, 165, 255)
                        self._fire_alert(frame, "LOITERING", person_count)

                    # Intrusion — per camera ROI
                    if len(self.roi[i]) == 2:
                        (rx1, ry1), (rx2, ry2) = self.roi[i]
                        if rx1 < cx < rx2 and ry1 < cy < ry2:
                            labels.append("INTRUSION")
                            color = (0, 0, 255)
                            self._fire_alert(frame, "INTRUSION", person_count)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"ID {tid}  {int(elapsed)}s",
                                (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    for j, lbl in enumerate(labels):
                        cv2.putText(frame, lbl, (x1, y1 - 24 - j * 16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (0, 0, 255), 2)

                # Prune entries for people who left the scene
                for gone in set(lt) - active_tids:
                    lt.pop(gone, None)
                    ltc.pop(gone, None)

                # ── Fight detection (threshold from slider) ──────────────────
                motion_thresh = self.vars["MOTION_THRESH"].get()
                self.fight_detectors[i].threshold = motion_thresh
                fight = self.fight_detectors[i].detect(frame, person_count)
                if fight:
                    cv2.putText(frame, "⚠ FIGHT DETECTED", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    self._fire_alert(frame, "FIGHT", person_count)

                # ── Crowd detection ──────────────────────────────────────────
                crowd_thresh = self.vars["CROWD_THRESH"].get()
                if person_count >= crowd_thresh:
                    cv2.putText(frame, f"⚠ CROWD ({person_count})",
                                (20, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 100, 255), 2)
                    self._fire_alert(frame, "CROWD", person_count)

                # ── OSD overlays ─────────────────────────────────────────────
                cv2.putText(frame, f"FPS {self.fps_vals[i]}",
                            (w - 80, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 212, 255), 1)
                cv2.putText(frame, f"PERSONS {person_count}",
                            (w - 110, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (46, 213, 115), 1)

                self._update_canvas(i, frame)

    # ═══════════════════════════════════════════════════════════════════════════
    #  CANVAS UPDATE
    # ═══════════════════════════════════════════════════════════════════════════
    def _update_canvas(self, idx, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        c   = self.canvases[idx]
        cw  = c.winfo_width()  or 400
        ch  = c.winfo_height() or 300
        if cw < 2 or ch < 2:
            return

        img   = Image.fromarray(cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_LINEAR))
        imgtk = ImageTk.PhotoImage(image=img)

        total_persons = sum(self.person_counts)
        fps0          = self.fps_vals[0]

        def _draw(c=c, imgtk=imgtk):
            c.delete("frame")
            c.create_image(0, 0, anchor="nw", image=imgtk, tags="frame")
            c._imgtk = imgtk                          # type: ignore  keep ref
            # Update header labels (cam 0 drives the header)
            if idx == 0:
                self.fps_lbl.config(text=f"FPS: {fps0}")
                self.person_lbl.config(text=f"PERSONS: {total_persons}")
            # Update stat counters
            for k, w in self.stat_widgets.items():
                w.config(text=str(self.alert_counts[k]))

        self.root.after(0, _draw)

    # ═══════════════════════════════════════════════════════════════════════════
    #  ALERT FIRING
    # ═══════════════════════════════════════════════════════════════════════════
    def _fire_alert(self, frame, alert_type, person_count):
        now      = time.time()
        cooldown = self.vars["COOLDOWN"].get()

        if now - self.last_alert_time.get(alert_type, 0) < cooldown:
            return

        self.last_alert_time[alert_type] = now
        self.alert_counts[alert_type]   += 1

        ts       = time.strftime("%H-%M-%S")
        ts_full  = time.strftime("%Y-%m-%d  %H:%M:%S")

        # ── Build styled snapshot ────────────────────────────────────────────
        import os
        os.makedirs("logs", exist_ok=True)

        snap = frame.copy()
        h, w = snap.shape[:2]

        # Banner colour: red for WEAPON/INTRUSION/FIGHT, orange for LOITERING/CROWD
        banner_bgr = (0, 71, 255) if alert_type in ("WEAPON", "INTRUSION", "FIGHT") \
                     else (0, 165, 255)

        banner_h = max(38, int(h * 0.09))
        foot_h   = max(32, int(h * 0.075))
        font     = cv2.FONT_HERSHEY_SIMPLEX

        # Top banner
        cv2.rectangle(snap, (0, 0), (w, banner_h), banner_bgr, -1)
        cv2.putText(snap, f"ALERT:  {alert_type}",
                    (12, int(banner_h * 0.72)),
                    font, banner_h / 52, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(snap, ts_full,
                    (w - int(w * 0.38), int(banner_h * 0.72)),
                    font, banner_h / 58, (255, 255, 255), 1, cv2.LINE_AA)

        # Bottom bar
        cv2.rectangle(snap, (0, h - foot_h), (w, h), (20, 20, 20), -1)
        foot_text = f"PERSONS: {person_count}   |   Guardian   |   {ts_full}"
        cv2.putText(snap, foot_text,
                    (12, h - int(foot_h * 0.28)),
                    font, foot_h / 52, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imwrite(f"logs/{alert_type}_{ts}.jpg", snap)
        with open("logs/alerts.txt", "a") as f:
            f.write(f"[{ts}] {alert_type} | persons={person_count}\n")

        # SMS
        try:
            self.alerts.notifier.send(f"🚨 {alert_type} detected at {ts}")
        except Exception as e:
            print("SMS failed:", e)

        # Alert list entry
        color   = ALERT_COLOR.get(alert_type, ACCENT)
        display = f"[{ts}]  {alert_type}  ({person_count}p)"

        def _update(display=display, color=color):
            self.alert_list.insert(0, display)
            self.alert_list.itemconfig(0, fg=color)
            if self.alert_list.size() > 80:
                self.alert_list.delete(80, "end")

        self.root.after(0, _update)

    # ═══════════════════════════════════════════════════════════════════════════
    #  CLOSE
    # ═══════════════════════════════════════════════════════════════════════════
    def _on_close(self):
        self.running = False
        if self.cameras:
            self.cameras.release()
        self.root.destroy()