"""gui.py – IRISGATE Graphical User Interface.

A full tkinter-based GUI for the IRISGATE iris-recognition access system.

Features:
  • Live camera feed with real-time eye-tracking overlay
  • Verify (فحص)  – check if a person is registered
  • Register (إضافة)  – enrol a new employee (requires IRIS_ADMIN_PIN)
  • Check-In (دخول)  – log arrival; records timestamp in the attendance DB
  • Check-Out (خروج)  – log departure; clears the active attendance record

Usage:
    set IRIS_ADMIN_PIN=12345
    python gui.py --model iris_model.pt
"""

import argparse
import datetime
import logging
import os
import sqlite3
import threading
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from camera import Camera
from eye_detect import EyeDetector
from iris_segment import IrisSegment
from iris_access import IrisAccessSystem, segment_iris, make_door_callback

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("iris.gui")


# =====================================================================
#  Attendance Database
# =====================================================================

class AttendanceDB:
    """SQLite-based attendance tracker (check-in / check-out)."""

    def __init__(self, db_path="attendance.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                emp_id      TEXT    NOT NULL,
                emp_name    TEXT,
                check_in    TEXT    NOT NULL,
                check_out   TEXT,
                status      TEXT    DEFAULT 'IN'
            )
        """)
        self.conn.commit()

    # -- queries ----------------------------------------------------------

    def is_checked_in(self, emp_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM attendance WHERE emp_id=? AND status='IN'",
            (emp_id,)).fetchone()
        return row is not None

    def check_in(self, emp_id: str, emp_name: str) -> str:
        """Record a check-in. Returns a status message."""
        if self.is_checked_in(emp_id):
            return f"{emp_name} is already checked in!"
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.conn.execute(
            "INSERT INTO attendance (emp_id, emp_name, check_in, status) "
            "VALUES (?, ?, ?, 'IN')",
            (emp_id, emp_name, now))
        self.conn.commit()
        return f"✔  {emp_name} checked in at {now}"

    def check_out(self, emp_id: str, emp_name: str) -> str:
        """Record a check-out. Returns a status message."""
        if not self.is_checked_in(emp_id):
            return f"{emp_name} is not currently checked in!"
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.conn.execute(
            "UPDATE attendance SET check_out=?, status='OUT' "
            "WHERE emp_id=? AND status='IN'",
            (now, emp_id))
        self.conn.commit()
        return f"✔  {emp_name} checked out at {now}"

    def get_today_log(self):
        """Return today's attendance rows."""
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        rows = self.conn.execute(
            "SELECT emp_id, emp_name, check_in, check_out, status "
            "FROM attendance WHERE check_in LIKE ? ORDER BY id DESC",
            (today + "%",)).fetchall()
        return rows

    def get_active(self):
        """Return currently checked-in employees."""
        return self.conn.execute(
            "SELECT emp_id, emp_name, check_in FROM attendance "
            "WHERE status='IN' ORDER BY check_in DESC").fetchall()


# =====================================================================
#  Main GUI Application
# =====================================================================

CAMERA_W, CAMERA_H = 640, 480          # display resolution
CAPTURE_W, CAPTURE_H = 1280, 720        # capture resolution for sharper iris crops
FRAME_COLLECT_COUNT = 4                 # frames to collect per verify
FRAME_COLLECT_GAP = 0.3                 # seconds between frame captures
STATUS_DURATION = 5                     # seconds to show result messages
REGISTER_MIN_CLARITY = 50               # min iris clarity % required during registration


class IrisGateGUI:

    def __init__(self, model_path="iris_model.pt", db_path="company.db",
                 key_path="secret.key", cam_id=0, serial_port=None):

        # ---- Backend ----
        door_cb = make_door_callback(serial_port=serial_port)
        self.system = IrisAccessSystem(
            model_path=model_path, db_path=db_path, key_path=key_path,
            door_callback=door_cb, device="cpu",
        )
        self.attendance = AttendanceDB()
        self.eye_det = EyeDetector()
        self.iris_seg = IrisSegment()

        # ---- Camera (opened in background at HD for sharper iris crops) ----
        self.cam_id = cam_id
        self.cam = None
        try:
            self.cam = Camera(cam_id=cam_id, width=CAPTURE_W, height=CAPTURE_H)
            self.cam.warm_up(5)
        except Exception as e:
            log.warning("Initial camera '%s' failed to open: %s", cam_id, e)

        # ---- State ----
        self._collecting = False
        self._collect_mode = None          # "verify" | "checkin" | "checkout" | "register"
        self._collected_frames = []
        self._last_capture_t = 0.0
        self._last_verified_info = None    # most recent verified employee info
        self._status_text = ""
        self._status_color = "#ffffff"
        self._status_until = 0.0
        self._register_data = {}           # temp storage during registration

        # ---- Build UI ----
        self.root = tk.Tk()
        self.root.title("IRISGATE – Iris Access Control")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(False, False)
        self._build_ui()
        self._update_attendance_table()

        # ---- Start camera loop ----
        self._tick()

    # =================================================================
    #  UI construction
    # =================================================================

    def _build_ui(self):
        r = self.root
        # Fonts
        TITLE_FT = ("Segoe UI", 18, "bold")
        BTN_FT   = ("Segoe UI", 13, "bold")
        LBL_FT   = ("Segoe UI", 11)
        STAT_FT  = ("Segoe UI", 14, "bold")
        TBL_FT   = ("Consolas", 10)

        # === Top bar ===
        top = tk.Frame(r, bg="#16213e", height=50)
        top.pack(fill="x")
        tk.Label(top, text="  🔐  IRISGATE  ", font=TITLE_FT,
                 bg="#16213e", fg="#e94560").pack(side="left", padx=10, pady=6)
        self.clock_lbl = tk.Label(top, font=LBL_FT, bg="#16213e", fg="#aaa")
        self.clock_lbl.pack(side="right", padx=16, pady=6)

        # === Main area ===
        body = tk.Frame(r, bg="#1a1a2e")
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # -- Left: camera --
        left = tk.Frame(body, bg="#1a1a2e")
        left.pack(side="left", padx=(0, 10))

        self.cam_label = tk.Label(left, bg="#000", width=CAMERA_W, height=CAMERA_H)
        self.cam_label.pack()

        self.status_bar = tk.Label(left, text="Ready – waiting for iris…",
                                   font=STAT_FT, bg="#0f3460", fg="#fff",
                                   anchor="center", height=2)
        self.status_bar.pack(fill="x", pady=(6, 0))

        # Camera source switcher (0/1/2 or phone IP Webcam URL)
        cam_bar = tk.Frame(left, bg="#16213e")
        cam_bar.pack(fill="x", pady=(6, 0))
        tk.Label(cam_bar, text="📷 Camera (ID or Phone URL):",
                 font=("Segoe UI", 9), bg="#16213e", fg="#ccc").pack(side="left", padx=6, pady=4)
        self.cam_entry = tk.Entry(cam_bar, font=("Consolas", 10), bg="#0f3460",
                                  fg="#fff", insertbackground="#fff")
        self.cam_entry.insert(0, str(self.cam_id))
        self.cam_entry.pack(side="left", fill="x", expand=True, padx=4, pady=4)
        tk.Button(cam_bar, text="Connect", font=("Segoe UI", 9, "bold"),
                  bg="#00897b", fg="#fff", cursor="hand2",
                  command=self._on_switch_camera).pack(side="right", padx=6, pady=4)

        # -- Right: controls --
        right = tk.Frame(body, bg="#1a1a2e", width=340)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # Action buttons
        btn_frame = tk.LabelFrame(right, text=" Actions ",
                                  font=LBL_FT, bg="#1a1a2e", fg="#ccc",
                                  bd=2, relief="groove")
        btn_frame.pack(fill="x", pady=(0, 10))

        self.btn_verify = tk.Button(
            btn_frame, text="🔍  Verify  (فحص)", font=BTN_FT,
            bg="#0f3460", fg="#fff", activebackground="#1a508b",
            activeforeground="#fff", cursor="hand2", height=2,
            command=self._on_verify)
        self.btn_verify.pack(fill="x", padx=8, pady=6)

        self.btn_checkin = tk.Button(
            btn_frame, text="✅  Check-In  (دخول)", font=BTN_FT,
            bg="#1b7a2b", fg="#fff", activebackground="#28a745",
            activeforeground="#fff", cursor="hand2", height=2,
            command=self._on_checkin)
        self.btn_checkin.pack(fill="x", padx=8, pady=4)

        self.btn_checkout = tk.Button(
            btn_frame, text="🚪  Check-Out  (خروج)", font=BTN_FT,
            bg="#b8860b", fg="#fff", activebackground="#d4a017",
            activeforeground="#fff", cursor="hand2", height=2,
            command=self._on_checkout)
        self.btn_checkout.pack(fill="x", padx=8, pady=4)

        self.btn_register = tk.Button(
            btn_frame, text="➕  Register  (إضافة)", font=BTN_FT,
            bg="#6a1b9a", fg="#fff", activebackground="#8e24aa",
            activeforeground="#fff", cursor="hand2", height=2,
            command=self._on_register)
        self.btn_register.pack(fill="x", padx=8, pady=(4, 4))

        util_row = tk.Frame(btn_frame, bg="#1a1a2e")
        util_row.pack(fill="x", padx=8, pady=(2, 8))

        self.btn_unlock = tk.Button(
            util_row, text="🔓 Unlock", font=("Segoe UI", 10, "bold"),
            bg="#37474f", fg="#fff", activebackground="#546e7a",
            activeforeground="#fff", cursor="hand2",
            command=self._on_unlock)
        self.btn_unlock.pack(side="left", fill="x", expand=True, padx=(0, 3))

        self.btn_reset = tk.Button(
            util_row, text="🗑 Clear DB", font=("Segoe UI", 10, "bold"),
            bg="#8b1e3f", fg="#fff", activebackground="#b71c1c",
            activeforeground="#fff", cursor="hand2",
            command=self._on_clear_db)
        self.btn_reset.pack(side="right", fill="x", expand=True, padx=(3, 0))

        # Identified person info
        info_frame = tk.LabelFrame(right, text=" Identified Person ",
                                   font=LBL_FT, bg="#1a1a2e", fg="#ccc",
                                   bd=2, relief="groove")
        info_frame.pack(fill="x", pady=(0, 10))

        self.info_labels = {}
        for field, label in [("id", "ID"), ("name", "Name"),
                             ("job", "Job"), ("department", "Dept"),
                             ("score", "Score"), ("status", "Status")]:
            row = tk.Frame(info_frame, bg="#1a1a2e")
            row.pack(fill="x", padx=8, pady=2)
            tk.Label(row, text=f"{label}:", font=LBL_FT, bg="#1a1a2e",
                     fg="#888", width=8, anchor="w").pack(side="left")
            lbl = tk.Label(row, text="—", font=LBL_FT, bg="#1a1a2e",
                           fg="#fff", anchor="w")
            lbl.pack(side="left", fill="x", expand=True)
            self.info_labels[field] = lbl

        # Attendance log
        log_frame = tk.LabelFrame(right, text=" Today's Attendance ",
                                  font=LBL_FT, bg="#1a1a2e", fg="#ccc",
                                  bd=2, relief="groove")
        log_frame.pack(fill="both", expand=True)

        cols = ("ID", "Name", "In", "Out", "St")
        self.att_tree = ttk.Treeview(log_frame, columns=cols,
                                     show="headings", height=8)
        for c, w in zip(cols, [50, 80, 70, 70, 35]):
            self.att_tree.heading(c, text=c)
            self.att_tree.column(c, width=w, minwidth=w)

        style = ttk.Style()
        style.configure("Treeview", background="#16213e",
                        foreground="#ddd", fieldbackground="#16213e",
                        font=TBL_FT, rowheight=22)
        style.configure("Treeview.Heading", background="#0f3460",
                        foreground="#fff", font=("Segoe UI", 9, "bold"))

        scrollbar = ttk.Scrollbar(log_frame, orient="vertical",
                                  command=self.att_tree.yview)
        self.att_tree.configure(yscrollcommand=scrollbar.set)
        self.att_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Refresh button
        tk.Button(right, text="🔄 Refresh Log", font=("Segoe UI", 10),
                  bg="#333", fg="#ccc", cursor="hand2",
                  command=self._update_attendance_table
                  ).pack(fill="x", padx=4, pady=4)

    # =================================================================
    #  Camera loop  (runs every ~30ms)
    # =================================================================

    def _tick(self):
        frame = self.cam.get_frame() if self.cam is not None else None
        if frame is not None:
            # Eye detection overlay
            eye_crop, display, eye_status = self.eye_det.get_eye(frame, annotate=True)

            # Quality & clarity percentage indicator on the display frame
            clarity_pct = 0
            ok_q = False
            if eye_crop is not None:
                clarity_pct, ok_q, quality_msg = self.iris_seg.clarity_score(eye_crop)
                if clarity_pct >= 70 and ok_q:
                    color = (0, 255, 0)
                elif clarity_pct >= REGISTER_MIN_CLARITY and ok_q:
                    color = (0, 255, 255)
                else:
                    color = (0, 140, 255)

                # Draw clarity bar + percentage text
                bar_x, bar_y, bar_w, bar_h = 10, display.shape[0] - 42, 180, 12
                cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
                fill_w = int(bar_w * clarity_pct / 100)
                cv2.rectangle(display, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
                cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
                cv2.putText(display, f"Iris Clarity: {clarity_pct}% ({quality_msg})",
                            (10, display.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
            else:
                cv2.putText(display, eye_status, (10, display.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 255), 1)

            # If we're collecting frames for verify/checkin/checkout/register
            if self._collecting and eye_crop is not None:
                min_req = REGISTER_MIN_CLARITY if self._collect_mode == "register" else 0
                now = time.time()
                if ok_q and clarity_pct >= min_req and (now - self._last_capture_t >= FRAME_COLLECT_GAP):
                    self._collected_frames.append(eye_crop.copy())
                    self._last_capture_t = now

                n = len(self._collected_frames)
                if self._collect_mode == "register" and (not ok_q or clarity_pct < min_req):
                    progress = f"Register {n}/{FRAME_COLLECT_COUNT} - Clarity {clarity_pct}% (need {min_req}%+)"
                    p_color = (0, 140, 255)
                else:
                    progress = f"Capturing... {n}/{FRAME_COLLECT_COUNT} (Clarity: {clarity_pct}%)"
                    p_color = (0, 255, 255)
                cv2.putText(display, progress, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, p_color, 2)

                if n >= FRAME_COLLECT_COUNT:
                    self._collecting = False
                    self._process_collected()

            # Convert to tkinter image
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            display_rgb = cv2.resize(display_rgb, (CAMERA_W, CAMERA_H))
            img = Image.fromarray(display_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.cam_label.imgtk = imgtk
            self.cam_label.configure(image=imgtk)

        # Update clock
        self.clock_lbl.config(
            text=datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))

        # Update status bar
        now = time.time()
        if now < self._status_until:
            self.status_bar.config(text=self._status_text, fg=self._status_color)
        elif self.cam is None:
            self.status_bar.config(
                text="⚠ No camera connected – enter ID or Phone URL below & click Connect",
                fg="#ff9800",
            )
        else:
            default = "🔵 Collecting…" if self._collecting else "Ready – waiting for iris…"
            self.status_bar.config(text=default, fg="#fff")

        self.root.after(30, self._tick)

    # =================================================================
    #  Actions
    # =================================================================

    def _set_buttons_enabled(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        for btn in (self.btn_verify, self.btn_checkin,
                    self.btn_checkout, self.btn_register):
            btn.config(state=state)

    def _start_collecting(self, mode: str):
        """Begin frame collection for the given mode."""
        if self.cam is None:
            messagebox.showwarning("No Camera",
                                   "Connect a webcam or phone camera first.",
                                   parent=self.root)
            return
        self._collecting = True
        self._collect_mode = mode
        self._collected_frames = []
        self._last_capture_t = 0.0
        self._set_buttons_enabled(False)
        self._show_status(f"Look at the camera… ({mode})", "#00bcd4")

    def _show_status(self, text, color="#fff", duration=STATUS_DURATION):
        self._status_text = text
        self._status_color = color
        self._status_until = time.time() + duration

    def _clear_info(self):
        for lbl in self.info_labels.values():
            lbl.config(text="—", fg="#fff")
        self._last_verified_info = None

    def _show_info(self, info, score, status_text, status_color):
        self.info_labels["id"].config(text=info.get("id", "—"))
        self.info_labels["name"].config(text=info.get("name", "—"))
        self.info_labels["job"].config(text=info.get("job", "—"))
        self.info_labels["department"].config(text=info.get("department", "—"))
        self.info_labels["score"].config(text=f"{score:.3f}")
        self.info_labels["status"].config(text=status_text, fg=status_color)

    # -- Verify --
    def _on_verify(self):
        self._clear_info()
        self._start_collecting("verify")

    # -- Check-In --
    def _on_checkin(self):
        self._clear_info()
        self._start_collecting("checkin")

    # -- Check-Out --
    def _on_checkout(self):
        self._clear_info()
        self._start_collecting("checkout")

    # -- Register --
    def _on_register(self):
        self._show_register_dialog()

    # -- Switch Camera (Webcam / Mobile IP / DroidCam) --
    def _on_switch_camera(self):
        src = self.cam_entry.get().strip()
        if not src:
            return
        try:
            new_cam = Camera(cam_id=src, width=CAPTURE_W, height=CAPTURE_H)
            new_cam.warm_up(3)
            old_cam = self.cam
            self.cam = new_cam
            self.cam_id = src
            if old_cam is not None:
                old_cam.release()
            self._show_status(f"✔ Connected to camera: {src}", "#4caf50")
        except Exception as e:
            messagebox.showerror("Camera Error",
                                 f"Cannot open camera '{src}':\n{e}",
                                 parent=self.root)

    # -- Clear DB --
    def _on_clear_db(self):
        if not messagebox.askyesno(
            "Clear Employees",
            "Delete all registered employees from company.db?\n"
            "(Use this to clear old mismatched registrations and re-register cleanly.)",
            parent=self.root,
        ):
            return
        pin = simpledialog.askstring("Admin PIN", "Enter Admin PIN to clear DB:",
                                     show="*", parent=self.root)
        if pin is None:
            return
        ok, msg = self.system.clear_employees(pin)
        color = "#4caf50" if ok else "#e94560"
        if ok:
            self._clear_info()
        self._show_status(("✔  " if ok else "✘  ") + msg, color)

    # -- Unlock --
    def _on_unlock(self):
        pin = simpledialog.askstring("Admin Unlock", "Enter Admin PIN:",
                                     show="*", parent=self.root)
        if pin is None:
            return
        ok, msg = self.system.unlock(pin)
        color = "#4caf50" if ok else "#e94560"
        self._show_status(("✔  " if ok else "✘  ") + msg, color)

    # =================================================================
    #  Process collected frames
    # =================================================================

    def _process_collected(self):
        """Run in a background thread to avoid freezing the GUI."""
        frames = list(self._collected_frames)
        mode = self._collect_mode
        threading.Thread(target=self._do_process, args=(frames, mode),
                         daemon=True).start()

    def _do_process(self, frames, mode):
        try:
            if mode == "register":
                # For register mode, frames are enrollment captures (skip verify!)
                data = self._register_data
                pin = data.get("pin", "")
                ok, msg = self.system.register(
                    admin_pin=pin,
                    emp_id=data["emp_id"],
                    name=data["name"],
                    age=data["age"],
                    job=data["job"],
                    dept=data["dept"],
                    eye_images=frames,
                    overwrite=data.get("overwrite", False),
                )
                color = "#4caf50" if ok else "#e94560"
                self.root.after(0, self._show_status,
                                ("✔  " if ok else "✘  ") + msg, color)
                if ok:
                    self.root.after(0, self._show_info,
                                   {"id": data["emp_id"], "name": data["name"],
                                    "job": data["job"], "department": data["dept"],
                                    "age": data["age"]},
                                   0.0, "✔ Registered", "#4caf50")
                return

            granted, info, score, reason = self.system.verify(frames)

            if mode == "verify":
                if granted:
                    checked_in = self.attendance.is_checked_in(info["id"])
                    att_status = "Currently IN" if checked_in else "Not checked in"
                    self.root.after(0, self._show_info, info, score,
                                   f"✔ Verified – {att_status}", "#4caf50")
                    self.root.after(0, self._show_status,
                                   f"✔  {info['name']}  –  Score: {score:.3f}",
                                   "#4caf50")
                    self._last_verified_info = info
                else:
                    self.root.after(0, self._clear_info)
                    self.root.after(0, self._show_status,
                                   f"✘  Not recognised – {reason}", "#e94560")

            elif mode == "checkin":
                if granted:
                    msg = self.attendance.check_in(info["id"], info["name"])
                    self.root.after(0, self._show_info, info, score,
                                   "✔ Checked IN", "#4caf50")
                    self.root.after(0, self._show_status, msg, "#4caf50")
                    self.root.after(0, self._update_attendance_table)
                    self._last_verified_info = info
                else:
                    self.root.after(0, self._show_status,
                                   f"✘  Cannot check in – {reason}", "#e94560")

            elif mode == "checkout":
                if granted:
                    msg = self.attendance.check_out(info["id"], info["name"])
                    self.root.after(0, self._show_info, info, score,
                                   "✔ Checked OUT", "#ff9800")
                    self.root.after(0, self._show_status, msg, "#ff9800")
                    self.root.after(0, self._update_attendance_table)
                    self._last_verified_info = info
                else:
                    self.root.after(0, self._show_status,
                                   f"✘  Cannot check out – {reason}", "#e94560")
        except Exception as e:
            log.exception("Processing failed")
            self.root.after(0, self._show_status, f"Error: {e}", "#e94560")
        finally:
            self.root.after(0, self._set_buttons_enabled, True)

    # =================================================================
    #  Register dialog
    # =================================================================

    def _show_register_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("Register New Employee")
        dlg.configure(bg="#1a1a2e")
        dlg.resizable(False, False)
        dlg.grab_set()

        FT = ("Segoe UI", 11)

        fields = {}
        for i, (key, label, show_char) in enumerate([
            ("pin",    "Admin PIN:", "*"),
            ("emp_id", "Employee ID:", None),
            ("name",   "Full Name:", None),
            ("age",    "Age:", None),
            ("job",    "Job Title:", None),
            ("dept",   "Department:", None),
        ]):
            tk.Label(dlg, text=label, font=FT, bg="#1a1a2e", fg="#ccc",
                     anchor="w").grid(row=i, column=0, padx=12, pady=5, sticky="w")
            entry = tk.Entry(dlg, font=FT, width=28, bg="#16213e", fg="#fff",
                             insertbackground="#fff",
                             show=show_char if show_char else "")
            entry.grid(row=i, column=1, padx=12, pady=5)
            fields[key] = entry

        overwrite_var = tk.BooleanVar()
        tk.Checkbutton(dlg, text="Overwrite if exists", variable=overwrite_var,
                       bg="#1a1a2e", fg="#ccc", selectcolor="#333",
                       font=("Segoe UI", 10)).grid(row=6, column=0,
                                                    columnspan=2, pady=4)

        def on_submit():
            # Validate
            vals = {k: e.get().strip() for k, e in fields.items()}
            for k, v in vals.items():
                if not v:
                    messagebox.showwarning("Missing field",
                                           f"Please fill in all fields.",
                                           parent=dlg)
                    return
            if not self.system._check_admin(vals["pin"]):
                messagebox.showerror("Wrong PIN",
                                     "Invalid Admin PIN (default: 12345 or IRIS_ADMIN_PIN).",
                                     parent=dlg)
                return
            self._register_data = {
                "pin": vals["pin"],
                "emp_id": vals["emp_id"],
                "name": vals["name"],
                "age": vals["age"],
                "job": vals["job"],
                "dept": vals["dept"],
                "overwrite": overwrite_var.get(),
            }
            dlg.destroy()
            self._start_collecting("register")

        tk.Button(dlg, text="📷  Start Capture", font=("Segoe UI", 12, "bold"),
                  bg="#6a1b9a", fg="#fff", activebackground="#8e24aa",
                  cursor="hand2", command=on_submit
                  ).grid(row=7, column=0, columnspan=2, pady=12, padx=12,
                         sticky="ew")

        # Center on parent
        dlg.transient(self.root)
        self.root.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - 400) // 2
        y = self.root.winfo_y() + 100
        dlg.geometry(f"+{x}+{y}")

    # =================================================================
    #  Attendance table
    # =================================================================

    def _update_attendance_table(self):
        for item in self.att_tree.get_children():
            self.att_tree.delete(item)
        rows = self.attendance.get_today_log()
        for emp_id, name, cin, cout, status in rows:
            # Shorten timestamps for table display
            cin_short = cin[11:16] if cin else ""
            cout_short = cout[11:16] if cout else "—"
            tag = "in" if status == "IN" else "out"
            self.att_tree.insert("", "end",
                                 values=(emp_id, name, cin_short, cout_short, status),
                                 tags=(tag,))
        self.att_tree.tag_configure("in", foreground="#4caf50")
        self.att_tree.tag_configure("out", foreground="#aaa")

    # =================================================================
    #  Run / cleanup
    # =================================================================

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        if self.cam is not None:
            self.cam.release()
        try:
            self.eye_det.close()
        except Exception:
            pass
        try:
            self.system.close()
        except Exception:
            pass
        try:
            self.attendance.conn.close()
        except Exception:
            pass
        self.root.destroy()


# =====================================================================
#  Entry point
# =====================================================================

def main():
    ap = argparse.ArgumentParser(description="IRISGATE GUI")
    ap.add_argument("--model", default="iris_model.pt",
                    help="Path to trained model checkpoint")
    ap.add_argument("--db", default="company.db",
                    help="Employee database path")
    ap.add_argument("--key", default="secret.key",
                    help="Encryption key file")
    ap.add_argument("--camera", type=str, default="0",
                    help="Camera device ID (0, 1, ...) or mobile stream URL")
    ap.add_argument("--serial", type=str, default=None,
                    help="Serial port for door control")
    args = ap.parse_args()

    app = IrisGateGUI(
        model_path=args.model,
        db_path=args.db,
        key_path=args.key,
        cam_id=args.camera,
        serial_port=args.serial,
    )
    app.run()


if __name__ == "__main__":
    main()
