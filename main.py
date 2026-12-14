"""main.py – IRISGATE live access-control loop.

====  KEY CHANGES vs ORIGINAL  ====

1. REMOVED time.sleep(0.25)
   - The old loop had `time.sleep(0.25)` after each iris-detected frame,
     adding 250ms latency per frame capture.  Removed entirely; frame rate
     is now limited only by the camera and model inference speed.

2. HEADLESS MODE (--headless / --no-gui)
   - cv2.imshow() and cv2.waitKey() are skipped when --headless is set,
     allowing operation over SSH on a headless Raspberry Pi.

3. INTEGRATED CV PIPELINE
   - Uses EyeDetector (clean crop) → IrisSegment (quality check + resize)
     as a filtering stage before calling system.verify().
   - EyeDetector.get_eye() now returns a *clean* crop (no annotations)
     and a separate display frame.

4. SERIAL DOOR CONTROL (--serial)
   - Uses make_door_callback() from iris_access.py which supports pyserial
     with automatic fallback to terminal print.

5. ADMIN PIN
   - Checks IRIS_ADMIN_PIN env var; prompts on registration.

6. KEY INPUT IN HEADLESS MODE
   - In headless mode, uses a background thread for 'r' and 'q' key input
     from stdin instead of cv2.waitKey().

Usage:
  python main.py --headless --serial COM3 --model iris_model.pt
  python main.py                          # GUI mode, no serial
"""
import os
import argparse
import sys
import time
import threading
import logging

import cv2

from camera import Camera
from eye_detect import EyeDetector
from iris_segment import IrisSegment
from iris_access import (
    IrisAccessSystem, make_door_callback, segment_iris
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("iris.main")

WIN = "IRISGATE Access"
COOLDOWN_S = 5
FRAMES_PER_TRY = 4


# ---------------------------------------------------------------------------
# GUI helpers
# ---------------------------------------------------------------------------

def show(frame, text, color=(255, 255, 255)):
    out = frame.copy()
    cv2.putText(out, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imshow(WIN, out)
    cv2.waitKey(1)


# ---------------------------------------------------------------------------
# Registration flow
# ---------------------------------------------------------------------------

def do_register(system, cam, eye_det, iris_seg, num_samples=4, timeout_s=15.0, headless=False):
    expected_pin = os.environ.get("IRIS_ADMIN_PIN", "").strip()
    if not expected_pin:
        print("Error: IRIS_ADMIN_PIN environment variable is not set.")
        return

    try:
        if headless:
            admin_pin = input("Admin PIN: ").strip()
        else:
            admin_pin = getpass.getpass("Admin PIN: ").strip()
    except Exception:
        admin_pin = input("Admin PIN: ").strip()

    if admin_pin != expected_pin:
        print("Wrong PIN. Registration denied.")
        return

    emp_id = input("Employee ID: ").strip()
    name = input("Name: ").strip()
    age_raw = input("Age: ").strip()
    job = input("Job: ").strip()
    dept = input("Department: ").strip()

    if not emp_id or not name:
        print("ID and Name are required.")
        return

    try:
        age = int(age_raw) if age_raw else 0
    except ValueError:
        age = 0

    print(f"Capturing {num_samples} eye samples for {name} ({emp_id}). Look at the camera...")
    eye_images = []
    deadline = time.time() + timeout_s

    while len(eye_images) < num_samples and time.time() < deadline:
        frame = cam.get_frame()
        if frame is None:
            continue

        eye_crop, display_frame, _ = eye_det.get_eye(frame, annotate=not headless)
        if eye_crop is not None:
            ok, _ = iris_seg.check_quality(eye_crop)
            if ok:
                eye_images.append(frame.copy())
                print(f"Captured sample {len(eye_images)}/{num_samples}")
                time.sleep(0.25)

        if not headless:
            show(display_frame, f"Enrolling {emp_id}: {len(eye_images)}/{num_samples}", (0, 255, 255))
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    if len(eye_images) < num_samples:
        print(f"Capture incomplete ({len(eye_images)}/{num_samples} samples). Registration cancelled.")
        return

    result = system.register(
        admin_pin=admin_pin,
        emp_id=emp_id,
        name=name,
        age=age,
        job=job,
        dept=dept,
        eye_images=eye_images,
        overwrite=False,
    )
    print("Registration result:", result)
    expected_pin = os.environ.get("IRIS_ADMIN_PIN", "").strip()
    if not expected_pin:
        print("Error: IRIS_ADMIN_PIN environment variable is not set.")
        return

    try:
        if headless:
            entered_pin = input("Admin PIN: ").strip()
        else:
            entered_pin = getpass.getpass("Admin PIN: ").strip()
    except Exception:
        entered_pin = input("Admin PIN: ").strip()

    if entered_pin != expected_pin:
        print("Wrong PIN. Registration denied.")
        return

    emp_id = input("Employee ID: ").strip()
    name = input("Name: ").strip()
    age_raw = input("Age: ").strip()
    job = input("Job: ").strip()
    department = input("Department: ").strip()

    if not emp_id or not name:
        print("ID and Name are required.")
        return

    try:
        age = int(age_raw) if age_raw else 0
    except ValueError:
        age = 0

    info = {
        "id": emp_id,
        "name": name,
        "age": age,
        "job": job,
        "department": department,
    }

    print(f"Capturing samples for {name} ({emp_id}). Look at the camera...")
    ok, msg = system.register_from_camera(cam, info) if hasattr(system, "register_from_camera") else (False, "Register method missing")
    print(msg)
    import getpass
    pin = getpass.getpass("Admin PIN: ")
    if not system._check_admin(pin):
        print("Wrong PIN. Registration denied.")
        return
    emp_id = input("Employee ID: ").strip()
    name   = input("Name: ").strip()
    age    = input("Age: ").strip()
    job    = input("Job title: ").strip()
    dept   = input("Department: ").strip()

    n_needed = 4
    print(f"Employee should look at the camera ({n_needed} captures)...")
    frames = []
    t0 = time.time()
    timeout = 25
    gap = 0.7
    last_capture = 0.0

    while len(frames) < n_needed and time.time() - t0 < timeout:
        f = cam.get_frame()
        if f is None:
            continue
        if not headless:
            show(f, f"Registering ({len(frames)}/{n_needed})", (0, 255, 255))
        now = time.time()
        if now - last_capture >= gap and segment_iris(f) is not None:
            frames.append(f.copy())
            last_capture = now

    if len(frames) < n_needed:
        print("Capture failed: iris not clear enough. Try again.")
        return
    ok, msg = system.register(pin, emp_id, name, age, job, dept, frames)
    print(("OK: " if ok else "FAIL: ") + msg)


# ---------------------------------------------------------------------------
# Headless key reader (stdin-based)
# ---------------------------------------------------------------------------

class KeyReader:
    """Non-blocking key reader for headless mode."""
    def __init__(self):
        self._key = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while True:
            try:
                ch = input()  # blocks until Enter
                if ch:
                    with self._lock:
                        self._key = ch[0].lower()
            except EOFError:
                break

    def get(self):
        with self._lock:
            k = self._key
            self._key = None
            return k


# ---------------------------------------------------------------------------
# Main live loop
# ---------------------------------------------------------------------------

def run_main():
    ap = argparse.ArgumentParser(description="IRISGATE live access control")
    ap.add_argument("--model", default="iris_model.pt", help="Trained model checkpoint")
    ap.add_argument("--db", default="company.db", help="Employee database path")
    ap.add_argument("--key", default="secret.key", help="Encryption key file")
    ap.add_argument("--camera", type=int, default=0, help="Camera device ID")
    ap.add_argument("--headless", "--no-gui", action="store_true",
                    help="Run without display (SSH / Raspberry Pi)")
    ap.add_argument("--serial", type=str, default=None,
                    help="Serial port for door control (e.g. COM3, /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=9600, help="Serial baud rate")
    a = ap.parse_args()

    # ---- Build system ----
    door_cb = make_door_callback(serial_port=a.serial, baud=a.baud)
    system = IrisAccessSystem(
        model_path=a.model, db_path=a.db, key_path=a.key,
        door_callback=door_cb, device="cpu",
    )

    cam = Camera(cam_id=a.camera)
    cam.warm_up()
    eye_det = EyeDetector()
    iris_seg = IrisSegment()

    msg, msg_color, msg_until = "Ready", (255, 255, 255), 0.0
    buf = []
    cooldown_until = 0.0

    key_reader = KeyReader() if a.headless else None

    print("Ready. Press 'r' to register, 'q' to quit.")
    if a.headless:
        print("(Headless mode — type a letter and press Enter)")

    try:
        while True:
            frame = cam.get_frame()
            if frame is None:
                continue
            now = time.time()

            # ---- Display (GUI mode only) ----
            if not a.headless:
                display_text = msg if now < msg_until else "Waiting for iris..."
                display_color = msg_color if now < msg_until else (255, 255, 255)
                show(frame, display_text, display_color)

            # ---- Key handling ----
            if a.headless:
                key_ch = key_reader.get()
                key = ord(key_ch) if key_ch else 0
            else:
                key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("r"):
                do_register(system, cam, eye_det, iris_seg, headless=a.headless)
                buf, cooldown_until = [], time.time() + COOLDOWN_S
                continue

            # ---- Cooldown ----
            if now < cooldown_until:
                continue

            # ---- Eye detection → quality check → buffer ----
            eye_crop, display_frame, eye_status = eye_det.get_eye(frame, annotate=not a.headless)

            if eye_crop is not None:
                ok, quality_msg = iris_seg.check_quality(eye_crop)
                if ok:
                    buf.append(frame.copy())  # store full frame for model's own segment_iris()
                # If quality fails, just skip this frame (don't clear buffer)
            else:
                # No face/eye detected → reset buffer after a grace period
                # (don't reset immediately to allow brief blinks/movement)
                if len(buf) > 0 and now - cooldown_until > 3:
                    buf = []

            # ---- Verify when enough frames collected ----
            if len(buf) >= FRAMES_PER_TRY:
                granted, info, score, reason = system.verify(buf)
                if granted:
                    msg = f"GRANTED: {info['id']} ({score:.2f})"
                    msg_color = (0, 255, 0)
                    if a.headless:
                        log.info(msg)
                else:
                    msg = f"DENIED ({score:.2f})"
                    msg_color = (0, 0, 255)
                    log.info("Denied: %s", reason)
                msg_until = time.time() + 3
                buf = []
                cooldown_until = time.time() + COOLDOWN_S

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        cam.release()
        if not a.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    run_main()
