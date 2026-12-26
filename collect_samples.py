"""
collect_samples.py - grab real camera samples so we can calibrate properly.

Usage:
    python collect_samples.py --name mohamed --count 15
    python collect_samples.py --name friend1 --count 15
    ...one person at a time (5+ different people is ideal)

Each run saves:
    samples/<name>/crop_XX.png   the 224x224 crop that actually reaches the model
    samples/<name>/raw_XX.png    the full camera frame

Send me the samples folder afterwards: if the crops do not look like the
training images, that is the real bug and no threshold will fix it.
"""
import argparse
import os
import time

import cv2

from camera import Camera
from eye_detect import EyeDetector
from iris_segment import IrisSegment

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="person id, e.g. mohamed")
ap.add_argument("--count", type=int, default=15)
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--out", default="samples")
ap.add_argument("--gap", type=float, default=0.7, help="seconds between captures")
a = ap.parse_args()

outdir = os.path.join(a.out, a.name)
os.makedirs(outdir, exist_ok=True)

cam = Camera(a.cam)
cam.warm_up(15)
det = EyeDetector()
seg = IrisSegment()

saved = 0
print(f"Collecting {a.count} samples for '{a.name}'. Look at the camera, then move slightly between captures.")
print("Press Ctrl+C to stop early.")

try:
    while saved < a.count:
        frame = cam.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        eye, _, _ = det.get_eye(frame, annotate=False)
        if eye is None:
            continue
        ok, reason = seg.check_quality(eye)
        if not ok:
            print("  skipped:", reason)
            time.sleep(0.2)
            continue
        crop = seg.process(eye)
        if crop is None:
            continue
        saved += 1
        cv2.imwrite(os.path.join(outdir, f"crop_{saved:02d}.png"), crop)
        cv2.imwrite(os.path.join(outdir, f"raw_{saved:02d}.png"), frame)
        clarity_pct, _, _ = seg.clarity_score(eye)
        print(f"  saved {saved}/{a.count}  clarity={clarity_pct}%")
        time.sleep(a.gap)
finally:
    cam.release()
    det.close()

print(f"\nDone: {saved} samples in {outdir}")
print("Now do the same for 3-4 other people, then run: python calibrate.py --samples samples")
