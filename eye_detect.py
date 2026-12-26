"""eye_detect.py – Iris-aware eye detection for IRISGATE.

Fixes & design:
- Uses MediaPipe FaceMesh landmarks (468..472) when available.
- When MediaPipe is unavailable (e.g. Python 3.14), uses a **strict anatomical
  right-eye ROI** inside the largest detected face (left side of camera image,
  upper-middle band) so it NEVER jumps between left/right eyes or nostrils/mouth.
- Inside the eye ROI, locates the actual iris/pupil center via HoughCircles
  with a glare-removed darkest-pupil fallback, and crops tightly around the
  iris (matching the 128x128 close-up training distribution).
- Always copies `eye_crop` BEFORE drawing overlays on `display`.
"""

import cv2
import numpy as np

try:
    import mediapipe as mp
    _HAS_MP_SOLUTIONS = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    mp = None
    _HAS_MP_SOLUTIONS = False


def _find_iris_circle(eye_roi):
    """Detect or estimate the iris circle inside an eye ROI.

    1. Tries HoughCircles in the central region of `eye_roi`.
    2. Fallback: removes bright corneal glints via morphological closing,
       finds the darkest smooth center (pupil) inside the central eye box,
       and estimates iris radius from eye width.

    Returns (cx, cy, r) in `eye_roi`-local coordinates, or None.
    """
    if eye_roi is None or eye_roi.size == 0:
        return None
    gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY) if eye_roi.ndim == 3 else eye_roi
    h, w = gray.shape
    m = min(h, w)
    if m < 24:
        return None

    # Central search bounds (exclude eyebrow at top and cheek at bottom)
    x_min, x_max = int(w * 0.18), int(w * 0.82)
    y_min, y_max = int(h * 0.22), int(h * 0.78)

    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=m,
        param1=70, param2=22,
        minRadius=max(6, int(m * 0.14)),
        maxRadius=max(10, int(m * 0.42)),
    )
    if circles is not None:
        cx, cy, r = circles[0][0]
        if x_min <= cx <= x_max and y_min <= cy <= y_max:
            return int(cx), int(cy), int(r)

    # Glare-removed darkest-pupil fallback inside central band
    central = gray[y_min:y_max, x_min:x_max]
    if central.size == 0:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # Erode bright corneal reflections / close small highlights
    no_glare = cv2.morphologyEx(central, cv2.MORPH_OPEN, kernel)
    smooth = cv2.GaussianBlur(no_glare, (9, 9), 0)
    _, _, min_loc, _ = cv2.minMaxLoc(smooth)
    cx = x_min + int(min_loc[0])
    cy = y_min + int(min_loc[1])
    # Anatomically, iris radius is ~22-25% of a Haar eye bounding box width
    r = max(8, int(w * 0.24))
    return cx, cy, r


class EyeDetector:
    def __init__(self, min_detection_confidence=0.5):
        self.use_mp = _HAS_MP_SOLUTIONS
        if self.use_mp:
            mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
            )
            self.face_cascade = None
            self.eye_cascade = None
            self.eye_glasses_cascade = None
        else:
            self.face_mesh = None
            hdir = cv2.data.haarcascades
            self.face_cascade = cv2.CascadeClassifier(
                hdir + "haarcascade_frontalface_default.xml"
            )
            self.eye_cascade = cv2.CascadeClassifier(
                hdir + "haarcascade_righteye_2splits.xml"
            )
            self.eye_glasses_cascade = cv2.CascadeClassifier(
                hdir + "haarcascade_eye_tree_eyeglasses.xml"
            )

    @staticmethod
    def _draw_iris_overlay(display, abs_cx, abs_cy, r):
        cv2.circle(display, (abs_cx, abs_cy), r, (255, 255, 0), 2)
        cv2.circle(display, (abs_cx, abs_cy), 3, (0, 0, 255), -1)
        cv2.putText(display, "IRIS", (abs_cx - 18, max(15, abs_cy - r - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    def get_eye(self, frame, annotate=True):
        """Return (eye_crop, display_frame, status).

        * eye_crop      – clean BGR crop tightly centered on the right iris.
        * display_frame – frame with iris circle drawn if annotate=True.
        * status        – descriptive string.
        """
        if frame is None or frame.size == 0:
            return None, frame, "No frame"

        h, w, _ = frame.shape
        display = frame.copy()

        if self.use_mp:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)
            if not results.multi_face_landmarks:
                return None, display, "No face"

            landmarks = results.multi_face_landmarks[0].landmark
            right_iris = landmarks[468]
            rx, ry = int(right_iris.x * w), int(right_iris.y * h)

            rim_pts = [landmarks[i] for i in (469, 470, 471, 472)]
            radii = [np.hypot(p.x * w - rx, p.y * h - ry) for p in rim_pts]
            iris_r = max(10, int(max(radii))) if radii else 20
            pad = max(28, min(80, int(iris_r * 1.25)))

            x1, y1 = max(0, rx - pad), max(0, ry - pad)
            x2, y2 = min(w, rx + pad), min(h, ry + pad)
            eye_crop = frame[y1:y2, x1:x2].copy()

            if eye_crop.size == 0:
                return None, display, "Empty crop"

            if annotate:
                self._draw_iris_overlay(display, rx, ry, iris_r)

            return eye_crop, display, "OK (MediaPipe)"

        # ---- Haar cascade fallback (right eye only, iris-centered) ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_face = max(80, min(h, w) // 5)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_face, min_face)
        )
        if len(faces) == 0:
            return None, display, "No face"

        # Pick the largest (closest) face
        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        if annotate:
            cv2.rectangle(display, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 1)

        # Strict anatomical right-eye search band (left half of face box, upper half)
        bx1 = fx + int(fw * 0.08)
        bx2 = fx + int(fw * 0.52)
        by1 = fy + int(fh * 0.18)
        by2 = fy + int(fh * 0.52)
        eye_band = gray[by1:by2, bx1:bx2]
        if eye_band.size == 0:
            return None, display, "No eye detected"

        min_eye = max(22, int(fw * 0.14))
        eyes = self.eye_cascade.detectMultiScale(
            eye_band, scaleFactor=1.1, minNeighbors=5, minSize=(min_eye, min_eye)
        )
        if len(eyes) == 0:
            eyes = self.eye_glasses_cascade.detectMultiScale(
                eye_band, scaleFactor=1.1, minNeighbors=5, minSize=(min_eye, min_eye)
            )
        if len(eyes) == 0:
            return None, display, "No eye detected"

        # Pick largest detection inside the right-eye band
        ex, ey, ew, eh = max(eyes, key=lambda b: b[2] * b[3])
        gx1, gy1 = bx1 + ex, by1 + ey
        gx2, gy2 = min(w, gx1 + ew), min(h, gy1 + eh)
        eye_roi = frame[gy1:gy2, gx1:gx2]

        iris = _find_iris_circle(eye_roi)
        if iris is None:
            return None, display, "No iris detected"

        cx, cy, iris_r = iris
        abs_cx = gx1 + cx
        abs_cy = gy1 + cy

        # Crop tightly around the iris center (matching close-up training images)
        pad = max(24, int(iris_r * 1.25))
        cx1, cy1 = max(0, abs_cx - pad), max(0, abs_cy - pad)
        cx2, cy2 = min(w, abs_cx + pad), min(h, abs_cy + pad)
        eye_crop = frame[cy1:cy2, cx1:cx2].copy()

        if eye_crop.size == 0 or min(eye_crop.shape[:2]) < 24:
            return None, display, "Empty crop"

        if annotate:
            cv2.rectangle(display, (gx1, gy1), (gx2, gy2), (100, 180, 100), 1)
            self._draw_iris_overlay(display, abs_cx, abs_cy, iris_r)

        return eye_crop, display, "OK (Iris-Haar)"

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
