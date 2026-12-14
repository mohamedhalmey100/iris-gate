"""eye_detect.py – Iris-aware eye detection for IRISGATE.

Detects the eye region, then runs HoughCircles to find the actual iris
boundary and draws it on the display frame so the user sees the iris
circle – not just a generic marker around the eye.
"""

import cv2
import numpy as np

try:
    import mediapipe as mp
    _HAS_MP_SOLUTIONS = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    mp = None
    _HAS_MP_SOLUTIONS = False


def _find_iris_circle(eye_crop):
    """Detect the iris circle inside an eye crop using HoughCircles.

    Returns (cx, cy, r) in crop-local coordinates, or None.
    """
    if eye_crop is None or eye_crop.size == 0:
        return None
    gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY) if eye_crop.ndim == 3 else eye_crop
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    h, w = gray.shape
    m = min(h, w)
    if m < 20:
        return None
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=1.5, minDist=m,
        param1=80, param2=25,
        minRadius=int(m * 0.12),
        maxRadius=int(m * 0.5),
    )
    if circles is not None:
        cx, cy, r = circles[0][0]
        return int(cx), int(cy), int(r)
    return None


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
        else:
            self.face_mesh = None
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_eye.xml"
            )

    def _annotate_iris(self, display, eye_crop, crop_x1, crop_y1):
        """Detect the iris circle in *eye_crop* and draw it on *display*.

        The circle coordinates are translated from crop-local back to
        full-frame coordinates using (crop_x1, crop_y1).
        """
        iris = _find_iris_circle(eye_crop)
        if iris is None:
            return False

        cx, cy, r = iris
        # Map back to full-frame coordinates
        abs_cx = crop_x1 + cx
        abs_cy = crop_y1 + cy

        # Outer iris boundary – cyan ring
        cv2.circle(display, (abs_cx, abs_cy), r, (255, 255, 0), 2)
        # Inner pupil marker – red dot
        cv2.circle(display, (abs_cx, abs_cy), 3, (0, 0, 255), -1)
        # Label
        cv2.putText(display, "IRIS", (abs_cx - 18, abs_cy - r - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        return True

    def get_eye(self, frame, annotate=True):
        """Return (eye_crop, display_frame, status).

        * eye_crop     – clean BGR crop (never annotated).
        * display_frame – frame with iris circle drawn if annotate=True.
        * status       – descriptive string.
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

            x1, y1 = max(0, rx - 60), max(0, ry - 60)
            x2, y2 = min(w, rx + 60), min(h, ry + 60)
            eye_crop = frame[y1:y2, x1:x2].copy()

            if eye_crop.size == 0:
                return None, display, "Empty crop"

            if annotate:
                # Try to detect and draw the actual iris circle
                found = self._annotate_iris(display, eye_crop, x1, y1)
                if not found:
                    # Fallback: draw a small marker at the landmark point
                    cv2.circle(display, (rx, ry), 20, (0, 255, 0), 2)
                    cv2.circle(display, (rx, ry), 2, (0, 0, 255), 2)

            return eye_crop, display, "OK (MediaPipe)"

        # ---- Haar cascade fallback ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.2, 5)
        for (fx, fy, fw, fh) in faces:
            if annotate:
                cv2.rectangle(display, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
            roi_gray = gray[fy : fy + fh, fx : fx + fw]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 6)
            for (ex, ey, ew, eh) in eyes[:1]:
                gx1, gy1 = fx + ex, fy + ey
                gx2, gy2 = min(w, gx1 + ew), min(h, gy1 + eh)
                eye_crop = frame[gy1:gy2, gx1:gx2].copy()
                if eye_crop.size == 0:
                    continue
                if annotate:
                    # Detect and draw actual iris circle in the eye crop
                    found = self._annotate_iris(display, eye_crop, gx1, gy1)
                    if not found:
                        cv2.rectangle(display, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)
                return eye_crop, display, "OK (Haar fallback)"

        return None, display, "No eye detected"

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
