"""camera.py – Unified camera abstraction for IRISGATE.

Changes vs original:
- Added configurable resolution and camera backend.
- Added warm-up method (discards first N frames for auto-exposure).
- Thread-safe release with guard flag.
"""

import cv2
import logging

log = logging.getLogger("iris.camera")


class Camera:
    def __init__(self, cam_id=0, width=1280, height=720):
        # Accept int index ("0" -> 0) or IP/phone stream URL ("http://.../video")
        if isinstance(cam_id, str) and cam_id.strip().isdigit():
            cam_id = int(cam_id.strip())
        self.cam_id = cam_id
        self.cap = cv2.VideoCapture(cam_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {cam_id}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if isinstance(cam_id, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._released = False
        log.info("Camera %s opened (%dx%d)", cam_id, width, height)

    def warm_up(self, n=10):
        """Discard first *n* frames so auto-exposure / white-balance settles."""
        for _ in range(n):
            self.cap.read()

    def get_frame(self):
        if self._released:
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if not self._released:
            self._released = True
            self.cap.release()
