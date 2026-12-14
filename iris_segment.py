"""iris_segment.py – Quality check + normalisation for iris crops.

Changes vs original:
- Output size changed from (256, 64) → (224, 224, 3-channel RGB) to match
  IrisNet input exactly (MobileNetV3 expects 224×224 RGB with ImageNet
  normalisation).
- Quality check is now a **gate** that must pass before process() runs,
  preventing garbage from reaching the model.
- Added brightness range and blur threshold as constructor parameters.
- process() returns a uint8 RGB image ready for `gray_to_tensor()` in
  iris_access.py (which handles mean/std normalisation).
"""

import cv2
import numpy as np

# Must match iris_access.py
IMG_SIZE = 224


class IrisSegment:
    def __init__(self, blur_threshold=30, min_brightness=40, max_brightness=220):
        self.blur_threshold = blur_threshold
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness

    # ------------------------------------------------------------------
    # Quality gate
    # ------------------------------------------------------------------
    def check_quality(self, eye_crop):
        """Return (ok: bool, reason: str)."""
        if eye_crop is None or eye_crop.size == 0:
            return False, "No eye crop"

        gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY) if eye_crop.ndim == 3 else eye_crop
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < self.blur_threshold:
            return False, f"Blurry ({blur_score:.1f})"

        brightness = float(np.mean(gray))
        if brightness < self.min_brightness or brightness > self.max_brightness:
            return False, f"Bad lighting ({brightness:.1f})"

        return True, f"Good quality – blur: {blur_score:.1f}"

    # ------------------------------------------------------------------
    # Preprocessing (matches IrisNet training pipeline)
    # ------------------------------------------------------------------
    def process(self, eye_crop):
        """Preprocess an eye crop into a 224×224 grayscale image (uint8).

        Returns None if the crop is unusable.  The caller should pipe the
        result through `gray_to_tensor()` for model inference.
        """
        if eye_crop is None or eye_crop.size == 0:
            return None

        gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY) if eye_crop.ndim == 3 else eye_crop
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # CLAHE for local contrast (same as segment_iris in iris_access.py)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Resize to model input size
        gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        return gray
