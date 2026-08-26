import re
from typing import Tuple

import cv2
import numpy as np
import easyocr


ALLOWED_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-"


class ButtonOCR:
    """
    OCR that operates only on the detected button crop.

    EasyOCR is used because it is lightweight, supports digits/letters,
    and does not require an external Tesseract installation.
    """

    def __init__(self, languages=None, min_confidence=0.20, gpu=False):
        self.languages = languages or ["en"]
        self.min_confidence = min_confidence
        self.reader = easyocr.Reader(self.languages, gpu=gpu, verbose=False)

    @staticmethod
    def _preprocess(crop: np.ndarray) -> np.ndarray:
        if crop is None or crop.size == 0:
            return crop

        h, w = crop.shape[:2]
        scale = max(2.0, 120.0 / max(1, min(h, w)))
        scale = min(scale, 5.0)
        up = cv2.resize(crop, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # Adaptive threshold helps with dark/light button surfaces.
        bw = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 7
        )
        return bw

    @staticmethod
    def _clean(text: str) -> str:
        text = text.upper().strip()
        text = re.sub(r"[^0-9A-Z\-]", "", text)

        # Common OCR confusions in elevator labels.
        replacements = {
            "O": "0",
            "I": "1",
            "L": "1",
        }
        # Only apply these substitutions when the token looks numeric.
        if text and all(c.isdigit() or c in "OIL" for c in text):
            text = "".join(replacements.get(c, c) for c in text)

        return text

    def read(self, crop: np.ndarray) -> Tuple[str, float]:
        if crop is None or crop.size == 0:
            return "", 0.0

        candidates = []
        variants = [crop, self._preprocess(crop)]

        for image in variants:
            results = self.reader.readtext(
                image,
                detail=1,
                paragraph=False,
                allowlist=ALLOWED_CHARS,
                text_threshold=0.35,
                low_text=0.20,
                link_threshold=0.20,
            )
            for _, text, confidence in results:
                cleaned = self._clean(text)
                if cleaned:
                    candidates.append((cleaned, float(confidence)))

        if not candidates:
            return "", 0.0

        candidates.sort(key=lambda x: x[1], reverse=True)
        text, confidence = candidates[0]

        if confidence < self.min_confidence:
            return "", confidence

        return text, round(confidence, 4)
