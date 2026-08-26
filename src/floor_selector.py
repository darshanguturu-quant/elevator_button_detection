import re
from typing import Optional


def _normalize(value: str) -> str:
    return str(value).strip().upper().replace(" ", "")


def _numeric_floor(text: str):
    """
    Returns an integer for numeric floor labels.
    Non-numeric labels such as B1, G, P2 return None.
    """
    text = _normalize(text)
    if re.fullmatch(r"\d+", text):
        return int(text)
    return None


def select_floor(detections, target_floor: str) -> Optional[dict]:
    """
    Match the requested floor to OCR text.

    Exact textual match is preferred. Numeric matching is then used for
    inputs such as 27 vs "27". The returned object contains the requested
    output fields plus OCR confidence.
    """
    target = _normalize(target_floor)

    exact = [
        d for d in detections
        if _normalize(d.get("text", "")) == target
    ]
    if exact:
        best = max(exact, key=lambda d: d["confidence"])
        return _public_result(best)

    target_num = _numeric_floor(target)
    if target_num is not None:
        numeric = [
            d for d in detections
            if _numeric_floor(d.get("text", "")) == target_num
        ]
        if numeric:
            best = max(
                numeric,
                key=lambda d: (
                    d.get("ocr_confidence", 0.0),
                    d.get("confidence", 0.0),
                ),
            )
            return _public_result(best)

    return None


def _public_result(det: dict) -> dict:
    return {
        "text": det.get("text", ""),
        "bbox": det["bbox"],
        "center": det["center"],
        "confidence": det["confidence"],
        "ocr_confidence": det.get("ocr_confidence", 0.0),
    }
