from typing import Any
import numpy as np


def detect_buttons(model: Any, image: np.ndarray, conf: float = 0.25):
    """
    Detect buttons with a YOLO model.

    Returns dictionaries using pixel coordinates:
    x1, y1, x2, y2, bbox, center, confidence
    """
    results = model.predict(source=image, conf=conf, verbose=False)

    detections = []
    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
            x1, y1, x2, y2 = xyxy
            h, w = image.shape[:2]

            x1 = max(0, min(x1, w - 1))
            x2 = max(x1 + 1, min(x2, w))
            y1 = max(0, min(y1, h - 1))
            y2 = max(y1 + 1, min(y2, h))

            confidence = float(box.conf[0].cpu().item())
            detections.append({
                "text": "",
                "bbox": [x1, y1, x2, y2],
                "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                "confidence": round(confidence, 4),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

    # Stable top-to-bottom, left-to-right order.
    detections.sort(key=lambda d: (d["center"][1], d["center"][0]))
    return detections
