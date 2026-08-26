"""
Run the complete elevator pipeline:
YOLOv8n button detection -> button crop -> OCR -> floor selection.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.detector import detect_buttons
from src.ocr import ButtonOCR
from src.floor_selector import select_floor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--target-floor", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ocr-min-conf", type=float, default=0.20)
    parser.add_argument("--output", default="examples/result.jpg")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    model = YOLO(args.weights)
    ocr = ButtonOCR(min_confidence=args.ocr_min_conf)

    start = time.perf_counter()
    detections = detect_buttons(model, image, conf=args.conf)
    detector_ms = (time.perf_counter() - start) * 1000

    for i, det in enumerate(detections, 1):
        crop = image[det["y1"]:det["y2"], det["x1"]:det["x2"]]
        det["text"], det["ocr_confidence"] = ocr.read(crop)
        print(f"Button {i} -> bbox {det['bbox']} -> confidence {det['confidence']:.2f} -> OCR: '{det['text']}'")

    selected = select_floor(detections, args.target_floor)

    annotated = image.copy()
    for det in detections:
        color = (0, 255, 0) if selected is det else (255, 180, 0)
        cv2.rectangle(
            annotated,
            (det["x1"], det["y1"]),
            (det["x2"], det["y2"]),
            color,
            2,
        )
        label = f'{det["text"] or "?"} {det["confidence"]:.2f}'
        cv2.putText(
            annotated, label,
            (det["x1"], max(20, det["y1"] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, annotated)

    result = {
        "target_floor": args.target_floor,
        "button": selected,
        "detector_latency_ms": round(detector_ms, 2),
        "num_detected_buttons": len(detections),
        "visualization": args.output,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
