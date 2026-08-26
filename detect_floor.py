"""
CLI entry point for elevator button detection and target floor localization.
Matches the exact schema specified in the assignment PDF.

Usage:
    python detect_floor.py --image path/to/image.jpg --floor 27
"""

import argparse
import json
import cv2
from ultralytics import YOLO
from src.detector import detect_buttons
from src.ocr import ButtonOCR
from src.floor_selector import select_floor


def main():
    parser = argparse.ArgumentParser(description="Elevator button target floor recognition")
    parser.add_argument("--image", type=str, required=True, help="Path to input elevator panel image")
    parser.add_argument("--floor", "--target-floor", dest="target_floor", type=str, required=True, help="Target floor number/label")
    parser.add_argument("--weights", type=str, default="models/best.pt", help="Path to trained YOLOv8n weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--ocr-min-conf", type=float, default=0.20, help="OCR minimum confidence threshold")
    parser.add_argument("--verbose", action="store_true", help="Print per-button detection and OCR details")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    model = YOLO(args.weights)
    ocr = ButtonOCR(min_confidence=args.ocr_min_conf)

    detections = detect_buttons(model, image, conf=args.conf)

    for i, det in enumerate(detections, 1):
        crop = image[det["y1"]:det["y2"], det["x1"]:det["x2"]]
        det["text"], det["ocr_confidence"] = ocr.read(crop)
        if args.verbose:
            print(f"Button {i} -> bbox {det['bbox']} -> confidence {det['confidence']:.2f} -> OCR: '{det['text']}'")

    selected = select_floor(detections, args.target_floor)

    # Format output according to assignment specification
    target_display = int(args.target_floor) if args.target_floor.isdigit() else args.target_floor
    
    result = {
        "target_floor": target_display,
        "button": selected
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
