"""
Comprehensive evaluation script for:
1. OCR accuracy on test button crops
2. End-to-end floor recognition accuracy on test panel images
"""

import os
import glob
import csv
import cv2
import yaml
from ultralytics import YOLO
from src.detector import detect_buttons
from src.ocr import ButtonOCR
from src.floor_selector import select_floor


def run_evaluation(raw_dataset_dir=r"C:\Users\sreej\Downloads\Elevator.v1i.yolov7pytorch"):
    # 1. Read class names
    data_yaml = os.path.join(raw_dataset_dir, "data.yaml")
    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, list):
        class_map = {i: str(v) for i, v in enumerate(names)}
    else:
        class_map = {int(k): str(v) for k, v in names.items()}

    ocr = ButtonOCR()
    model = YOLO("models/best.pt")

    test_img_dir = os.path.join(raw_dataset_dir, "test", "images")
    test_lbl_dir = os.path.join(raw_dataset_dir, "test", "labels")

    label_files = glob.glob(os.path.join(test_lbl_dir, "*.txt"))
    
    # ---------------- OCR Evaluation ----------------
    ocr_total = 0
    ocr_correct = 0
    ocr_rows = []

    # ---------------- End-to-End Evaluation ----------------
    e2e_total = 0
    e2e_correct = 0

    floor_classes = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "B", "G"}

    for lbl_path in label_files:
        stem = os.path.splitext(os.path.basename(lbl_path))[0]
        # find matching image
        img_candidates = glob.glob(os.path.join(test_img_dir, f"{stem}.*"))
        if not img_candidates:
            continue
        img_path = img_candidates[0]
        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        ground_truth_buttons = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cls_name = class_map.get(cls_id, "")
            if cls_name not in floor_classes:
                continue

            cx, cy, bw, bh = [float(x) for x in parts[1:]]
            x1 = max(0, int((cx - bw / 2) * w))
            y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w, int((cx + bw / 2) * w))
            y2 = min(h, int((cy + bh / 2) * h))

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # OCR eval
            pred_text, conf = ocr.read(crop)
            is_correct = (pred_text == cls_name.upper())
            ocr_total += 1
            if is_correct:
                ocr_correct += 1

            ground_truth_buttons.append({
                "target_floor": cls_name,
                "bbox": [x1, y1, x2, y2],
                "center": [(x1 + x2) // 2, (y1 + y2) // 2]
            })

        # End-to-End eval on this panel
        detections = detect_buttons(model, img, conf=0.25)
        for det in detections:
            crop = img[det["y1"]:det["y2"], det["x1"]:det["x2"]]
            det["text"], det["ocr_confidence"] = ocr.read(crop)

        for gt in ground_truth_buttons:
            e2e_total += 1
            selected = select_floor(detections, gt["target_floor"])
            if selected is not None:
                # Check center distance / overlap
                pred_c = selected["center"]
                gt_c = gt["center"]
                dist = ((pred_c[0] - gt_c[0])**2 + (pred_c[1] - gt_c[1])**2)**0.5
                # if distance is within tolerance (e.g., 35px)
                if dist <= 40:
                    e2e_correct += 1

    print("\n--- OCR Benchmark Results ---")
    print(f"Number of buttons evaluated: {ocr_total}")
    print(f"Correctly recognized:       {ocr_correct}")
    print(f"Incorrectly recognized:     {ocr_total - ocr_correct}")
    print(f"OCR accuracy:               {(ocr_correct / ocr_total * 100):.2f}%" if ocr_total else "0.00%")

    print("\n--- End-to-End Pipeline Results ---")
    print(f"Total test cases:            {e2e_total}")
    print(f"Correct floor identification:{e2e_correct}")
    print(f"End-to-end Accuracy:        {(e2e_correct / e2e_total * 100):.2f}%" if e2e_total else "0.00%")


if __name__ == "__main__":
    run_evaluation()
