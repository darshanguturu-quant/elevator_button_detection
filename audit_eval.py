"""
Rigorous evaluation audit script.
Computes:
1. Detection metrics & validation settings
2. Isolated OCR accuracy (Oracle GT crops) vs. Pipeline OCR accuracy (YOLO detected crops)
3. True End-to-End accuracy (IoU >= 0.50 with ground truth target bbox)
4. Exact Failure Attribution Breakdown (Detection Failure, OCR Failure, Selection Failure)
"""

import os
import glob
import json
import cv2
import yaml
import numpy as np
from ultralytics import YOLO
from src.detector import detect_buttons
from src.ocr import ButtonOCR
from src.floor_selector import select_floor


def compute_iou(boxA, boxB):
    # box: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


def run_audit(raw_dataset_dir=r"C:\Users\sreej\Downloads\Elevator.v1i.yolov7pytorch"):
    data_yaml = os.path.join(raw_dataset_dir, "data.yaml")
    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, list):
        class_map = {i: str(v) for i, v in enumerate(names)}
    else:
        class_map = {int(k): str(v) for k, v in names.items()}

    floor_classes = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "B", "G"}

    model = YOLO("models/best.pt")
    ocr = ButtonOCR()

    test_img_dir = os.path.join(raw_dataset_dir, "test", "images")
    test_lbl_dir = os.path.join(raw_dataset_dir, "test", "labels")
    label_files = glob.glob(os.path.join(test_lbl_dir, "*.txt"))

    # Tracking counters
    total_gt_buttons = 0
    gt_crops_correct_ocr = 0

    e2e_total_queries = 0
    e2e_correct_iou50 = 0

    failure_detection_miss = 0    # Button not detected (no detection with IoU >= 0.5)
    failure_ocr_misread = 0       # Button detected (IoU >= 0.5), but OCR output wrong
    failure_selection_logic = 0   # Button detected and OCR correct, but floor selector failed
    failure_false_positive = 0    # Wrong button selected

    for lbl_path in sorted(label_files):
        stem = os.path.splitext(os.path.basename(lbl_path))[0]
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

        gt_buttons = []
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

            # 1. Oracle OCR (Ground Truth Crop)
            crop_gt = img[y1:y2, x1:x2]
            pred_gt_ocr, conf_gt_ocr = ocr.read(crop_gt)
            is_gt_ocr_correct = (pred_gt_ocr == cls_name.upper())

            total_gt_buttons += 1
            if is_gt_ocr_correct:
                gt_crops_correct_ocr += 1

            gt_buttons.append({
                "label": cls_name.upper(),
                "bbox": [x1, y1, x2, y2],
                "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                "gt_ocr_pred": pred_gt_ocr,
                "gt_ocr_correct": is_gt_ocr_correct
            })

        # 2. Pipeline Run (YOLO Detections -> Crop -> OCR -> Floor Selector)
        detections = detect_buttons(model, img, conf=0.25)
        for det in detections:
            crop_det = img[det["y1"]:det["y2"], det["x1"]:det["x2"]]
            det["text"], det["ocr_confidence"] = ocr.read(crop_det)

        # 3. Evaluate End-to-End for each target floor query
        for gt in gt_buttons:
            e2e_total_queries += 1
            target_floor = gt["label"]

            # Match with YOLO detections
            matching_dets = []
            for det in detections:
                iou = compute_iou(det["bbox"], gt["bbox"])
                if iou >= 0.50:
                    matching_dets.append((det, iou))

            best_det_match = max(matching_dets, key=lambda x: x[1])[0] if matching_dets else None

            # Run floor selector
            selected = select_floor(detections, target_floor)

            if selected is not None:
                selected_iou = compute_iou(selected["bbox"], gt["bbox"])
                if selected_iou >= 0.50:
                    e2e_correct_iou50 += 1
                else:
                    # Selected something else (false positive candidate)
                    failure_false_positive += 1
            else:
                # Target floor was not selected / returned null
                if best_det_match is None:
                    failure_detection_miss += 1
                elif best_det_match.get("text", "") != target_floor:
                    failure_ocr_misread += 1
                else:
                    failure_selection_logic += 1

    print("===============================================================")
    print("AUDIT EVALUATION SUMMARY")
    print("===============================================================")
    print(f"Total Test Images:                   {len(label_files)}")
    print(f"Total Evaluated Ground-Truth Buttons:{total_gt_buttons}")
    print("---------------------------------------------------------------")
    print("1. ISOLATED OCR (Oracle GT Crops):")
    print(f"   - Correctly Recognized:           {gt_crops_correct_ocr} / {total_gt_buttons}")
    print(f"   - Oracle OCR Accuracy:            {(gt_crops_correct_ocr / total_gt_buttons * 100):.2f}%")
    print("---------------------------------------------------------------")
    print("2. TRUE END-TO-END PIPELINE (YOLO Detection -> OCR -> Floor Selector):")
    print(f"   - Total Queries:                  {e2e_total_queries}")
    print(f"   - Correct (IoU >= 0.50 with GT):  {e2e_correct_iou50}")
    print(f"   - End-to-End Accuracy:            {(e2e_correct_iou50 / e2e_total_queries * 100):.2f}%")
    print("---------------------------------------------------------------")
    print("3. FAILURE ATTRIBUTION BREAKDOWN (Total Failures = {}):".format(e2e_total_queries - e2e_correct_iou50))
    print(f"   - (a) Detection Failure (Missed): {failure_detection_miss} ({(failure_detection_miss / (e2e_total_queries - e2e_correct_iou50) * 100):.2f}%)")
    print(f"   - (b) OCR Misread (Detected box): {failure_ocr_misread} ({(failure_ocr_misread / (e2e_total_queries - e2e_correct_iou50) * 100):.2f}%)")
    print(f"   - (c) Floor Selection Logic:      {failure_selection_logic} ({(failure_selection_logic / (e2e_total_queries - e2e_correct_iou50) * 100):.2f}%)")
    print(f"   - (d) False Positive Misalignment:{failure_false_positive} ({(failure_false_positive / (e2e_total_queries - e2e_correct_iou50) * 100):.2f}%)")
    print("===============================================================")


if __name__ == "__main__":
    run_audit()
