"""
Script to investigate and reconcile:
1. Runtime Detection Recall at conf=0.25 vs validation recall at conf=0.001
2. Exact crop-by-crop comparison between Oracle GT crops and YOLO detected crops
"""

import os
import glob
import cv2
import yaml
import numpy as np
from ultralytics import YOLO
from src.detector import detect_buttons
from src.ocr import ButtonOCR
from src.floor_selector import select_floor


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


def main(raw_dataset_dir=r"C:\Users\sreej\Downloads\Elevator.v1i.yolov7pytorch"):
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

    total_gt = 0
    gt_detected_iou50 = 0
    gt_detected_any_iou = 0
    gt_completely_missed = 0

    oracle_correct_list = []
    pipeline_correct_list = []
    
    oracle_only_correct = []
    pipeline_only_correct = []
    both_correct = []
    both_incorrect = []

    missed_gt_details = []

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

            crop_gt = img[y1:y2, x1:x2]
            pred_gt_ocr, conf_gt_ocr = ocr.read(crop_gt)
            is_gt_correct = (pred_gt_ocr == cls_name.upper())

            gt_buttons.append({
                "stem": stem,
                "label": cls_name.upper(),
                "bbox": [x1, y1, x2, y2],
                "gt_ocr": pred_gt_ocr,
                "gt_correct": is_gt_correct,
                "gt_w": x2 - x1,
                "gt_h": y2 - y1
            })

        # Run YOLO detection at inference threshold (conf=0.25)
        detections = detect_buttons(model, img, conf=0.25)
        for det in detections:
            crop_det = img[det["y1"]:det["y2"], det["x1"]:det["x2"]]
            det["text"], det["ocr_confidence"] = ocr.read(crop_det)

        for gt in gt_buttons:
            total_gt += 1
            if gt["gt_correct"]:
                oracle_correct_list.append(gt)

            # Check IoU with all detections
            ious = [(d, compute_iou(d["bbox"], gt["bbox"])) for d in detections]
            matching_50 = [m for m in ious if m[1] >= 0.50]
            matching_any = [m for m in ious if m[1] > 0.10]

            best_det = max(matching_50, key=lambda x: x[1])[0] if matching_50 else None

            if best_det is not None:
                gt_detected_iou50 += 1
                det_ocr_correct = (best_det.get("text", "") == gt["label"])
                gt["det_bbox"] = best_det["bbox"]
                gt["det_ocr"] = best_det.get("text", "")
                gt["det_correct"] = det_ocr_correct
                gt["det_w"] = best_det["bbox"][2] - best_det["bbox"][0]
                gt["det_h"] = best_det["bbox"][3] - best_det["bbox"][1]

                if det_ocr_correct:
                    pipeline_correct_list.append(gt)

                if gt["gt_correct"] and det_ocr_correct:
                    both_correct.append(gt)
                elif gt["gt_correct"] and not det_ocr_correct:
                    oracle_only_correct.append(gt)
                elif not gt["gt_correct"] and det_ocr_correct:
                    pipeline_only_correct.append(gt)
                else:
                    both_incorrect.append(gt)
            else:
                gt_completely_missed += 1
                missed_gt_details.append(gt)

    print("=================================================================")
    print("DETECTION RECONCILIATION")
    print("=================================================================")
    print(f"Total Ground-Truth Buttons:           {total_gt}")
    print(f"GT Buttons Detected with IoU >= 0.50: {gt_detected_iou50}")
    print(f"GT Buttons Missed (IoU < 0.50):       {gt_completely_missed}")
    print(f"Runtime Detection Recall (conf=0.25): {(gt_detected_iou50 / total_gt * 100):.2f}% ({gt_detected_iou50}/{total_gt})")
    print(f"Validation Recall (conf=0.001):       96.20% (228/237)")
    print("-----------------------------------------------------------------")
    print("Missed Buttons Breakdown (Total = {}):".format(len(missed_gt_details)))
    for m in missed_gt_details:
        print(f"  - [{m['stem']}] Floor: {m['label']}, GT BBox: {m['bbox']}, Oracle OCR: '{m['gt_ocr']}' (Correct={m['gt_correct']})")
    
    print("\n=================================================================")
    print("OCR DISCREPANCY RECONCILIATION")
    print("=================================================================")
    print(f"Oracle OCR Correct (GT crops):       {len(oracle_correct_list)} / {total_gt} ({(len(oracle_correct_list)/total_gt*100):.2f}%)")
    print(f"Pipeline OCR Correct (Detected box): {len(pipeline_correct_list)} / {gt_detected_iou50} ({(len(pipeline_correct_list)/gt_detected_iou50*100):.2f}%)")
    print(f"Both Oracle & Pipeline Correct:      {len(both_correct)}")
    print(f"Oracle Correct ONLY:                 {len(oracle_only_correct)}")
    print(f"Pipeline Correct ONLY:               {len(pipeline_only_correct)}")
    print(f"Both Incorrect:                      {len(both_incorrect)}")
    print("-----------------------------------------------------------------")
    print("Crops where Pipeline Succeeded but Oracle Failed:")
    for p in pipeline_only_correct[:10]:
        print(f"  - [{p['stem']}] Floor {p['label']}: GT crop gave '{p['gt_ocr']}' (size {p['gt_w']}x{p['gt_h']}) | YOLO crop gave '{p['det_ocr']}' (size {p['det_w']}x{p['det_h']})")


if __name__ == "__main__":
    main()
