"""
Script to inspect the 5 False Positive Misalignment cases and reconcile 89 vs 92.
"""

import os
import glob
import cv2
import yaml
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

    print("--- Detailed Per-Case Analysis ---")
    
    # We want to check:
    # 1. For each GT button, find best matching YOLO detection (best_det with max IoU)
    #    Is best_det OCR == GT label? (89 cases)
    # 2. When query = GT label is passed to select_floor(detections, query):
    #    Does select_floor return a box?
    #    If yes: what is the IoU of selected box with GT box?
    #    - If IoU >= 0.50 -> 87 cases
    #    - If IoU < 0.50 -> 5 cases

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

            gt_buttons.append({
                "label": cls_name.upper(),
                "bbox": [x1, y1, x2, y2],
            })

        detections = detect_buttons(model, img, conf=0.25)
        for det in detections:
            crop_det = img[det["y1"]:det["y2"], det["x1"]:det["x2"]]
            det["text"], det["ocr_confidence"] = ocr.read(crop_det)

        for gt in gt_buttons:
            target_floor = gt["label"]

            # Find matching YOLO detection for this GT button
            ious = [(d, compute_iou(d["bbox"], gt["bbox"])) for d in detections]
            matching_50 = [m for m in ious if m[1] >= 0.50]
            best_det = max(matching_50, key=lambda x: x[1])[0] if matching_50 else None

            best_det_correct = (best_det is not None and best_det.get("text", "") == target_floor)

            selected = select_floor(detections, target_floor)

            if selected is not None:
                selected_iou = compute_iou(selected["bbox"], gt["bbox"])
                if selected_iou < 0.50:
                    print(f"\n[MISALIGNMENT CASE] Image: {stem}, Target: {target_floor}")
                    print(f"  GT BBox: {gt['bbox']}")
                    print(f"  Selected BBox: {selected['bbox']}, Text: '{selected.get('text')}', Selected IoU: {selected_iou:.4f}")
                    print(f"  Was best_det for this GT button found? {best_det is not None}")
                    if best_det is not None:
                        print(f"  Best Det BBox: {best_det['bbox']}, Best Det Text: '{best_det.get('text')}', IoU: {compute_iou(best_det['bbox'], gt['bbox']):.4f}")
                        print(f"  Did best_det have correct OCR? {best_det_correct}")
                    # List all detections on this image with their text
                    print("  All detections on this image:")
                    for idx, d in enumerate(detections):
                        print(f"    Det {idx}: bbox={d['bbox']}, text='{d.get('text')}', conf={d['confidence']}, ocr_conf={d.get('ocr_confidence')}, iou_with_gt={compute_iou(d['bbox'], gt['bbox']):.4f}")


if __name__ == "__main__":
    main()
