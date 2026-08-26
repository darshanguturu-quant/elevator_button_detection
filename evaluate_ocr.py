"""
OCR evaluation.

Create a CSV with:
image, x1, y1, x2, y2, ground_truth

The boxes should correspond to button crops in the test set.
"""

import argparse
import csv
from pathlib import Path

import cv2

from src.ocr import ButtonOCR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--min-conf", type=float, default=0.20)
    args = parser.parse_args()

    ocr = ButtonOCR(min_confidence=args.min_conf)

    total = correct = 0
    rows = []

    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image = cv2.imread(row["image"])
            if image is None:
                continue

            x1, y1, x2, y2 = [int(row[k]) for k in ("x1", "y1", "x2", "y2")]
            crop = image[y1:y2, x1:x2]

            prediction, conf = ocr.read(crop)
            truth = row["ground_truth"].strip().upper()

            total += 1
            ok = prediction == truth
            correct += int(ok)

            rows.append({
                "image": row["image"],
                "ground_truth": truth,
                "prediction": prediction,
                "ocr_confidence": conf,
                "correct": ok,
            })

    accuracy = correct / total if total else 0.0

    print(f"Buttons evaluated:     {total}")
    print(f"Correctly recognized:  {correct}")
    print(f"Incorrectly recognized:{total - correct}")
    print(f"OCR accuracy:          {accuracy:.4f}")


if __name__ == "__main__":
    main()
