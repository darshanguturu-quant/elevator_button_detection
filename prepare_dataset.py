"""
Prepare the Roboflow Elevator Computer Vision Dataset for one-class
YOLOv8 button detection.

Expected input:
    raw_dataset/
        train/images
        train/labels
        valid/images
        valid/labels
        test/images
        test/labels
        data.yaml

The source dataset currently listed on Roboflow contains 400 images and
18 classes. This script keeps classes that represent elevator buttons
and converts them to a single "button" class. Non-button classes are
discarded.

Because dataset exports can change class names, inspect raw_dataset/data.yaml
before running and adjust BUTTON_CLASS_NAMES if needed.
"""

from pathlib import Path
import argparse
import shutil
import yaml


# Classes visible in the public dataset listing that represent buttons.
# Add/remove names after checking the exact data.yaml from the downloaded
# dataset.
BUTTON_CLASS_NAMES = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12",
    "B", "G", "Elevator-Buttons",
}


def read_names(data_yaml: Path):
    data = yaml.safe_load(data_yaml.read_text())
    names = data["names"]
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def convert_split(raw_root: Path, split: str, out_root: Path, names):
    src_split = raw_root / ("valid" if split == "val" else split)
    img_src = src_split / "images"
    label_src = src_split / "labels"

    img_dst = out_root / "images" / split
    label_dst = out_root / "labels" / split
    img_dst.mkdir(parents=True, exist_ok=True)
    label_dst.mkdir(parents=True, exist_ok=True)

    for image_path in img_src.glob("*"):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue

        label_path = label_src / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue

        out_lines = []
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            class_name = names.get(class_id, "")
            if class_name in BUTTON_CLASS_NAMES:
                # One-class detector: all button-like classes become class 0.
                out_lines.append("0 " + " ".join(parts[1:]))

        if not out_lines:
            continue

        shutil.copy2(image_path, img_dst / image_path.name)
        (label_dst / label_path.name).write_text("\n".join(out_lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="Downloaded Roboflow dataset directory")
    parser.add_argument("--out", default="data/elevator_buttons")
    args = parser.parse_args()

    raw_root = Path(args.raw)
    out_root = Path(args.out)

    data_yaml = raw_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing {data_yaml}")

    names = read_names(data_yaml)
    print("Source classes:")
    for idx, name in names.items():
        print(f"  {idx}: {name}")

    for split in ("train", "val", "test"):
        convert_split(raw_root, split, out_root, names)

    print(f"\nPrepared dataset at: {out_root}")
    print("Update data/elevator_buttons.yaml only if your export paths differ.")


if __name__ == "__main__":
    main()
