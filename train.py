"""
Train a YOLOv8n elevator-button detector.

The model is initialized from YOLOv8n pretrained weights and fine-tuned
on the prepared elevator-button dataset. This satisfies the requirement
that the primary detector is YOLOv8n and is trained/fine-tuned for this task.
"""

from pathlib import Path
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/elevator_buttons.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="0, 1, cpu, or leave unset")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="elevator_button_yolov8n")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")

    train_args = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=args.project,
        name=args.name,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        patience=20,
        cos_lr=True,
        degrees=5.0,
        translate=0.05,
        scale=0.20,
        shear=2.0,
        perspective=0.0005,
        fliplr=0.0,          # text is not horizontally symmetric
        mosaic=1.0,
        close_mosaic=10,
        cache=False,
        verbose=True,
    )

    if args.device:
        train_args["device"] = args.device

    results = model.train(**train_args)

    print("\nTraining finished.")
    print(f"Best weights: {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
