"""
Evaluate YOLO detection metrics and benchmark detector latency.
"""

import argparse
import time
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--data", default="data/elevator_buttons.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--image", default=None,
                        help="Optional image used for latency benchmark")
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    model = YOLO(args.weights)

    val_args = dict(data=args.data, split=args.split, imgsz=args.imgsz, verbose=False)
    if args.device:
        val_args["device"] = args.device

    metrics = model.val(**val_args)
    print("\nDetection metrics")
    print(f"Precision:   {metrics.box.mp:.4f}")
    print(f"Recall:      {metrics.box.mr:.4f}")
    print(f"mAP@50:      {metrics.box.map50:.4f}")
    print(f"mAP@50:95:   {metrics.box.map:.4f}")

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise FileNotFoundError(args.image)

        for _ in range(5):
            model.predict(image, imgsz=args.imgsz, verbose=False)

        t0 = time.perf_counter()
        for _ in range(args.iterations):
            model.predict(image, imgsz=args.imgsz, verbose=False)
        elapsed = time.perf_counter() - t0

        latency_ms = elapsed / args.iterations * 1000
        fps = 1000.0 / latency_ms
        print("\nLatency benchmark")
        print(f"Latency: {latency_ms:.2f} ms/image")
        print(f"FPS:     {fps:.2f}")


if __name__ == "__main__":
    main()
