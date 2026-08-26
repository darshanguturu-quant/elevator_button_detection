"""
Download the elevator dataset from Roboflow Universe using your API key.

Usage:
    python download_dataset.py --api-key YOUR_API_KEY [--workspace yoloocr-nkrtb] [--project elevator-vcdce-ulxwv] [--version 1]
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Download dataset from Roboflow")
    parser.add_argument("--api-key", type=str, required=True, help="Roboflow Private API Key")
    parser.add_argument("--workspace", type=str, default="yoloocr-nkrtb", help="Roboflow workspace ID")
    parser.add_argument("--project", type=str, default="elevator-vcdce-ulxwv", help="Roboflow project ID")
    parser.add_argument("--version", type=int, default=1, help="Dataset version number")
    parser.add_argument("--raw-dir", type=str, default="raw_dataset", help="Output directory for raw download")
    parser.add_argument("--auto-prepare", action="store_true", default=True, help="Automatically run prepare_dataset.py")
    args = parser.parse_args()

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "roboflow"])
        from roboflow import Roboflow

    print(f"Connecting to Roboflow (workspace: {args.workspace}, project: {args.project}, v{args.version})...")
    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(args.workspace).project(args.project)
    version = project.version(args.version)

    raw_path = Path(args.raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading YOLOv8 dataset to {raw_path.resolve()}...")
    version.download("yolov8", location=str(raw_path))
    print("Download complete!")

    if args.auto_prepare:
        print("\nRunning prepare_dataset.py to convert into one-class format...")
        subprocess.check_call([
            sys.executable,
            "prepare_dataset.py",
            "--raw", str(raw_path),
            "--out", "data/elevator_buttons"
        ])
        print("\nAll set! Prepared dataset is ready in data/elevator_buttons/")
        print("You can now start training with:")
        print("    python train.py")


if __name__ == "__main__":
    main()
