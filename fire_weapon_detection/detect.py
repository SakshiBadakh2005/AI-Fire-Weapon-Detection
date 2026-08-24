import argparse
from pathlib import Path

from ultralytics import YOLO


def run_detection(source: str, weights: str, conf: float = 0.25):
    model = YOLO(weights)
    results = model(source, conf=conf, save=True)

    for result in results:
        print(f"Detected objects in {result.path}: {result.names}")
        print(f"Boxes: {result.boxes}")

    print(f"Results saved to: {Path('runs/detect').resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fire and weapon detection.")
    parser.add_argument("--source", type=str, default="0", help="Image path, folder path, or webcam index")
    parser.add_argument("--weights", type=str, default="runs/fire_weapon_detect/weights/best.pt", help="Model checkpoint path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    run_detection(args.source, args.weights, args.conf)
