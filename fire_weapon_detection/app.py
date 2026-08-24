import cv2
import argparse
from .detect import run_detection


def main():
    parser = argparse.ArgumentParser(description='App wrapper for live detection')
    parser.add_argument('--source', type=str, default='0', help='Webcam index (0) or video/file path')
    parser.add_argument('--weights', type=str, default='runs/fire_weapon_detect/weights/best.pt')
    parser.add_argument('--out', type=str, default=None, help='Output folder or video path')
    parser.add_argument('--min-hits', type=int, default=3, help='Minimum consecutive frames to confirm detection')
    args = parser.parse_args()

    run_detection(args.source, args.weights, out=args.out, min_hits=args.min_hits)


if __name__ == '__main__':
    main()
