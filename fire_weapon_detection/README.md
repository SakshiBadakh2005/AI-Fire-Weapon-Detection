# Fire and Weapon Detection

This project uses YOLOv8 to detect two classes:

- fire
- weapon

What's changed in this branch

- Configurable training: use `yolov8s.pt` by default for better accuracy. Training script accepts CLI args for model, epochs, imgsz, batch size, augment, and patience.
- Unified detection script to support image/video/webcam, per-class confidence thresholds, temporal smoothing/tracking to reduce false positives, and JSON output of detections.
- Lightweight IoU-based tracker implemented in `postprocess.py` (no extra heavy deps) to require detections to persist N frames before being considered confirmed.
- `app.py` now acts as a simple wrapper for live detection with minimal flags.

Quick start

1) Install dependencies (prefer a virtualenv):

```bash
cd fire_weapon_detection
python -m venv .venv
# Activate the venv (Windows example)
.venv\Scripts\activate
pip install -r requirements.txt
# ultralytics may install torch automatically; if not, install torch compatible with your CUDA
```

2) Prepare dataset

Create a dataset in the `data` folder with this structure:

```text
data/
  train/
    images/
    labels/
  val/
    images/
    labels/
```

Each label file should be in YOLO format:

```text
0 0.50 0.50 0.20 0.20
1 0.30 0.30 0.15 0.15
```

Class mapping:

- 0 = fire
- 1 = weapon

3) Train the model

Use the provided training script (defaults to yolov8s):

```bash
python train.py --model yolov8s.pt --data data.yaml --epochs 150 --imgsz 1280 --batch 8 --augment
```

4) Run detection

On an image:

```bash
python detect.py --source path/to/image.jpg --weights runs/fire_weapon_detect_v2/weights/best.pt --out outputs
```

On a video or webcam:

```bash
python detect.py --source 0 --weights runs/fire_weapon_detect_v2/weights/best.pt --min-hits 3 --out output.mp4
```

Notes and recommendations

- If you have limited GPU memory, reduce `--imgsz` to 640 and/or use `yolov8n.pt` or `yolov8s.pt` with smaller batch sizes.
- To further improve weapon precision, consider a two-stage approach: run a small classifier on cropped detections to verify weapons.
- Add diverse training images, many negative examples, and use augmentations (mosaic, mixup, color jitter) to reduce false positives.

