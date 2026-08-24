# Fire and Weapon Detection

This project uses YOLOv8 to detect two classes:

- fire
- weapon

## Setup

```bash
cd fire_weapon_detection
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Prepare dataset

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

## Train the model

```bash
python train.py
```

The trained weights will be saved in:

```text
runs/fire_weapon_detect/weights/best.pt
```

## Run detection on an image

```bash
python detect.py --source your_image.jpg
```

## Run webcam detection

```bash
python app.py
```

## Notes

- This is a custom object-detection pipeline based on YOLOv8.
- For best results, train on a large annotated dataset with real fire and weapon images.
- You can replace `yolov8n.pt` with a larger model like `yolov8s.pt` or `yolov8m.pt` for better accuracy.
