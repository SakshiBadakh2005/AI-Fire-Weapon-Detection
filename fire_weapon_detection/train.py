from ultralytics import YOLO
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 model for fire & weapon detection")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Backbone model to use (yolov8n.pt|yolov8s.pt|yolov8m.pt)")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", type=str, default="runs")
    parser.add_argument("--name", type=str, default="fire_weapon_detect_v2")
    parser.add_argument("--augment", action="store_true", help="Enable augmentation (mosaic/mixup)")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    args = parser.parse_args()

    print("Loading model:", args.model)
    model = YOLO(args.model)

    print("Starting training with the following parameters:")
    print(vars(args))

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        pretrained=True,
        augment=args.augment,
        patience=args.patience,
    )

    print("Training finished. Running validation...")
    model.val()


if __name__ == "__main__":
    main()
