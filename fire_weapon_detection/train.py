from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        project="runs",
        name="fire_weapon_detect",
        pretrained=True,
        patience=10,
    )
    model.val()


if __name__ == "__main__":
    main()
