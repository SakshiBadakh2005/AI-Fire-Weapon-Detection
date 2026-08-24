import cv2

from ultralytics import YOLO


MODEL_PATH = "runs/fire_weapon_detect/weights/best.pt"
FALLBACK_MODEL = "yolov8n.pt"


def main():
    model_path = MODEL_PATH
    try:
        model = YOLO(model_path)
    except Exception:
        print(f"Model not found at {MODEL_PATH}. Falling back to pretrained YOLOv8 weights.")
        model = YOLO(FALLBACK_MODEL)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check that a camera is connected.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read frame from webcam.")
            break

        results = model(frame, conf=0.25, verbose=False)
        annotated = results[0].plot()

        cv2.imshow("Fire and Weapon Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
