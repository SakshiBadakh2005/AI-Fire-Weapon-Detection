import argparse
import os
from pathlib import Path
import cv2
import json

from ultralytics import YOLO
from .postprocess import SimpleTracker


def draw_detections(frame, detections, names):
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        cls = det['class_id']
        conf = det['conf']
        label = f"{names.get(cls,cls)} {conf:.2f}"
        color = (0, 0, 255) if names.get(cls, str(cls)) == 'weapon' else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def filter_by_class_threshold(boxes, names, conf_fire, conf_weapon, default_conf=0.25):
    filtered = []
    for b in boxes:
        cls = int(b.cls[0]) if hasattr(b, 'cls') else int(b.cls)
        conf = float(b.conf[0]) if hasattr(b, 'conf') else float(b.conf)
        xyxy = b.xyxy[0].tolist() if hasattr(b, 'xyxy') else b.xyxy
        name = names.get(cls, str(cls))
        threshold = default_conf
        if name == 'fire':
            threshold = conf_fire
        elif name == 'weapon':
            threshold = conf_weapon

        if conf >= threshold:
            filtered.append({'bbox': xyxy, 'class_id': cls, 'conf': conf})
    return filtered


def run_detection(source: str, weights: str, conf_fire: float = 0.25, conf_weapon: float = 0.25, iou: float = 0.45, min_hits: int = 3, out: str | None = None):
    model = YOLO(weights)

    # load names mapping
    names = {}
    try:
        names = model.model.names if hasattr(model, 'model') else model.names
    except Exception:
        # fallback
        names = {0: 'fire', 1: 'weapon'}

    tracker = SimpleTracker(iou_threshold=0.3, max_misses=5, min_hits=min_hits)

    # Prepare output
    out_writer = None
    save_json = []

    # Determine source type
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    elif os.path.isdir(source):
        # process all images in folder
        img_paths = sorted([os.path.join(source, f) for f in os.listdir(source) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        cap = None
    else:
        # file (image or video)
        if source.lower().endswith(('.jpg', '.jpeg', '.png')):
            cap = None
            img_paths = [source]
        else:
            cap = cv2.VideoCapture(source)

    def process_frame(frame, frame_idx=None):
        results = model(frame, conf=0.01, iou=iou, verbose=False)
        res = results[0]
        boxes = res.boxes
        filtered = []
        # ultralytics Boxes: boxes.cls, boxes.conf, boxes.xyxy
        if hasattr(boxes, 'data'):
            # newer ultralytics returns Boxes object
            for box in boxes:
                # box: tensor row
                # use object's attributes
                try:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()
                except Exception:
                    # fallback
                    continue
                name = names.get(cls, str(cls))
                threshold = conf_fire if name == 'fire' else (conf_weapon if name == 'weapon' else 0.25)
                if conf >= threshold:
                    filtered.append({'bbox': xyxy, 'class_id': cls, 'conf': conf})
        else:
            # older API
            filtered = filter_by_class_threshold(boxes, names, conf_fire, conf_weapon, default_conf=0.25)

        # update tracker
        tracks = tracker.update(filtered)
        # prepare overlay detections: those tracks that are confirmed (hits >= min_hits)
        confirmed = [t for t in tracks if t['hits'] >= tracker.min_hits]

        annotated = draw_detections(frame, confirmed, names)

        # collect JSON results
        if frame_idx is not None:
            frame_data = {'frame': frame_idx, 'detections': confirmed}
            save_json.append(frame_data)

        return annotated

    if 'cap' in locals() and cap is not None:
        fps = max(10, int(cap.get(cv2.CAP_PROP_FPS) or 20))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if out:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(out, fourcc, fps, (width, height))

        frame_idx = 0
        while True:
            success, frame = cap.read()
            if not success:
                break
            annotated = process_frame(frame, frame_idx)
            cv2.imshow('Detection', annotated)
            if out_writer:
                out_writer.write(annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_idx += 1

        cap.release()
        if out_writer:
            out_writer.release()
        cv2.destroyAllWindows()

    else:
        # Process images
        for idx, p in enumerate(img_paths):
            frame = cv2.imread(p)
            annotated = process_frame(frame, idx)
            out_path = None
            if out:
                os.makedirs(out, exist_ok=True)
                out_path = os.path.join(out, os.path.basename(p))
                cv2.imwrite(out_path, annotated)
            cv2.imshow('Detection', annotated)
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()

    # save results json if requested
    if out:
        try:
            json_path = os.path.join(out, 'detection_results.json') if os.path.isdir(out) else out + '.json'
            with open(json_path, 'w') as f:
                json.dump(save_json, f, indent=2)
            print(f"Saved detection json to {json_path}")
        except Exception as e:
            print("Failed to save JSON results:", e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run fire/weapon detection on image/video/webcam')
    parser.add_argument('--source', type=str, default='0', help='Image file, folder, video file, or webcam index (default 0)')
    parser.add_argument('--weights', type=str, default='runs/fire_weapon_detect/weights/best.pt', help='Path to weights')
    parser.add_argument('--conf-fire', type=float, default=0.25, help='Confidence threshold for fire class')
    parser.add_argument('--conf-weapon', type=float, default=0.25, help='Confidence threshold for weapon class')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS/IoU threshold')
    parser.add_argument('--min-hits', type=int, default=3, help='Minimum consecutive hits before confirming detection')
    parser.add_argument('--out', type=str, default=None, help='Output folder or video path to save annotated results')
    args = parser.parse_args()

    run_detection(args.source, args.weights, args.conf_fire, args.conf_weapon, args.iou, args.min_hits, args.out)
