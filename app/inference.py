import time
import cv2
from ultralytics import YOLO
from .state import (
    latest_frame, frame_lock,
    latest_detections, detections_lock
)

MODEL_SIZE = 320
FRAME_SKIP = 10

model = YOLO("yolov8n.pt")

def inference_loop():
    global latest_detections
    frame_id = 0

    while True:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            time.sleep(0.05)
            continue

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            time.sleep(0.01)
            continue

        h, w = frame.shape[:2]
        small = cv2.resize(frame, (MODEL_SIZE, int(MODEL_SIZE * h / w)))

        results = model(small, imgsz=MODEL_SIZE, conf=0.4, verbose=False)

        detections = []
        if results[0].boxes:
            for box, cls in zip(
                results[0].boxes.xyxy.cpu().numpy(),
                results[0].boxes.cls.cpu().numpy()
            ):
                x1, y1, x2, y2 = box
                sx = w / MODEL_SIZE
                sy = h / small.shape[0]

                detections.append((
                    (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)),
                    model.names[int(cls)]
                ))

        with detections_lock:
            latest_detections = detections

        time.sleep(0.01)
