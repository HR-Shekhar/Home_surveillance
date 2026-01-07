import cv2
from ultralytics import YOLO
import threading
import time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse

app = FastAPI()

# ---- Camera config ----
CAMERA_URL = "http://192.168.29.68:4747/video"  # replace PHONE_IP
model = YOLO("yolov8n.pt")
FRAME_SKIP = 6  # run YOLO every 6 frames
frame_count = 0
last_detections = []


latest_frame = None
lock = threading.Lock()
yolo_frame = None
yolo_lock = threading.Lock()

def camera_loop():
    global latest_frame, yolo_frame

    cap = cv2.VideoCapture(CAMERA_URL)

    if not cap.isOpened():
        print("ERROR: Cannot open camera stream")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # update frame for YOLO thread
        with yolo_lock:
            yolo_frame = frame.copy()

        # draw detections (from YOLO thread)
        for box, label in last_detections:
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

        ret, jpeg = cv2.imencode(".jpg", frame)
        if ret:
            with lock:
                latest_frame = jpeg.tobytes()

        time.sleep(0.01)

def yolo_loop():
    global last_detections
    frame_id = 0

    while True:
        with yolo_lock:
            if yolo_frame is None:
                continue
            frame = yolo_frame.copy()

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            time.sleep(0.01)
            continue

        # downscale before YOLO
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, int(320 * h / w)))

        results = model(small, imgsz=320, conf=0.4, verbose=False)

        detections = []
        if results[0].boxes:
            for box, cls in zip(
                results[0].boxes.xyxy.cpu().numpy(),
                results[0].boxes.cls.cpu().numpy()
            ):
                # scale boxes back
                x1, y1, x2, y2 = box
                scale_x = w / 320
                scale_y = h / small.shape[0]

                box_scaled = (
                    int(x1 * scale_x),
                    int(y1 * scale_y),
                    int(x2 * scale_x),
                    int(y2 * scale_y)
                )
                label = model.names[int(cls)]
                detections.append((box_scaled, label))

        last_detections = detections
        time.sleep(0.01)


threading.Thread(target=camera_loop, daemon=True).start()
threading.Thread(target=yolo_loop, daemon=True).start()


def frame_generator():
    while True:
        with lock:
            if latest_frame is None:
                continue
            frame = latest_frame

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.03)

@app.get("/")
def index():
    html = """
    <html>
        <head>
            <title>Home Surveillance</title>
        </head>
        <body>
            <h2>Live Camera Feed</h2>
            <img src="/video" width="640">
        </body>
    </html>
    """
    return HTMLResponse(html)

@app.get("/video")
def video():
    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
