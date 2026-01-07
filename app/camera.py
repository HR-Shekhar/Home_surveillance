import cv2
import time
from .state import latest_frame, frame_lock

CAMERA_URL = "http://192.168.29.68:4747/video"

def camera_loop():
    global latest_frame

    cap = cv2.VideoCapture(CAMERA_URL)
    if not cap.isOpened():
        print("ERROR: Camera not opened")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        with frame_lock:
            latest_frame = frame

        time.sleep(0.01)
