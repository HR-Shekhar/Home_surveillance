import threading

# Raw frame from camera
latest_frame = None
frame_lock = threading.Lock()

# JPEG-encoded frame for streaming
latest_jpeg = None
jpeg_lock = threading.Lock()

# YOLO detections
latest_detections = []
detections_lock = threading.Lock()
