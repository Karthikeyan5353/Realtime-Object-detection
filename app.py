from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
import numpy as np

app = Flask(__name__)

# Load YOLOv5 model
model = YOLO("yolov5s.pt")  # pretrained small model

# Initialize camera and detection state
camera = None
detection_on = True  # detection enabled by default

def generate_frames():
    global camera, detection_on
    while True:
        if camera is not None and camera.isOpened():
            success, frame = camera.read()
            if not success:
                break

            if detection_on:
                # Run YOLO detection
                results = model(frame)
                annotated_frame = results[0].plot()
            else:
                # Show raw camera frame
                annotated_frame = frame
        else:
            # Placeholder frame when camera not started
            annotated_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
    return "Camera Started"

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global camera
    if camera is not None:
        camera.release()
        camera = None
    return "Camera Stopped"

@app.route('/detection_on', methods=['POST'])
def detection_on_route():
    global detection_on
    detection_on = True
    return "Detection Enabled"

@app.route('/detection_off', methods=['POST'])
def detection_off_route():
    global detection_on
    detection_on = False
    return "Detection Disabled"

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
