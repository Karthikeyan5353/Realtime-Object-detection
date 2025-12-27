from ultralytics import YOLO
import cv2

# Load YOLOv5 (actually YOLOv8 package supports YOLOv5 weights too)
model = YOLO("yolov5s.pt")  # pretrained small model

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference
    results = model(frame)

    # Draw results on frame
    annotated_frame = results[0].plot()

    # Show video
    cv2.imshow("YOLOv5 Object Detection", annotated_frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
