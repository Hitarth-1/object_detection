# from ultralytics import YOLO
# import cv2

# # Load YOLO model
# model = YOLO("yolo11n.pt")

# # Open webcam
# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("Error: Could not open webcam.")
#     exit()

# while True:

#     # Capture frame
#     ret, frame = cap.read()

#     if not ret:
#         print("Error: Could not read frame.")
#         break

#     # Detect and track objects
#     results = model.track(
#         frame,
#         imgsz=320,
#         persist=True,
#         verbose=False
#     )

#     result = results[0]

#     # Process every detected object
#     for box in result.boxes:

#         class_id = int(box.cls[0])
#         confidence = float(box.conf[0])

#         x1, y1, x2, y2 = map(int, box.xyxy[0])

#         object_name = model.names[class_id]

#         # Get tracking ID
#         if box.id is not None:
#             track_id = int(box.id[0])
#             label = f"{object_name} ID:{track_id} {confidence:.2f}"
#         else:
#             label = f"{object_name} {confidence:.2f}"

#         # Draw bounding box
#         cv2.rectangle(
#             frame,
#             (x1, y1),
#             (x2, y2),
#             (0, 255, 0),
#             2
#         )

#         # Draw label
#         cv2.putText(
#             frame,
#             label,
#             (x1, max(y1 - 10, 20)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             (0, 255, 0),
#             2
#         )

#     # Show webcam
#     cv2.imshow("YOLO Object Detection & Tracking", frame)

#     # Press Q to quit
#     if cv2.waitKey(1) & 0xFF == ord("q"):
#         break

# # Release resources
# cap.release()
# cv2.destroyAllWindows()



from ultralytics import YOLO
import cv2

# ==================================
# 1. LOAD YOLO MODEL
# ==================================

model = YOLO("models/yolo11n.pt")

# ==================================
# 2. OPEN WEBCAM
# ==================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("YOLO Object Detection Started")
print("Press Q to quit")

# ==================================
# 3. REAL-TIME DETECTION
# ==================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Error: Cannot read webcam frame")
        break

    # Detect and track objects
    results = model.track(
        frame,
        imgsz=320,
        persist=True,
        verbose=False
    )

    result = results[0]

    # Draw detected objects
    for box in result.boxes:

        # Object information
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        object_name = model.names[class_id]

        # Bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Tracking ID
        if box.id is not None:
            track_id = int(box.id[0])
            label = f"{object_name} ID:{track_id} {confidence:.2f}"
        else:
            label = f"{object_name} {confidence:.2f}"

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Display label
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Show output
    cv2.imshow("YOLO Object Detection & Tracking", frame)

    # Exit using Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==================================
# 4. RELEASE RESOURCES
# ==================================

cap.release()
cv2.destroyAllWindows()

print("Detection stopped.")
