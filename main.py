
import cv2
import time
from datetime import datetime
import mediapipe
from ultralytics import YOLO

from detection.face_detection import detect_faces

# -------------------------
# YOLO Model
# -------------------------
model = YOLO("yolov8n.pt")

# -------------------------
# MediaPipe Face Mesh
# -------------------------
face_mesh = mediapipe.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# -------------------------
# Webcam
# -------------------------
cap = cv2.VideoCapture(0)

# -------------------------
# Parameters
# -------------------------
LOOKING_AWAY_LIMIT = 4
LOG_COOLDOWN = 5

looking_away_start = None
last_log_time = {}

# -------------------------
# Logging Function
# -------------------------
def log_violation(message):
    now = time.time()
    if now - last_log_time.get(message, 0) > LOG_COOLDOWN:
        with open("logs.txt", "a") as f:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"{ts} - {message}\n")
        last_log_time[message] = now


# -------------------------
# Main Loop
# -------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -------------------------
    # Face Detection (Module)
    # -------------------------
    faces, face_alert = detect_faces(frame)

    if face_alert:
        cv2.putText(
            frame,
            f"ALERT: {face_alert}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )
        log_violation(face_alert)

    # Multiple faces detection
    if len(faces) > 1:
        cv2.putText(
            frame,
            "ALERT: Multiple Faces Detected",
            (50, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )
        log_violation("Multiple Faces Detected")

    # -------------------------
    # Gaze Detection
    # -------------------------
    results_mesh = face_mesh.process(rgb)

    if results_mesh.multi_face_landmarks:
        landmarks = results_mesh.multi_face_landmarks[0]
        left_eye = landmarks.landmark[468]
        right_eye = landmarks.landmark[473]
        eye_x = (left_eye.x + right_eye.x) / 2

        if eye_x < 0.45 or eye_x > 0.55:
            if looking_away_start is None:
                looking_away_start = time.time()
            elif time.time() - looking_away_start > LOOKING_AWAY_LIMIT:
                cv2.putText(
                    frame,
                    "ALERT: Looking Away",
                    (50, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )
                log_violation("Looking Away")
        else:
            looking_away_start = None

    # -------------------------
    # YOLO Phone Detection
    # -------------------------
    results = model(frame)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label == "cell phone":
                cv2.putText(
                    frame,
                    "ALERT: Phone Detected",
                    (50, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )
                log_violation("Phone Detected")

    # Draw face rectangles
    for (x, y, fw, fh) in faces:
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)

    cv2.imshow("AI Exam Proctoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
