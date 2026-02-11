import cv2
import time

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

FACE_MISSING_LIMIT = 5

face_missing_start = None


def detect_faces(frame):
    global face_missing_start

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    alert_message = None

    if len(faces) == 0:
        if face_missing_start is None:
            face_missing_start = time.time()
        elif time.time() - face_missing_start > FACE_MISSING_LIMIT:
            alert_message = "Face Not Detected"
    else:
        face_missing_start = None

    return faces, alert_message
