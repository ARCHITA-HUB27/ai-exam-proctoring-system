# 🧠 ProctorAI – AI-Based Exam Monitoring System

This is a real-time AI-powered exam monitoring system built using Python, OpenCV, MediaPipe, and YOLOv8.

The system detects suspicious activities during online exams and logs violations with timestamps.

---

## 🚀 Features

- Face Detection
- Face Absence Detection (time-based alert)
- Multiple Face Detection
- Gaze / Looking Away Detection
- Mobile Phone Detection (YOLOv8)
- Automatic Logging of Violations
- Real-time Webcam Monitoring

---

## 🛠 Technologies Used

- Python
- OpenCV
- MediaPipe
- YOLOv8 (Ultralytics)
- NumPy

---

## 📂 Project Structure

ai-exam-proctoring-system/
│
├── main.py  
├── logs.txt  
├── requirements.txt  
├── README.md  
└── detection/  
    ├── face_detection.py  
    ├── gaze_detection.py  
    └── phone_detection.py  

---

## ⚙️ How To Run The Project

1. Create virtual environment:

2. Activate environment:

3. Install dependencies:

4. Run the project:

---

## 🧠 How It Works

- OpenCV detects faces.
- MediaPipe tracks eye movement.
- YOLOv8 detects mobile phones.
- If suspicious activity is detected, an alert appears.
- All violations are saved in `logs.txt`.

---

## 👩‍💻 Developed By

Archita Sen  
B.Tech CSE Student  
