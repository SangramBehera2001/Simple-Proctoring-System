
---

````markdown
# Simple Proctoring System

This project is a **basic webcam-based proctoring tool** implemented in Python.  
It monitors a test-taker in real time, detects suspicious behaviors, and logs them into a CSV file.

---

## ✨ Features
- **Webcam access** (via OpenCV).
- **Face detection** in real-time:
  - Detects if a face is present.
  - Detects if **multiple faces** appear (possible cheating).
  - Detects **absence** (no face for configurable seconds).
- **Logs events with timestamps** into `proctor_log.csv`.
- **Stops automatically** after a fixed duration (default: 2 minutes).
- **Optional webcam preview** with bounding boxes drawn.

---

## ⚙️ Requirements
- Python 3.8+
- Install dependencies:
  ```bash
  pip install opencv-python numpy
````

---

## 🚀 How to Run

### Default run (2 minutes, show webcam, absence threshold 5s)

```bash
python proctor.py
```

### Custom duration, absence threshold, and hide webcam

```bash
python proctor.py --duration 60 --display 0 --absence-threshold 3
```

### Force Haar Cascade instead of DNN (fallback mode)

```bash
python proctor.py --use-haar
```

### Write this README file to disk

```bash
python proctor.py --write-readme
```

---

## 📂 Output

* **CSV log file**: `proctor_log.csv`
  Columns: `timestamp, event, details`

### Example log snippet

```
[2025-09-11 12:00:01] monitor_started duration=120s stability_frames=3 confirm_frames=2
[2025-09-11 12:00:05] face_present single_face_detected
[2025-09-11 12:00:20] absence_started absent_for=5s
[2025-09-11 12:00:28] absence_cleared faces=1
[2025-09-11 12:00:29] multiple_faces count=2
[2025-09-11 12:02:01] monitor_stopped actual_elapsed=120s configured_duration=120s
```

Events logged include:

* `monitor_started` – system begins monitoring
* `face_present` – at least one face detected
* `multiple_faces` – more than one face detected
* `absence_started` – no face detected for threshold seconds
* `absence_cleared` – face reappeared after absence
* `monitor_stopped` – monitoring ended (timeout or manual quit)

---

## 🧠 How It Works

* **OpenCV DNN (Res10 SSD)** face detector (default):
  More robust to lighting/pose, fewer false detections than Haar.
* **Optional Haar Cascade fallback**: older, faster but less reliable.
* **Centroid tracking + Non-Maximum Suppression (NMS)** ensures stable face counts and avoids double-detections.
* **Stability frames & confirm frames**: reduce false positives by requiring consistent detection across frames.
* **Absence detection**: logs absence only if no face for *N* continuous seconds (default 5s).

---

## ⚠️ Limitations

* Works best under **normal lighting** with frontal/semi-frontal faces.
* May still mis-detect in very **low-light or cluttered backgrounds**.
* Haar Cascade mode is less robust (more false alarms).
* This is a **demo**: a production proctoring system would add:

  * Liveness detection (anti-photo/spoofing)
  * Gaze/head pose tracking
  * Encrypted & secure logging
  * Stronger models (YOLO, RetinaFace, etc.)

---

## 👨‍💻 Author Notes

This project demonstrates a **basic proctoring pipeline**:
capturing webcam → detecting faces → logging suspicious events → stopping after set duration.

It is designed as a **simple assignment** for learning, not as a production tool.

```

