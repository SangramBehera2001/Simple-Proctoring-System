

````markdown
# Simple Proctoring System

## 📌 Overview
This is a simple proctoring system implemented in **Python** using **OpenCV**.  
It simulates basic online exam proctoring by monitoring a student’s face through the webcam.  

The script can:
- Detect whether a face is present.
- Detect if **multiple faces** appear (suspicious behavior).
- Detect if the student is **absent for a few seconds** (no face detected).
- Log all events with **timestamps** into a CSV file.
- Stop automatically after a fixed monitoring duration.
- Optionally display the webcam feed with bounding boxes and status text.

> ⚠️ This is a **demo project** for educational purposes. It is not production-grade proctoring software.

---

## 📂 Project Files
- `proctor.py` — main Python script  
- `deploy.prototxt` — DNN model definition (Res10 SSD)  
- `res10_300x300_ssd_iter_140000.caffemodel` — DNN pre-trained weights  
- `proctor_log.csv` — log file generated at runtime  
- `README.md` — this documentation  

---

## ⚙️ Requirements
- Python 3.8 or newer
- Libraries:
  - [opencv-python](https://pypi.org/project/opencv-python/)
  - [numpy](https://pypi.org/project/numpy/)

Install dependencies:
```bash
pip install opencv-python numpy
````

---

## ▶️ How to Run

### 1. Default run (2 minutes monitoring, display on, absence threshold = 5s)

```bash
python proctor.py
```

### 2. Custom settings

```bash
# Run for 60 seconds, hide webcam display, absence threshold = 3 seconds
python proctor.py --duration 60 --display 0 --absence-threshold 3
```

### 3. Use Haar Cascade (if DNN files are missing)

```bash
python proctor.py --use-haar
```

### 4. Command-line options

| Option                | Default          | Description                                  |
| --------------------- | ---------------- | -------------------------------------------- |
| `--duration`          | 120              | Monitoring duration in seconds               |
| `--display`           | 1                | Show webcam feed (1 = yes, 0 = no)           |
| `--absence-threshold` | 5                | Seconds of continuous absence before logging |
| `--csv`               | proctor\_log.csv | CSV log file path                            |
| `--camera-index`      | 0                | Webcam index (0 = default camera)            |
| `--use-haar`          | (flag)           | Use Haar Cascade instead of DNN              |

---

## 📝 Output Log

Events are logged into `proctor_log.csv` with 3 columns:

```
timestamp,event,details
2025-09-11 17:59:34,monitor_started,duration=120s detector=OpenCV DNN (Res10 SSD)
2025-09-11 17:59:35,face_present,single_face_detected
2025-09-11 17:59:40,absence_started,absent_for=5s
2025-09-11 17:59:47,absence_cleared,faces=1
2025-09-11 18:01:34,monitor_stopped,actual_elapsed=120s configured_duration=120s
```

**Events include:**

* `monitor_started` / `monitor_stopped`
* `face_present` (first detection of a single face)
* `multiple_faces` (when more than one face appears)
* `absence_started` (face absent for threshold seconds)
* `absence_cleared` (face detected again after absence)

---

## 📊 Detection Models

By default, the program uses the **OpenCV DNN face detector (Res10 SSD)**:

* `deploy.prototxt` — model architecture
* `res10_300x300_ssd_iter_140000.caffemodel` — pre-trained weights

If these files are not present, you can run with `--use-haar` to use OpenCV’s built-in **Haar Cascade** model (less accurate, more false positives).

---

## 🚀 Demo Flow (what to show in presentation)

1. Start script → log shows `monitor_started`.
2. Sit in front of camera → log `face_present`.
3. Move away for >5 seconds → log `absence_started`.
4. Return → log `absence_cleared` + `face_present`.
5. Bring another person → log `multiple_faces`.
6. Quit (press `q`) → log `monitor_stopped`.

---

## ⚠️ Notes & Limitations

* This is a **basic simulation**, not a production-ready system.
* No liveness detection, anti-spoofing, or secure data handling.
* False positives/negatives may occur (e.g., due to lighting or background objects).
* Designed for **learning and demonstration purposes only**.

---

```

