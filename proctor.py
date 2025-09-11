#!/usr/bin/env python3
"""
proctor.py - Proctoring using OpenCV DNN (Res10 SSD) with robust logging

Place these files in the same folder:
  - deploy.prototxt
  - res10_300x300_ssd_iter_140000.caffemodel

Usage:
  python proctor.py
  python proctor.py --display 1 --absence-threshold 5 --duration 120
  python proctor.py --use-haar
"""

import cv2
import argparse
import time
import csv
import os
from datetime import datetime
import numpy as np

# Expected DNN filenames (must be inside the same project folder)
PROTO_FILE = "deploy.prototxt"
MODEL_FILE = "res10_300x300_ssd_iter_140000.caffemodel"


# Returns a human readable timestamp string used in the CSV and console
def timestamp():
    return datetime.now().isoformat(sep=' ', timespec='seconds')


# If the CSV doesn’t exist, create it and write the header and this ensures the CSV has the columns timestamp,event,details
def ensure_csv_header(csv_path):
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'event', 'details'])


#Append one event row to the CSV and print to console
def log_event(csv_path, event, details=''):
    t = timestamp()
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([t, event, details])
    print(f'[{t}]    {event}     {details}')



# Non-maximum suppression (boxes as [x1,y1,x2,y2]) - it removes overlapping duplicate boxes (purpose - to merge/keep the strongest overlapping detections so the same face isn’t counted several times
def non_max_suppression(boxes, scores, threshold=0.4):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes, dtype=float)
    scores = np.array(scores, dtype=float)
    x1 = boxes[:,0]; y1 = boxes[:,1]; x2 = boxes[:,2]; y2 = boxes[:,3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= threshold)[0]
        order = order[inds + 1]
    return [boxes[i].astype(int).tolist() for i in keep]


# DNN face detection (Res10 SSD)
def detect_faces_dnn(net, frame, conf_thresh=0.5):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300,300)), 1.0, (300,300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()
    boxes = []
    scores = []
    for i in range(detections.shape[2]):
        conf = float(detections[0,0,i,2])
        if conf < conf_thresh:
            continue
        box = detections[0,0,i,3:7] * np.array([w,h,w,h])
        (startX, startY, endX, endY) = box.astype("int")
        startX = max(0, startX); startY = max(0, startY)
        endX = min(w-1, endX); endY = min(h-1, endY)
        boxes.append([startX, startY, endX, endY])
        scores.append(conf)
    # apply NMS
    keep = non_max_suppression(boxes, scores, threshold=0.3)
    return keep

# Haar detection wrapper
def detect_faces_haar(cascade, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(60,60))
    boxes = []
    for (x,y,w,h) in faces:
        boxes.append([x, y, x+w, y+h])
    # convert to int
    return [[int(v) for v in b] for b in boxes]

def parse_args():
    p = argparse.ArgumentParser(description='Simple Proctoring (DNN default)')
    p.add_argument('--duration', type=int, default=120, help='Monitoring duration in seconds')
    p.add_argument('--display', type=int, default=1, choices=[0,1], help='Show webcam display (1) or not (0)')
    p.add_argument('--absence-threshold', type=int, default=5, help='Seconds of continuous no-face before logging absence')
    p.add_argument('--csv', type=str, default='proctor_log.csv', help='CSV log file path')
    p.add_argument('--camera-index', type=int, default=0, help='cv2 camera index')
    p.add_argument('--use-haar', action='store_true', help='Use Haar cascade instead of DNN')
    return p.parse_args()

def main():
    args = parse_args()

    csv_path = args.csv
    ensure_csv_header(csv_path)

    # Load detector
    use_haar = bool(args.use_haar)
    net = None
    haar_cascade = None
    detector_name = None

    if not use_haar:
        # require DNN files present locally
        if not (os.path.exists(PROTO_FILE) and os.path.exists(MODEL_FILE)):
            raise RuntimeError(f"DNN model files not found. Please place '{PROTO_FILE}' and '{MODEL_FILE}' in the same folder as proctor.py or run with --use-haar")
        try:
            net = cv2.dnn.readNetFromCaffe(PROTO_FILE, MODEL_FILE)
            detector_name = "OpenCV DNN (Res10 SSD)"
        except Exception as e:
            print("Failed to load DNN model, falling back to Haar. Error:", e)
            use_haar = True

    if use_haar:
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        haar_cascade = cv2.CascadeClassifier(haar_path)
        if haar_cascade.empty():
            raise RuntimeError("Failed to load Haar cascade from OpenCV. Install/repair OpenCV.")
        detector_name = "Haar Cascade"

    # Open camera
    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    start_time = time.monotonic()
    end_time = start_time + args.duration

    # state for logging transitions
    in_absence = False
    absence_start_monotonic = None
    last_face_count = 0

    log_event(csv_path, 'monitor_started', f'duration={args.duration}s detector={detector_name}')

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera")
                break

            # choose detector
            if not use_haar and net is not None:
                faces = detect_faces_dnn(net, frame)
            else:
                faces = detect_faces_haar(haar_cascade, frame)

            face_count = len(faces)
            now_monotonic = time.monotonic()

            # Absence detection: no faces for continuous threshold seconds
            if face_count == 0:
                if absence_start_monotonic is None:
                    absence_start_monotonic = now_monotonic
                elapsed_absence = now_monotonic - absence_start_monotonic
                # FIXED: use args.absence_threshold (underscore)
                if (not in_absence) and (elapsed_absence >= args.absence_threshold):
                    in_absence = True
                    log_event(csv_path, 'absence_started', f'absent_for={int(elapsed_absence)}s')
            else:
                # Face(s) detected
                if in_absence:
                    in_absence = False
                    log_event(csv_path, 'absence_cleared', f'faces={face_count}')
                absence_start_monotonic = None

            # Multiple faces detection (log on transition)
            if face_count > 1 and last_face_count <= 1:
                log_event(csv_path, 'multiple_faces', f'count={face_count}')

            # Single face presence (log on transition from 0 to 1)
            if face_count == 1 and last_face_count == 0:
                log_event(csv_path, 'face_present', 'single_face_detected')

            last_face_count = face_count

            # Optionally display
            if args.display:
                for (x1, y1, x2, y2) in faces:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                status_text = f'Faces: {face_count} | Absence: {int(in_absence)}'
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.imshow('Proctoring', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print('Manual quit requested (q)')
                    break

            # Stop after duration
            if now_monotonic >= end_time:
                break

        # End monitoring
        actual_elapsed = int(time.monotonic() - start_time)
        log_event(csv_path, 'monitor_stopped', f'actual_elapsed={actual_elapsed}s configured_duration={args.duration}s')

    finally:
        cap.release()
        if args.display:
            cv2.destroyAllWindows()

if __name__ == '__main__':
    main()


