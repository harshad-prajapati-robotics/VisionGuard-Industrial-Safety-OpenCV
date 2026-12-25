import cv2
import time
import os
from datetime import datetime

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("alerts", exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50, detectShadows=False)

laptop_cam = cv2.VideoCapture(0)
warmup = 0
prev_time = time.time()
last_save_time = 0

print("VisionGuard Running! Sit on the RIGHT side.")

while True:
    ret, frame = laptop_cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Left-Side Restricted Robot Danger Zone (ROI)
    zx1, zy1 = int(w * 0.03), int(h * 0.14)
    zx2, zy2 = int(w * 0.50), int(h * 0.92)
    roi_frame = frame[zy1:zy2, zx1:zx2]

    if warmup < 30:
        warmup += 1
        fgbg.apply(roi_frame, learningRate=0.1)
        cv2.putText(frame, "ADJUSTING CAMERA... SIT ON RIGHT SIDE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("VisionGuard - Industrial Robot Safety System", frame)
        cv2.waitKey(1)
        continue

    intrusion = False

    # 1. Human Face Detection
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    for (x, y, fw, fh) in faces:
        cx, cy = x + fw // 2, y + fh // 2
        in_zone = (zx1 < cx < zx2) and (zy1 < cy < zy2)
        color = (0, 0, 255) if in_zone else (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
        cv2.circle(frame, (cx, cy), 5, color, -1)
        cv2.putText(frame, "HUMAN", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if in_zone:
            intrusion = True

    # 2. Hand / Object Detection inside Danger Zone
    fgmask = fgbg.apply(roi_frame, learningRate=0.001)
    fgmask = cv2.erode(fgmask, None, iterations=2)
    fgmask = cv2.dilate(fgmask, None, iterations=3)
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_c)
        roi_area = (zx2 - zx1) * (zy2 - zy1)
        if area > (roi_area * 0.88):
            fgbg.apply(roi_frame, learningRate=0.5)
        elif area > 2500:
            mx, my, mw, mh = cv2.boundingRect(largest_c)
            cv2.rectangle(frame, (zx1 + mx, zy1 + my), (zx1 + mx + mw, zy1 + my + mh), (0, 0, 255), 2)
            text_y = max(zy1 + 52, zy1 + my - 10)
            cv2.putText(frame, "HAND / OBJECT INTRUSION", (zx1 + mx, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            intrusion = True

    # 3. Semi-Transparent Zone Overlay & Top Dark Status Bar
    overlay = frame.copy()
    z_color = (0, 0, 255) if intrusion else (0, 200, 0)
    cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), z_color, -1)
    frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), z_color, 2)
    cv2.putText(frame, "ROBOT DANGER ZONE", (zx1 + 12, zy1 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    fps = 1.0 / max(time.time() - prev_time, 1e-5)
    prev_time = time.time()
    status_txt = "ROBOT: EMERGENCY STOP!" if intrusion else "ROBOT: RUNNING SAFELY"
    cv2.rectangle(frame, (0, 0), (w, 45), (25, 25, 25), -1)
    cv2.putText(frame, f"FPS: {fps:.1f} | {status_txt}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, z_color, 2)

    # 4. Auto-Save Intrusion Alert Snapshot (3-sec debounce cooldown)
    if intrusion and (time.time() - last_save_time) > 3.0:
        last_save_time = time.time()
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        img_name = f"alerts/alert_{ts}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"[ALERT PHOTO SAVED] -> {img_name}")

    cv2.imshow("VisionGuard - Industrial Robot Safety System", frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord('b'), ord('B')):
        fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50, detectShadows=False)
        warmup = 20
    elif key in (ord('s'), ord('S')):
        cv2.imwrite("safe_workcell_demo.jpg", frame)
        print("Saved safe_workcell_demo.jpg!")
    elif key in (ord('q'), ord('Q')):
        break

laptop_cam.release()
cv2.destroyAllWindows()
