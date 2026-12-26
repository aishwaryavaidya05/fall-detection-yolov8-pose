"""
Fall Detection System - Full Build (Weeks 1-4 combined)
YOLOv8n-pose + rule-based fall logic + alerts + logging

Run: python fall_detection_system.py
Press 'q' to quit.

Outputs created automatically:
  - snapshots/         : saved frame images when a fall is detected
  - fall_log.csv        : timestamped log of every fall event
"""

import cv2
import csv
import os
import time
import math
import smtplib
import threading
from email.message import EmailMessage
from collections import deque
from datetime import datetime
from ultralytics import YOLO

try:
    import winsound  # Windows-only; sound alert silently skipped on other OSes
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# ============================================================
# CONFIG
# ============================================================

# SOURCE: set to a video file path, or 0 for live webcam
SOURCE = "./fall-01-cam0.mp4"

CONFIDENCE_THRESHOLD = 0.5      # min keypoint confidence to use a point
FALL_CONSECUTIVE_FRAMES = 6     # how many consecutive "fall-like" frames needed to confirm a fall
VELOCITY_WINDOW = 5             # how many frames back to compare hip y-position for velocity check
VELOCITY_DROP_THRESHOLD = 40    # pixels of downward hip movement within window to count as "fast drop"
DROP_TO_ORIENTATION_WINDOW = 20 # frames after a fast drop during which flat orientation still counts
ASPECT_RATIO_FALL_THRESHOLD = 1.0   # width/height > this => lying down orientation
TORSO_ANGLE_FALL_THRESHOLD = 55      # degrees from vertical; > this => horizontal-ish torso
COOLDOWN_SECONDS = 5             # don't re-trigger a new fall alert within this many seconds

SNAPSHOT_DIR = "snapshots"
LOG_FILE = "fall_log.csv"

# ------------------------------------------------------------
# ALERTS
# ------------------------------------------------------------
SOUND_ALERT_ENABLED = True   # plays a beep on Windows when a fall is confirmed

EMAIL_ALERT_ENABLED = False  # set True once you've filled in the settings below
EMAIL_FROM = "your_email@gmail.com"
EMAIL_PASSWORD = "your_16_char_app_password"   # Gmail App Password, NOT your normal password
EMAIL_TO = "recipient_email@gmail.com"
EMAIL_SMTP_SERVER = "smtp.gmail.com"
EMAIL_SMTP_PORT = 587

# SAFE ZONES: rectangular regions (in pixel coordinates) where lying down is
# expected and should NOT trigger a fall alert, e.g. a bed or couch.
# Format: (x1, y1, x2, y2) = top-left and bottom-right corners.
# Leave empty [] if you don't want any zones excluded.
# TIP: run the script once, note roughly where the bed/couch appears on screen
# (frame coordinates start at (0,0) top-left), and fill in the box.
SAFE_ZONES = [
    # Example: a bed area in the right side of frame
    # (400, 100, 640, 400),
]


def point_in_safe_zone(x, y):
    for (x1, y1, x2, y2) in SAFE_ZONES:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return False

# ============================================================
# COCO Pose keypoint indices
# ============================================================
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16

SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6)
]


def setup_output_dirs():
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "frame_number", "aspect_ratio", "torso_angle_deg", "snapshot_file"])


def draw_skeleton(frame, keypoints, confidences):
    for idx, (x, y) in enumerate(keypoints):
        if confidences[idx] < CONFIDENCE_THRESHOLD:
            continue
        cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
    for (i, j) in SKELETON:
        if confidences[i] < CONFIDENCE_THRESHOLD or confidences[j] < CONFIDENCE_THRESHOLD:
            continue
        x1, y1 = keypoints[i]
        x2, y2 = keypoints[j]
        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
    return frame


def get_bbox_aspect_ratio(keypoints, confidences):
    """width / height of the bounding box formed by all confident keypoints."""
    xs, ys = [], []
    for idx, (x, y) in enumerate(keypoints):
        if confidences[idx] >= CONFIDENCE_THRESHOLD:
            xs.append(x)
            ys.append(y)
    if len(xs) < 2:
        return None
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    if height == 0:
        return None
    return width / height


def get_torso_angle(keypoints, confidences):
    """Angle (degrees) of the shoulder-midpoint -> hip-midpoint line, relative to vertical.
    0 deg = standing straight up. ~90 deg = horizontal (lying down)."""
    needed = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    if any(confidences[i] < CONFIDENCE_THRESHOLD for i in needed):
        return None

    shoulder_mid = (
        (keypoints[L_SHOULDER][0] + keypoints[R_SHOULDER][0]) / 2,
        (keypoints[L_SHOULDER][1] + keypoints[R_SHOULDER][1]) / 2,
    )
    hip_mid = (
        (keypoints[L_HIP][0] + keypoints[R_HIP][0]) / 2,
        (keypoints[L_HIP][1] + keypoints[R_HIP][1]) / 2,
    )

    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]

    angle_from_vertical = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
    return angle_from_vertical


def get_hip_y(keypoints, confidences):
    if confidences[L_HIP] < CONFIDENCE_THRESHOLD or confidences[R_HIP] < CONFIDENCE_THRESHOLD:
        return None
    return (keypoints[L_HIP][1] + keypoints[R_HIP][1]) / 2


class FallDetector:
    """Tracks one person's state across frames and decides if they've fallen."""

    def __init__(self):
        self.hip_y_history = deque(maxlen=VELOCITY_WINDOW)
        self.fall_frame_streak = 0
        self.last_alert_time = 0
        self.fall_confirmed = False
        self.frames_since_drop = None  # None = no recent drop detected

    def update(self, keypoints, confidences, frame_number):
        aspect_ratio = get_bbox_aspect_ratio(keypoints, confidences)
        torso_angle = get_torso_angle(keypoints, confidences)
        hip_y = get_hip_y(keypoints, confidences)

        fast_drop = False
        if hip_y is not None:
            if len(self.hip_y_history) == self.hip_y_history.maxlen:
                drop = hip_y - self.hip_y_history[0]
                if drop > VELOCITY_DROP_THRESHOLD:
                    fast_drop = True
            self.hip_y_history.append(hip_y)

        orientation_flat = (
            aspect_ratio is not None and aspect_ratio > ASPECT_RATIO_FALL_THRESHOLD
        ) or (
            torso_angle is not None and torso_angle > TORSO_ANGLE_FALL_THRESHOLD
        )

        # Location context: if the person is inside a defined safe zone (e.g. bed,
        # couch), suppress fall logic entirely - lying down there is expected.
        in_safe_zone = False
        if hip_y is not None and confidences[L_HIP] >= CONFIDENCE_THRESHOLD and confidences[R_HIP] >= CONFIDENCE_THRESHOLD:
            hip_x = (keypoints[L_HIP][0] + keypoints[R_HIP][0]) / 2
            in_safe_zone = point_in_safe_zone(hip_x, hip_y)

        # Suddenness: a real fall = a fast vertical drop, FOLLOWED BY a sustained
        # flat/horizontal orientation. This is what separates an actual fall from a
        # slow, deliberate lie-down (e.g. getting into bed) - that only ever
        # satisfies the orientation check, never the speed check.
        # We can't require both to be true on the exact same frame (the drop is a
        # brief event, the orientation persists after it), so instead: once a fast
        # drop happens, open a short window (DROP_TO_ORIENTATION_WINDOW frames) during
        # which sustained flat orientation counts toward confirming the fall.
        if fast_drop and not in_safe_zone:
            self.frames_since_drop = 0

        recent_drop = self.frames_since_drop is not None and self.frames_since_drop <= DROP_TO_ORIENTATION_WINDOW
        if self.frames_since_drop is not None:
            self.frames_since_drop += 1

        fall_like_frame = orientation_flat and recent_drop and not in_safe_zone

        if fall_like_frame:
            self.fall_frame_streak += 1
        else:
            self.fall_frame_streak = 0
            self.fall_confirmed = False

        is_new_fall_event = False
        now = time.time()
        if self.fall_frame_streak >= FALL_CONSECUTIVE_FRAMES and not self.fall_confirmed:
            if now - self.last_alert_time > COOLDOWN_SECONDS:
                self.fall_confirmed = True
                self.last_alert_time = now
                is_new_fall_event = True

        return {
            "aspect_ratio": aspect_ratio,
            "torso_angle": torso_angle,
            "fast_drop": fast_drop,
            "streak": self.fall_frame_streak,
            "is_new_fall_event": is_new_fall_event,
            "fall_active": self.fall_confirmed,
        }


def log_fall_event(frame, frame_number, aspect_ratio, torso_angle):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    snapshot_name = f"fall_{timestamp}_frame{frame_number}.jpg"
    snapshot_path = os.path.join(SNAPSHOT_DIR, snapshot_name)
    cv2.imwrite(snapshot_path, frame)

    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            timestamp,
            frame_number,
            f"{aspect_ratio:.2f}" if aspect_ratio else "",
            f"{torso_angle:.1f}" if torso_angle else "",
            snapshot_name,
        ])
    print(f"[ALERT] Fall detected at frame {frame_number} -> saved {snapshot_name}")
    return snapshot_path, timestamp


def play_sound_alert():
    if not SOUND_ALERT_ENABLED:
        return
    if HAS_WINSOUND:
        # 3 quick beeps, non-blocking (runs on a separate thread from the caller)
        for _ in range(3):
            winsound.Beep(1000, 300)  # 1000 Hz for 300 ms
            time.sleep(0.1)
    else:
        print("[SOUND] Fall alert! (winsound not available on this OS - no beep played)")


def send_email_alert(snapshot_path, timestamp):
    if not EMAIL_ALERT_ENABLED:
        return
    try:
        msg = EmailMessage()
        msg["Subject"] = f"Fall Alert - {timestamp}"
        msg["From"] = EMAIL_FROM
        msg["To"] = EMAIL_TO
        msg.set_content(f"A fall was detected at {timestamp}. Snapshot attached.")

        if os.path.exists(snapshot_path):
            with open(snapshot_path, "rb") as f:
                img_data = f.read()
            msg.add_attachment(img_data, maintype="image", subtype="jpeg",
                                filename=os.path.basename(snapshot_path))

        with smtplib.SMTP(EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_FROM, EMAIL_PASSWORD)
            server.send_message(msg)
        print(f"[EMAIL] Alert sent to {EMAIL_TO}")
    except Exception as e:
        print(f"[EMAIL] Failed to send alert: {e}")


def trigger_alerts(snapshot_path, timestamp):
    """Runs sound + email alerts on a background thread so the video loop never freezes waiting on them."""
    def _run():
        play_sound_alert()
        send_email_alert(snapshot_path, timestamp)
    threading.Thread(target=_run, daemon=True).start()


def main():
    setup_output_dirs()

    model = YOLO("yolov8n-pose.pt")

    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {SOURCE}")
        return

    is_file = isinstance(SOURCE, str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = int(1000 / fps) if is_file else 1

    detector = FallDetector()
    frame_number = 0

    print(f"Processing: {SOURCE}. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video reached." if is_file else "Failed to grab frame.")
            break

        frame_number += 1
        results = model(frame, imgsz=416, verbose=False)

        alert_this_frame = False

        for result in results:
            if result.keypoints is None:
                continue

            all_keypoints = result.keypoints.xy.cpu().numpy()
            all_confidences = result.keypoints.conf
            if all_confidences is None:
                continue
            all_confidences = all_confidences.cpu().numpy()

            # NOTE: for multi-person video you'd want one FallDetector per tracked person.
            # This keeps it simple for now (single-person clips, which the sample dataset uses).
            for person_kpts, person_confs in zip(all_keypoints, all_confidences):
                frame = draw_skeleton(frame, person_kpts, person_confs)

                state = detector.update(person_kpts, person_confs, frame_number)

                if state["is_new_fall_event"]:
                    snapshot_path, timestamp = log_fall_event(frame, frame_number, state["aspect_ratio"], state["torso_angle"])
                    trigger_alerts(snapshot_path, timestamp)

                if state["fall_active"]:
                    alert_this_frame = True

        # On-screen overlay
        if alert_this_frame:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 255), -1)
            cv2.putText(frame, "FALL DETECTED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

        cv2.imshow("Fall Detection System", frame)

        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Check '{SNAPSHOT_DIR}/' for snapshots and '{LOG_FILE}' for the event log.")


if __name__ == "__main__":
    main()