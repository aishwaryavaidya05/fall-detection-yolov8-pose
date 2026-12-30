"""
Core fall detection logic - shared by the CLI script and the Streamlit app.
No UI code here, just detection + alerts.
"""

import cv2
import csv
import os
import time
import math
import smtplib
from email.message import EmailMessage
from collections import deque
from datetime import datetime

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

SNAPSHOT_DIR = "snapshots"
LOG_FILE = "fall_log.csv"


def setup_output_dirs():
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "frame_number", "aspect_ratio", "torso_angle_deg", "snapshot_file"])


def draw_skeleton(frame, keypoints, confidences, confidence_threshold):
    for idx, (x, y) in enumerate(keypoints):
        if confidences[idx] < confidence_threshold:
            continue
        cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
    for (i, j) in SKELETON:
        if confidences[i] < confidence_threshold or confidences[j] < confidence_threshold:
            continue
        x1, y1 = keypoints[i]
        x2, y2 = keypoints[j]
        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
    return frame


def get_bbox_aspect_ratio(keypoints, confidences, confidence_threshold):
    xs, ys = [], []
    for idx, (x, y) in enumerate(keypoints):
        if confidences[idx] >= confidence_threshold:
            xs.append(x)
            ys.append(y)
    if len(xs) < 2:
        return None
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    if height == 0:
        return None
    return width / height


def get_torso_angle(keypoints, confidences, confidence_threshold):
    needed = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    if any(confidences[i] < confidence_threshold for i in needed):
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
    return math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))


def get_hip_y(keypoints, confidences, confidence_threshold):
    if confidences[L_HIP] < confidence_threshold or confidences[R_HIP] < confidence_threshold:
        return None
    return (keypoints[L_HIP][1] + keypoints[R_HIP][1]) / 2


def point_in_safe_zone(x, y, safe_zones):
    for (x1, y1, x2, y2) in safe_zones:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return False


class FallDetector:
    """Tracks one person's state across frames and decides if they've fallen.
    All thresholds are passed in at construction so the UI can adjust them live."""

    def __init__(self, confidence_threshold=0.5, fall_consecutive_frames=6,
                 velocity_window=5, velocity_drop_threshold=40,
                 drop_to_orientation_window=20, aspect_ratio_threshold=1.0,
                 torso_angle_threshold=55, cooldown_seconds=5, safe_zones=None):
        self.confidence_threshold = confidence_threshold
        self.fall_consecutive_frames = fall_consecutive_frames
        self.velocity_drop_threshold = velocity_drop_threshold
        self.drop_to_orientation_window = drop_to_orientation_window
        self.aspect_ratio_threshold = aspect_ratio_threshold
        self.torso_angle_threshold = torso_angle_threshold
        self.cooldown_seconds = cooldown_seconds
        self.safe_zones = safe_zones or []

        self.hip_y_history = deque(maxlen=velocity_window)
        self.fall_frame_streak = 0
        self.last_alert_time = 0
        self.fall_confirmed = False
        self.frames_since_drop = None

    def update(self, keypoints, confidences):
        ct = self.confidence_threshold
        aspect_ratio = get_bbox_aspect_ratio(keypoints, confidences, ct)
        torso_angle = get_torso_angle(keypoints, confidences, ct)
        hip_y = get_hip_y(keypoints, confidences, ct)

        fast_drop = False
        if hip_y is not None:
            if len(self.hip_y_history) == self.hip_y_history.maxlen:
                drop = hip_y - self.hip_y_history[0]
                if drop > self.velocity_drop_threshold:
                    fast_drop = True
            self.hip_y_history.append(hip_y)

        orientation_flat = (
            aspect_ratio is not None and aspect_ratio > self.aspect_ratio_threshold
        ) or (
            torso_angle is not None and torso_angle > self.torso_angle_threshold
        )

        in_safe_zone = False
        if hip_y is not None and confidences[L_HIP] >= ct and confidences[R_HIP] >= ct:
            hip_x = (keypoints[L_HIP][0] + keypoints[R_HIP][0]) / 2
            in_safe_zone = point_in_safe_zone(hip_x, hip_y, self.safe_zones)

        if fast_drop and not in_safe_zone:
            self.frames_since_drop = 0

        recent_drop = self.frames_since_drop is not None and self.frames_since_drop <= self.drop_to_orientation_window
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
        if self.fall_frame_streak >= self.fall_consecutive_frames and not self.fall_confirmed:
            if now - self.last_alert_time > self.cooldown_seconds:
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
            timestamp, frame_number,
            f"{aspect_ratio:.2f}" if aspect_ratio else "",
            f"{torso_angle:.1f}" if torso_angle else "",
            snapshot_name,
        ])
    return snapshot_path, timestamp


def send_email_alert(snapshot_path, timestamp, email_from, email_password, email_to,
                      smtp_server="smtp.gmail.com", smtp_port=587):
    try:
        msg = EmailMessage()
        msg["Subject"] = f"Fall Alert - {timestamp}"
        msg["From"] = email_from
        msg["To"] = email_to
        msg.set_content(f"A fall was detected at {timestamp}. Snapshot attached.")

        if os.path.exists(snapshot_path):
            with open(snapshot_path, "rb") as f:
                img_data = f.read()
            msg.add_attachment(img_data, maintype="image", subtype="jpeg",
                                filename=os.path.basename(snapshot_path))

        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(email_from, email_password)
            server.send_message(msg)
        return True, "Email sent"
    except Exception as e:
        return False, str(e)
