"""
Fall Detection System - Streamlit Web GUI

Run: streamlit run app.py
"""

import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
import time
from ultralytics import YOLO

import fall_core as core

st.set_page_config(page_title="Fall Detection System", layout="wide")

# True  = public/cloud deployment: upload-only, no webcam, no sound, no email form.
# False = running locally on your own machine: webcam, sound and email options appear.
PUBLIC_DEMO = True

# ------------------------------------------------------------
# Session state init
# ------------------------------------------------------------
if "running" not in st.session_state:
    st.session_state.running = False
if "fall_events" not in st.session_state:
    st.session_state.fall_events = []  # list of dicts for display table

core.setup_output_dirs()


@st.cache_resource
def load_model():
    return YOLO("yolov8n-pose.pt")


model = load_model()

# ------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------
st.sidebar.title("⚙️ Settings")

source_options = ["Upload video file"] if PUBLIC_DEMO else ["Upload video file", "Webcam"]
source_type = st.sidebar.radio("Video source", source_options)

video_path = None
webcam_index = 0
if source_type == "Upload video file":
    uploaded_file = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        video_path = tfile.name
else:
    webcam_index = st.sidebar.number_input("Webcam index", min_value=0, max_value=5, value=0, step=1)

st.sidebar.subheader("Detection thresholds")
confidence_threshold = st.sidebar.slider("Keypoint confidence min", 0.1, 0.9, 0.5, 0.05)
fall_consecutive_frames = st.sidebar.slider("Consecutive frames to confirm fall", 2, 20, 6)
velocity_drop_threshold = st.sidebar.slider("Fast-drop threshold (pixels)", 10, 100, 40)
torso_angle_threshold = st.sidebar.slider("Torso angle threshold (deg)", 20, 90, 55)
aspect_ratio_threshold = st.sidebar.slider("Aspect ratio threshold", 0.5, 2.0, 1.0, 0.05)
cooldown_seconds = st.sidebar.slider("Cooldown between alerts (sec)", 1, 15, 5)

sound_alert_enabled = False
email_alert_enabled = False
if not PUBLIC_DEMO:
    st.sidebar.subheader("Alerts")
    sound_alert_enabled = st.sidebar.checkbox("Sound alert (beep)", value=True)
    email_alert_enabled = st.sidebar.checkbox("Email alert", value=False)

email_from = email_password = email_to = ""
if email_alert_enabled:
    email_from = st.sidebar.text_input("From (Gmail address)")
    email_password = st.sidebar.text_input("Gmail App Password", type="password")
    email_to = st.sidebar.text_input("Send alerts to")

# ------------------------------------------------------------
# Main layout
# ------------------------------------------------------------
st.title("🚨 Fall Detection System")
st.caption("YOLOv8n-pose + rule-based fall logic (suddenness + orientation)")
st.warning(
    "Research demo, not a safety device. On the UR Fall Detection Dataset "
    "(30 fall and 40 daily-activity clips) the default settings detected 11 of 30 falls "
    "and raised 5 false alarms. Please do not upload videos of people who have not agreed to it."
)

col1, col2 = st.columns([2, 1])

with col1:
    video_placeholder = st.empty()
    status_placeholder = st.empty()

with col2:
    st.subheader("Controls")
    start_col, stop_col = st.columns(2)
    start_clicked = start_col.button("▶ Start", use_container_width=True, type="primary")
    stop_clicked = stop_col.button("⏹ Stop", use_container_width=True)

    st.subheader("Fall Events")
    events_placeholder = st.empty()

if start_clicked:
    st.session_state.running = True
if stop_clicked:
    st.session_state.running = False


def render_events_table():
    if st.session_state.fall_events:
        df = pd.DataFrame(st.session_state.fall_events)
        events_placeholder.dataframe(df, use_container_width=True, hide_index=True)
    else:
        events_placeholder.info("No falls detected yet.")


render_events_table()

# ------------------------------------------------------------
# Main detection loop
# ------------------------------------------------------------
if st.session_state.running:
    source = video_path if source_type == "Upload video file" else webcam_index

    if source is None:
        st.warning("Please upload a video file first.")
        st.session_state.running = False
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            st.error(f"Could not open video source: {source}")
            st.session_state.running = False
        else:
            detector = core.FallDetector(
                confidence_threshold=confidence_threshold,
                fall_consecutive_frames=fall_consecutive_frames,
                velocity_drop_threshold=velocity_drop_threshold,
                torso_angle_threshold=torso_angle_threshold,
                aspect_ratio_threshold=aspect_ratio_threshold,
                cooldown_seconds=cooldown_seconds,
            )
            frame_number = 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 30

            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    status_placeholder.info("End of video reached.")
                    st.session_state.running = False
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

                    for person_kpts, person_confs in zip(all_keypoints, all_confidences):
                        frame = core.draw_skeleton(frame, person_kpts, person_confs, confidence_threshold)
                        state = detector.update(person_kpts, person_confs)

                        if state["is_new_fall_event"]:
                            snapshot_path, timestamp = core.log_fall_event(
                                frame, frame_number, state["aspect_ratio"], state["torso_angle"]
                            )
                            st.session_state.fall_events.append({
                                "Time": timestamp,
                                "Frame": frame_number,
                                "Aspect Ratio": f"{state['aspect_ratio']:.2f}" if state["aspect_ratio"] else "-",
                                "Torso Angle": f"{state['torso_angle']:.1f}" if state["torso_angle"] else "-",
                            })
                            render_events_table()

                            if sound_alert_enabled:
                                try:
                                    import winsound
                                    winsound.Beep(1000, 300)
                                except ImportError:
                                    pass

                            if email_alert_enabled and email_from and email_password and email_to:
                                ok, msg = core.send_email_alert(
                                    snapshot_path, timestamp, email_from, email_password, email_to
                                )
                                if ok:
                                    status_placeholder.success(f"Email alert sent to {email_to}")
                                else:
                                    status_placeholder.error(f"Email failed: {msg}")

                        if state["fall_active"]:
                            alert_this_frame = True

                if alert_this_frame:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 255), -1)
                    cv2.putText(frame, "FALL DETECTED", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
                    status_placeholder.error("⚠️ FALL DETECTED")
                else:
                    status_placeholder.success("Monitoring... no fall detected")

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            cap.release()

st.sidebar.markdown("---")
st.sidebar.caption(f"Logs saved to `{core.LOG_FILE}` | Snapshots in `{core.SNAPSHOT_DIR}/`")