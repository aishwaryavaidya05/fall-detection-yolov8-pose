# Real-Time Fall Detection using Pose Estimation

A fall detection system built on **YOLOv8n-pose** and OpenCV. It uses explainable rules that combine body orientation with how *suddenly* the person dropped, to tell falls apart from slowly lying down. It uses the nano model so it can run on a CPU-only laptop.

**Live demo:** https://fall-detection-yolo.streamlit.app/

## How it works

1. **Pose estimation:** a pretrained model returns 17 body keypoints per person in each frame. No model training is involved.
2. **Signals:**
   - **Torso angle:** shoulder-to-hip line relative to vertical.
   - **Aspect ratio:** width / height of the box around confident keypoints.
   - **Hip drop:** downward movement of the hips over a few frames.
3. **Fall rule:** a fast hip drop followed by a flat posture held for several frames.
4. **Alerts:** on-screen banner, sound, snapshot and CSV log, with a cooldown to prevent repeats. Sound is for local use.
5. **Safe zones:** alerts can be suppressed over a bed or couch (command-line script only).

| Parameter | Default |
|---|---|
| Keypoint confidence minimum | 0.5 |
| Fast-drop threshold | 40 px within 5 frames |
| Aspect ratio threshold | 1.0 |
| Torso angle threshold | 55 degrees |
| Flat frames to confirm | 6 (within 20 frames of the drop) |
| Alert cooldown | 5 s |

## Project structure

```
fall_core.py              # detection logic
fall_detection_system.py  # command-line version
app.py                    # Streamlit dashboard
evaluate.py               # accuracy, precision, recall, F1
week1_pose_skeleton.py    # skeleton overlay demo
requirements.txt
```

## Results

Tested on the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) with default thresholds. A fall clip counts as detected if at least one alert is raised.

| Clip set | Fall / ADL clips | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Clips 01 to 10 of each class | 10 / 10 | 90.0% | 100.0% | 80.0% | 88.9% |
| Full dataset | 30 / 40 | 65.7% | 68.8% | 36.7% | 47.8% |

On the full dataset, 11 of 30 falls were detected, with 5 false alarms on 40 daily-activity (ADL) clips.

## Limitations

- Most falls in the full dataset are missed.
- Pixel thresholds depend on resolution and camera distance.
- Gradual falls can be missed, and quick deliberate drops can cause false alarms.
- One detector state is shared by everyone in the frame.
- The camera 0 videos show depth and colour side by side, and the pose model can detect a skeleton on the depth half.
- The dataset has staged falls from a lab, so real-world performance is unknown.
- This is a student project, **not a certified safety or medical device**.

## Future work

- Safe zones in the Streamlit app
- Per-person tracking
- Learned classifier on pose sequences

## Dataset and acknowledgements

The videos are not included in this repository. The dataset is licensed CC BY-NC-SA 4.0 for non-commercial academic use.

> Kwolek, B., Kepski, M. *Human fall detection on embedded platform using depth maps and wireless accelerometer.* Computer Methods and Programs in Biomedicine, 117(3), 2014, pp. 489-501.

Pose model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).