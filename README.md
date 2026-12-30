# Real-Time Fall Detection System using Pose Estimation

A real-time fall detection system built on **YOLOv8n-pose** keypoints and OpenCV. Instead of a black-box classifier, it uses an **explainable rule-based approach** that fuses body orientation with how *suddenly* the person dropped, so slowly lying down is not flagged as a fall. It runs on a CPU-only laptop (tested design target: 8 GB RAM) using the nano model at reduced input size.

> Add a demo GIF or screenshots here, e.g. `![demo](docs/demo.gif)`

## How it works

1. **Pose estimation**: a pretrained YOLOv8n-pose model returns 17 body keypoints per person for every frame. No model training is involved.
2. **Three signals** are computed from the keypoints:
   - **Torso angle**: angle of the shoulder-midpoint to hip-midpoint line relative to vertical (about 0 degrees standing, about 90 degrees lying down).
   - **Aspect ratio**: width / height of the box around the confident keypoints (greater than 1 means the body is wider than tall).
   - **Hip drop velocity**: downward movement of the hip midpoint over a short window of frames.
3. **Suddenness rule**: a fall requires a **fast hip drop** *followed by* a **flat orientation** (aspect ratio or torso angle past its threshold) sustained for several consecutive frames. Slow, deliberate lying down (for example getting into bed) never produces the fast drop, so it is not flagged.
4. **Safe zones** (command-line script only): rectangular regions such as a bed or couch where alerts are suppressed.
5. **Alerts and logging**: on-screen banner, sound alert, optional email with snapshot, snapshot image saved to `snapshots/`, and a row appended to `fall_log.csv`. A cooldown prevents repeat alerts for one event.

Default thresholds (all adjustable):

| Parameter | Default |
|---|---|
| Keypoint confidence minimum | 0.5 |
| Fast-drop threshold | 40 px within 5 frames |
| Aspect ratio threshold | 1.0 |
| Torso angle threshold | 55 degrees |
| Consecutive flat frames to confirm | 6 (within 20 frames of the drop) |
| Alert cooldown | 5 s |

## Project structure

```
fall_core.py              # detection logic (shared by the Streamlit app and evaluation script)
fall_detection_system.py  # standalone command-line version (OpenCV window, safe zones, sound/email alerts)
app.py                    # Streamlit web dashboard
evaluate.py               # runs the detector on labeled clips and reports accuracy/precision/recall/F1
week1_pose_skeleton.py    # minimal skeleton-overlay demo
requirements.txt
```

## Setup

```bash
git clone https://github.com/<your-username>/fall-detection-yolov8-pose.git
cd fall-detection-yolov8-pose

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

The model weights (`yolov8n-pose.pt`, about 6 MB) download automatically on first run.

## Usage

**Streamlit dashboard** (upload a video or use a webcam, tune thresholds live):
```bash
streamlit run app.py
```

**Command-line version** (edit `SOURCE` at the top of the file: a video path, or `0` for a webcam):
```bash
python fall_detection_system.py
```
Press `q` to quit. Safe zones are configured in the `SAFE_ZONES` list in this script.

**Evaluation** on labeled clips (filenames starting with `fall` count as falls, `adl` as normal activity):
```bash
python evaluate.py clips_test
python evaluate.py clips_tune --drop 30 --torso-angle 50    # try different thresholds without editing code
```

On some Windows machines the webcam shows a black frame with OpenCV's default backend. If that happens, open it with `cv2.VideoCapture(0, cv2.CAP_DSHOW)`.

### Email alerts

Email alerts are off by default. To enable them, use a Gmail **App Password** (not your normal password). In the Streamlit app, enter it in the sidebar. **Never commit credentials to the repository.**

## Deploying the Streamlit app

`app.py` has a `PUBLIC_DEMO` switch near the top. With `PUBLIC_DEMO = True` (the default) the app is upload-only: no webcam, sound or email options, which is what you want on a public server. For local use with a webcam, sound and email alerts, set `PUBLIC_DEMO = False`.

To deploy on [Streamlit Community Cloud](https://share.streamlit.io):
1. Push `app.py`, `fall_core.py`, `requirements.txt` and `packages.txt` to the root of a GitHub repo.
2. Sign in at share.streamlit.io with GitHub and choose **Create app**.
3. Select the repo, the branch, and `app.py` as the main file.
4. Under Advanced settings pick Python 3.11 or 3.12, then deploy.

The first build takes several minutes, and the first video run also downloads the model weights.

Live demo: _add your app URL here once deployed_

## Dataset

Evaluated with the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) (30 fall and 40 daily-activity sequences). Only the camera 0 RGB videos (`*-cam0.mp4`, a view parallel to the floor) are used. The videos are **not** included in this repository; download them from the dataset page.

The dataset is licensed CC BY-NC-SA 4.0 for non-commercial academic use. If you use it, please cite:

> Kwolek, B., Kepski, M. *Human fall detection on embedded platform using depth maps and wireless accelerometer.* Computer Methods and Programs in Biomedicine, 117(3), 2014, pp. 489-501.

## Results

All results use the **default thresholds listed above, with no tuning**. A clip counts as "detected" if the system raises at least one fall alert. Clips are the camera 0 videos from the UR Fall Detection Dataset.

| Clip set | Fall clips | ADL clips | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `fall-01` to `fall-10`, `adl-01` to `adl-10` | 10 | 10 | 90.0% | 100.0% | 80.0% | 88.9% |

In detail: 8 of 10 falls detected, 0 false alarms on 10 daily-activity clips (confusion matrix: TP 8, FN 2, FP 0, TN 10).

Several daily-activity clips reached torso angles of about 90 degrees without triggering an alert (`adl-04`, `adl-05`, `adl-06`), because the hips never dropped quickly. This is the effect the "sudden drop" requirement is designed to produce.

**Missed falls:**
- `fall-03`: no fast hip drop detected and the torso angle peaked at only about 33 degrees.
- `fall-06`: the torso reached about 89 degrees, but no fast hip drop was detected.

**Reproduce:**
```bash
python evaluate.py clips_tune     # fall-01..10, adl-01..10
```

Caveat: these clips come from one lab setting, so the numbers say little about other rooms, cameras, or people. With 10 clips per class, one clip changes recall by 10 percentage points.

## Limitations

- **Evaluated on a subset**: the figures above cover clips 01 to 10 of each class only (20 of the 70 clips in the dataset); performance on the remaining clips is lower.
- **Rule-based, so it is sensitive to camera setup.** Pixel thresholds depend on video resolution and how far the person is from the camera; expect to re-tune for a new camera.
- **Gradual falls** (for example sliding down a wall) may not produce a fast enough hip drop and can be missed.
- **Intentional quick drops to the floor** (for example dropping into a push-up) can look like a fall.
- **Small, single-environment evaluation**: the dataset was recorded in one lab with staged falls, so performance on real homes, other cameras, or real (unstaged) falls is unknown.
- **Single-person logic**: one detector state is shared across people in frame.
- Safe zones are available in the command-line script but not yet in the Streamlit app.
- This is a student project and is **not a certified safety or medical device**.

## Future work

- Safe-zone drawing in the Streamlit app
- Per-person tracking for multi-person scenes
- Learned classifier on pose sequences to complement the rules
- SMS or Telegram alerts

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the pretrained pose model
- UR Fall Detection Dataset (Kwolek and Kepski, 2014)
