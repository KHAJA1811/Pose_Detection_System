# AI-Based Pose Detection System

A real-time posture monitoring system using MediaPipe and OpenCV.

## Quick Start

```bash
cd pose_detection_system
pip install -r requirements.txt
python main.py
```

## Keyboard Controls

| Key | Action |
|-----|--------|
| `E` | Switch to **Educational Mode** (student alerts) |
| `M` | Switch to **Medical Mode** (continuous alignment monitoring) |
| `Q` | Quit |

## Features

### Educational Mode
- Detects full-body posture in real time
- Gives a **visual alert** ("Bad Posture" in red) on screen
- Plays a **beep sound** and **speaks "Please sit straight"** when bad posture is detected
- 4-second cooldown between alerts to avoid spam
- Shows a countdown timer for the next alert

### Medical Mode
- Uses a higher-accuracy pose model
- Continuously monitors: shoulder alignment, lateral spine lean, head-forward posture, and ear-over-shoulder alignment
- Shows a live **metrics panel** with numeric alignment values
- Color-coded per-metric status (green = OK, red = issue)
- Speaks alerts for each detected misalignment

## Posture Checks

| Check | What it detects |
|-------|-----------------|
| Shoulder tilt | Uneven shoulders (one higher than the other) |
| Lateral lean | Body leaning sideways |
| Head forward posture | Neck craning forward (text neck) |
| Slouching | Rounded back / collapsed torso |
| Ear-shoulder alignment | (Medical mode) Head displaced from spine axis |

## File Structure

```
pose_detection_system/
├── main.py               # Entry point — webcam capture & mode switching
├── posture_detection.py  # MediaPipe processing & posture analysis logic
├── alert.py              # Beep sound + text-to-speech alerts with cooldown
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Linux Audio Setup (optional)

For the best experience on Linux, install system audio packages:

```bash
sudo apt install espeak alsa-utils
# or
sudo apt install festival
```

## Troubleshooting

- **Camera not found**: Change `WEBCAM_INDEX` in `main.py` (try 0, 1, 2)
- **No TTS voice**: Install `espeak` on Linux, or ensure speakers are on
- **Low FPS**: Lower the resolution in `main.py` or use `model_complexity=0` in `posture_detection.py`
- **Mediapipe install fails**: Ensure Python 3.9–3.11 and try `pip install mediapipe --upgrade`
