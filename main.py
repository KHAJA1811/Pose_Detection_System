"""
main.py
-------
AI-Based Pose Detection System
================================
Entry point for the real-time posture monitoring application.

Controls:
  E  – Switch to Educational Mode (student posture alerts)
  M  – Switch to Medical Mode (continuous alignment monitoring)
  Q  – Quit

Usage:
  python main.py

Requirements:
  pip install -r requirements.txt
"""

import cv2
import time
import sys

from posture_detection import PostureDetector
from alert import AlertManager


# ─── Configuration ────────────────────────────────────────────────────────────

WEBCAM_INDEX = 0          # Change to 1, 2, etc. if your webcam isn't the default
ALERT_COOLDOWN_SEC = 4    # Seconds between repeated posture alerts
INITIAL_MODE = "educational"   # "educational" or "medical"

# How many consecutive bad-posture frames before triggering an alert
# (avoids triggering on momentary movements)
BAD_POSTURE_FRAME_THRESHOLD = 15


# ─── Helpers ──────────────────────────────────────────────────────────────────

def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam and apply optimised capture settings."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera at index {index}.")
        print("  • Check that your webcam is connected.")
        print("  • Try changing WEBCAM_INDEX in main.py (e.g. 0, 1, 2).")
        sys.exit(1)

    # Request a reasonable resolution for performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # Target 30 FPS from the camera
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def compute_fps(prev_time: float) -> tuple[float, float]:
    """Compute FPS and return (fps, new_prev_time)."""
    now = time.time()
    elapsed = now - prev_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, now


# ─── Main Loop ────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  AI-Based Pose Detection System")
    print("  Press  E = Educational Mode")
    print("         M = Medical Mode")
    print("         Q = Quit")
    print("=" * 60)

    # Initialise camera
    cap = open_camera(WEBCAM_INDEX)

    # Start with the configured mode
    current_mode = INITIAL_MODE
    detector = PostureDetector(mode=current_mode)
    alerter = AlertManager(cooldown_seconds=ALERT_COOLDOWN_SEC)

    # FPS tracking
    prev_time = time.time()

    # Bad-posture frame counter (for threshold-based alerting)
    bad_posture_streak = 0

    print(f"\n[INFO] Starting in {current_mode.capitalize()} mode …")
    print("[INFO] Camera opened. Waiting for pose …\n")

    while True:
        # ── Read frame ───────────────────────────────────────────────────────
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame. Retrying …")
            time.sleep(0.05)
            continue

        # Mirror the frame for a natural selfie-camera feel
        frame = cv2.flip(frame, 1)

        # ── Pose detection ───────────────────────────────────────────────────
        results = detector.process_frame(frame)

        # ── Skeleton overlay ─────────────────────────────────────────────────
        detector.draw_skeleton(frame, results)

        # ── Posture analysis ─────────────────────────────────────────────────
        analysis = detector.analyze_posture(results, frame.shape)

        # ── Compute FPS ──────────────────────────────────────────────────────
        fps, prev_time = compute_fps(prev_time)

        # ── On-screen annotations ────────────────────────────────────────────
        frame = detector.draw_posture_feedback(frame, analysis, current_mode, fps)

        # ── Alert logic ──────────────────────────────────────────────────────
        if not analysis["is_good"]:
            bad_posture_streak += 1
        else:
            bad_posture_streak = 0   # Reset streak when posture is good

        # Fire alert only after N consecutive bad frames (prevents false positives)
        if bad_posture_streak >= BAD_POSTURE_FRAME_THRESHOLD:
            alerter.trigger_alert()

            # Educational mode: show cooldown timer on screen
            if current_mode == "educational":
                cooldown_left = alerter.seconds_until_next_alert()
                if cooldown_left > 0:
                    cd_text = f"Next alert in {cooldown_left:.0f}s"
                    cv2.putText(
                        frame, cd_text,
                        (10, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA,
                    )

        # Medical mode: always show continuous alignment status bar
        if current_mode == "medical":
            _draw_medical_status_bar(frame, analysis)

        # ── Display ──────────────────────────────────────────────────────────
        cv2.imshow("AI Pose Detection System", frame)

        # ── Keyboard controls ────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            print("\n[INFO] Quitting …")
            break

        elif key == ord("e") or key == ord("E"):
            if current_mode != "educational":
                current_mode = "educational"
                bad_posture_streak = 0
                detector.close()
                detector = PostureDetector(mode=current_mode)
                print("[INFO] Switched to Educational Mode")

        elif key == ord("m") or key == ord("M"):
            if current_mode != "medical":
                current_mode = "medical"
                bad_posture_streak = 0
                detector.close()
                detector = PostureDetector(mode=current_mode)
                print("[INFO] Switched to Medical Mode")

    # ── Cleanup ──────────────────────────────────────────────────────────────
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


# ─── Medical mode UI helper ───────────────────────────────────────────────────

def _draw_medical_status_bar(frame, analysis: dict) -> None:
    """
    Draw a continuous alignment status bar at the top of the frame
    specifically for Medical mode — gives an at-a-glance spine health summary.
    """
    metrics = analysis.get("metrics", {})
    h, w = frame.shape[:2]

    bar_items = [
        ("Shoulder", metrics.get("shoulder_tilt_pct", 0), 15),   # (label, value, threshold)
        ("Lean", metrics.get("lateral_lean_pct", 0), 25),
        ("Head", metrics.get("head_forward_pct", 0), 30),
    ]

    x_start = 10
    y_pos = 60
    for label, value, threshold in bar_items:
        color = (0, 200, 0) if value < threshold else (0, 0, 220)
        status = "OK" if value < threshold else "!"
        cv2.putText(
            frame,
            f"{label}: {value:.0f}% [{status}]",
            (x_start, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA,
        )
        x_start += 180


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
