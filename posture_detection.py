"""
posture_detection.py
--------------------
Handles MediaPipe Pose processing and posture analysis logic.
Detects full body landmarks, analyzes posture quality,
and identifies issues like slouching or uneven shoulders.
"""

import cv2
import mediapipe as mp
import numpy as np


# Initialize MediaPipe Pose solution
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ─── Landmark Index Constants ─────────────────────────────────────────────────
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_KNEE = 25
RIGHT_KNEE = 26


class PostureDetector:
    """
    Wraps MediaPipe Pose and implements posture-quality analysis.

    Attributes
    ----------
    mode : str
        Either "educational" or "medical".
    pose : mp.solutions.pose.Pose
        The MediaPipe Pose model instance.
    """

    def __init__(self, mode: str = "educational"):
        self.mode = mode.lower()

        # Create MediaPipe Pose model
        # min_detection_confidence – minimum confidence to consider a detection valid
        # min_tracking_confidence  – minimum confidence to keep tracking (avoids re-detection)
        # model_complexity 1 = balanced accuracy/speed; use 2 for medical mode
        complexity = 2 if self.mode == "medical" else 1
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    # ─── Core Processing ──────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray):
        """
        Run MediaPipe Pose on a single BGR frame.

        Returns
        -------
        results : MediaPipe Pose results object (or None)
        """
        # MediaPipe expects RGB; convert in-place for speed
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False          # prevents unnecessary copy
        results = self.pose.process(rgb)
        rgb.flags.writeable = True
        return results

    def draw_skeleton(self, frame: np.ndarray, results) -> np.ndarray:
        """
        Draw pose landmarks and connections onto the frame.

        Uses MediaPipe's built-in drawing utilities with a custom style
        so joints and bones are clearly visible against any background.
        """
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=results.pose_landmarks,
                connections=mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
            )
        return frame

    # ─── Posture Analysis ─────────────────────────────────────────────────────

    def analyze_posture(self, results, frame_shape: tuple) -> dict:
        """
        Analyse posture quality from landmark positions.

        Returns a dict with:
            is_good        : bool  – overall posture verdict
            issues         : list  – human-readable issue strings
            metrics        : dict  – raw computed values for display
        """
        issues = []
        metrics = {}

        if not results.pose_landmarks:
            return {"is_good": False, "issues": ["No pose detected"], "metrics": {}}

        lm = results.pose_landmarks.landmark
        h, w = frame_shape[:2]

        # Extract key landmark pixel coordinates
        def px(idx):
            return np.array([lm[idx].x * w, lm[idx].y * h])

        l_shoulder = px(LEFT_SHOULDER)
        r_shoulder = px(RIGHT_SHOULDER)
        l_hip = px(LEFT_HIP)
        r_hip = px(RIGHT_HIP)
        nose = px(NOSE)
        l_ear = px(LEFT_EAR)
        r_ear = px(RIGHT_EAR)

        # ── 1. Shoulder Evenness ──────────────────────────────────────────────
        # Healthy: shoulders at nearly the same vertical height.
        shoulder_tilt_px = abs(l_shoulder[1] - r_shoulder[1])
        shoulder_width_px = abs(l_shoulder[0] - r_shoulder[0]) + 1  # avoid /0
        shoulder_tilt_ratio = shoulder_tilt_px / shoulder_width_px
        metrics["shoulder_tilt_pct"] = round(shoulder_tilt_ratio * 100, 1)

        # Threshold: tilt > 15% of shoulder width is considered uneven
        if shoulder_tilt_ratio > 0.15:
            issues.append("Uneven shoulders")

        # ── 2. Spine Alignment (slouch detection) ────────────────────────────
        # Use mid-shoulder and mid-hip points to estimate trunk lean.
        mid_shoulder = (l_shoulder + r_shoulder) / 2
        mid_hip = (l_hip + r_hip) / 2

        # Forward lean: if shoulders are notably in front of hips (x-axis in image)
        lateral_offset = abs(mid_shoulder[0] - mid_hip[0])
        trunk_height = abs(mid_shoulder[1] - mid_hip[1]) + 1
        lean_ratio = lateral_offset / trunk_height
        metrics["lateral_lean_pct"] = round(lean_ratio * 100, 1)

        if lean_ratio > 0.25:
            issues.append("Lateral spine lean")

        # ── 3. Head/Neck Position ─────────────────────────────────────────────
        # Head forward posture: nose significantly in front of shoulder midpoint.
        head_forward = nose[0] - mid_shoulder[0]       # positive = forward in frame
        head_forward_ratio = abs(head_forward) / (shoulder_width_px + 1)
        metrics["head_forward_pct"] = round(head_forward_ratio * 100, 1)

        if head_forward_ratio > 0.3:
            issues.append("Head forward posture / neck strain")

        # ── 4. Vertical Slouch (rounded back) ────────────────────────────────
        # If the shoulders are unusually low relative to the hips (person hunching)
        # we measure the vertical distance between mid-shoulder and mid-hip.
        torso_vertical = mid_hip[1] - mid_shoulder[1]   # positive = shoulder above hip
        # Normalise by frame height so it's resolution-independent
        torso_ratio = torso_vertical / h
        metrics["torso_height_ratio"] = round(torso_ratio, 3)

        # A very short torso ratio suggests the person is rounded / slouching
        if torso_ratio < 0.12:
            issues.append("Slouching / rounded back detected")

        # ── 5. Medical Mode: ear-shoulder alignment ───────────────────────────
        if self.mode == "medical":
            # In an ideal upright posture the ear should be above the shoulder.
            mid_ear = (l_ear + r_ear) / 2
            ear_shoulder_x_diff = abs(mid_ear[0] - mid_shoulder[0])
            ear_ratio = ear_shoulder_x_diff / (shoulder_width_px + 1)
            metrics["ear_shoulder_offset_pct"] = round(ear_ratio * 100, 1)

            if ear_ratio > 0.25:
                issues.append("Head/neck misalignment (ear not over shoulder)")

        is_good = len(issues) == 0
        return {"is_good": is_good, "issues": issues, "metrics": metrics}

    # ─── On-Screen Annotations ────────────────────────────────────────────────

    def draw_posture_feedback(
        self,
        frame: np.ndarray,
        analysis: dict,
        mode: str,
        fps: float,
    ) -> np.ndarray:
        """
        Overlay posture status, mode label, FPS, and issue list on the frame.
        """
        h, w = frame.shape[:2]

        # ── Status banner (top centre) ────────────────────────────────────────
        is_good = analysis["is_good"]
        status_text = "Good Posture" if is_good else "Bad Posture"
        status_color = (0, 200, 0) if is_good else (0, 0, 220)   # green or red (BGR)
        status_bg = (0, 60, 0) if is_good else (0, 0, 80)

        # Filled rectangle behind status text
        cv2.rectangle(frame, (w // 2 - 130, 12), (w // 2 + 130, 48), status_bg, -1)
        cv2.putText(
            frame, status_text,
            (w // 2 - 120, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2, cv2.LINE_AA,
        )

        # ── Mode label (top-left) ─────────────────────────────────────────────
        mode_label = f"Mode: {mode.capitalize()}"
        cv2.putText(
            frame, mode_label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 0), 2, cv2.LINE_AA,
        )

        # ── FPS counter (top-right) ───────────────────────────────────────────
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame, fps_text,
            (w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA,
        )

        # ── Issue list (left side) ────────────────────────────────────────────
        issues = analysis.get("issues", [])
        if issues:
            y_offset = 80
            cv2.putText(
                frame, "Issues detected:",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 220), 1, cv2.LINE_AA,
            )
            for i, issue in enumerate(issues):
                y_offset += 24
                cv2.putText(
                    frame, f"  • {issue}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 60, 200), 1, cv2.LINE_AA,
                )

        # ── Medical mode metrics panel (bottom-left) ──────────────────────────
        if mode == "medical":
            metrics = analysis.get("metrics", {})
            y_start = h - 130
            cv2.rectangle(frame, (5, y_start - 10), (260, h - 5), (20, 20, 20), -1)
            cv2.putText(
                frame, "Alignment Metrics:",
                (10, y_start + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
            )
            metric_lines = [
                f"Shoulder tilt : {metrics.get('shoulder_tilt_pct', 0):.1f}%",
                f"Lateral lean  : {metrics.get('lateral_lean_pct', 0):.1f}%",
                f"Head forward  : {metrics.get('head_forward_pct', 0):.1f}%",
                f"Ear-shoulder  : {metrics.get('ear_shoulder_offset_pct', 0):.1f}%",
            ]
            for i, line in enumerate(metric_lines):
                cv2.putText(
                    frame, line,
                    (10, y_start + 32 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 200, 255), 1, cv2.LINE_AA,
                )

        # ── Keyboard shortcut hint (bottom-right) ─────────────────────────────
        hints = ["[E] Educational  [M] Medical  [Q] Quit"]
        cv2.putText(
            frame, hints[0],
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA,
        )

        return frame

    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()
