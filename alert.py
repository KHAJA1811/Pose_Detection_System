"""
alert.py
--------
Handles all alert mechanisms for the Pose Detection System.

Provides:
  - Beep sound alert (cross-platform: winsound on Windows, aplay/beep on Linux/macOS)
  - Text-to-speech: says "Please sit straight"
  - Cooldown logic to avoid spamming alerts (configurable seconds)
"""

import time
import threading
import platform
import os


class AlertManager:
    """
    Manages audio (beep) and text-to-speech (TTS) alerts with a cooldown.

    Parameters
    ----------
    cooldown_seconds : int
        Minimum time (seconds) between repeated alerts. Default is 4 seconds.
    """

    def __init__(self, cooldown_seconds: int = 4):
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time: float = 0.0   # Unix timestamp of last alert
        self._os = platform.system()         # "Windows", "Darwin", "Linux"

        # Pre-check TTS availability so we don't crash mid-session
        self._tts_engine = self._init_tts()

    # ─── Initialisation ───────────────────────────────────────────────────────

    def _init_tts(self):
        """
        Attempt to initialise a TTS engine.
        Returns the engine object, or None if unavailable.
        """
        # Try pyttsx3 first (cross-platform, works offline)
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)    # words per minute
            engine.setProperty("volume", 1.0)  # 0.0 – 1.0
            return engine
        except Exception:
            pass

        # Fallback: will use OS-level speech commands in trigger_tts()
        return None

    # ─── Public API ───────────────────────────────────────────────────────────

    def should_alert(self) -> bool:
        """Return True if enough time has passed since the last alert."""
        elapsed = time.time() - self._last_alert_time
        return elapsed >= self.cooldown_seconds

    def trigger_alert(self) -> None:
        """
        Trigger a beep + TTS alert in a background thread.
        Records the current time to enforce the cooldown.
        """
        if not self.should_alert():
            return

        # Mark alert time BEFORE starting thread to prevent rapid re-trigger
        self._last_alert_time = time.time()

        # Run in a daemon thread so it never blocks the video loop
        t = threading.Thread(target=self._run_alert, daemon=True)
        t.start()

    def seconds_until_next_alert(self) -> float:
        """How many seconds remain in the current cooldown (0 if ready)."""
        remaining = self.cooldown_seconds - (time.time() - self._last_alert_time)
        return max(0.0, remaining)

    # ─── Private helpers ──────────────────────────────────────────────────────

    def _run_alert(self) -> None:
        """Runs beep then TTS (blocking, called from background thread)."""
        self._play_beep()
        self._speak("Please sit straight")

    def _play_beep(self) -> None:
        """Play a short beep sound using the best available method."""
        try:
            if self._os == "Windows":
                import winsound
                # frequency=800 Hz, duration=300 ms
                winsound.Beep(800, 300)

            elif self._os == "Darwin":   # macOS
                # Use the built-in 'say' command with a silent word to trigger the bell
                os.system("afplay /System/Library/Sounds/Glass.aiff 2>/dev/null || "
                           "echo -e '\\a'")

            else:   # Linux
                # Try several approaches in order of preference
                if os.system("which aplay > /dev/null 2>&1") == 0:
                    # aplay can play raw PCM; we generate a tiny beep inline with python
                    self._play_linux_beep_aplay()
                else:
                    # Fallback: terminal bell
                    print("\a", end="", flush=True)
        except Exception:
            # Last resort: terminal bell (works everywhere, mostly inaudible)
            print("\a", end="", flush=True)

    def _play_linux_beep_aplay(self) -> None:
        """Generate a 440 Hz sine-wave beep and play via aplay on Linux."""
        try:
            import numpy as np
            import struct

            sample_rate = 22050
            duration = 0.3  # seconds
            freq = 440.0    # Hz

            t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
            wave = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)

            # Write raw PCM to a temporary file then play it
            tmp_path = "/tmp/_pose_beep.raw"
            with open(tmp_path, "wb") as f:
                for sample in wave:
                    f.write(struct.pack("<h", sample))

            os.system(
                f"aplay -r {sample_rate} -f S16_LE -c 1 {tmp_path} > /dev/null 2>&1"
            )
        except Exception:
            print("\a", end="", flush=True)

    def _speak(self, text: str) -> None:
        """
        Convert text to speech.
        Tries pyttsx3 first, then falls back to OS-level commands.
        """
        if self._tts_engine is not None:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
                return
            except Exception:
                pass   # Fall through to OS-level TTS

        # OS-level fallbacks
        try:
            if self._os == "Windows":
                # PowerShell speech synthesis
                ps_cmd = (
                    f'powershell -Command "Add-Type -AssemblyName System.Speech; '
                    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
                    f'.Speak(\\'{text}\\')"'
                )
                os.system(ps_cmd)

            elif self._os == "Darwin":
                # macOS built-in 'say' command
                os.system(f'say "{text}"')

            else:
                # Linux: try espeak or festival
                if os.system("which espeak > /dev/null 2>&1") == 0:
                    os.system(f'espeak "{text}" 2>/dev/null')
                elif os.system("which festival > /dev/null 2>&1") == 0:
                    os.system(f'echo "{text}" | festival --tts 2>/dev/null')
                else:
                    print(f"[TTS] {text}")  # Silent fallback: print to console
        except Exception as e:
            print(f"[TTS fallback] {text}  (error: {e})")
