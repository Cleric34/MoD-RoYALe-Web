"""Android device screen capture via ADB screencap (or scrcpy availability check)."""

from __future__ import annotations

import io
import subprocess
import time
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image


class ScreenCapture:
    """Grabs RGB frames from an authorized ADB device serial."""

    def __init__(self) -> None:
        self.active: bool = False
        self.fps: float = 0.0
        self.last_frame_ts: Optional[float] = None
        self.last_error: Optional[str] = None

    def grab_frame(self, serial: str) -> Optional[np.ndarray]:
        t0 = time.perf_counter()
        try:
            raw = subprocess.check_output(
                ["adb", "-s", serial, "exec-out", "screencap", "-p"], timeout=3
            )
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            arr = np.array(img, dtype=np.uint8)
            dt = max(1e-3, time.perf_counter() - t0)
            self.fps = round(1.0 / dt, 2)
            self.last_frame_ts = time.time()
            self.active = True
            self.last_error = None
            return arr
        except Exception as exc:
            self.active = False
            self.last_error = str(exc)
            return None

    def status(self) -> Dict[str, Any]:
        return {
            "active": self.active,
            "fps": self.fps,
            "last_frame_ts": self.last_frame_ts,
            "error": self.last_error,
        }
