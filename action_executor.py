"""Safe ADB touch action executor with bounds validation and emergency stop."""

from __future__ import annotations

import subprocess
import time
from typing import Any, Dict, Optional


class ActionExecutor:
    """Executes validated card + arena tap inputs on an authorized ADB device."""

    def __init__(self) -> None:
        self.emergency_stopped: bool = False
        self.last_status: str = "IDLE"
        self.last_error: Optional[str] = None

    def reset(self) -> None:
        self.emergency_stopped = False
        self.last_status = "IDLE"
        self.last_error = None

    def stop(self) -> None:
        self.emergency_stopped = True
        self.last_status = "STOPPED"

    def execute_tap(
        self,
        serial: str,
        card_px: int,
        card_py: int,
        arena_px: int,
        arena_py: int,
        frame_w: int,
        frame_h: int,
    ) -> bool:
        if self.emergency_stopped:
            self.last_status = "BLOCKED_EMERGENCY_STOP"
            return False
        if not (0 <= card_px < frame_w and 0 <= card_py < frame_h):
            self.last_status = "INVALID_CARD_COORDS"
            return False
        if not (0 <= arena_px < frame_w and 0 <= arena_py < frame_h):
            self.last_status = "INVALID_ARENA_COORDS"
            return False

        try:
            subprocess.check_call(
                ["adb", "-s", serial, "shell", "input", "tap", str(card_px), str(card_py)],
                timeout=2,
            )
            time.sleep(0.12)
            if self.emergency_stopped:
                self.last_status = "ABORTED_MID_TAP"
                return False
            subprocess.check_call(
                ["adb", "-s", serial, "shell", "input", "tap", str(arena_px), str(arena_py)],
                timeout=2,
            )
            self.last_status = "EXECUTED"
            self.last_error = None
            return True
        except Exception as exc:
            self.last_status = "ERROR"
            self.last_error = str(exc)
            return False

    def status(self) -> Dict[str, Any]:
        return {
            "status": self.last_status,
            "emergency_stopped": self.emergency_stopped,
            "error": self.last_error,
        }
