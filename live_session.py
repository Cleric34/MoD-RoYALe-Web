"""Mode B — LIVE OPS physical Android phone gameplay session manager."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from action_executor import ActionExecutor
from device_manager import DeviceManager
from match_recorder import MatchRecorder
from model_adapter import ModelAdapter
from perception_adapter import PerceptionAdapter
from screen_capture import ScreenCapture
from sim.arena import ARENA_H, ARENA_W


class LiveSessionManager:
    """Runs autonomous phone gameplay ONLY when device, capture, and trained model are ready."""

    def __init__(
        self,
        device_mgr: DeviceManager,
        capture: ScreenCapture,
        perception: PerceptionAdapter,
        executor: ActionExecutor,
        model_adapter: ModelAdapter,
        recorder: MatchRecorder,
    ) -> None:
        self.device_mgr = device_mgr
        self.capture = capture
        self.perception = perception
        self.executor = executor
        self.model = model_adapter
        self.recorder = recorder

        self.active: bool = False
        self.match_id: Optional[str] = None
        self.start_time: Optional[float] = None
        self.trace: List[Dict[str, Any]] = []
        self.heatmap = np.zeros((ARENA_H, ARENA_W), dtype=np.int32)
        self.last_decision: Optional[Dict[str, Any]] = None
        self.last_obs_ts: Optional[float] = None
        self.last_error: Optional[str] = None
        self._task: Optional[asyncio.Task] = None

    def start(self) -> Dict[str, Any]:
        dev = self.device_mgr.status()
        if not dev["connected"] or not dev["selected_serial"]:
            return {"ok": False, "error": "Cannot start LIVE OPS: No authorized USB device connected."}
        if not self.model.loaded:
            return {"ok": False, "error": "Cannot start LIVE OPS: MODEL NOT LOADED."}
        if self.active:
            return {"ok": True, "match_id": self.match_id, "already_running": True}

        self.match_id = self.recorder.new_match_id("live")
        self.start_time = time.time()
        self.trace = []
        self.heatmap.fill(0)
        self.last_decision = None
        self.last_error = None
        self.perception.reset()
        self.executor.reset()
        self.active = True
        self._task = asyncio.create_task(self._loop(dev["selected_serial"]))
        return {"ok": True, "match_id": self.match_id, "mode": "live"}

    async def stop(self, reason: str = "Stopped by user") -> Dict[str, Any]:
        self.active = False
        self.executor.stop()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self.match_id and self.trace:
            dur = time.time() - (self.start_time or time.time())
            self.recorder.save_match("live", self.trace, reason, dur, self.match_id)
        return {"ok": True, "match_id": self.match_id, "reason": reason}

    async def _loop(self, serial: str) -> None:
        hx = torch.zeros(1, 1, self.model.agent.hidden_size, device=self.model.device)
        while self.active:
            dev = self.device_mgr.status()
            if not dev["connected"] or dev["selected_serial"] != serial:
                self.last_error = "Device disconnected mid-match."
                await self.stop("INTERRUPTED: Device disconnected")
                break

            frame = await asyncio.to_thread(self.capture.grab_frame, serial)
            if frame is None:
                self.last_error = self.capture.last_error or "Frame capture failed."
                await asyncio.sleep(0.5)
                continue

            fh, fw = frame.shape[:2]
            grid, hand_ids, scalars, is_spell = self.perception.process_frame(frame)
            self.last_obs_ts = time.time()

            c_mask = torch.ones((1, 5), dtype=torch.bool)
            t_mask = torch.zeros((1, 4, ARENA_H, ARENA_W), dtype=torch.bool)
            for i in range(4):
                if is_spell[i]:
                    t_mask[0, i, :, :] = True
                else:
                    t_mask[0, i, 1:15, :] = True

            pred, hx = await asyncio.to_thread(
                self.model.infer, grid, hand_ids, scalars, c_mask, t_mask, hx
            )
            executed = False
            if not pred["is_wait"] and pred["tile_x"] is not None and pred["tile_y"] is not None:
                cx, cy = self.perception.card_slot_to_screen(pred["card_slot"], fw, fh)
                ax, ay = self.perception.tile_to_screen(pred["tile_x"], pred["tile_y"], fw, fh)
                executed = await asyncio.to_thread(
                    self.executor.execute_tap, serial, cx, cy, ax, ay, fw, fh
                )
                if executed:
                    self.heatmap[pred["tile_y"], pred["tile_x"]] += 1

            t_rel = round(time.time() - (self.start_time or time.time()), 2)
            entry = {
                "time": t_rel,
                "state": {"elixir": [0.0, round(float(scalars[0] * 10.0), 1)], "units": []},
                "decision": {
                    "action": None
                    if pred["is_wait"]
                    else {"card": f"slot_{pred['card_slot']}", "x": pred["tile_x"], "y": pred["tile_y"]},
                    "source": "trained_model",
                    "card_probs": pred["card_probs"],
                },
                "executed": executed,
                "outcome": "ADB tap executed" if executed else "WAIT",
            }
            self.trace.append(entry)
            self.last_decision = {**pred, "time": t_rel, "executed": executed}
            await asyncio.sleep(0.5)

    def status(self) -> Dict[str, Any]:
        dev = self.device_mgr.status()
        obs_age = round(time.time() - self.last_obs_ts, 2) if self.last_obs_ts else None
        return {
            "active": self.active,
            "mode": "live",
            "match_id": self.match_id,
            "elapsed_seconds": round(time.time() - self.start_time, 1) if self.active and self.start_time else 0.0,
            "device": dev,
            "capture": self.capture.status(),
            "perception": self.perception.status(),
            "model": self.model.status(),
            "executor": self.executor.status(),
            "observation_age_s": obs_age,
            "last_decision": self.last_decision,
            "heatmap": self.heatmap.tolist() if self.active else None,
            "has_completed_trace": self.recorder.get_last("live") is not None,
            "error": self.last_error,
        }
