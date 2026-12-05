"""Perception adapter reusing model/bridge/live_agent.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
MODEL_REPO_DIR = ROOT_DIR / "model"
if str(MODEL_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_REPO_DIR))

from bridge.live_agent import (  # noqa: E402
    ARENA_BOX,
    CARD_SLOTS,
    SCREEN_H,
    SCREEN_W,
    frame_to_obs,
    load_card_cnn,
    load_unit_detector,
)
from sim.arena import ARENA_H, ARENA_W  # noqa: E402


class PerceptionAdapter:
    """Converts captured Android frames into ClashRoyaleAgent observations."""

    def __init__(self) -> None:
        card_ckpt = self._resolve_ckpt("card_cnn.pt")
        unit_ckpt = self._resolve_ckpt("unit_detector.pt")
        self.card_cnn = load_card_cnn(str(card_ckpt)) if card_ckpt else None
        self.unit_detector = load_unit_detector(str(unit_ckpt)) if unit_ckpt else None
        self.card_cnn_path = str(card_ckpt) if card_ckpt else None
        self.unit_detector_path = str(unit_ckpt) if unit_ckpt else None
        self.prev_grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)

    @staticmethod
    def _resolve_ckpt(filename: str) -> Path | None:
        for d in (ROOT_DIR / "checkpoints", MODEL_REPO_DIR / "checkpoints"):
            p = d / filename
            if p.is_file():
                return p
        return None

    def reset(self) -> None:
        self.prev_grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[bool]]:
        grid, hand_ids, scalars, is_spell = frame_to_obs(
            frame, self.prev_grid, self.card_cnn, self.unit_detector
        )
        self.prev_grid = grid.copy()
        return grid, hand_ids, scalars, is_spell

    def tile_to_screen(self, tx: int, ty: int, frame_w: int, frame_h: int) -> Tuple[int, int]:
        sx = frame_w / SCREEN_W
        sy = frame_h / SCREEN_H
        l, t, r, b = ARENA_BOX
        px = int((l + (tx + 0.5) / ARENA_W * (r - l)) * sx)
        py = int((b - (ty + 0.5) / ARENA_H * (b - t)) * sy)
        return px, py

    def card_slot_to_screen(self, slot: int, frame_w: int, frame_h: int) -> Tuple[int, int]:
        cx, cy = CARD_SLOTS[slot]
        return int(cx * frame_w / SCREEN_W), int(cy * frame_h / SCREEN_H)

    def status(self) -> Dict[str, Any]:
        return {
            "ready": self.card_cnn is not None and self.unit_detector is not None,
            "card_cnn_loaded": self.card_cnn is not None,
            "card_cnn_path": self.card_cnn_path,
            "unit_detector_loaded": self.unit_detector is not None,
            "unit_detector_path": self.unit_detector_path,
        }
