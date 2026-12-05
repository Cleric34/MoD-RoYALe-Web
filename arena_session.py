"""Mode A — Arena Demo session manager (strictly separated from LIVE OPS)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

ROOT_DIR = Path(__file__).resolve().parent
MODEL_REPO_DIR = ROOT_DIR / "model"
if str(MODEL_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_REPO_DIR))

from sim.arena import ARENA_H, ARENA_W, ArenaSim  # noqa: E402
from sim.cards import CARDS  # noqa: E402
from train.train_ppo import get_masks  # noqa: E402

from match_recorder import MatchRecorder  # noqa: E402
from model_adapter import ModelAdapter  # noqa: E402

FRONTEND_TO_CARD_IDX = {
    "knight": 0,
    "arch": 1,
    "giant": 2,
    "musk": 3,
    "fire": 4,
    "zap": 5,
    "skel": 6,
    "hog": 7,
    "valk": 8,
    "mega": 9,
    "min": 10,
    "pekka": 11,
}
FRONTEND_SPELL_IDS = {"fire", "zap", "arrows", "log", "poison", "rocket"}
FRONTEND_COSTS = {
    "knight": 3, "arch": 3, "giant": 5, "musk": 4, "fire": 4, "zap": 2,
    "skel": 1, "hog": 4, "valk": 4, "mega": 7, "min": 3, "pekka": 7,
}


class ArenaSessionManager:
    """Manages Arena Demo matches using the trained model when loaded, or explicit scripted fallback."""

    def __init__(self, model_adapter: ModelAdapter, recorder: MatchRecorder) -> None:
        self.model = model_adapter
        self.recorder = recorder
        self.active: bool = False
        self.match_id: Optional[str] = None
        self.sim: Optional[ArenaSim] = None
        self.hx: Optional[torch.Tensor] = None
        self._visitor_hx: Dict[str, torch.Tensor] = {}

    def start(self) -> Dict[str, Any]:
        self.match_id = self.recorder.new_match_id("arena")
        self.sim = ArenaSim(dt=0.5, max_time=30.0)
        self.sim.reset()
        self.hx = (
            torch.zeros(1, 1, self.model.agent.hidden_size, device=self.model.device)
            if self.model.loaded and self.model.agent is not None
            else None
        )
        self.active = True
        return {
            "match_id": self.match_id,
            "mode": "arena",
            "model_loaded": self.model.loaded,
            "bot_source": "trained_model" if self.model.loaded else "scripted_fallback",
        }

    def infer_action(self) -> Dict[str, Any]:
        if not self.active or self.sim is None:
            return {"ok": False, "error": "Arena session not active."}
        if not self.model.loaded:
            return {
                "ok": False,
                "bot_source": "scripted_fallback",
                "error": "MODEL NOT LOADED; use scripted fallback on client.",
            }
        grid, hand_ids, scalars = self.sim._obs()
        c_mask, t_mask = get_masks(self.sim, self.model.device)
        pred, self.hx = self.model.infer(grid, hand_ids, scalars, c_mask, t_mask, self.hx)
        card_id = self.sim.decks[0][pred["card_slot"]] if not pred["is_wait"] else None
        return {
            "ok": True,
            "match_id": self.match_id,
            "bot_source": "trained_model",
            "card_id": card_id,
            "card_name": CARDS[card_id].name if card_id is not None else "WAIT",
            **pred,
        }

    def stop(self) -> Dict[str, Any]:
        self.active = False
        return {"ok": True, "match_id": self.match_id, "mode": "arena"}

    def decide_from_frontend(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if not self.model.loaded or self.model.agent is None:
            return {"ok": False, "source": "scripted_fallback", "error": "MODEL NOT LOADED"}

        import numpy as np

        grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)
        for u in state.get("units") or []:
            tx = max(0, min(ARENA_W - 1, int(round(float(u.get("x", 9))))))
            # Bot is side=1 at top (y=0..15); mirror y so bot perspective matches agent (bottom)
            raw_y = float(u.get("y", 16))
            ty = max(0, min(ARENA_H - 1, int(round(raw_y))))
            ch = 1 if u.get("side") == 1 else 0
            grid[ch, ty, tx] = min(1.0, grid[ch, ty, tx] + 0.5)
            grid[4, ty, tx] = min(1.0, float(u.get("hp", 500)) / 2000.0)

        for tw in state.get("towers") or []:
            if float(tw.get("hp", 0)) <= 0:
                continue
            tx = max(0, min(ARENA_W - 1, int(round(float(tw.get("x", 9))))))
            ty = max(0, min(ARENA_H - 1, int(round(float(tw.get("y", 16))))))
            ch = 3 if tw.get("side") == 1 else 2
            grid[ch, ty, tx] = min(1.0, float(tw.get("hp", 0)) / max(1.0, float(tw.get("max", 2500))))

        grid[7, 15:17, :] = 1.0
        grid[8, 1:15, :] = 1.0

        hands = state.get("hands") or [[], []]
        bot_hand = hands[1] if len(hands) > 1 else []
        queues = state.get("queues") or [[], []]
        next_card = queues[1][0] if len(queues) > 1 and queues[1] else (bot_hand[0] if bot_hand else "knight")
        hand_slots = (list(bot_hand) + ["knight"] * 4)[:4]
        hand_ids = np.array(
            [FRONTEND_TO_CARD_IDX.get(c, 0) for c in hand_slots] + [FRONTEND_TO_CARD_IDX.get(next_card, 0)],
            dtype=np.int64,
        )

        elixir_arr = state.get("elixir") or [5.0, 5.0]
        bot_elixir = float(elixir_arr[1]) if len(elixir_arr) > 1 else 5.0
        scalars = np.zeros(12, dtype=np.float32)
        scalars[0] = bot_elixir / 10.0
        scalars[1] = min(1.0, float(state.get("time", 0.0)) / 30.0)

        c_mask = torch.ones((1, 5), dtype=torch.bool, device=self.model.device)
        t_mask = torch.zeros((1, 4, ARENA_H, ARENA_W), dtype=torch.bool, device=self.model.device)
        for i, cid in enumerate(hand_slots):
            cost = FRONTEND_COSTS.get(cid, 4)
            if bot_elixir < cost:
                c_mask[0, i] = False
            if cid in FRONTEND_SPELL_IDS:
                t_mask[0, i, :, :] = True
            else:
                t_mask[0, i, 1:15, :] = True

        sid = str(state.get("session_id") or "default")
        if len(self._visitor_hx) > 200 and sid not in self._visitor_hx:
            self._visitor_hx.clear()
        hx = self._visitor_hx.get(sid)
        if hx is None or float(state.get("time", 0.0)) <= 0.6:
            hx = torch.zeros(1, 1, self.model.agent.hidden_size, device=self.model.device)

        pred, next_hx = self.model.infer(grid, hand_ids, scalars, c_mask, t_mask, hx)
        self._visitor_hx[sid] = next_hx
        if pred["is_wait"]:
            return {"ok": True, "action": None, "source": "trained_model", **pred}

        slot = pred["card_slot"]
        chosen_cid = hand_slots[slot]
        tx = float(max(1, min(17, pred["tile_x"])))
        ty_raw = int(pred["tile_y"])
        # For spells, mirror ty so enemy-half targets land on player's side (y > 17)
        ty = float(31 - ty_raw) if chosen_cid in FRONTEND_SPELL_IDS else float(max(1, min(14, ty_raw)))
        return {
            "ok": True,
            "action": {"card": chosen_cid, "x": tx, "y": ty},
            "source": "trained_model",
            **pred,
        }
