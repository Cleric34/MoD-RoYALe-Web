"""Reusable ClashRoyaleAgent loader and inference adapter."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

ROOT_DIR = Path(__file__).resolve().parent
MODEL_REPO_DIR = ROOT_DIR / "model"
if str(MODEL_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_REPO_DIR))

from model.agent import ClashRoyaleAgent  # noqa: E402
from sim.arena import ARENA_H, ARENA_W  # noqa: E402


class ModelAdapter:
    """Loads a trained ClashRoyaleAgent checkpoint once and runs eval-mode inference."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.agent: Optional[ClashRoyaleAgent] = None
        self.checkpoint_path: Optional[str] = None
        self.loaded: bool = False
        self.param_count: int = ClashRoyaleAgent().count_parameters()
        self.last_latency_ms: Optional[float] = None
        self.error: Optional[str] = None
        self.discover_and_load()

    def find_checkpoint(self) -> Optional[Path]:
        search_dirs = [ROOT_DIR / "checkpoints", MODEL_REPO_DIR / "checkpoints"]
        for d in search_dirs:
            if d.is_dir():
                pts = list(d.glob("agent_epoch_*.pt"))
                if pts:
                    def _epoch_num(p: Path) -> int:
                        m = re.search(r"(\d+)", p.stem)
                        return int(m.group(1)) if m else 0
                    return max(pts, key=_epoch_num)
                other_pts = sorted(p for p in d.glob("*.pt") if p.name not in ("card_cnn.pt", "unit_detector.pt"))
                if other_pts:
                    return other_pts[-1]
        return None

    def load_training_history(self) -> List[Dict[str, Any]]:
        for p in (ROOT_DIR / "logs" / "metrics.json", MODEL_REPO_DIR / "logs" / "metrics.json"):
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    hist = data.get("history", [])
                    if not isinstance(hist, list):
                        return []
                    out = []
                    for row in hist:
                        wr = float(row.get("win_rate", 0.0))
                        out.append(
                            {
                                "epoch": row.get("epoch"),
                                "win_rate": round(wr * 100.0, 2) if wr <= 1.0 else wr,
                                "average_reward": float(row.get("average_reward", row.get("avg_reward", 0.0))),
                                "avg_damage": float(row.get("avg_damage", 0.0)),
                            }
                        )
                    return out
                except Exception:
                    return []
        return []

    def discover_and_load(self) -> bool:
        ckpt = self.find_checkpoint()
        if ckpt is None:
            self.loaded = False
            self.agent = None
            self.checkpoint_path = None
            self.error = (
                "MODEL NOT LOADED: No trained .pt checkpoint found in checkpoints/ "
                "or model/checkpoints/ (expected e.g. checkpoints/agent_epoch_42.pt)."
            )
            return False

        try:
            agent = ClashRoyaleAgent().to(self.device)
            state = torch.load(str(ckpt), map_location=self.device, weights_only=True)
            agent.load_state_dict(state)
            agent.eval()
            self.agent = agent
            self.checkpoint_path = str(ckpt)
            self.loaded = True
            self.param_count = agent.count_parameters()
            self.error = None
            return True
        except Exception as exc:
            self.loaded = False
            self.agent = None
            self.checkpoint_path = str(ckpt)
            self.error = f"Failed to load checkpoint {ckpt}: {exc}"
            return False

    def status(self) -> Dict[str, Any]:
        history = self.load_training_history()
        return {
            "loaded": self.loaded,
            "status": "MODEL READY" if self.loaded else "MODEL NOT LOADED",
            "architecture": "ClashRoyaleAgent (Spatial CNN + Card/Scalar MLP -> GRU(256) -> FCN)",
            "parameter_count": self.param_count,
            "checkpoint_path": self.checkpoint_path,
            "device": str(self.device),
            "last_latency_ms": self.last_latency_ms,
            "training_history": history,
            "latest_metrics": history[-1] if history else None,
            "error": self.error,
        }

    def infer(
        self,
        grid: np.ndarray,
        hand_ids: np.ndarray,
        scalars: np.ndarray,
        card_mask: torch.Tensor,
        tile_mask: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        deterministic: bool = True,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        if not self.loaded or self.agent is None:
            raise RuntimeError(self.error or "MODEL NOT LOADED")

        t0 = time.perf_counter()
        with torch.no_grad():
            g_t = torch.from_numpy(grid).unsqueeze(0).to(self.device)
            h_t = torch.from_numpy(hand_ids).unsqueeze(0).to(self.device)
            s_t = torch.from_numpy(scalars).unsqueeze(0).to(self.device)
            if hx is None:
                hx = torch.zeros(1, 1, self.agent.hidden_size, device=self.device)

            c_log, t_log, val, next_hx = self.agent(g_t, h_t, s_t, hx)
            masked_c = c_log.masked_fill(~card_mask.to(self.device), -1e9)
            c_probs = torch.softmax(masked_c, dim=-1).squeeze(0).cpu().tolist()
            if deterministic:
                c_idx = int(masked_c.argmax(dim=-1).item())
            else:
                c_idx = int(Categorical(logits=masked_c).sample().item())

            tx, ty = None, None
            if c_idx < 4:
                t_logits = t_log[0, c_idx].masked_fill(~tile_mask[0, c_idx].to(self.device), -1e9)
                t_idx = int(t_logits.flatten().argmax().item())
                ty, tx = divmod(t_idx, ARENA_W)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_latency_ms = latency_ms
        return (
            {
                "card_slot": c_idx,
                "is_wait": c_idx == 4,
                "tile_x": tx,
                "tile_y": ty,
                "value": round(float(val.item()), 4),
                "card_probs": [round(float(p), 4) for p in c_probs],
                "latency_ms": latency_ms,
            },
            next_hx,
        )
