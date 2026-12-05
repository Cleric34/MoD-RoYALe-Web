"""Separate match trace storage for Arena Demo and LIVE OPS."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional


class MatchRecorder:
    """Keeps Arena and LIVE OPS match traces strictly separated."""

    def __init__(self) -> None:
        self.arena_matches: Dict[str, Dict[str, Any]] = {}
        self.live_matches: Dict[str, Dict[str, Any]] = {}
        self.last_arena_id: Optional[str] = None
        self.last_live_id: Optional[str] = None

    def new_match_id(self, mode: str) -> str:
        return f"{mode}_{uuid.uuid4().hex[:8]}"

    def save_match(
        self,
        mode: str,
        trace: List[Dict[str, Any]],
        result: Optional[str],
        duration: Optional[float],
        match_id: Optional[str] = None,
    ) -> str:
        mid = match_id or self.new_match_id(mode)
        record = {
            "match_id": mid,
            "mode": mode,
            "trace": trace,
            "result": result,
            "duration": duration,
        }
        if mode == "live":
            self.live_matches[mid] = record
            self.last_live_id = mid
        else:
            self.arena_matches[mid] = record
            self.last_arena_id = mid
        return mid

    def get_last(self, mode: str) -> Optional[Dict[str, Any]]:
        if mode == "live":
            return self.live_matches.get(self.last_live_id) if self.last_live_id else None
        return self.arena_matches.get(self.last_arena_id) if self.last_arena_id else None
