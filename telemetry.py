"""WebSocket telemetry broadcaster (LIVE OPS only, 1 Hz)."""

from __future__ import annotations

import asyncio
from typing import Set

from fastapi import WebSocket

from live_session import LiveSessionManager


class TelemetryHub:
    def __init__(self, live_mgr: LiveSessionManager) -> None:
        self.live_mgr = live_mgr
        self.clients: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def stream_loop(self) -> None:
        while True:
            if self.clients:
                payload = self.live_mgr.status()
                dead = []
                for ws in list(self.clients):
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    self.disconnect(ws)
            await asyncio.sleep(1.0)
