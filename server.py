"""FastAPI backend for MoD-RoYALe Genesis / Arena / LIVE OPS / Gemini X-RAY."""

from __future__ import annotations

import asyncio
import os
import secrets
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from action_executor import ActionExecutor
from arena_session import ArenaSessionManager
from device_manager import DeviceManager
from live_session import LiveSessionManager
from match_recorder import MatchRecorder
from model_adapter import ModelAdapter
from perception_adapter import PerceptionAdapter
from screen_capture import ScreenCapture
from telemetry import TelemetryHub
from xray_service import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    XRayAnalyzeRequest,
    XRayAnalyzeResponse,
    analyze_match_async,
)

HTML_PATH = Path(__file__).resolve().parent / "MoD-RoYALe-Genesis-Perception-V2.html"
PUBLIC_READONLY_LIVEOPS = os.environ.get("PUBLIC_READONLY_LIVEOPS", "false").lower() == "true"
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
_xray_rate_buckets: Dict[str, List[float]] = defaultdict(list)


def _check_xray_public_guard(request: Request, req: XRayAnalyzeRequest) -> None:
    is_proxied = bool(request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"))
    if not is_proxied and not PUBLIC_READONLY_LIVEOPS:
        return
    ip = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for") or "public"
    now = time.time()
    bucket = [t for t in _xray_rate_buckets[ip] if now - t < 60.0]
    if len(bucket) >= 5:
        raise HTTPException(status_code=429, detail="Rate limit exceeded for X-RAY analysis (max 5/min).")
    bucket.append(now)
    _xray_rate_buckets[ip] = bucket
    if req.match_id and req.match_id not in match_recorder.arena_matches and req.match_id not in match_recorder.live_matches and not req.trace:
        raise HTTPException(status_code=400, detail="Unknown match_id for X-RAY analysis.")
    if len(req.trace) > 200:
        raise HTTPException(status_code=400, detail="Trace payload exceeds public limit.")


def _require_admin(request: Request) -> None:
    is_proxied = bool(request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"))
    if not PUBLIC_READONLY_LIVEOPS and not is_proxied:
        return
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="Read-only public LIVE OPS: administrator token not configured.")
    token = request.headers.get("x-admin-token") or ""
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    if not secrets.compare_digest(token, ADMIN_TOKEN):
        raise HTTPException(status_code=401, detail="Administrator authentication required.")

model_adapter = ModelAdapter()
device_manager = DeviceManager()
screen_capture = ScreenCapture()
perception_adapter = PerceptionAdapter()
action_executor = ActionExecutor()
match_recorder = MatchRecorder()
arena_session = ArenaSessionManager(model_adapter, match_recorder)
live_session = LiveSessionManager(
    device_manager,
    screen_capture,
    perception_adapter,
    action_executor,
    model_adapter,
    match_recorder,
)
telemetry_hub = TelemetryHub(live_session)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if model_adapter.loaded and model_adapter.agent is not None:
        import numpy as np
        import torch
        with torch.no_grad():
            g = np.zeros((12, 32, 18), dtype=np.float32)
            h = np.zeros((5,), dtype=np.int64)
            s = np.zeros((12,), dtype=np.float32)
            cm = torch.ones((1, 5), dtype=torch.bool)
            tm = torch.ones((1, 4, 32, 18), dtype=torch.bool)
            model_adapter.infer(g, h, s, cm, tm)
    task = asyncio.create_task(telemetry_hub.stream_loop())
    try:
        yield
    finally:
        task.cancel()
        if live_session.active:
            await live_session.stop("Server shutdown")


app = FastAPI(title="MoD-RoYALe Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DeviceConnectRequest(BaseModel):
    serial: Optional[str] = None


@app.get("/")
async def serve_frontend() -> FileResponse:
    return FileResponse(HTML_PATH)


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "model": GEMINI_MODEL,
        "api_key_configured": bool(GEMINI_API_KEY),
        "ppo_model_loaded": model_adapter.loaded,
        "adb_available": device_manager.adb_available(),
        "scrcpy_available": device_manager.scrcpy_available(),
    }


@app.get("/api/model/status")
async def model_status() -> Dict[str, Any]:
    return model_adapter.status()


@app.get("/api/device/status")
async def device_status() -> Dict[str, Any]:
    return device_manager.status()


@app.get("/api/device/list")
async def device_list() -> Dict[str, Any]:
    return {"devices": device_manager.list_devices(), "adb_available": device_manager.adb_available()}


@app.post("/api/device/connect")
async def device_connect(req: DeviceConnectRequest, _: None = Depends(_require_admin)) -> Dict[str, Any]:
    return device_manager.connect(serial=req.serial)


@app.post("/api/device/disconnect")
async def device_disconnect(_: None = Depends(_require_admin)) -> Dict[str, Any]:
    if live_session.active:
        await live_session.stop("Disconnected by user")
    return device_manager.disconnect()


@app.post("/api/arena/start")
async def arena_start() -> Dict[str, Any]:
    return arena_session.start()


@app.post("/api/arena/action")
async def arena_action() -> Dict[str, Any]:
    return arena_session.infer_action()


@app.post("/api/arena/decide")
async def arena_decide(state: Dict[str, Any]) -> Dict[str, Any]:
    return arena_session.decide_from_frontend(state)


@app.post("/api/arena/stop")
async def arena_stop() -> Dict[str, Any]:
    return arena_session.stop()


@app.post("/api/live/start")
async def live_start(_: None = Depends(_require_admin)) -> Dict[str, Any]:
    return live_session.start()


@app.post("/api/live/stop")
async def live_stop(_: None = Depends(_require_admin)) -> Dict[str, Any]:
    return await live_session.stop("Stopped by user")


@app.get("/api/live/status")
async def live_status() -> Dict[str, Any]:
    return live_session.status()


@app.post("/api/xray/analyze", response_model=XRayAnalyzeResponse)
async def analyze_match(req: XRayAnalyzeRequest, request: Request) -> XRayAnalyzeResponse:
    _check_xray_public_guard(request, req)
    if req.trace:
        match_recorder.save_match(req.mode, req.trace, req.result, req.duration, req.match_id)
    return await analyze_match_async(req)


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await telemetry_hub.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        telemetry_hub.disconnect(ws)
    except Exception:
        telemetry_hub.disconnect(ws)
