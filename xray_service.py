"""Gemini X-RAY post-match analysis service (isolated from gameplay)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_XRAY_MODEL") or "gemini-3.5-flash"
GEMINI_TIMEOUT_SECONDS = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "12"))

_client: Optional[genai.Client] = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=int(GEMINI_TIMEOUT_SECONDS * 1000)),
    )
    if GEMINI_API_KEY
    else None
)


class XRayAnalyzeRequest(BaseModel):
    match_id: Optional[str] = None
    mode: str = "arena"
    trace: List[Dict[str, Any]] = Field(default_factory=list)
    result: Optional[str] = None
    duration: Optional[float] = None
    final_state: Optional[Dict[str, Any]] = None


class DecisionCoordinates(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None


class TacticalDecision(BaseModel):
    timestamp: float
    card: str
    coordinates: Optional[DecisionCoordinates] = None
    elixir_at_decision: Optional[float] = None
    explanation: str
    observed_outcome: str


class TacticalMistake(BaseModel):
    timestamp: Optional[float] = None
    description: str


class XRayAnalyzeResponse(BaseModel):
    status: str
    source: str
    mode: str
    match_id: Optional[str] = None
    overall_match_summary: str
    key_tactical_decisions: List[TacticalDecision]
    tactical_mistakes: List[TacticalMistake]
    overall_strategy: str
    limitations: Optional[str] = None
    latency_s: Optional[float] = None
    error: Optional[str] = None


def summarize_trace_for_prompt(req: XRayAnalyzeRequest) -> str:
    executed_events = []
    wait_count = 0
    for entry in req.trace:
        t = round(float(entry.get("time", 0.0)), 1)
        state = entry.get("state") or {}
        elixir_list = state.get("elixir") or []
        bot_elixir = round(float(elixir_list[1]), 1) if len(elixir_list) > 1 else None
        decision = entry.get("decision") or {}
        action = decision.get("action")
        executed = bool(entry.get("executed", False))
        outcome = entry.get("outcome") or ""
        if executed and action:
            executed_events.append(
                {
                    "t": t,
                    "card": action.get("card", "unknown"),
                    "x": action.get("x"),
                    "y": action.get("y"),
                    "elixir": bot_elixir,
                    "outcome": outcome,
                }
            )
        else:
            wait_count += 1
    return json.dumps(
        {
            "mode": req.mode,
            "result": req.result or "UNKNOWN",
            "duration_s": round(float(req.duration or 0.0), 1),
            "waits": wait_count,
            "deployments": executed_events[:12],
        },
        separators=(",", ":"),
    )


def local_fallback_analysis(req: XRayAnalyzeRequest, reason: str, latency_s: Optional[float] = None) -> XRayAnalyzeResponse:
    executed = [
        e for e in req.trace if e.get("executed") and (e.get("decision") or {}).get("action")
    ]
    decisions: List[TacticalDecision] = []
    for entry in executed[:6]:
        t = round(float(entry.get("time", 0.0)), 1)
        action = entry["decision"]["action"]
        elixir_list = (entry.get("state") or {}).get("elixir") or []
        bot_elixir = round(float(elixir_list[1]), 1) if len(elixir_list) > 1 else None
        card = str(action.get("card", "unknown"))
        x, y = action.get("x"), action.get("y")
        decisions.append(
            TacticalDecision(
                timestamp=t,
                card=card,
                coordinates=DecisionCoordinates(x=x, y=y),
                elixir_at_decision=bot_elixir,
                explanation=f"Bot deployed {card} at ({x}, {y}) with {bot_elixir} elixir.",
                observed_outcome=entry.get("outcome") or "Deployment executed.",
            )
        )
    duration = round(float(req.duration or 0.0), 1)
    result = req.result or "Match completed"
    return XRayAnalyzeResponse(
        status="READY",
        source="fallback",
        mode=req.mode,
        match_id=req.match_id,
        overall_match_summary=(
            f"{result} after {duration}s ({req.mode} mode). "
            f"Recorded {len(req.trace)} ticks with {len(executed)} deployments."
        ),
        key_tactical_decisions=decisions,
        tactical_mistakes=[],
        overall_strategy="Local evidence-based summary generated because Gemini was unavailable.",
        limitations=reason,
        latency_s=latency_s,
        error=reason,
    )


def _call_gemini_sync(trace_summary: str) -> Dict[str, Any]:
    if _client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured on the backend.")
    prompt = (
        "Analyze ONLY this Clash Royale match trace. Do not invent events or claim hidden reasoning. "
        "Return compact JSON with keys: overall_match_summary (2 sentences), "
        "key_tactical_decisions (max 4 items: timestamp, card, coordinates {x,y}, elixir_at_decision, explanation, observed_outcome), "
        "tactical_mistakes (max 2 items: timestamp, description), overall_strategy (1 sentence), limitations (1 sentence).\n"
        f"Trace: {trace_summary}"
    )
    response = _client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=600,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    raw = (response.text or "").strip()
    return json.loads(raw)


async def analyze_match_async(req: XRayAnalyzeRequest) -> XRayAnalyzeResponse:
    print(
        f"Match trace received (mode={req.mode}, entries={len(req.trace)}, result={req.result}, duration={req.duration})",
        flush=True,
    )
    if not req.trace:
        res = local_fallback_analysis(req, "Empty match trace received.")
        print("Full generated analysis (fallback):", flush=True)
        print(res.model_dump_json(indent=2), flush=True)
        return res

    trace_summary = summarize_trace_for_prompt(req)
    t0 = time.perf_counter()
    try:
        print(f"Gemini analysis started (model={GEMINI_MODEL})", flush=True)
        parsed = await asyncio.wait_for(
            asyncio.to_thread(_call_gemini_sync, trace_summary),
            timeout=GEMINI_TIMEOUT_SECONDS,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"Gemini analysis completed in {elapsed}s", flush=True)
        res = XRayAnalyzeResponse(
            status="READY",
            source="gemini",
            mode=req.mode,
            match_id=req.match_id,
            overall_match_summary=parsed.get("overall_match_summary", ""),
            key_tactical_decisions=[
                TacticalDecision(**d) for d in parsed.get("key_tactical_decisions", [])
            ],
            tactical_mistakes=[
                TacticalMistake(**m) for m in parsed.get("tactical_mistakes", [])
            ],
            overall_strategy=parsed.get("overall_strategy", ""),
            limitations=parsed.get("limitations"),
            latency_s=elapsed,
        )
        print("Full generated analysis:", flush=True)
        print(res.model_dump_json(indent=2), flush=True)
        return res
    except asyncio.TimeoutError:
        elapsed = round(time.perf_counter() - t0, 2)
        res = local_fallback_analysis(
            req, f"Gemini request timed out after {GEMINI_TIMEOUT_SECONDS}s.", latency_s=elapsed
        )
        print("Full generated analysis (fallback):", flush=True)
        print(res.model_dump_json(indent=2), flush=True)
        return res
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        res = local_fallback_analysis(req, f"Gemini analysis error: {exc}", latency_s=elapsed)
        print("Full generated analysis (fallback):", flush=True)
        print(res.model_dump_json(indent=2), flush=True)
        return res
