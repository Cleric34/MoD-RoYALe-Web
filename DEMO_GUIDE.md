# DEMO_GUIDE.md — Hackathon Presentation Guide

## 1. Starting the Demo
Run `start_demo.bat` or in CMD:
```cmd
uvicorn server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`.

## 2. Walkthrough Flow
1. **GENESIS**: Scroll through the Mega Knight cinematic.
2. **ARENA**: Click **START MATCH**. The match runs for **30 real-world seconds** (`00:30` -> `00:00`) using `performance.now()`.
3. **X-RAY**: After `MATCH COMPLETE`, scroll down toward Slide 3. The scroll-triggered hook fires **one** asynchronous `POST /api/xray/analyze` call to Gemini (`gemini-3.8-flash`) and populates the white portrait phone UI.
4. **LIVE OPS**: Shows `DEVICE DISCONNECTED` unless an authorized USB Android phone (with `adb` on PATH) and a trained `.pt` checkpoint in `checkpoints/` are present.
5. **PERCEPTION**: Scroll-driven explanation of the `[12, 32, 18]` spatial tensor and `[5]` card embeddings.
