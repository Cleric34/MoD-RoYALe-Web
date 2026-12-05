# MoD-RoYALe — Genesis / Arena / X-RAY / LIVE OPS / Perception

End-to-end Clash Royale RL agent showcase and backend integration.

## Production Entry Point
- **Frontend**: [MoD-RoYALe-Genesis-Perception-V2.html](MoD-RoYALe-Genesis-Perception-V2.html) (served by FastAPI at `GET /`).
- **Backend**: [server.py](server.py) (`uvicorn server:app --host 127.0.0.1 --port 8000`).

## Architecture
- **Model Repository**: Cloned into `model/` from `https://github.com/krithik-ds/MoD-RoYALe`.
  - `ClashRoyaleAgent` (`model/model/agent.py`): Spatial CNN + Card Embeddings + Scalar MLP -> `GRU(256)` -> Card Head (`[B, 5]`) + Value Head (`[B]`) + Card-Conditioned FCN Tile Head (`[B, 4, 32, 18]`).
  - **Verified Parameter Count**: `1,143,530` trainable parameters.
  - **Observation Space**: `grid [12, 32, 18]`, `hand_ids [5]`, `scalars [12]`.
  - **Action Space**: 4 hand cards + WAIT (`5`), plus `32x18` arena tile grid.
- **Mode A — Arena Demo**: 30-second (`DEMO_MATCH_DURATION = 30`, `performance.now()` wall-clock) browser Clash Royale simulator with scripted fallback when no `.pt` checkpoint is present, and scroll-triggered Gemini X-RAY post-match explanation.
- **Mode B — LIVE OPS**: Physical Android USB/ADB gameplay & 1 Hz WebSocket telemetry (`/ws/telemetry`), disabled until an authorized USB device and trained checkpoint are connected.

## Setup & Launch
```bat
pip install -r requirements.txt
start_demo.bat
```
Manual fallback:
```cmd
uvicorn server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`.
