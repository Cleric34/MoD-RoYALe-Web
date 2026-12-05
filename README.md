<div align="center">
  <img src="docs/assets/banner.svg" alt="MoD-RoYALe — Learn. Decide. Dominate." width="100%" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-Recurrent%20PPO-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Parameters-1%2C143%2C530-f5c518?style=flat-square" alt="Parameters" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Gemini%20X--RAY-Post--Match%20Analysis-4778ef?style=flat-square&logo=google&logoColor=white" alt="Gemini" />
  <img src="https://img.shields.io/badge/Deployment-Localhost%20%26%20Render-0b132b?style=flat-square" alt="Deployment" />
</p>

---

## 1. Identity & 30-Second Overview

**MoD-RoYALe** (*Learn. Decide. Dominate.*) is a compact, end-to-end **1,143,530-parameter Recurrent PPO** reinforcement learning agent trained from blank orthogonal weights to play **Clash Royale** autonomously—paired with an interactive web showcase featuring:

- **GENESIS** — Scroll-controlled Mega Knight cinematic introduction.
- **ARENA** — Playable 30-second Clash Royale simulator driven by the trained `agent_epoch_50.pt` policy.
- **X-RAY** — Scroll-triggered post-match tactical explanation powered by Google Gemini (`gemini-3.5-flash`) with deterministic local fallback.
- **LIVE OPS** — Real-time telemetry & physical Android USB/ADB control dashboard (read-only/disconnected when no USB phone is attached).
- **PERCEPTION** — Scroll-driven walkthrough of the `[12, 32, 18]` spatial state tensor and card embeddings.

---

## 2. Live Demo & Deployment Status

- **Local Demo**: Launch via `start_demo.bat` or `uvicorn server:app --host 127.0.0.1 --port 8000` → `http://127.0.0.1:8000`.
- **Cloud Deployment (Render)**: Blueprint configured in [`render.yaml`](render.yaml) with CPU PyTorch in [`requirements.txt`](requirements.txt) and `.python-version` (`3.12.10`). *(Verify your live `https://*.onrender.com` URL after Render deploy completes.)*

---

## 3. Demo Preview

The production frontend ([`MoD-RoYALe-Genesis-Perception-V2.html`](MoD-RoYALe-Genesis-Perception-V2.html)) integrates all five slides (**GENESIS → ARENA → X-RAY → LIVE OPS → PERCEPTION**) into a single FastAPI-served application with zero frontend API key exposure.

---

## 4. Key Performance Metrics (Verified vs. Reported)

> [!NOTE]
> All metrics below are strictly separated by measurement context. Simulator training metrics are not claimed as held-out evaluation or real-phone Clash Royale win rates.

| Metric | Value | Context / Scope |
| :--- | :--- | :--- |
| **PPO Trainable Parameters** | **`1,143,530`** | Verified directly via `ClashRoyaleAgent.count_parameters()` |
| **Training Epochs** | **`50`** | Recorded in [`logs/metrics.json`](logs/metrics.json) (`ArenaSim`, `dt=0.5s`) |
| **Final Simulator Win Rate** | **`81.25%`** | Epoch 50 training win rate against 5 scripted archetypes (not held-out) |
| **Final Average Damage** | **`10,139.69`** | Epoch 50 simulator training average damage per episode |
| **Final Average Reward** | **`2.28`** (`2.2797`) | Epoch 50 simulator training average episode reward |
| **Warmed Local Policy Inference** | **`10.34 ms`** | Measured on local CPU (`POST /api/arena/decide` after startup warm-up) |
| **Gemini X-RAY Latency** | **`2.77 s`** | Measured local API call (`gemini-3.5-flash`, `thinking_budget=0`) |
| **Arena Demo Duration** | **`30 s`** | Wall-clock `performance.now()` timer (`DEMO_MATCH_DURATION = 30`) |
| **Real-Phone Perception / ADB** | **Not Yet Validated** | `card_cnn.pt` & `unit_detector.pt` load cleanly; live phone capture untested without USB hardware |

---

## 5. Problem Statement

Real-time strategy games like Clash Royale require continuous spatial-temporal reasoning under strict resource constraints:
1. **Combinatorial Action Space**: Choosing *when* to wait vs. *which* of 4 cards to play on an `18 × 32` arena grid.
2. **Partial Observability & Timing**: Tracking unit momentum, elixir regeneration, and tower health across time.
3. **Explainability Gap**: Neural policy logits are opaque to human players without post-match tactical grounding.

---

## 6. Our Approach

1. **Compact Recurrent Actor-Critic (`1.14M` params)**: Combines a spatial CNN, learned card embeddings, scalar MLP, `GRU(256)` memory, and a card-conditioned FCN tile head—fast enough for **~10 ms CPU inference**.
2. **Strict Legal Action Masking**: Masks unaffordable cards and illegal troop placement tiles before sampling/argmax.
3. **Isolated Post-Match Explainability**: Gemini (`gemini-3.5-flash`) is **never** used for gameplay decisions; it runs once per completed match on the recorded trace when scrolling into **X-RAY**.
4. **Strict Mode Separation**: **Arena Demo** (browser simulator + trained PPO model) and **LIVE OPS** (physical Android USB/ADB) maintain separate session managers, match IDs, and trace stores.

---

## 7. Technical Contributions & Novelty

- **Card-Conditioned FCN Tile Head**: Concatenates `[B, 64, 32, 18]` spatial features with broadcast `[B, 256, 32, 18]` GRU hidden state to score `[B, 4, 32, 18]` tile logits per hand slot.
- **Explicit `WAIT` Action**: Slot `4` in the 5-way card head lets the agent learn elixir patience rather than forcing premature deployments.
- **Evidence-Grounded X-RAY**: Scroll-intercepted cinematic + async Gemini JSON analysis with deterministic local fallback and per-IP rate limiting.

---

## 8. System Architecture

```mermaid
flowchart LR
    U["Browser Frontend<br/>(GENESIS / ARENA / X-RAY / LIVE OPS / PERCEPTION)"]
    API["FastAPI Backend<br/>(server.py)"]
    MA["ModelAdapter<br/>(agent_epoch_50.pt)"]
    AS["ArenaSessionManager<br/>(Per-visitor GRU hx)"]
    XR["XRayService<br/>(gemini-3.5-flash + Fallback)"]
    MR["MatchRecorder<br/>(Arena vs Live Traces)"]
    LS["LiveSessionManager + ADB<br/>(Local USB Phone Only)"]
    WS["TelemetryHub<br/>(/ws/telemetry · 1 Hz)"]

    U -- "POST /api/arena/decide" --> API --> AS --> MA
    U -- "POST /api/xray/analyze" --> API --> XR
    API --> MR
    API --> LS --> WS --> U
```

---

## 9. Neural Network Architecture

Verified from [`model/model/agent.py`](model/model/agent.py) (`ClashRoyaleAgent`, **`1,143,530`** trainable parameters):

```mermaid
flowchart TD
    G["Spatial Grid [B, 12, 32, 18]"] --> SC["spatial_conv (Conv2d 12->32->64)"]
    SC --> SP["spatial_pool (Conv2d + AdaptiveAvgPool 4x3) -> [B, 768]"]
    H["Hand + Next IDs [B, 5]"] --> CE["card_emb (Embedding 16x16) -> [B, 80]"]
    S["Scalars [B, 12]"] --> CAT1["Concat [B, 92] -> scalar_mlp -> [B, 128]"]
    CE --> CAT1
    SP --> CAT2["Concat [B, 896] -> GRU(256) -> h [B, 256]"]
    CAT1 --> CAT2
    CAT2 --> CH["card_head -> [B, 5] (4 cards + WAIT)"]
    CAT2 --> VH["value_head -> [B]"]
    SC --> TH["Concat [B, 64+256, 32, 18] -> tile_head -> [B, 4, 32, 18]"]
    CAT2 --> TH
```

---

## 10. Observation and Action Spaces

| Tensor / Output | Shape | Description |
| :--- | :--- | :--- |
| **Spatial Observation** | `[12, 32, 18]` | 12-channel arena grid (ally/enemy units, towers, unit roles, deltas, river/deploy zones) |
| **Hand IDs** | `[5]` | 4 current hand card indices + 1 next-card index (`0..15`) |
| **Scalar Features** | `[12]` | Normalized elixir, match clock, tower HP differentials, and state scalars |
| **Card-Selection Output** | `[B, 5]` | Logits over 4 hand slots + `WAIT` (index `4`) |
| **Tile-Placement Output** | `[B, 4, 32, 18]` | Per-card spatial logits across the `18 × 32` arena grid |
| **Critic Value Output** | `[B]` | Scalar state-value estimate for PPO advantage estimation |

---

## 11. PPO Training Methodology

```mermaid
flowchart LR
    SIM["ArenaSim (dt=0.5s, 5 Opponent Archetypes)"] --> OBS["Collect (grid, hand_ids, scalars)"]
    OBS --> POL["ClashRoyaleAgent + Legal Action Masks"]
    POL --> ACT["Sample Card & Tile -> Step Environment"]
    ACT --> GAE["Compute GAE (gamma=0.99, lam=0.95)"]
    GAE --> PPO["Clipped PPO Loss (clip=0.2, 16-step BPTT)"]
    PPO --> CKPT["Save checkpoints/agent_epoch_*.pt & logs/metrics.json"]
```

---

## 12. Training Results

Plotted directly from the 50 recorded epochs in [`logs/metrics.json`](logs/metrics.json) (no synthetic smoothing):

<div align="center">
  <img src="docs/assets/training_charts.png" alt="MoD-RoYALe 50-Epoch Training Progression" width="100%" />
</div>

- **Epoch 1**: Win Rate `81.25%`, Avg Damage `9,886.75`, Avg Reward `1.70`
- **Epoch 50**: Win Rate `81.25%`, Avg Damage `10,139.69`, Avg Reward `2.28`

---

## 13. Perception Pipeline

- Implemented in [`perception_adapter.py`](perception_adapter.py) wrapping [`model/bridge/live_agent.py`](model/bridge/live_agent.py).
- Loads trained [`checkpoints/card_cnn.pt`](checkpoints/card_cnn.pt) (`CardClassifierCNN`) and [`checkpoints/unit_detector.pt`](checkpoints/unit_detector.pt) (`UnitDetectorCNN`).
- Extracts `[12, 32, 18]` spatial tensor, `[5]` hand IDs, and pink elixir bar ratio from `1260×2800` frames. *(Real-world frame accuracy is not yet benchmarked without a connected USB device.)*

---

## 14. Arena Demonstration

- **Decision Loop**: Frontend [`MoD-RoYALe-Genesis-Perception-V2.html`](MoD-RoYALe-Genesis-Perception-V2.html) posts state to `POST /api/arena/decide` with per-visitor `session_id`, receiving `source: "trained_model"` actions in **`10.34 ms`** (local CPU benchmark).
- **30-Second Timer**: Driven by `DEMO_MATCH_DURATION = 30` and `performance.now()`, ending at `00:00` or king tower destruction with crown + HP tiebreaker.

---

## 15. Gemini X-RAY Explainability

```mermaid
flowchart LR
    END["Match Ends -> finalizeCompletedMatch()"] --> SCROLL["User Scrolls Down to Slide 3"]
    SCROLL --> LOCK["Intercept Scroll + King Cinematic"]
    LOCK --> API["1x Async POST /api/xray/analyze (gemini-3.5-flash, 12s timeout)"]
    API -- "Success (2.77s)" --> REV["xray:reveal -> Populate White Phone UI"]
    API -- "Timeout / Error" --> FB["Deterministic Local Evidence Fallback"]
    FB --> REV
```

---

## 16. LIVE OPS and Physical Device Integration

```mermaid
flowchart LR
    PH["Android Phone (USB Debugging)"] --> ADB["ADB screencap (device_manager.py / screen_capture.py)"]
    ADB --> PER["PerceptionAdapter (card_cnn.pt + unit_detector.pt)"]
    PER --> PPO["ModelAdapter (agent_epoch_50.pt)"]
    PPO --> EXE["ActionExecutor (adb shell input tap · START/STOP BOT)"]
    PPO --> WS["WebSocket /ws/telemetry (1 Hz) -> LIVE OPS"]
```

- **Validation Status**: Infrastructure implemented and unit/endpoint-tested; **physical phone execution is currently UNTESTED / BLOCKED** on this machine due to absent `adb`/`scrcpy` binaries and USB device.
- **Cloud Behavior**: On Render (`PUBLIC_READONLY_LIVEOPS=true`), LIVE OPS displays `DEVICE DISCONNECTED — LOCAL USB CONNECTION REQUIRED` and blocks unauthenticated state-changing endpoints (`401`/`403`).

---

## 17. Technology Stack

- **RL & Inference**: PyTorch, NumPy, Pillow
- **Backend**: FastAPI, Uvicorn, Pydantic, WebSockets, python-dotenv
- **Explainability**: Google GenAI SDK (`gemini-3.5-flash`)
- **Frontend**: Standalone HTML5 Canvas / CSS3 / Vanilla JS
- **Device Bridge**: Android Debug Bridge (`adb`), `scrcpy`

---

## 18. Repository Structure

```text
CR WEBSITE/
├── MoD-RoYALe-Genesis-Perception-V2.html   # Production single-file frontend
├── server.py                               # FastAPI entrypoint & security guards
├── model_adapter.py                        # Checkpoint loader & CPU inference
├── arena_session.py                        # Mode A: Isolated Arena Demo sessions
├── live_session.py                         # Mode B: Physical phone LIVE OPS loop
├── device_manager.py                       # USB/ADB detection & serial selection
├── screen_capture.py                       # ADB screencap frame grabber
├── perception_adapter.py                   # Card & unit CNN observation builder
├── action_executor.py                      # Bounds-checked ADB tap executor
├── xray_service.py                         # Gemini 3.5 Flash X-RAY + fallback
├── match_recorder.py                       # Separate Arena & Live trace store
├── telemetry.py                            # 1 Hz WebSocket broadcaster
├── checkpoints/                            # agent_epoch_50.pt, card_cnn.pt, unit_detector.pt
├── logs/metrics.json                       # 50-epoch PPO training history
├── model/                                  # Cloned MoD-RoYALe architecture & sim
├── docs/assets/                            # Documentation banner & training charts
├── render.yaml                             # Render Web Service Blueprint
├── requirements.txt                        # CPU-compatible Python dependencies
├── start_demo.bat / start_tunnel.bat       # Windows local & Cloudflare launchers
├── DEMO_GUIDE.md                           # Hackathon presentation walkthrough
└── IMPLEMENTATION_LOG.md                   # Engineering audit & blocker log
```

---

## 19. Quick Start

```cmd
git clone https://github.com/Cleric34/MoD-RoYALe-Web.git
cd MoD-RoYALe-Web
pip install -r requirements.txt
copy .env.example .env
uvicorn server:app --host 127.0.0.1 --port 8000
```
Or double-click `start_demo.bat` on Windows and open `http://127.0.0.1:8000`.

---

## 20. Cloud Deployment (Render)

- Blueprint: [`render.yaml`](render.yaml) (`pip install -r requirements.txt`, `python -m uvicorn server:app --host 0.0.0.0 --port $PORT`, health check `/api/health`, Python `3.12.10`).
- **Memory Note**: Measured startup RSS with all 3 checkpoints loaded is **`380.3 MB`** (Windows PyTorch); Linux CPU-only PyTorch is lighter, but Render Free (`512 MB`) is tight—upgrade to **Render Standard (2 GB)** if OOM occurs under load.

---

## 21. Limitations & Evaluation

- **Simulator vs. Real Game**: `81.25%` win rate is measured on `ArenaSim` against 5 scripted archetypes, not ladder Clash Royale.
- **Physical Phone Blocker**: End-to-end ADB/scrcpy phone gameplay has not yet been executed on live hardware.
- **X-RAY Scope**: Gemini explains only recorded trace evidence; it does not access internal GRU weights.

---

## 22. Future Work

1. Benchmark `CardClassifierCNN` and `UnitDetectorCNN` accuracy on labeled real-match Android frames.
2. Expand `ArenaSim` card roster and add top-K counterfactual lookahead rollouts.
3. Add an authenticated local-to-cloud device relay for remote LIVE OPS streaming.

---

## 23. Contributors & Acknowledgements

- **Model & RL Training**: [`krithik-ds/MoD-RoYALe`](https://github.com/krithik-ds/MoD-RoYALe)
- **Web Platform, Arena Integration, Gemini X-RAY & Deployment**: [`Cleric34/MoD-RoYALe-Web`](https://github.com/Cleric34/MoD-RoYALe-Web)
- **Further Reading**: [`DEMO_GUIDE.md`](DEMO_GUIDE.md) · [`IMPLEMENTATION_LOG.md`](IMPLEMENTATION_LOG.md)
