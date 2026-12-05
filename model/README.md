# MoD-RoYALe

A **1.14M-parameter** deep learning agent trained **from blank random weights** (no pretrained models, no external AI APIs) to play Clash Royale autonomously in real time.

## Why MoD-RoYALe?
Hard-coded `if-else` bots break against unexpected decks, and cloud LLMs are too slow for real-time strategy. MoD-RoYALe combines exact game rules (`0` trainable params) with a compact neural network that learns **elixir patience**, **counter-timing**, and **tile placement** from scratch.

### Key Features
- **Explicit `Wait` Action:** Learns when to hold elixir instead of spamming cards at the bridge.
- **8-Card Opponent Tracker:** Tracks revealed enemy cards and their 4-card cycle in real time.
- **Top-K Short-Horizon Lookahead:** Evaluates candidate `(card, tile)` plays a few seconds ahead in our simulator before committing.
- **Deck-Agnostic Training:** Practices against rush, beatdown, building, and spell archetypes to avoid overfitting to one deck.
- **Live USB Play & Dashboard:** Connects to a real Android phone via `scrcpy` + `adb` while streaming a live `18×32` placement heatmap and win-rate progression.

---

## Architecture (`1,143,530` Parameters)
- **Inputs:** `12 × 32 × 18` arena grid (troops, towers, unit roles, motion/frame-diff, legal mask) + learned card embeddings (4 hand slots + next card) + scalar state (elixir, timer, tower HP).
- **Backbone:** `Spatial CNN + Card/Scalar MLP → GRU (256)` temporal memory.
- **Heads:**
  - `card_head` (`5`): Card 1–4 or `Wait`
  - `tile_head` (`4 × 32 × 18` FCN): Card-conditioned placement heatmap with per-card legal masking
  - `value_head` (`1`): State-value estimate for Recurrent PPO

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the `<10M` parameter budget and forward pass:
```bash
python3 -m model.agent
```

Check your Android USB connection (`adb` + `scrcpy`):
```bash
python3 -m bridge.test_adb
```

---

## Project Structure
- `model/agent.py` — `1.14M`-parameter Recurrent Actor-Critic network
- `bridge/test_adb.py` — USB/ADB device connection check
- `PLAN.md` — Full architecture, M4 training strategy, and research-gap updates
- `PPT_CONTENT.md` — Phase 1 Review presentation
- `docs/TRAINING_GUIDE.md` — Step-by-step training walkthrough
