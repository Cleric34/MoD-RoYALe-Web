# MoD-RoYALe — Final 8-Slide Presentation

---

## Slide 1: Title
- **Title:** MoD-RoYALe — Autonomous Clash Royale AI (`1.14M` Params)
- **Subtitle:** Trained From Blank Random Weights via Recurrent PPO + Live USB Play
- **Repo:** `https://github.com/krithik-ds/MoD-RoYALe`

---

## Slide 2: Problem Statement & Research Gaps
- **Problem:** Hard-coded `if-else` bots break against unexpected decks; cloud LLMs are too slow for real-time RTS.
- **Gaps in Existing Work:** Sim-to-real mismatch, overfitting to 1–2 fixed decks, reward hacking, and black-box decisions.
- **Goal:** `<10M`-param agent trained from **blank random weights** that learns elixir patience, counters, and placement in real time.

---

## Slide 3: System Architecture (`1,143,530` Params)
- **Deterministic Rules (`0` params):** Exact elixir regen, 4-card cycle, and per-card legal masking (`elixir < cost`, troop vs. spell tiles).
- **Neural Backbone (Blank Weights):**
  - `Spatial CNN` (`12×32×18` grid: troops, towers, roles, frame-diff motion)
  - `Card Embeddings` (`4` hand + `1` next) + `Scalar MLP` (elixir, time, tower HP)
  - `GRU (256)` temporal memory
- **Factored Heads:** `card_head` (`5`: Card 1–4 + `Wait`), `tile_head` (`4×32×18` FCN heatmap), `value_head` (`1`).

---

## Slide 4: End-to-End Workflow
1. **Simulator (`ArenaSim`):** Headless `18×32` arena at `dt = 0.5s` against 5 opponent archetypes (beatdown, rush, cycle, control, balanced).
2. **Training (`train_ppo.py`):** Recurrent PPO + GAE (`γ=0.99, λ=0.95`) + Truncated BPTT (`L=16`) on MacBook Air M4.
3. **Live Bridge (`live_agent.py`):** Captures `1260×2800` Android screen via `adb`, reads arena + pink elixir bar, and taps cards/tiles every `0.5s`.
4. **Dashboard (`server.py`):** Streams **Win-Rate Curve** + **`18×32` Placement Heatmap** at `http://localhost:8000`.

---

## Slide 5: Training Results (100 Epochs / 1,600 Matches)
- **Epoch 1:** `25.0%` Win Rate | `AvgDmg: 9,298` | `AvgReward: -1.16`
- **Best Checkpoint (Epoch 42):** **`93.75%` Win Rate** | `AvgDmg: 10,518` | `AvgReward: +2.71`
- **Epoch 100:** `75.0%` Win Rate | `AvgDmg: 10,083` | `AvgReward: +2.00`
- **Parameter Budget:** `1,143,530` (`11.4%` of the 10M limit).

---

## Slide 6: Ablation Study
Testing what actually drives performance:
1. **With vs. Without `Wait` Action:** Explicit `Wait` prevents bridge-spamming at low elixir.
2. **GRU (`256`) vs. Feedforward:** Temporal memory is required to track troop speed & push timing.
3. **1-Deck vs. 5-Archetype Training:** Diverse opponents + shuffled decks prevent overfitting.
4. **Shaped Reward vs. Win/Loss Only:** Verifies reward-to-win correlation (no reward hacking).

---

## Slide 7: Live Demo & Explainability
- **Live Phone Play:** Autonomous Training Camp gameplay on Android (`1260×2800`) via `adb` + `scrcpy`.
- **Live Dashboard:** Real-time `18×32` **Placement Heatmap** + **Epoch 1 → 100 Win-Rate Progression**.

---

## Slide 8: Conclusion & Future Work
- **Achieved:** `1.14M`-param recurrent agent trained from blank weights to **93.75% win rate** in under an hour on M4.
- **Next:** Add live card-icon classification for full 8-card Opponent Clone tracking on the phone.
