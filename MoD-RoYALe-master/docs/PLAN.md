# Clash Royale AI — Hackathon Plan & Research Updates

## 1. Objective & Hard Constraints
Build and train a compact (**`<10M` parameters**) deep learning agent from **blank random weights** to play Clash Royale autonomously in real time during live judging (Training Camp / Friendly Battle), paired with a **live dashboard** showing placement heatmaps and Epoch 1 → Final win-rate progression.

**Non-Negotiable Rules:**
- `< 10,000,000` total trainable parameters.
- Blank random weight initialization only (no pretrained vision/gameplay models).
- No external AI APIs.
- No hard-coded `if-else` strategy rules (only legal-action masking for elixir cost and valid deployable tiles).

---

## 2. System Architecture Plan

### A. Live Game Connection (Physical Android via USB)
- **Screen Capture:** `scrcpy` over USB (~15–30ms latency) feeding frames to Python.
- **Action Execution:** Persistent `adb shell` pipe (~15ms latency) sending `input tap` / `input swipe` for card selection and `(x, y)` tile placement.
- **State Extraction:** Lightweight pixel/color-based extractor (no pretrained YOLO/OCR) mapping the screen to an `18 × 32` arena grid + scalar game state (elixir, 4-card hand, next card, timer, tower HP).

### B. Compact Deep Learning Model (`~2M–3M` Params, M4-Ready)
Instead of 7+ separate neural networks, we use **one shared `<10M` backbone** trained from blank random weights on PyTorch `mps`/CPU (no TensorRT):
- **Spatial CNN:** 3–4 Conv layers with striding/pooling (never flatten `64×32×18` directly into `256`!) processing **`[12, 32, 18]`** board channels:
  - Ally/enemy ground & air occupancy, buildings/towers, spells, **unit-role channel**, **motion/frame-diff channels**, and valid deploy mask.
- **Scalar + Card Embedding Encoder:** Learned **card embeddings** for the 4 hand slots + next card (not just costs) + scalar MLP for elixir, time, 2x elixir, and tower HP.
- **Temporal Memory (GRU, `hidden_size=256`):** Tracks troop movement and opponent rhythm; hidden state is reset at match start and trained with truncated BPTT.
- **Card-Conditioned FCN Heads (Recurrent PPO):**
  - `card_head`: 5 logits (`Card 1–4` + `Wait / No-Op`).
  - `tile_head`: **Fully Convolutional Head** outputting **`[4, 32, 18]`** (card-conditioned spatial logits, conditioned on broadcast GRU state) with **per-card legal placement masking** (spells vs. troops).
  - `value_head`: Scalar state-value estimate for PPO.
- **Deterministic Rules (`0` Params):** Exact elixir regen, 4-card cycle, and per-card legal-action masking.

### C. Training Pipeline (24-Hour M4 Strategy)
1. **Shared Decision Interval (`0.5s` / 2 Hz):** Both the fast headless simulator (using frame-skip) and the live USB loop operate at the exact same `0.5s` decision rate to eliminate temporal sim-to-real mismatch.
2. **Recurrent PPO Self-Play:** Store GRU hidden states per rollout, train with truncated BPTT windows, and benchmark `mps` vs. `cpu` early. Train against diverse opponent archetypes (beatdown, cycle, buildings, spells).
3. **Imitation Warm-Up (Optional/Fast):** Behavioral cloning on recorded/scripted matches for rapid early convergence.
4. **Live Inference + Continual Fine-Tuning:** Run frozen weights (`<5ms`) during live judging; optionally log live `(state, action, reward)` for post-match replay updates.

### D. Live Judging Dashboard
- **Placement Heatmap:** Real-time `18 × 32` probability overlay showing where the model drops troops.
- **Win-Rate Progression:** Epoch 1 → Final checkpoint curve.
- **Live Telemetry:** Current elixir, chosen card vs. `Wait`, inference latency (`ms`).

---

## 3. What We Are Updating (Addressing Existing Research Gaps)
Drawing from **ARENA-LAB** analysis of existing Clash Royale RL projects (`RoyaleGym`, `ClashAI`, `KATACR`, `crforge`), we are explicitly fixing four common failures:

| Research Gap | Common Mistake | Our Update |
|---|---|---|
| **Gap C: Reward Hacking** | Optimizing tower damage or elixir trades while losing matches | Track **Win Rate**, **Tower Damage**, **Elixir Efficiency**, and **Reward-to-Win Correlation** separately |
| **Gap D: Deck Overfitting** | Training on 1 fixed meta deck and collapsing against unseen cards | Train against **diverse opponent archetypes** (beatdown, fast cycle, buildings, spells) and evaluate on held-out decks |
| **Gap E: Sim-to-Real / Coverage** | Reporting invalid results on unsupported mechanics | Explicitly document supported cards/mechanics and keep state representation aligned with live screen extraction |
| **Gap F: Black-Box Decisions** | No explanation for why a card/tile was chosen | Log **top-3 alternative `(card, tile)` actions** and value estimates on the live dashboard |


---

## 4. Opponent Clone & Parallel Counterfactual Lookahead
- **Live Opponent Clone:** Tracks the opponent's revealed **8-card deck**, **4-card cycle**, estimated elixir, and response habits (aggressive vs. defensive, lane preference) to build a live virtual clone of that specific opponent.
- **Parallel "What-If" Rollouts:** Every `0.5s`, the `1.14M`-param Actor proposes top-K candidate `(card, tile)` moves (plus `Wait`); the fast simulator branches parallel 3–5 second futures (`our move × opponent clone's likely responses`) in ~10–15ms, and the Critic selects the highest-value play.
