# MoD-RoYALe — Training Results, Conclusion & Future Work

## 1. Training Results (Measured)
- **Model Size:** `1,144,346` trainable parameters (`ClashRoyaleAgent`) + `31,904` (`CardClassifierCNN`) = **`1.18M` total** (well under the `10M` limit).
- **Initialization:** Blank random weights (Orthogonal init, `gain=1.0`). No pretrained gameplay models or external AI APIs.
- **Simulator Progression (`ArenaSim`, `dt = 0.5s`, 5 opponent archetypes):**
  - **Initial 100-Epoch Run:** Climbed from **25.0%** (Epoch 1) to **93.75%** (Epoch 42).
  - **Resumed 50-Epoch Run (`mps`):** Reached **100.0% Win Rate** at Epoch 35 (`+3.25` reward) and Epoch 48 (`+3.31` reward, `10,410` avg damage).
  - **Updated 50-Epoch Run:** Finished at **81.25% Win Rate** (`10,140` avg damage, `+2.28` reward).
- **`CardClassifierCNN`:** Trained from blank weights on 120 Clash Royale card icons to **99.2% accuracy** (`0.1323` loss).

---

## 2. Conclusion
We demonstrated that a compact **`~1.18M`-parameter** hybrid architecture (deterministic elixir/cycle/legality rules + `Spatial CNN + Card/Scalar MLP → GRU(256) → Card-Conditioned FCN`) can learn Clash Royale strategy—including elixir patience (`Wait`), lane defense, and card placement—**from blank random weights** on a single MacBook Air M4, paired with a live FastAPI heatmap dashboard and real-time Android USB/ADB integration.

---

## 3. Future Work
1. **Real-Screenshot Unit Detector:** Train `UnitDetectorCNN` on labeled real-match screenshots (e.g., `Clash-Royale-Detection-Dataset`) to close the sim-to-real perception gap.
2. **Full 127-Card Simulator Coverage:** Expand `sim/cards.py` with air/ground separation, bridge pathfinding, and Evolution/Hero abilities.
3. **Top-K Counterfactual Lookahead & Opponent Clone:** Run short-horizon `ArenaSim` rollouts during live play to score candidate `(card, tile)` moves against the opponent's tracked 8-card cycle.
