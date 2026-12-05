"""Recurrent PPO training loop from blank weights with diverse opponents and metrics logging."""

import argparse
import json
import os
from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from sim.arena import ArenaSim, ARENA_W, ARENA_H
from sim.cards import CARDS
from model.agent import ClashRoyaleAgent


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def opponent_policy(sim: ArenaSim, style: str) -> Tuple[int, int, int]:
    """Diverse opponent archetypes to prevent overfitting to a single deck."""
    e = sim.elixir[1]
    affordable = [i for i in range(4) if e >= CARDS[sim.decks[1][i]].cost]
    if not affordable:
        return (-1, 0, 0)
    pick = int(sim.rng.choice(affordable))
    if style == "beatdown":
        if e >= 8.0:
            return (pick, int(sim.rng.choice([3, 14])), 28)
        if e >= 5.0 and sim.rng.random() < 0.35:
            return (pick, int(sim.rng.integers(2, 16)), 22)
    elif style == "rush":
        if e >= 4.0:
            return (pick, int(sim.rng.choice([3, 14])), 18)
    elif style == "cycle":
        if e >= 2.5:
            return (pick, int(sim.rng.integers(1, 17)), int(sim.rng.integers(18, 26)))
    elif style == "control":
        player_crossed = any(u.team == 0 and u.y >= 14.0 for u in sim.units)
        if player_crossed and e >= 3.0:
            return (pick, 9, 20)
        if e >= 9.0:
            return (pick, int(sim.rng.choice([3, 14])), 26)
    else:  # balanced
        if e >= 5.0 and sim.rng.random() < 0.4:
            return (pick, int(sim.rng.integers(2, 16)), int(sim.rng.integers(18, 25)))
    return (-1, 0, 0)


def get_masks(sim: ArenaSim, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-card legal action mask [1, 5] and tile mask [1, 4, 32, 18]."""
    card_mask = torch.ones((1, 5), dtype=torch.bool, device=device)
    tile_mask = torch.zeros((1, 4, ARENA_H, ARENA_W), dtype=torch.bool, device=device)
    for i in range(4):
        card = CARDS[sim.decks[0][i]]
        if sim.elixir[0] < card.cost:
            card_mask[0, i] = False
        if card.is_spell:
            tile_mask[0, i, :, :] = True
        else:
            tile_mask[0, i, 1:15, :] = True
    return card_mask, tile_mask


def compute_gae(rewards: List[float], values: List[float], dones: List[bool], gamma: float = 0.99, lam: float = 0.95):
    advs = np.zeros(len(rewards), dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        next_val = 0.0 if dones[t] or t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * lam * (0.0 if dones[t] else last_gae)
        advs[t] = last_gae
    returns = advs + np.array(values, dtype=np.float32)
    return advs, returns


def train(epochs: int = 20, episodes_per_epoch: int = 16, lr: float = 3e-4, bptt_len: int = 16, resume: str = ""):
    device = get_device()
    print(f"Training ClashRoyaleAgent on {device}")
    agent = ClashRoyaleAgent().to(device)
    if resume:
        agent.load_state_dict(torch.load(resume, map_location=device))
        print(f"Resumed weights from {resume}")
    print(f"Trainable params: {agent.count_parameters():,}")
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    styles = ["beatdown", "rush", "cycle", "control", "balanced"]
    history = []
    heatmap = np.zeros((ARENA_H, ARENA_W), dtype=np.float32)

    for epoch in range(1, epochs + 1):
        wins, total_dmg, total_leaked = 0, 0.0, 0.0
        ep_rewards = []

        # Rollout storage
        buf_g, buf_h, buf_s, buf_hx = [], [], [], []
        buf_cm, buf_tm, buf_ca, buf_ta = [], [], [], []
        buf_lp, buf_val, buf_rew, buf_done = [], [], [], []

        for ep in range(episodes_per_epoch):
            sim = ArenaSim(dt=0.5, max_time=180.0)
            style = styles[ep % len(styles)]
            grid, hand_ids, scalars = sim.reset()
            hx = torch.zeros(1, 1, agent.hidden_size, device=device)
            done = False
            prev_hp_diff = scalars[3] - scalars[4]
            ep_r = 0.0

            while not done:
                g_t = torch.from_numpy(grid).unsqueeze(0).to(device)
                h_t = torch.from_numpy(hand_ids).unsqueeze(0).to(device)
                s_t = torch.from_numpy(scalars).unsqueeze(0).to(device)
                c_mask, t_mask = get_masks(sim, device)

                with torch.no_grad():
                    c_log, t_log, val, next_hx = agent(g_t, h_t, s_t, hx)
                    c_log = c_log.masked_fill(~c_mask, -1e9)
                    c_dist = Categorical(logits=c_log)
                    c_act = c_dist.sample()
                    c_idx = int(c_act.item())

                    if c_idx < 4:
                        t_logits = t_log[0, c_idx].masked_fill(~t_mask[0, c_idx], -1e9).flatten()
                        t_dist = Categorical(logits=t_logits)
                        t_act = t_dist.sample()
                        t_idx = int(t_act.item())
                        ty, tx = divmod(t_idx, ARENA_W)
                        heatmap[ty, tx] += 1.0
                        lp = c_dist.log_prob(c_act) + t_dist.log_prob(t_act)
                        action0 = (c_idx, tx, ty)
                    else:
                        t_idx = 0
                        lp = c_dist.log_prob(c_act)
                        action0 = (-1, 0, 0)

                action1 = opponent_policy(sim, style)
                (grid, hand_ids, scalars), done, info = sim.step(action0, action1)

                hp_diff = scalars[3] - scalars[4]
                r = (hp_diff - prev_hp_diff) * 5.0 - (0.02 if sim.elixir[0] >= 9.9 else 0.0)
                prev_hp_diff = hp_diff
                if done:
                    if info["winner"] == 0:
                        r += 2.0
                        wins += 1
                    elif info["winner"] == 1:
                        r -= 2.0
                    total_dmg += info["damage_dealt"]
                    total_leaked += sim.elixir_leaked[0]

                buf_g.append(g_t)
                buf_h.append(h_t)
                buf_s.append(s_t)
                buf_hx.append(hx.detach())
                buf_cm.append(c_mask)
                buf_tm.append(t_mask)
                buf_ca.append(c_act)
                buf_ta.append(torch.tensor([t_idx], device=device))
                buf_lp.append(lp)
                buf_val.append(float(val.item()))
                buf_rew.append(r)
                buf_done.append(done)

                hx = next_hx
                ep_r += r
            ep_rewards.append(ep_r)

        advs, rets = compute_gae(buf_rew, buf_val, buf_done)
        advs_t = torch.tensor((advs - advs.mean()) / (advs.std() + 1e-8), device=device)
        rets_t = torch.tensor(rets, device=device)

        # Truncated BPTT PPO update
        T = len(buf_rew)
        for _ in range(3):  # PPO epochs
            for start in range(0, T, bptt_len):
                end = min(start + bptt_len, T)
                cur_hx = buf_hx[start].clone()
                losses = []
                for t in range(start, end):
                    c_log, t_log, val, cur_hx = agent(buf_g[t], buf_h[t], buf_s[t], cur_hx)
                    if buf_done[t]:
                        cur_hx = torch.zeros_like(cur_hx)

                    c_log = c_log.masked_fill(~buf_cm[t], -1e9)
                    c_dist = Categorical(logits=c_log)
                    c_idx = int(buf_ca[t].item())
                    new_lp = c_dist.log_prob(buf_ca[t])
                    ent = c_dist.entropy()
                    if c_idx < 4:
                        t_logits = t_log[0, c_idx].masked_fill(~buf_tm[t][0, c_idx], -1e9).flatten()
                        t_dist = Categorical(logits=t_logits)
                        new_lp = new_lp + t_dist.log_prob(buf_ta[t])
                        ent = ent + t_dist.entropy()

                    ratio = torch.exp(new_lp - buf_lp[t].detach())
                    surr1 = ratio * advs_t[t]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * advs_t[t]
                    p_loss = -torch.min(surr1, surr2)
                    v_loss = 0.5 * F.mse_loss(val.squeeze(), rets_t[t])
                    losses.append(p_loss + v_loss - 0.01 * ent)

                loss = torch.stack(losses).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        win_rate = wins / episodes_per_epoch
        avg_dmg = total_dmg / episodes_per_epoch
        avg_r = float(np.mean(ep_rewards))
        print(f"Epoch {epoch:02d}/{epochs} | WinRate: {win_rate:.2f} | AvgDmg: {avg_dmg:.0f} | AvgReward: {avg_r:.2f}")

        history.append({"epoch": epoch, "win_rate": win_rate, "avg_damage": avg_dmg, "avg_reward": avg_r})
        with open("logs/metrics.json.tmp", "w") as f:
            json.dump({"history": history, "heatmap": heatmap.tolist()}, f)
        os.replace("logs/metrics.json.tmp", "logs/metrics.json")
        torch.save(agent.state_dict(), f"checkpoints/agent_epoch_{epoch}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()
    train(epochs=args.epochs, episodes_per_epoch=args.episodes, resume=args.resume)
