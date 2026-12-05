"""Fast headless 18x32 Clash Royale simulator."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from sim.cards import CARDS, CARD_NAMES, Card

ARENA_W = 18
ARENA_H = 32


@dataclass
class Unit:
    team: int  # 0 = agent (bottom), 1 = opponent (top)
    card: Card
    x: float
    y: float
    hp: float
    max_hp: float
    cooldown: float = 0.0
    is_tower: bool = False


class ArenaSim:
    """Deterministic tick-based 18x32 arena simulator."""

    def __init__(self, dt: float = 0.5, max_time: float = 180.0, seed: Optional[int] = None):
        self.dt = dt
        self.max_time = max_time
        self.rng = np.random.default_rng(seed)
        self.prev_grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self.elixir = [5.0, 5.0]
        self.units: List[Unit] = []
        self.decks = [
            list(self.rng.permutation(CARD_NAMES)),
            list(self.rng.permutation(CARD_NAMES)),
        ]
        self.damage_dealt = [0.0, 0.0]
        self.elixir_leaked = [0.0, 0.0]
        self.prev_grid.fill(0.0)

        # Princess + King towers
        towers = [
            (0, 3.5, 6.0, 1400.0, 70.0),
            (0, 13.5, 6.0, 1400.0, 70.0),
            (0, 8.5, 2.5, 2400.0, 85.0),
            (1, 3.5, 25.0, 1400.0, 70.0),
            (1, 13.5, 25.0, 1400.0, 70.0),
            (1, 8.5, 28.5, 2400.0, 85.0),
        ]
        for team, x, y, hp, dmg in towers:
            t_card = Card(99, "Tower", 0, hp, dmg, 0.0, 6.5, 1.0, role=5, is_building=True)
            self.units.append(Unit(team=team, card=t_card, x=x, y=y, hp=hp, max_hp=hp, is_tower=True))

        return self.get_obs(0)

    def _deploy(self, team: int, card_idx: int, x: int, y: int) -> bool:
        if card_idx < 0 or card_idx >= 4:
            return False
        name = self.decks[team][card_idx]
        card = CARDS[name]
        if self.elixir[team] < card.cost:
            return False

        if not card.is_spell:
            y = int(np.clip(y, 1, 14)) if team == 0 else int(np.clip(y, 17, 30))
        x = int(np.clip(x, 0, ARENA_W - 1))

        self.elixir[team] -= card.cost
        self.decks[team].pop(card_idx)
        self.decks[team].append(name)

        if card.is_spell:
            for u in self.units:
                if u.team != team and np.hypot(u.x - x, u.y - y) <= card.splash_radius:
                    dmg = card.damage * (0.35 if u.is_tower else 1.0)
                    u.hp -= dmg
                    self.damage_dealt[team] += dmg
        else:
            for i in range(card.count):
                ox = float(np.clip(x + (i - (card.count - 1) / 2.0) * 0.6, 0.5, ARENA_W - 1.5))
                self.units.append(Unit(team=team, card=card, x=ox, y=float(y), hp=card.hp, max_hp=card.hp))
        return True

    def step(self, action0: Tuple[int, int, int], action1: Optional[Tuple[int, int, int]] = None):
        self._deploy(0, *action0)
        if action1 is not None:
            self._deploy(1, *action1)

        rate = (2.0 / 2.8) if self.time >= 120.0 else (1.0 / 2.8)
        for t in (0, 1):
            new_e = self.elixir[t] + rate * self.dt
            if new_e > 10.0:
                self.elixir_leaked[t] += new_e - 10.0
                new_e = 10.0
            self.elixir[t] = new_e

        for u in self.units:
            if u.hp <= 0:
                continue
            u.cooldown = max(0.0, u.cooldown - self.dt)
            enemies = [
                e for e in self.units
                if e.team != u.team and e.hp > 0 and (not u.card.targets_buildings_only or e.card.is_building)
            ]
            if not enemies:
                continue

            target = min(enemies, key=lambda e: np.hypot(e.x - u.x, e.y - u.y))
            dist = np.hypot(target.x - u.x, target.y - u.y)

            if dist <= u.card.attack_range:
                if u.cooldown <= 0.0 and u.card.damage > 0:
                    if u.card.splash_radius > 0:
                        for e in enemies:
                            if np.hypot(e.x - target.x, e.y - target.y) <= u.card.splash_radius:
                                e.hp -= u.card.damage
                                self.damage_dealt[u.team] += u.card.damage
                    else:
                        target.hp -= u.card.damage
                        self.damage_dealt[u.team] += u.card.damage
                    u.cooldown = u.card.attack_speed
            elif u.card.speed > 0:
                step_d = min(dist, u.card.speed * self.dt)
                u.x += ((target.x - u.x) / dist) * step_d
                u.y += ((target.y - u.y) / dist) * step_d

        self.units = [u for u in self.units if u.hp > 0]
        self.time += self.dt

        king0 = any(u.is_tower and u.team == 0 and u.max_hp == 2400.0 for u in self.units)
        king1 = any(u.is_tower and u.team == 1 and u.max_hp == 2400.0 for u in self.units)
        done = (not king0) or (not king1) or (self.time >= self.max_time)

        winner = None
        if done:
            if not king0 and king1:
                winner = 1
            elif not king1 and king0:
                winner = 0
            else:
                hp0 = sum(u.hp for u in self.units if u.is_tower and u.team == 0)
                hp1 = sum(u.hp for u in self.units if u.is_tower and u.team == 1)
                winner = 0 if hp0 > hp1 else (1 if hp1 > hp0 else -1)

        obs = self.get_obs(0)
        return obs, done, {"winner": winner, "damage_dealt": self.damage_dealt[0]}

    def get_obs(self, team: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (grid [12, 32, 18], hand_ids [5], scalars [12])."""
        grid = np.zeros((12, ARENA_H, ARENA_W), dtype=np.float32)
        for u in self.units:
            ix = int(np.clip(round(u.x), 0, ARENA_W - 1))
            iy = int(np.clip(round(u.y), 0, ARENA_H - 1))
            if team == 1:
                iy = ARENA_H - 1 - iy
            ally = u.team == team
            hp_frac = u.hp / max(u.max_hp, 1.0)
            if u.is_tower or u.card.is_building:
                grid[2 if ally else 3, iy, ix] += hp_frac
            else:
                grid[0 if ally else 1, iy, ix] += hp_frac
            grid[4, iy, ix] = u.card.role / 6.0  # unit role

        # Frame-diff motion channels (ally & enemy)
        grid[5] = grid[0] - self.prev_grid[0]
        grid[6] = grid[1] - self.prev_grid[1]
        grid[7, 15:17, :] = 1.0  # river
        grid[8, 1:15, :] = 1.0   # legal troop deploy half
        self.prev_grid = grid.copy()

        hand_ids = np.array([CARDS[self.decks[team][i]].id for i in range(5)], dtype=np.int64)
        scalars = np.zeros(12, dtype=np.float32)
        scalars[0] = self.elixir[team] / 10.0
        scalars[1] = self.time / self.max_time
        scalars[2] = 1.0 if self.time >= 120.0 else 0.0
        scalars[3] = sum(u.hp for u in self.units if u.is_tower and u.team == team) / 5200.0
        scalars[4] = sum(u.hp for u in self.units if u.is_tower and u.team != team) / 5200.0
        return grid, hand_ids, scalars
