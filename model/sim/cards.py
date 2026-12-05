"""Card stats and role definitions for ArenaSim."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Card:
    id: int
    name: str
    cost: int
    hp: float
    damage: float
    speed: float          # tiles/sec
    attack_range: float   # tiles
    attack_speed: float   # sec/hit
    role: int             # 1=tank, 2=mini_tank, 3=swarm, 4=ranged, 5=building, 6=spell
    count: int = 1
    is_spell: bool = False
    is_building: bool = False
    targets_buildings_only: bool = False
    splash_radius: float = 0.0


CARDS: Dict[str, Card] = {
    "Giant": Card(0, "Giant", 5, 1800, 120, 1.2, 1.2, 1.5, role=1, targets_buildings_only=True),
    "HogRider": Card(1, "HogRider", 4, 950, 150, 2.6, 1.0, 1.4, role=1, targets_buildings_only=True),
    "Knight": Card(2, "Knight", 3, 850, 95, 1.7, 1.0, 1.2, role=2),
    "Musketeer": Card(3, "Musketeer", 4, 450, 115, 1.6, 5.5, 1.1, role=4),
    "Skeletons": Card(4, "Skeletons", 1, 65, 45, 2.2, 0.8, 1.0, role=3, count=3),
    "Valkyrie": Card(5, "Valkyrie", 4, 1050, 130, 1.6, 1.2, 1.5, role=2, splash_radius=1.8),
    "Cannon": Card(6, "Cannon", 3, 600, 90, 0.0, 5.5, 1.0, role=5, is_building=True),
    "Fireball": Card(7, "Fireball", 4, 0, 380, 0.0, 0.0, 0.0, role=6, is_spell=True, splash_radius=2.5),
}

CARD_NAMES: List[str] = list(CARDS.keys())
