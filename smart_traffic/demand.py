"""Seeded peak-hour demand: synthetic volumes or measured turning counts."""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from .network import MOVEMENTS, Intersection

CLASSES = ("car", "bus", "truck")
MIX = {"car": 0.93, "bus": 0.04, "truck": 0.03}
TURN_SHARE = {"through": 0.70, "left": 0.15, "right": 0.15}
VEH_PER_LANE_H = {"major": 400, "minor": 280}  # major: 3 or more lanes upstream
DOMINANT = {"morning": "NE", "evening": "SW"}  # assumed headings of the heavier flow
DIRECTIONAL = (1.15, 0.85)

VTYPES = """
<vType id="car" vClass="passenger" emissionClass="HBEFA3/PC_G_EU4" speedDev="0.1"/>
<vType id="bus" vClass="bus" emissionClass="HBEFA3/Bus" speedDev="0.05"/>
<vType id="truck" vClass="truck" emissionClass="HBEFA3/HDV" speedDev="0.05"/>
"""

COUNT_COLUMNS = ["interval_min", "approach", "movement", "cars", "buses", "trucks"]


@dataclass(frozen=True)
class Rate:
    start: float
    end: float
    approach: str
    movement: str
    vclass: str
    veh_h: float


@dataclass(frozen=True)
class Trip:
    id: str
    depart: float
    vclass: str
    approach: str
    movement: str


def synthetic_rates(ix: Intersection, peak: str, end: float, scale: float = 1.0) -> list[Rate]:
    rates = []
    for ap in ix.approaches:
        per_lane = VEH_PER_LANE_H["major" if ap.lanes >= 3 else "minor"]
        volume = ap.lanes * per_lane * scale * DIRECTIONAL[ap.heading not in DOMINANT[peak]]
        total = sum(TURN_SHARE[m] for m in ap.routes)
        rates += [Rate(0, end, ap.id, m, c, volume * TURN_SHARE[m] / total * MIX[c])
                  for m in ap.routes for c in CLASSES]
    return rates


def measured_rates(ix: Intersection, path: Path, warmup: float) -> tuple[list[Rate], float]:
    """Read turning counts. Rows are per interval; the first interval also feeds the warm-up."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = set(COUNT_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    routes = {a.id: a.routes for a in ix.approaches}
    clock: dict[tuple[str, str], float] = {}
    rates = []
    for n, row in enumerate(rows, 2):
        key = (row["approach"], row["movement"])
        if key[0] not in routes or key[1] not in routes[key[0]]:
            raise ValueError(f"{path}:{n}: unknown approach/movement {key}")
        minutes = float(row["interval_min"])
        counts = [float(row[c]) for c in ("cars", "buses", "trucks")]
        if minutes <= 0 or min(counts) < 0:
            raise ValueError(f"{path}:{n}: interval must be positive and counts not negative")
        start = clock.get(key, 0.0)
        end = (start or warmup) + minutes * 60
        clock[key] = end
        rates += [Rate(start, end, *key, c, v * 60 / minutes) for c, v in zip(CLASSES, counts)]
    if not rates:
        raise ValueError(f"{path}: no rows")
    if len(set(clock.values())) > 1:
        raise ValueError(f"{path}: every movement must cover the same total time")
    return rates, max(clock.values())


def make_trips(rates: list[Rate], seed: int) -> list[Trip]:
    """Poisson arrivals, one independent random stream per rate."""
    raw = []
    for r in rates:
        rng = random.Random(f"{seed}|{r.approach}|{r.movement}|{r.vclass}|{r.start}")
        t = r.start
        while r.veh_h > 0:
            t += rng.expovariate(r.veh_h / 3600)
            if t >= r.end:
                break
            raw.append((round(t, 2), r.approach, r.movement, r.vclass))
    raw.sort()
    return [Trip(f"{c}.{i}", t, c, a, m) for i, (t, a, m, c) in enumerate(raw)]


def write_routes(ix: Intersection, trips: list[Trip], path: Path) -> None:
    lines = ["<routes>", VTYPES]
    for ap in ix.approaches:
        for move, edges in ap.routes.items():
            lines.append(f'<route id="{ap.id}|{MOVEMENTS.index(move)}" edges="{" ".join(edges)}"/>')
    lines += [f'<vehicle id="{t.id}" type="{t.vclass}" route="{t.approach}|{MOVEMENTS.index(t.movement)}" '
              f'depart="{t.depart}" departLane="best" departSpeed="max"/>' for t in trips]
    path.write_text("\n".join([*lines, "</routes>"]), encoding="utf-8")
