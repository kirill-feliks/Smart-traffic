"""Signal plans: safe phases, fixed-time search and the adaptive decision rule."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from .network import ALL_RED_S, YELLOW_S, Intersection

Phase = tuple[int, str]
MIN_GREEN_THROUGH_S = 20  # crossing time for pedestrians, who are not simulated
MIN_GREEN_TURN_S = 7
CYCLES_S = (60, 75, 90, 105, 120, 140)


@dataclass(frozen=True)
class Stage:
    state: str
    min_green: int


@dataclass(frozen=True)
class AdaptiveParams:
    margin: int = 2  # extra queued vehicles a rival stage needs to take over
    max_green: int = 60
    max_red: int = 120
    bus_extension: int = 10


def green_indices(phases: list[Phase]) -> list[int]:
    """Real green phases: no yellow, and not the short all-red clearance."""
    return [i for i, (dur, st) in enumerate(phases)
            if "y" not in st.lower() and "g" in st.lower() and dur > ALL_RED_S]


def protected_only(states: list[str]) -> list[str]:
    """Stop yielding turns in stages where they are permissive if another stage protects them.

    Otherwise cars wait in the middle of the junction, and skipping their stage can lock it for good.
    """
    protected = {i for st in states for i, s in enumerate(st) if s == "G"}
    return ["".join("r" if s == "g" and i in protected else s for i, s in enumerate(st)) for st in states]


def stages(ix: Intersection) -> list[Stage]:
    through = {(a.id, r[r.index(a.id) + 1]) for a in ix.approaches
               for m, r in a.routes.items() if m == "through"}
    result = []
    for state in protected_only([ix.phases[i][1] for i in green_indices(ix.phases)]):
        serves = any(s in "Gg" and (a.rsplit("_", 1)[0], b.rsplit("_", 1)[0]) in through
                     for s, (a, b) in zip(state, ix.links))
        result.append(Stage(state, MIN_GREEN_THROUGH_S if serves else MIN_GREEN_TURN_S))
    if len(result) < 2:
        raise ValueError("the signal needs at least two green phases")
    return result


def transition(cur: str, nxt: str) -> list[Phase]:
    """Yellow then all-red for every movement that loses its green."""
    losing = [a in "Gg" and b not in "Gg" for a, b in zip(cur, nxt)]
    yellow = "".join("y" if lose else (a if a in "Gg" else "r") for a, lose in zip(cur, losing))
    red = "".join(a if a in "Gg" and b in "Gg" else "r" for a, b in zip(cur, nxt))
    return [(YELLOW_S, yellow), (ALL_RED_S, red)]


def build_plan(stage_list: list[Stage], greens: list[int]) -> list[Phase]:
    plan: list[Phase] = []
    for i, (stage, green) in enumerate(zip(stage_list, greens)):
        plan.append((max(green, stage.min_green), stage.state))
        plan += transition(stage.state, stage_list[(i + 1) % len(stage_list)].state)
    return plan


def default_greens(ix: Intersection) -> list[int]:
    return [ix.phases[i][0] for i in green_indices(ix.phases)]


def split_cycle(cycle: int, weights: list[float], stage_list: list[Stage]) -> list[int]:
    """Give every stage its minimum, then share the rest of the cycle by weight."""
    mins = [s.min_green for s in stage_list]
    spare = max(0, cycle - len(mins) * (YELLOW_S + ALL_RED_S) - sum(mins))
    total = sum(weights) or 1.0
    return [m + round(spare * w / total) for m, w in zip(mins, weights)]


def search_fixed(stage_list: list[Stage], start: list[int],
                 evaluate: Callable[[list[list[int]]], list[float]],
                 seed: int, rounds: int = 4, batch: int = 12) -> tuple[list[int], float]:
    """Seeded random search refined around the best plan. Never returns worse than `start`."""
    rng = random.Random(seed)
    tried: dict[tuple[int, ...], float] = {}

    def score(plans: list[list[int]]) -> None:
        new = [list(p) for p in dict.fromkeys(map(tuple, plans)) if p not in tried]
        for plan, cost in zip(new, evaluate(new) if new else []):
            tried[tuple(plan)] = cost

    first = [max(g, s.min_green) for g, s in zip(start, stage_list)]
    even = [1.0] * len(stage_list)
    plans = [first] + [split_cycle(c, even, stage_list) for c in CYCLES_S]
    while len(plans) < batch + 6:
        plans.append(split_cycle(rng.choice(CYCLES_S), [rng.random() for _ in stage_list], stage_list))
    score(plans)
    for step in range(rounds - 1):
        elite = sorted(tried, key=lambda k: (tried[k], k))[:3]
        spread = 12 // (step + 1)
        score([[max(s.min_green, g + rng.randint(-spread, spread))
                for g, s in zip(rng.choice(elite), stage_list)] for _ in range(batch)])
    best = min(tried, key=lambda k: (tried[k], k))
    return list(best), tried[best]


def choose_stage(cur: int, green_s: int, queued: list[int], in_zone: int, red_s: list[int],
                 stage_list: list[Stage], p: AdaptiveParams, hold: bool = False) -> int:
    """Return the stage to run next; equal to `cur` means keep the green.

    queued: vehicles stopped in the busiest lane of each stage, skipping lanes `cur` serves.
    in_zone: vehicles in the busiest lane of the current green within detector range.
    hold: a bus is approaching on green and its extension is not used up.
    """
    if green_s < stage_list[cur].min_green:
        return cur
    rivals = [i for i, q in enumerate(queued) if i != cur and q > 0]
    if not rivals:
        return cur
    overdue = [i for i in rivals if red_s[i] >= p.max_red]
    if overdue:  # fairness beats everything except minimum green
        return max(overdue, key=lambda i: (red_s[i], -i))
    best = max(rivals, key=lambda i: (queued[i], red_s[i], -i))
    if green_s >= p.max_green or in_zone == 0 or queued[best] > in_zone + p.margin:
        return cur if hold else best
    return cur
