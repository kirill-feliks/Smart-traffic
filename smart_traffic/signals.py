"""Signal plans: safe phases, fixed-time search and the adaptive decision rule."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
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
    yellow: int = YELLOW_S
    all_red: int = ALL_RED_S


@dataclass(frozen=True)
class SignalPlan:
    """A real plan measured on site or supplied by the city."""

    greens: list[int]
    yellow: int = YELLOW_S
    all_red: int = ALL_RED_S
    min_green: list[int] | None = None  # e.g. pedestrian crossing times

    def check(self, stage_count: int) -> None:
        for name, values in (("greens", self.greens), ("min_green", self.min_green)):
            if values is None:
                continue
            if not isinstance(values, list) or len(values) != stage_count:
                raise ValueError(f"signal plan: {name} needs {stage_count} values, one per stage")
            if any(type(v) is not int or v < 1 for v in values):
                raise ValueError(f"signal plan: {name} must be whole positive seconds")
        if type(self.yellow) is not int or type(self.all_red) is not int or self.yellow < 3 or self.all_red < 0:
            raise ValueError("signal plan: yellow must be 3 s or more and all_red 0 s or more")

    def apply(self, stage_list: list[Stage]) -> list[Stage]:
        self.check(len(stage_list))
        mins = self.min_green or [s.min_green for s in stage_list]
        return [replace(s, min_green=m, yellow=self.yellow, all_red=self.all_red)
                for s, m in zip(stage_list, mins)]


@dataclass(frozen=True)
class AdaptiveParams:
    """Limits for adjusting a fixed plan. gap=-1, stretch=1.0, skip=False repeats the plan exactly."""

    targets: tuple[int, ...]  # green seconds of the plan being adjusted
    gap: int = 0  # end green early once the busiest served lane has this many vehicles or fewer
    stretch: float = 1.25  # longest green as a multiple of the target
    skip: bool = True  # pass over stages where nobody waits
    bus_extension: int = 10


FLOWING_VEH = 4  # vehicles in 80 m of one lane that still justify running past the target


def green_indices(phases: list[Phase]) -> list[int]:
    """Real green phases: no yellow, and not the short all-red clearance."""
    return [i for i, (dur, st) in enumerate(phases)
            if "y" not in st.lower() and "g" in st.lower() and dur > ALL_RED_S]


def stage_movements(ix: Intersection, stage: Stage) -> list[tuple[str, str, str]]:
    """(street, heading, movement) for every movement with green in this stage."""
    green = {(a.rsplit("_", 1)[0], b.rsplit("_", 1)[0])
             for s, (a, b) in zip(stage.state, ix.links) if s in "Gg"}
    return [(a.street, a.heading, m) for a in ix.approaches for m, r in a.routes.items()
            if (a.id, r[r.index(a.id) + 1]) in green]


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


def transition(cur: str, nxt: str, yellow_s: int = YELLOW_S, all_red_s: int = ALL_RED_S) -> list[Phase]:
    """Yellow then all-red for every movement that loses its green."""
    losing = [a in "Gg" and b not in "Gg" for a, b in zip(cur, nxt)]
    yellow = "".join("y" if lose else (a if a in "Gg" else "r") for a, lose in zip(cur, losing))
    red = "".join(a if a in "Gg" and b in "Gg" else "r" for a, b in zip(cur, nxt))
    return [(d, s) for d, s in ((yellow_s, yellow), (all_red_s, red)) if d > 0]


def build_plan(stage_list: list[Stage], greens: list[int]) -> list[Phase]:
    """Greens are used as given, so a real plan is reproduced exactly."""
    plan: list[Phase] = []
    for i, (stage, green) in enumerate(zip(stage_list, greens)):
        plan.append((green, stage.state))
        plan += transition(stage.state, stage_list[(i + 1) % len(stage_list)].state,
                           stage.yellow, stage.all_red)
    return plan


def default_greens(ix: Intersection) -> list[int]:
    return [ix.phases[i][0] for i in green_indices(ix.phases)]


def split_cycle(cycle: int, weights: list[float], stage_list: list[Stage]) -> list[int]:
    """Give every stage its minimum, then share the rest of the cycle by weight."""
    mins = [s.min_green for s in stage_list]
    spare = max(0, cycle - sum(s.yellow + s.all_red for s in stage_list) - sum(mins))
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


def choose_stage(cur: int, green_s: int, waiting: list[int], in_zone: int,
                 stage_list: list[Stage], p: AdaptiveParams, hold: bool = False) -> int:
    """Return the stage to run next; equal to `cur` means keep the green.

    waiting: vehicles in the busiest lane of each stage, skipping lanes `cur` serves.
    in_zone: vehicles in the busiest lane of the current green within detector range.
    hold: a bus is approaching on green and its extension is not used up.
    Stages keep their order, so no demand waits longer than one full cycle for its green.
    """
    if hold or green_s < stage_list[cur].min_green:
        return cur
    order = [(cur + k) % len(stage_list) for k in range(1, len(stage_list))]
    nxt = next((i for i in order if waiting[i] > 0 or not p.skip), cur)
    target = p.targets[cur]
    over = green_s >= target and (in_zone < FLOWING_VEH or green_s >= target * p.stretch)
    return nxt if over or in_zone <= p.gap else cur
