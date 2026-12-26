"""Tune every strategy on training seeds, then compare them on separate evaluation seeds."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from .demand import measured_rates, synthetic_rates
from .metrics import RunMetrics, compare
from .network import Intersection
from .signals import (AdaptiveParams, SignalPlan, build_plan, default_greens, search_fixed, stage_movements, stages)
from .simulate import Window, run_fixed_quick, run_full

MODES = ("baseline", "optimized_fixed", "adaptive_traci", "adaptive_bus")


@dataclass(frozen=True)
class Config:
    seed: int = 1
    runs: int = 10
    train_runs: int = 2
    steps: int = 3600
    warmup: int = 600
    rounds: int = 4
    scale: float = 1.0
    modes: tuple[str, ...] = MODES
    workers: int = max(1, os.cpu_count() or 1)


def cost(m: RunMetrics) -> float:
    """Mean wait, with weight on the slowest vehicles and on anyone left behind."""
    return m.wait_mean_s + 0.25 * m.wait_p95_s + m.unserved_veh


def evaluate_peak(ix: Intersection, peak: str, cfg: Config, counts: Path | None = None,
                  real_plan: SignalPlan | None = None) -> dict:
    window = Window(cfg.warmup, cfg.warmup + cfg.steps)
    if counts:
        rates, end = measured_rates(ix, counts, cfg.warmup)
        window = Window(cfg.warmup, end)
    else:
        rates = synthetic_rates(ix, peak, window.end, cfg.scale)
    stage_list = stages(ix)
    if real_plan:
        stage_list = real_plan.apply(stage_list)
        base_greens = real_plan.greens
    else:
        base_greens = [max(g, s.min_green) for g, s in zip(default_greens(ix), stage_list)]
    train = [cfg.seed * 1000 + i for i in range(cfg.train_runs)]
    test = [cfg.seed * 1000 + 500 + i for i in range(cfg.runs)]
    base_plan = build_plan(stage_list, base_greens)
    params: dict[str, object] = {"baseline_greens": list(base_greens)}
    results: dict[str, list[RunMetrics]] = {}

    with ProcessPoolExecutor(cfg.workers) as pool:
        def mean_costs(futures: list[list]) -> list[float]:
            return [sum(cost(f.result()) for f in fs) / len(fs) for fs in futures]

        def try_plans(plans: list[list[int]]) -> list[float]:
            return mean_costs([[pool.submit(run_fixed_quick, ix, build_plan(stage_list, p), rates, s, window)
                                for s in train] for p in plans])

        def final(plan, adaptive=None) -> list[RunMetrics]:
            return [f.result() for f in
                    [pool.submit(run_full, ix, plan, rates, s, window, adaptive) for s in test]]

        results["baseline"] = final(base_plan)
        if set(cfg.modes) - {"baseline"}:  # adaptive modes adjust this plan, so it is always needed
            best, _ = search_fixed(stage_list, base_greens, try_plans, cfg.seed, cfg.rounds)
            params["optimized_greens"] = best
            results["optimized_fixed"] = final(best_plan := build_plan(stage_list, best))
        if {"adaptive_traci", "adaptive_bus"} & set(cfg.modes):
            grid = [AdaptiveParams(tuple(best), gap, stretch, skip=gap >= 0)
                    for gap, stretch in product((-1, 0, 1, 2), (1.0, 1.25, 1.5))]
            costs = mean_costs([[pool.submit(run_full, ix, best_plan, rates, s, window, (stage_list, p, False))
                                 for s in train] for p in grid])
            chosen = grid[min(range(len(grid)), key=lambda i: (costs[i], i))]
            params["adaptive"] = asdict(chosen)
            for mode, bus in (("adaptive_traci", False), ("adaptive_bus", True)):
                if mode in cfg.modes:
                    results[mode] = final(best_plan, (stage_list, chosen, bus))
    fixed = results.get("optimized_fixed")
    return {
        "vs_fixed": {m: compare(fixed, rs) for m, rs in results.items()
                     if fixed and m.startswith("adaptive")},
        "stages": [{"movements": stage_movements(ix, s), "min_green": s.min_green, "yellow": s.yellow,
                    "all_red": s.all_red} for s in stage_list],
        "peak": peak, "vehicles_per_hour": round(sum(r.veh_h * (r.end - r.start) for r in rates) / window.end),
        "train_seeds": train, "test_seeds": test, "parameters": params,
        "runs": {m: [r.as_dict() for r in rs] for m, rs in results.items()},
        "comparison": {m: compare(results["baseline"], rs) for m, rs in results.items()},
    }
