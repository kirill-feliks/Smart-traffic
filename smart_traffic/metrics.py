"""Aggregate per-vehicle output into the numbers used in reports."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .demand import Trip

LITRE_MG = {"car": 745_000, "bus": 832_000, "truck": 832_000}  # petrol, diesel, diesel
STARVED_S = 180
MIN_EFFECT = 0.01  # smaller relative changes are not reported as a difference

# key -> (Russian label, unit, True when lower is better)
METRICS: dict[str, tuple[str, str, bool]] = {
    "wait_mean_s": ("Среднее ожидание", "с", True),
    "wait_p95_s": ("Ожидание, 95-й процентиль", "с", True),
    "wait_max_s": ("Максимальное ожидание", "с", True),
    "worst_approach_wait_s": ("Среднее ожидание на худшем подходе", "с", True),
    "bus_wait_mean_s": ("Среднее ожидание автобусов", "с", True),
    "travel_time_s": ("Среднее время проезда", "с", True),
    "speed_kmh": ("Средняя скорость", "км/ч", False),
    "queue_mean_veh": ("Средняя очередь, сумма подходов", "авто", True),
    "queue_max_veh": ("Максимальная очередь на подходе", "авто", True),
    "throughput_veh_h": ("Пропускная способность", "авто/ч", False),
    "co2_kg_h": ("Выбросы CO2", "кг/ч", True),
    "fuel_l_h": ("Расход топлива", "л/ч", True),
    "starved_veh": (f"Ждали дольше {STARVED_S} с", "авто", True),
    "unserved_veh": ("Не успели проехать", "авто", True),
}


@dataclass(frozen=True)
class RunMetrics:
    wait_mean_s: float
    wait_p95_s: float
    wait_max_s: float
    worst_approach_wait_s: float
    bus_wait_mean_s: float
    travel_time_s: float
    speed_kmh: float
    queue_mean_veh: float
    queue_max_veh: float
    throughput_veh_h: float
    co2_kg_h: float
    fuel_l_h: float
    starved_veh: float
    unserved_veh: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def summarize(trips: list[Trip], info: dict[str, dict[str, float]], queues: list[list[int]],
              warmup: float, end: float) -> RunMetrics:
    """Measure every vehicle scheduled inside [warmup, end), including those that never finished.

    Waiting includes time spent queued outside the network before insertion.
    """
    hours = (end - warmup) / 3600
    chosen = [t for t in trips if warmup <= t.depart < end]
    if not chosen:
        raise ValueError("no vehicles in the measurement window")
    seen = [(t, info[t.id]) for t in chosen if t.id in info]
    never_in = len(chosen) - len(seen)
    if not seen:
        raise ValueError("no vehicle entered the network")
    waits = np.array([i["waiting"] + i["delay_in"] for _, i in seen])
    times = np.array([i["duration"] + i["delay_in"] for _, i in seen])
    by_approach: dict[str, list[float]] = {}
    for (t, _), w in zip(seen, waits):
        by_approach.setdefault(t.approach, []).append(float(w))
    bus = [w for (t, _), w in zip(seen, waits) if t.vclass == "bus"]
    q = np.array(queues) if queues else np.zeros((1, 1))
    return RunMetrics(
        wait_mean_s=float(waits.mean()), wait_p95_s=float(np.percentile(waits, 95)),
        wait_max_s=float(waits.max()),
        worst_approach_wait_s=max(float(np.mean(v)) for v in by_approach.values()),
        bus_wait_mean_s=float(np.mean(bus)) if bus else 0.0,
        travel_time_s=float(times.mean()),
        speed_kmh=float(sum(i["distance"] for _, i in seen) / times.sum() * 3.6),
        queue_mean_veh=float(q.sum(axis=1).mean()), queue_max_veh=float(q.max()),
        throughput_veh_h=sum(warmup <= i["arrival"] < end for i in info.values()) / hours,
        co2_kg_h=sum(i["co2_mg"] for _, i in seen) / 1e6 / hours,
        fuel_l_h=sum(i["fuel_mg"] / LITRE_MG[t.vclass] for t, i in seen) / hours,
        starved_veh=float((waits > STARVED_S).sum()),
        unserved_veh=float(never_in + sum(i["arrival"] < 0 for _, i in seen)),
    )


# two-sided 95% Student t quantiles by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 12: 2.179, 14: 2.145, 19: 2.093, 24: 2.064, 29: 2.045}


def t95(df: int) -> float:
    """Quantile from the table; between entries use the next lower df (wider interval)."""
    return _T95[max(k for k in _T95 if k <= df)]


def compare(base: list[RunMetrics], other: list[RunMetrics]) -> dict[str, dict[str, float | bool | None]]:
    """Paired comparison: run i of both lists used the same seed and the same vehicles."""
    out: dict[str, dict[str, float | bool | None]] = {}
    for key in METRICS:
        b = np.array([getattr(m, key) for m in base])
        o = np.array([getattr(m, key) for m in other])
        diff = o - b
        half = t95(len(diff) - 1) * float(diff.std(ddof=1)) / math.sqrt(len(diff)) if len(diff) > 1 else None
        mean = float(diff.mean())
        out[key] = {
            "baseline": float(b.mean()), "value": float(o.mean()), "delta": mean, "ci95": half,
            "delta_pct": mean / float(b.mean()) * 100 if b.mean() else None,
            "significant": half is not None and abs(mean) > half
            and abs(mean) >= MIN_EFFECT * abs(float(b.mean())),
        }
    return out
