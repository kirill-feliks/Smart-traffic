"""Run SUMO for one plan and one seed and collect per-vehicle results."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import sumolib
import traci

from .demand import Rate, Trip, make_trips, write_routes
from .metrics import RunMetrics, summarize
from .network import Intersection
from .signals import AdaptiveParams, Phase, Stage, choose_stage, transition

DRAIN_S = 900  # after demand stops, let queued vehicles finish
DETECTOR_M = 80.0
QUEUE_EVERY_S = 5


@dataclass(frozen=True)
class Window:
    warmup: float
    end: float


def _write_inputs(ix: Intersection, trips: list[Trip], plan: list[Phase], work: Path,
                  detectors: bool) -> None:
    write_routes(ix, trips, work / "routes.rou.xml")
    rows = [f'<tlLogic id="{ix.tls_id}" type="static" programID="plan" offset="0">']
    rows += [f'<phase duration="{d}" state="{s}"/>' for d, s in plan]
    rows.append("</tlLogic>")
    if detectors:
        rows += [f'<laneAreaDetector id="det|{lane}" lane="{lane}" endPos="-0.1" '
                 f'length="{DETECTOR_M}" friendlyPos="true" period="100000" file="NUL"/>'
                 for lane in ix.entry_lanes]
    (work / "plan.add.xml").write_text("<additional>" + "".join(rows) + "</additional>", encoding="utf-8")


def _sumo_args(ix: Intersection, work: Path, seed: int, window: Window) -> list[str]:
    return [
        sumolib.checkBinary("sumo"), "-n", str(ix.net_file), "-r", str(work / "routes.rou.xml"),
        "-a", str(work / "plan.add.xml"), "--seed", str(seed), "--end", str(window.end + DRAIN_S),
        "--step-length", "1", "--time-to-teleport", "-1", "--no-step-log", "true",
        "--no-warnings", "true", "--device.emissions.probability", "1",
        "--tripinfo-output", str(work / "trips.xml"), "--tripinfo-output.write-unfinished", "true",
    ]


def read_trips(path: Path) -> dict[str, dict[str, float]]:
    result = {}
    for _, el in ET.iterparse(path):
        if el.tag == "tripinfo":
            em = el.find("emissions")
            result[el.get("id")] = {
                "arrival": float(el.get("arrival")), "duration": float(el.get("duration")),
                "distance": float(el.get("routeLength")), "waiting": float(el.get("waitingTime")),
                "delay_in": float(el.get("departDelay")),
                "co2_mg": float(em.get("CO2_abs")), "fuel_mg": float(em.get("fuel_abs")),
            }
            el.clear()
    return result


def run_fixed_quick(ix: Intersection, plan: list[Phase], rates: list[Rate], seed: int,
                    window: Window) -> RunMetrics:
    """Plain SUMO without TraCI. Used by the search; queues are not recorded."""
    work = Path(tempfile.mkdtemp(prefix="st_"))
    try:
        trips = make_trips(rates, seed)
        _write_inputs(ix, trips, plan, work, False)
        res = subprocess.run(_sumo_args(ix, work, seed, window), capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError(f"sumo failed:\n{res.stderr[-2000:]}")
        return summarize(trips, read_trips(work / "trips.xml"), [], window.warmup, window.end)
    finally:
        shutil.rmtree(work, ignore_errors=True)


class AdaptiveController:
    """Queue-aware stage selection from 80 m detectors, inside fixed safety bounds."""

    def __init__(self, ix: Intersection, stage_list: list[Stage], params: AdaptiveParams,
                 bus_priority: bool, conn) -> None:
        self.ix, self.stages, self.p, self.bus, self.conn = ix, stage_list, params, bus_priority, conn
        entry = set(ix.entry_lanes)
        # Only protected green counts as served: a permissive left ("g") may still be stuck.
        self.lanes = [({ix.links[i][0] for i, s in enumerate(st.state) if s == "G"}
                       or {ix.links[i][0] for i, s in enumerate(st.state) if s == "g"}) & entry
                      for st in stage_list]
        self.cur, self.green, self.held = 0, 0, 0
        self.red = [0] * len(stage_list)
        self.pending: list[str] = []
        conn.trafficlight.setRedYellowGreenState(ix.tls_id, stage_list[0].state)

    def idle(self) -> int:
        """Seconds until the next possible decision; the detectors are not needed before it."""
        if self.pending:
            return 1
        return max(1, self.stages[self.cur].min_green - self.green)

    def step(self, dt: int) -> None:
        for i in range(len(self.red)):
            self.red[i] = 0 if i == self.cur and not self.pending else self.red[i] + dt
        if self.pending:
            self.conn.trafficlight.setRedYellowGreenState(self.ix.tls_id, self.pending.pop(0))
            return
        self.green += dt
        if self.green < self.stages[self.cur].min_green:
            return
        det = self.conn.lanearea
        mine = self.lanes[self.cur]
        halted = {x: det.getLastStepHaltingNumber(f"det|{x}") for ls in self.lanes for x in ls - mine}
        # The busiest lane decides, so a full left pocket can compete with several through lanes.
        queued = [max((halted[x] for x in ls - mine), default=0) for ls in self.lanes]
        in_zone = max(det.getLastStepVehicleNumber(f"det|{x}") for x in mine)
        args = (self.cur, self.green, queued, in_zone, self.red, self.stages, self.p)
        nxt = choose_stage(*args)
        if nxt != self.cur and self.bus and self.held < self.p.bus_extension and any(
                v.startswith("bus") for x in mine for v in det.getLastStepVehicleIDs(f"det|{x}")):
            nxt = choose_stage(*args, hold=True)
            self.held += nxt == self.cur
        if nxt != self.cur:
            change = transition(self.stages[self.cur].state, self.stages[nxt].state)
            self.pending = [s for d, s in change for _ in range(d)] + [self.stages[nxt].state]
            self.conn.trafficlight.setRedYellowGreenState(self.ix.tls_id, self.pending.pop(0))
            self.cur, self.green, self.held = nxt, 0, 0


def run_full(ix: Intersection, plan: list[Phase], rates: list[Rate], seed: int, window: Window,
             adaptive: tuple[list[Stage], AdaptiveParams, bool] | None = None) -> RunMetrics:
    """TraCI run with queue sampling, optionally under adaptive control."""
    work = Path(tempfile.mkdtemp(prefix="st_"))
    label = work.name
    try:
        trips = make_trips(rates, seed)
        _write_inputs(ix, trips, plan, work, adaptive is not None)
        traci.start(_sumo_args(ix, work, seed, window), label=label)
        conn = traci.getConnection(label)
        try:
            groups = {a.id: next(iter(a.routes.values())) for a in ix.approaches}
            groups = {k: r[: r.index(k) + 1] for k, r in groups.items()}
            control = AdaptiveController(ix, *adaptive, conn) if adaptive else None
            queues, now, stop = [], 0, int(window.end + DRAIN_S)
            while conn.simulation.getMinExpectedNumber() > 0 and now < stop:
                dt = QUEUE_EVERY_S - now % QUEUE_EVERY_S
                if control:
                    dt = min(dt, control.idle())
                now += dt
                conn.simulationStep(float(now))
                if control:
                    control.step(dt)
                if now % QUEUE_EVERY_S == 0 and window.warmup <= now < window.end:
                    queues.append([sum(conn.edge.getLastStepHaltingNumber(e) for e in edges)
                                   for edges in groups.values()])
        finally:
            conn.close()
        return summarize(trips, read_trips(work / "trips.xml"), queues, window.warmup, window.end)
    finally:
        shutil.rmtree(work, ignore_errors=True)
