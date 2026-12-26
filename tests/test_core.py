import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from smart_traffic import cli, demand, metrics, network, report, signals, simulate

P = signals.AdaptiveParams(targets=(30, 12), gap=0, stretch=1.5)
ST = [signals.Stage("Gr", 20), signals.Stage("rG", 7)]


@pytest.fixture(scope="session")
def ix(tmp_path_factory):
    return network.describe(network.build_demo(tmp_path_factory.mktemp("net")))


def test_turn_types():
    assert network.turn_type(0, 10) == "through"
    assert network.turn_type(0, 90) == "right"
    assert network.turn_type(0, 270) == "left"
    assert network.turn_type(350, 80) == "right"
    assert network.turn_type(0, 180) is None


def test_demo_intersection(ix):
    assert len(ix.approaches) == 4
    assert all(set(a.routes) == set(network.MOVEMENTS) for a in ix.approaches)
    assert [s.min_green for s in signals.stages(ix)] == [20, 7, 20, 7]


def test_transition_has_yellow_then_all_red():
    assert signals.transition("Gr", "rG") == [(3, "yr"), (2, "rr")]
    assert signals.transition("GG", "Gr") == [(3, "Gy"), (2, "Gr")]


def test_no_movement_loses_green_without_yellow(ix):
    plan = signals.build_plan(signals.stages(ix), signals.default_greens(ix))
    for (_, a), (_, b) in zip(plan, plan[1:] + plan[:1]):
        assert not any(x in "Gg" and y == "r" for x, y in zip(a, b))


@pytest.mark.parametrize("green,waiting,zone,expected", [
    (19, [0, 9], 0, 0),   # minimum green always holds
    (25, [0, 9], 0, 1),   # served early
    (25, [0, 9], 3, 0),   # plan still running
    (30, [0, 9], 3, 1),   # plan finished, flow has thinned out
    (30, [0, 9], 5, 0),   # plan finished, dense flow: extend
    (45, [0, 9], 5, 1),   # extension used up
    (90, [0, 0], 0, 0),   # nobody waits elsewhere: rest in green
])
def test_choose_stage(green, waiting, zone, expected):
    assert signals.choose_stage(0, green, waiting, zone, ST, P) == expected


def test_stage_order_is_kept_and_empty_stages_are_skipped():
    st = [signals.Stage(s, 7) for s in ("Grr", "rGr", "rrG")]
    p = signals.AdaptiveParams((10, 10, 10))
    assert signals.choose_stage(0, 10, [0, 1, 50], 0, st, p) == 1
    assert signals.choose_stage(0, 10, [0, 0, 50], 0, st, p) == 2


def test_neutral_settings_repeat_the_fixed_plan(ix):
    window = simulate.Window(100, 400)
    rates = demand.synthetic_rates(ix, "morning", window.end)
    st, greens = signals.stages(ix), [29, 8, 29, 8]
    plan = signals.build_plan(st, greens)
    neutral = signals.AdaptiveParams(tuple(greens), gap=-1, stretch=1.0, skip=False)
    fixed = simulate.run_full(ix, plan, rates, 7, window)
    assert simulate.run_full(ix, plan, rates, 7, window, (st, neutral, False)).wait_mean_s == pytest.approx(
        fixed.wait_mean_s, rel=0.05)


def test_search_is_reproducible_and_not_worse_than_start():
    def evaluate(plans):
        return [abs(a - 33) + abs(b - 12) for a, b in plans]
    first = signals.search_fixed(ST, [25, 25], evaluate, seed=3)
    assert first == signals.search_fixed(ST, [25, 25], evaluate, seed=3)
    assert first[1] <= evaluate([[25, 25]])[0]
    assert first[0][0] >= 20 and first[0][1] >= 7


def test_demand_reproducible_and_near_target(ix):
    rates = demand.synthetic_rates(ix, "morning", 3600)
    trips = demand.make_trips(rates, 1)
    assert trips == demand.make_trips(rates, 1)
    assert trips != demand.make_trips(rates, 2)
    assert len(trips) == pytest.approx(sum(r.veh_h for r in rates), rel=0.08)


def test_measured_counts(ix, tmp_path):
    ap = ix.approaches[0].id
    f = tmp_path / "c.csv"
    head = "interval_min,approach,movement,cars,buses,trucks\n"
    f.write_text(head + f"15,{ap},through,90,3,0\n15,{ap},through,60,0,0\n")
    rates, end = demand.measured_rates(ix, f, 600)
    assert end == 600 + 1800
    assert [(r.start, r.end, r.veh_h) for r in rates if r.vclass == "car"] == [
        (0.0, 1500, 360), (1500, 2400, 240)]
    f.write_text(head + "15,nowhere,through,1,0,0\n")
    with pytest.raises(ValueError, match="unknown approach"):
        demand.measured_rates(ix, f, 600)


def test_summary_counts_waiting_outside_and_unserved():
    trips = [demand.Trip(f"car.{i}", 10.0, "car", "a", "through") for i in range(3)]
    row = dict(duration=100, distance=1000, waiting=20, co2_mg=1e6, fuel_mg=745_000)
    info = {"car.0": dict(row, arrival=110, delay_in=0), "car.1": dict(row, arrival=-1, delay_in=200)}
    m = metrics.summarize(trips, info, [[1, 4], [3, 0]], 0, 3600)
    assert m.wait_mean_s == 120 and m.wait_max_s == 220
    assert m.unserved_veh == 2 and m.starved_veh == 1
    assert m.co2_kg_h == 2 and m.fuel_l_h == 2
    assert m.queue_mean_veh == 4 and m.queue_max_veh == 4


def test_runs_repeat_exactly_and_adaptive_works(ix):
    window = simulate.Window(100, 400)
    rates = demand.synthetic_rates(ix, "evening", window.end)
    st = signals.stages(ix)
    plan = signals.build_plan(st, signals.default_greens(ix))
    a, b = (simulate.run_full(ix, plan, rates, 5, window) for _ in range(2))
    quick = simulate.run_fixed_quick(ix, plan, rates, 5, window)
    assert a == b and quick.wait_mean_s == a.wait_mean_s
    adaptive = [simulate.run_full(ix, plan, rates, 5, window, (st, signals.AdaptiveParams((29, 8, 29, 8)), True)) for _ in range(2)]
    assert adaptive[0] == adaptive[1] and adaptive[0] != a
    assert adaptive[0].unserved_veh == 0


def _osm(path):
    """Two dual carriageways crossing at four signal nodes, as OSM maps large junctions."""
    pts, ways, nid = {}, [], 0

    def node(x, y, sig=False):
        nonlocal nid
        nid += 1
        pts[nid] = (71.4 + x / 69700, 51.1 + y / 111200, sig)
        return nid
    corner = {(x, y): node(x, y, True) for x in (-8, 8) for y in (-8, 8)}
    for x, d, name in ((8, 1, "проспект Туран"), (-8, -1, "проспект Туран")):
        ways.append((name, [node(x, -500 * d), corner[x, -8 * d], corner[x, 8 * d], node(x, 500 * d)], 3))
    for y, d in ((-8, 1), (8, -1)):
        ways.append(("улица Тест", [node(-500 * d, y), corner[-8 * d, y], corner[8 * d, y], node(500 * d, y)], 2))
    root = ET.Element("osm", version="0.6")
    for i, (lon, lat, sig) in pts.items():
        n = ET.SubElement(root, "node", id=str(i), lat=f"{lat:.7f}", lon=f"{lon:.7f}", version="1")
        if sig:
            ET.SubElement(n, "tag", k="highway", v="traffic_signals")
    for i, (name, refs, lanes) in enumerate(ways, 1):
        w = ET.SubElement(root, "way", id=str(i), version="1")
        for r in refs:
            ET.SubElement(w, "nd", ref=str(r))
        for k, v in (("highway", "primary"), ("oneway", "yes"), ("lanes", str(lanes)), ("name", name)):
            ET.SubElement(w, "tag", k=k, v=v)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def test_osm_dual_carriageway(tmp_path):
    _osm(tmp_path / "x.osm")
    net = network.build_osm(tmp_path / "x.osm", tmp_path)
    ix = network.describe(net, (("Тұран", "Туран"), ("Тест",)))
    assert sorted(a.heading for a in ix.approaches) == ["E", "N", "S", "W"]
    assert all(set(a.routes) == set(network.MOVEMENTS) for a in ix.approaches)
    with pytest.raises(ValueError, match="no signal"):
        network.describe(net, (("Нет такой",),))


def test_cli_demo_writes_report(tmp_path):
    assert cli.main(["run", "--demo", "--peak", "morning", "--mode", "adaptive_traci", "--out", str(tmp_path)]) == 0
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "назвать нельзя" in html and "учебный" in html and "data:image/png" in html
    assert (tmp_path / "results.csv").read_text().count("\n") == 1 + 3 * 3


def test_lane_overrides(tmp_path):
    _osm(tmp_path / "x.osm")
    changed = network.apply_lanes(tmp_path / "x.osm", tmp_path / "y.osm", {"Туран": 5}, {"Тест": 4})
    assert changed == ["улица Тест"]  # assumed values never replace existing tags
    ix = network.describe(network.build_osm(tmp_path / "y.osm", tmp_path), (("Туран",), ("Тест",)))
    assert {a.street: a.lanes for a in ix.approaches} == {"проспект Туран": 3, "улица Тест": 4}


def test_roads_only_drops_editor_names():
    raw = (b'<osm><node id="1" lat="1" lon="1" user="someone" uid="5"/><node id="2" lat="1" lon="2"/>'
           b'<way id="3" user="someone"><nd ref="1"/><tag k="highway" v="primary_link"/></way>'
           b'<way id="4"><nd ref="2"/><tag k="building" v="yes"/></way></osm>')
    out = cli.roads_only(raw)
    assert b"someone" not in out and b'id="3"' in out and b'id="2"' not in out and b'id="4"' not in out


def test_left_pockets_add_protected_left(tmp_path):
    _osm(tmp_path / "x.osm")
    streets = (("Туран",), ("Тест",))
    net = network.build_osm(tmp_path / "x.osm", tmp_path)
    before = network.describe(net, streets)
    net, widened = network.add_left_pockets(net, before.tls_id, tmp_path)
    after = network.describe(net, streets, before.tls_id)
    assert len(widened) == 4
    assert len(signals.stages(after)) == 4
    assert [a.routes for a in after.approaches] == [a.routes for a in before.approaches]


def test_left_turn_waits_for_its_own_stage():
    assert signals.protected_only(["GGgr", "rrGr", "rrrG"]) == ["GGrr", "rrGr", "rrrG"]
    assert signals.protected_only(["Gg", "rG"]) == ["Gr", "rG"]
    assert signals.protected_only(["Ggr", "rrG"]) == ["Ggr", "rrG"]  # nothing protects it: keep


def test_real_plan_is_reproduced_exactly(ix):
    plan = signals.SignalPlan([15, 7, 30, 9], yellow=4, all_red=4, min_green=[25, 7, 25, 7])
    st = plan.apply(signals.stages(ix))
    built = signals.build_plan(st, plan.greens)
    assert [d for d, _ in built] == [15, 4, 4, 7, 4, 4, 30, 4, 4, 9, 4, 4]
    assert [s.min_green for s in st] == [25, 7, 25, 7]
    for bad in (dict(greens=[10, 10]), dict(greens=[10, 7, 10, "9"]), dict(greens=[9] * 4, yellow=1)):
        with pytest.raises(ValueError, match="signal plan"):
            signals.SignalPlan(**bad).check(4)


def test_cli_with_measured_counts_and_plan(ix, tmp_path):
    counts, plan, out = tmp_path / "c.csv", tmp_path / "p.json", tmp_path / "out"
    rows = [f"10,{a.id},{m},{60 if m == 'through' else 12},2,1" for a in ix.approaches for m in a.routes]
    counts.write_text("interval_min,approach,movement,cars,buses,trucks\n" + "\n".join(rows))
    plan.write_text('{"greens": [35, 10, 25, 8], "all_red": 4}')
    args = ["run", "--demo", "--mode", "optimized_fixed", "--counts", str(counts), "--signal-plan", str(plan)]
    assert cli.main([*args, "--out", str(out)]) == 0
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Измеренный поток" in html and "назвать нельзя" not in html
    plan.write_text('{"green": [1]}')
    assert cli.main([*args, "--out", str(out)]) == 1


def test_jammed_modes_are_not_compared():
    def run(wait, unserved):
        values = dict.fromkeys(metrics.METRICS, 1.0) | {"wait_mean_s": wait, "unserved_veh": unserved}
        return [metrics.RunMetrics(**values)] * 2
    base, good, jam = run(100.0, 0), run(50.0, 0), run(20.0, 500)
    result = {"vehicles_per_hour": 1000, "comparison": {
        "baseline": metrics.compare(base, base), "optimized_fixed": metrics.compare(base, good),
        "adaptive_traci": metrics.compare(base, jam)}}
    text = " ".join(report.takeaways(result))
    assert "Подобранный план: снижает" in text
    assert "Адаптивный: в модели затор" in text and "Адаптивный: снижает" not in text


def test_recommendation_lists_seconds_per_stage(ix):
    moves = signals.stage_movements(ix, signals.stages(ix)[1])
    assert {(h, m) for _, h, m in moves} == {("N", "left"), ("S", "left")}
    values = dict.fromkeys(metrics.METRICS, 1.0) | {"unserved_veh": 0}
    slow, fast = ([metrics.RunMetrics(**(values | {"wait_mean_s": w}))] * 2 for w in (60.0, 30.0))
    result = {"vehicles_per_hour": 1000, "parameters": {"baseline_greens": [8], "optimized_greens": [20]},
              "stages": [{"movements": moves, "yellow": 3, "all_red": 2}],
              "comparison": {"baseline": metrics.compare(slow, slow), "optimized_fixed": metrics.compare(slow, fast)}}
    assert "+12 с" in report.recommendation(result, True)
    assert "не совет для дороги" in report.recommendation(result, False)
    result["comparison"]["optimized_fixed"] = metrics.compare(slow, slow)
    assert "Рекомендации нет" in report.recommendation(result, True)


def test_published_kabanbay_plan_is_reproduced(tmp_path):
    from smart_traffic import panel
    args = argparse.Namespace(preset="kabanbay", osm=None, out=str(tmp_path), streets=None, tls=None, lanes=None,
                              no_left_pockets=False)
    ix, _, notes = cli.load(args)
    plan = json.loads(Path("data/kabanbay/plan.json").read_text())
    stage_list = signals.SignalPlan(**plan).apply(signals.stages(ix))
    phases = signals.build_plan(stage_list, plan["greens"])
    assert sum(d for d, _ in phases) == 103  # cycle printed in the article
    assert [len(signals.stage_movements(ix, s)) for s in stage_list] == [3, 3, 5, 3]
    for name, total in (("morning", 5262), ("evening", 5600)):
        rates, end = demand.measured_rates(ix, Path(f"data/kabanbay/{name}.csv"), 0)
        assert end == 3600 and round(sum(r.veh_h for r in rates)) == total
    assert len(panel.describe_form(ix, notes, Path("data/kabanbay"))["published"]["counts"]) == 10
