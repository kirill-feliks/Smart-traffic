"""Command line: `panel` opens the web panel, `inspect` shows a signal, `run` compares strategies, `fetch` downloads a map."""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import sumolib

from . import pipeline, report
from .demand import COUNT_COLUMNS
from .network import (DEFAULT_SPEED_KMH, Intersection, Preset, add_left_pockets, apply_lanes, build_demo,
                      build_osm, describe)
from .signals import SignalPlan, default_greens, stages

PRESETS = {
    "demo": Preset("Учебный перекрёсток (не реальный)"),
    "turan": Preset("Туран / Улы Дала", (71.3870, 51.0950, 71.4030, 51.1052),
                    (("Тұран", "Туран"), ("Ұлы Дала", "Улы Дала")),
                    (("Тұран", 3), ("Ұлы Дала", 2))),
    "mangilik-el": Preset("Мангилик Ел / Улы Дала", (71.4190, 51.0903, 71.4350, 51.1007),
                          (("Мәңгілік Ел", "Мангилик Ел"), ("Ұлы Дала", "Улы Дала")),
                          (("Мәңгілік Ел", 3), ("Ұлы Дала", 2))),
    "kabanbay": Preset("Кабанбай батыра / Улы Дала", (71.3980, 51.0930, 71.4140, 51.1040),
                       (("Қабанбай", "Кабанбай"), ("Ұлы Дала", "Улы Дала")),
                       (),
                       ("Nt Nr St", "Nt Nr Nl", "Et El* Wt Wl* Wr", "St Sl Wr"),
                       "Фазы, план светофора от 16.08.2022 и подсчёт машин взяты из статьи: Жандарбекова, Арпабеков, "
                       "Мурзабекова, Вестник ЕНУ, 2023, doi.org/10.32523/2616-7263-2023-143-2-156-166. "
                       "С тех пор план и поток могли измениться. В статье нет доли автобусов и грузовых, "
                       "все машины посчитаны как легковые. "
                       "Принято по 3 полосы в каждую сторону: с 2 полосами, как местами в карте, "
                       "подсчитанный поток не проходит. Полосы нужно сверить с местностью. "
                       "Левые повороты с Улы Дала модель занижает: в пробном расчёте за 40 минут "
                       "проехала примерно половина подсчитанных машин.",
                       (("Қабанбай", 3), ("Ұлы Дала", 3))),
    "turan-orynbor": Preset("Туран / Орынбор", (71.3920, 51.1080, 71.4075, 51.1184),
                            (("Тұран", "Туран"), ("Орынбор",)), (("Тұран", 3), ("Орынбор", 2))),
    "turan-syganak": Preset("Туран / Сыганак", (71.3967, 51.1219, 71.4125, 51.1321),
                            (("Тұран", "Туран"), ("Сығанақ", "Сыганак")), (("Тұран", 3), ("Сығанақ", 4))),
}


def load(args: argparse.Namespace) -> tuple[Intersection, str, list[str]]:
    work = Path(args.out) / "network"
    preset = PRESETS[args.preset]
    if not args.osm and preset.bbox is None:
        return describe(build_demo(work)), preset.title, []
    osm = Path(args.osm or f"maps/{args.preset}.osm")
    if not osm.exists():
        raise ValueError(f"no map file {osm}; run: python -m smart_traffic fetch --preset {args.preset}")
    streets = tuple((s,) for s in args.streets) if args.streets else preset.streets
    spec = () if args.streets or args.osm or args.tls else preset.stages
    forced = {}
    for item in args.lanes or []:
        name, _, count = item.rpartition("=")
        if not name or not count.isdigit() or not 1 <= int(count) <= 8:
            raise ValueError(f"--lanes expects NAME=NUMBER, got {item!r}")
        forced[name] = int(count)
    work.mkdir(parents=True, exist_ok=True)
    assumed = dict(preset.lanes)
    changed = apply_lanes(osm, work / "map.osm", assumed, {**(dict(preset.forced_lanes) if spec else {}), **forced})
    net = build_osm(work / "map.osm", work)
    ix = describe(net, streets, args.tls)
    pockets: list[str] = []
    if not args.no_left_pockets:
        net, pockets = add_left_pockets(net, ix.tls_id, work)
    ix = describe(net, streets, ix.tls_id, spec)
    notes = [f"Число полос в одну сторону задано флагом --lanes: {n}, {v}." for n, v in forced.items()]
    notes += [f"Для части улицы {n} в OpenStreetMap нет числа полос. Принято {v} в одну сторону, "
              "нужно сверить с местностью." for n, v in assumed.items()
              if any(n in c for c in changed) and not any(f.lower() in n.lower() for f in forced)]
    if pockets:
        notes.append(f"В карте нет отдельных полос для левого поворота. Они добавлены как допущение на подходах: "
                     f"{len(pockets)}." + ("" if spec else " Вместе с ними появились отдельные фазы левого поворота."))
    if spec:
        notes.append(preset.note)
    notes.append(f"Где скорость не отмечена, принято {DEFAULT_SPEED_KMH} км/ч. "
                 "Карта: участники OpenStreetMap, лицензия ODbL.")
    names = " / ".join(sorted({a.street for a in ix.approaches}))
    return ix, f"Перекрёсток: {names}", notes


ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street"}


def roads_only(data: bytes) -> bytes:
    """Keep drivable roads and turn restrictions; drop editor names and everything else."""
    root = ET.fromstring(data)

    def tags(el: ET.Element) -> dict[str, str]:
        return {t.get("k", ""): t.get("v", "") for t in el.findall("tag")}

    ways = [w for w in root.findall("way") if tags(w).get("highway", "").removesuffix("_link") in ROADS]
    used = {nd.get("ref") for w in ways for nd in w.findall("nd")}
    keep = [n for n in root.findall("node") if n.get("id") in used] + ways
    keep += [r for r in root.findall("relation") if tags(r).get("type") == "restriction"]
    out = ET.Element("osm", version="0.6", attribution="OpenStreetMap contributors",
                     license="http://opendatacommons.org/licenses/odbl/1-0/")
    for el in keep:
        for attr in ("user", "uid", "changeset", "timestamp"):
            el.attrib.pop(attr, None)
        out.append(el)
    return ET.tostring(out, encoding="utf-8", xml_declaration=True)


def cmd_fetch(args: argparse.Namespace) -> None:
    preset = PRESETS[args.preset]
    bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else preset.bbox
    if bbox is None or len(bbox) != 4:
        raise ValueError("give --bbox west,south,east,north")
    url = f"{args.server}/map?" + urllib.parse.urlencode({"bbox": ",".join(map(str, bbox))}, safe=",")
    req = urllib.request.Request(url, headers={"User-Agent": "smart-traffic"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = roads_only(resp.read())
    path = Path(args.osm or f"maps/{args.preset}.osm")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"{path}: {len(data)} bytes")


def cmd_inspect(args: argparse.Namespace) -> None:
    ix, title, notes = load(args)
    print(f"{title}\nsignal id: {ix.tls_id}\n\napproaches (use these ids in the counts file):")
    for a in ix.approaches:
        print(f"  {a.id}  {a.street}, travelling {a.heading}, {a.lanes} lanes: {', '.join(a.routes)}")
    print("\n" + "\n".join(notes))
    print("\ngreen stages (order used in the signal plan file):")
    for n, (st, g) in enumerate(zip(stages(ix), default_greens(ix)), 1):
        lanes = {ix.links[i][0].rsplit("_", 1)[0] for i, c in enumerate(st.state) if c == "G"}
        print(f"  {n}: {g} s, minimum {st.min_green} s, protected green from {', '.join(sorted(lanes))}")
    if args.counts_template:
        with open(args.counts_template, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(COUNT_COLUMNS)
            w.writerows([15, a.id, m, 0, 0, 0] for a in ix.approaches for m in a.routes)
        print(f"\ncounts template: {args.counts_template}")


def cmd_run(args: argparse.Namespace) -> None:
    ix, title, notes = load(args)
    quick = dict(runs=3, train_runs=1, steps=600, warmup=200, rounds=1) if args.demo else dict(
        runs=args.runs, steps=args.steps)
    modes = pipeline.MODES if args.mode == "all" else tuple(dict.fromkeys(("baseline", args.mode)))
    cfg = pipeline.Config(seed=args.seed, scale=args.scale, modes=modes, **quick)
    plan = None
    if args.signal_plan:
        try:
            plan = SignalPlan(**json.loads(Path(args.signal_plan).read_text(encoding="utf-8")))
        except TypeError as err:
            raise ValueError(f"{args.signal_plan}: {err}") from None
        plan.check(len(stages(ix)))
    warnings = []
    if args.preset == "demo" and not args.osm:
        warnings.append("Перекрёсток учебный. Эти цифры ничего не говорят о реальных улицах Астаны.")
    if args.counts:
        warnings.append("Поток задан по файлу подсчёта. Модель не сверена с реальными очередями и временем проезда.")
    else:
        warnings.append("Поток машин синтетический: объёмы заданы допущением, а не измерены.")
    if not plan:
        warnings.append("Исходный план светофора создан программой SUMO. Это не действующий план города, "
                        "поэтому улучшение относительно него не равно улучшению на дороге.")
    if plan and any(g < m for g, m in zip(plan.greens, plan.min_green or [s.min_green for s in stages(ix)])):
        warnings.append("В заданном плане есть зелёный короче минимального. Исходный режим посчитан как есть, "
                        "остальные режимы соблюдают минимум.")
    ped = "задан минимальный зелёный из плана" if plan and plan.min_green else "задан минимальный зелёный 20 с"
    warnings.append(f"Пешеходы не моделируются, для них {ped}. "
                    "Соседние светофоры не учитываются.")
    warnings += notes
    if args.demo:
        warnings.append("Быстрая проверка с малым числом прогонов. Для выводов не годится.")
    peaks = ["measured"] if args.counts else (
        ["morning", "evening"] if args.peak == "both" else [args.peak])
    results = []
    for peak in peaks:
        print(f"{peak}: running", flush=True)
        r = pipeline.evaluate_peak(ix, peak, cfg, Path(args.counts) if args.counts else None, plan)
        results.append(r)
        print("\n".join("  " + t for t in report.takeaways(r)), flush=True)
    version = subprocess.run([sumolib.checkBinary("sumo"), "--version"], capture_output=True, text=True)
    report.write_all({
        "title": title, "real_plan": plan is not None, "tls_id": ix.tls_id, "warnings": warnings, "results": results,
        "sumo_version": version.stdout.split("\n")[0].split()[-1],
        "command": "python -m smart_traffic " + shlex.join(args.raw),
    }, Path(args.out))
    print(f"report: {Path(args.out) / 'report.html'}")


def cmd_panel(args: argparse.Namespace) -> None:
    from .panel import Panel, serve

    def load_form(preset: str, out: Path) -> tuple[Intersection, list[str], Path]:
        ix, _, notes = load(argparse.Namespace(preset=preset, osm=None, out=str(out), streets=None, tls=None,
                                               lanes=None, no_left_pockets=False))
        return ix, notes, Path("data") / preset
    ready = {k: p.title for k, p in PRESETS.items() if p.bbox is None or Path(f"maps/{k}.osm").exists()}
    order = sorted(ready, key=lambda k: (k == "demo", not Path(f"data/{k}").exists()))  # real data first
    serve(Panel({k: ready[k] for k in order}, load_form, Path(args.out)), args.port, not args.no_browser)


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="smart_traffic", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, func in (("run", cmd_run), ("inspect", cmd_inspect), ("fetch", cmd_fetch)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--preset", choices=PRESETS, default="demo")
        p.add_argument("--osm", help="OpenStreetMap .osm file")
        p.add_argument("--out", default="out")
        if name == "fetch":
            p.add_argument("--bbox", help="west,south,east,north")
            p.add_argument("--server", default="https://api.openstreetmap.org/api/0.6")
            continue
        p.add_argument("--streets", nargs=2, metavar=("STREET_A", "STREET_B"))
        p.add_argument("--tls", help="exact signal id")
        p.add_argument("--lanes", nargs="+", metavar="NAME=N", help="lanes per direction, replaces OSM")
        p.add_argument("--no-left-pockets", action="store_true", help="do not add assumed left-turn lanes")
        if name == "inspect":
            p.add_argument("--counts-template", help="write an empty counts CSV here")
            continue
        p.add_argument("--mode", choices=("all", *pipeline.MODES), default="all")
        p.add_argument("--peak", choices=("both", "morning", "evening"), default="both")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--runs", type=int, default=10, help="evaluation runs per mode (2 or more)")
        p.add_argument("--steps", type=int, default=3600, help="measured seconds")
        p.add_argument("--scale", type=float, default=1.0, help="multiply synthetic volumes")
        p.add_argument("--counts", help="CSV with measured turning counts")
        p.add_argument("--signal-plan", help='JSON with the real plan: greens, yellow, all_red, min_green')
        p.add_argument("--demo", action="store_true", help="fast check with few short runs")
    p = sub.add_parser("panel", help="open the panel in a browser")
    p.set_defaults(func=cmd_panel)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--out", default="out/panel")
    p.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(raw)
    args.raw = raw
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0
