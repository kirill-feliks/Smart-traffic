"""Command line: `inspect` shows a signal, `run` compares strategies, `fetch` downloads a map."""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import sumolib

from . import pipeline, report
from .demand import COUNT_COLUMNS
from .network import Intersection, Preset, build_demo, build_osm, describe
from .signals import default_greens, stages

PRESETS = {
    "demo": Preset("Учебный перекрёсток (не реальный)"),
}


def load(args: argparse.Namespace) -> tuple[Intersection, str]:
    work = Path(args.out) / "network"
    preset = PRESETS[args.preset]
    if not args.osm and preset.bbox is None:
        return describe(build_demo(work)), preset.title
    osm = Path(args.osm or f"maps/{args.preset}.osm")
    if not osm.exists():
        raise ValueError(f"no map file {osm}; run: python -m smart_traffic fetch --preset {args.preset}")
    streets = tuple((s,) for s in args.streets) if args.streets else preset.streets
    ix = describe(build_osm(osm, work), streets, args.tls)
    names = " / ".join(sorted({a.street for a in ix.approaches}))
    return ix, f"Перекрёсток: {names}"


def cmd_fetch(args: argparse.Namespace) -> None:
    preset = PRESETS[args.preset]
    bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else preset.bbox
    if bbox is None or len(bbox) != 4:
        raise ValueError("give --bbox west,south,east,north")
    w, s, e, n = bbox
    query = f"[out:xml][timeout:90];(way[highway]({s},{w},{n},{e});>;);out body;"
    req = urllib.request.Request(args.server, urllib.parse.urlencode({"data": query}).encode(),
                                 {"User-Agent": "smart-traffic"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if b"<osm" not in data[:500]:
        raise ValueError("the server did not return OSM data")
    path = Path(args.osm or f"maps/{args.preset}.osm")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"{path}: {len(data)} bytes")


def cmd_inspect(args: argparse.Namespace) -> None:
    ix, title = load(args)
    print(f"{title}\nsignal id: {ix.tls_id}\n\napproaches (use these ids in the counts file):")
    for a in ix.approaches:
        print(f"  {a.id}  {a.street}, travelling {a.heading}, {a.lanes} lanes: {', '.join(a.routes)}")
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
    ix, title = load(args)
    quick = dict(runs=3, train_runs=1, steps=600, warmup=200, rounds=1) if args.demo else dict(
        runs=args.runs, steps=args.steps)
    modes = pipeline.MODES if args.mode == "all" else tuple(dict.fromkeys(("baseline", args.mode)))
    cfg = pipeline.Config(seed=args.seed, scale=args.scale, modes=modes, **quick)
    greens = json.loads(Path(args.signal_plan).read_text())["greens"] if args.signal_plan else None
    warnings = []
    if args.preset == "demo" and not args.osm:
        warnings.append("Перекрёсток учебный. Эти цифры ничего не говорят о реальных улицах Астаны.")
    if args.counts:
        warnings.append("Поток задан по файлу подсчёта. Модель не сверена с реальными очередями и временем проезда.")
    else:
        warnings.append("Поток машин синтетический: объёмы заданы допущением, а не измерены.")
    if not greens:
        warnings.append("Исходный план светофора создан программой SUMO. Это не действующий план города, "
                        "поэтому улучшение относительно него не равно улучшению на дороге.")
    warnings.append("Пешеходы не моделируются, для них задан минимальный зелёный 20 с. "
                    "Соседние светофоры не учитываются.")
    if args.demo:
        warnings.append("Быстрая проверка с малым числом прогонов. Для выводов не годится.")
    peaks = ["measured"] if args.counts else (
        ["morning", "evening"] if args.peak == "both" else [args.peak])
    results = []
    for peak in peaks:
        print(f"{peak}: running", flush=True)
        r = pipeline.evaluate_peak(ix, peak, cfg, Path(args.counts) if args.counts else None, greens)
        results.append(r)
        print("\n".join("  " + t for t in report.takeaways(r)), flush=True)
    version = subprocess.run([sumolib.checkBinary("sumo"), "--version"], capture_output=True, text=True)
    report.write_all({
        "title": title, "tls_id": ix.tls_id, "warnings": warnings, "results": results,
        "sumo_version": version.stdout.split("\n")[0].split()[-1],
        "command": "python -m smart_traffic " + shlex.join(args.raw),
    }, Path(args.out))
    print(f"report: {Path(args.out) / 'report.html'}")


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
            p.add_argument("--server", default="https://overpass-api.de/api/interpreter")
            continue
        p.add_argument("--streets", nargs=2, metavar=("STREET_A", "STREET_B"))
        p.add_argument("--tls", help="exact signal id")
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
        p.add_argument("--signal-plan", help='JSON {"greens": [...]} with the real green durations')
        p.add_argument("--demo", action="store_true", help="fast check with few short runs")
    args = parser.parse_args(raw)
    args.raw = raw
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0
