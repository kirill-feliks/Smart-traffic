"""Local web panel. Listens on this computer only and runs `smart_traffic run` in a subprocess."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .demand import COUNT_COLUMNS
from .network import Intersection
from .report import HEADING_RU, MOVE_RU
from .signals import SignalPlan, stage_movements, stages

PAGE = Path(__file__).with_name("panel.html")
MAX_BODY = 100_000


def published(ix: Intersection, folder: Path) -> dict:
    """Plan and counts kept in the repository for this junction, to fill the form in advance."""
    result: dict = {}
    if (folder / "plan.json").exists():
        result["plan"] = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if (folder / "morning.csv").exists():
        with open(folder / "morning.csv", newline="", encoding="utf-8") as fh:
            rows = {(r["approach"], r["movement"]): r for r in csv.DictReader(fh)}
        order = [rows[a.id, m] for a in ix.approaches for m in a.routes]
        result["minutes"] = int(order[0]["interval_min"])
        result["counts"] = [[int(r[c]) for c in ("cars", "buses", "trucks")] for r in order]
    return result


def describe_form(ix: Intersection, notes: list[str], data: Path) -> dict:
    who = []
    for st in stages(ix):
        groups: dict[tuple[str, str], list[str]] = {}
        for street, heading, move in stage_movements(ix, st):
            groups.setdefault((street, heading), []).append(MOVE_RU[move])
        who.append([f"{s}, на {HEADING_RU[h]}: {', '.join(m)}" for (s, h), m in groups.items()])
    return {
        "notes": notes,
        "published": published(ix, data),
        "stages": [{"who": w, "min_green": st.min_green} for w, st in zip(who, stages(ix))],
        "movements": [{"approach": a.id, "movement": m,
                       "label": f"{a.street}, на {HEADING_RU[a.heading]}: {MOVE_RU[m]}"}
                      for a in ix.approaches for m in a.routes],
    }


def _whole(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value) or not low <= value <= high:
        raise ValueError(f"{name}: нужно целое число от {low} до {high}")
    return int(value)


def prepare(body: dict, form: dict, out: Path) -> list[str]:
    """Validate the form, write input files and return command line arguments."""
    out.mkdir(parents=True, exist_ok=True)
    args = ["run", "--preset", str(body["preset"]), "--out", str(out)]
    greens, mins = body.get("greens") or [], body.get("min_green") or []
    count = len(form["stages"])
    if any(g is not None for g in greens):
        if len(greens) != count or None in greens:
            raise ValueError("Заполните зелёный для всех фаз или оставьте все поля пустыми")
        if len(mins) != count:
            raise ValueError("Заполните минимум для всех фаз")
        plan = {"greens": [_whole(g, "Зелёный", 1, 300) for g in greens],
                "min_green": [_whole(m, "Минимум", 1, 300) for m in mins],
                "yellow": _whole(body.get("yellow"), "Жёлтый", 3, 10),
                "all_red": _whole(body.get("all_red"), "Красный для всех", 0, 10)}
        SignalPlan(**plan).check(count)
        (out / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        args += ["--signal-plan", str(out / "plan.json")]
    counts = body.get("counts") or []
    if any(v is not None for row in counts for v in row):
        if len(counts) != len(form["movements"]) or any(row[0] is None for row in counts):
            raise ValueError("Заполните легковые для всех направлений (можно 0) или оставьте всю таблицу пустой")
        minutes = _whole(body.get("minutes"), "Считали минут", 1, 600)
        rows = [[_whole(v or 0, "Число машин", 0, 100_000) for v in row] for row in counts]
        if not sum(map(sum, rows)):
            raise ValueError("Число машин везде равно нулю")
        with open(out / "counts.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(COUNT_COLUMNS)
            for move, row in zip(form["movements"], rows):  # the counted rate is held for one hour
                writer.writerow([60, move["approach"], move["movement"], *(v * 60 / minutes for v in row)])
        args += ["--counts", str(out / "counts.csv")]
    return args + (["--demo"] if body.get("quick") else [])


class Panel:
    def __init__(self, presets: dict, load, out: Path) -> None:
        self.presets, self.load, self.out = presets, load, out
        self.lock, self.forms = threading.Lock(), {}
        self.process: subprocess.Popen | None = None
        self.job: dict = {"state": "idle"}

    def form(self, preset: str) -> dict:
        if preset not in self.presets:
            raise ValueError("Такого перекрёстка нет")
        with self.lock:
            if preset not in self.forms:
                self.forms[preset] = describe_form(*self.load(preset, self.out / "forms" / preset))
            return self.forms[preset]

    def start(self, body: dict) -> None:
        form = self.form(str(body.get("preset")))
        with self.lock:
            if self.job["state"] == "running":
                raise ValueError("Расчёт уже идёт")
            number = time.strftime("%Y%m%d-%H%M%S")
            out = self.out / number
            args = prepare(body, form, out)
            self.log = open(out / "log.txt", "w", encoding="utf-8")
            self.process = subprocess.Popen([sys.executable, "-m", "smart_traffic", *args], stdout=self.log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
            self.job = {"state": "running", "id": number, "title": self.presets[body["preset"]],
                        "began": time.time(), "out": out}

    def status(self) -> dict:
        with self.lock:
            job = self.job
            if job["state"] == "running":
                code = self.process.poll()
                if code is not None:
                    self.log.close()
                    job["state"] = "done" if code == 0 else "failed"
                    if code:
                        lines = (job["out"] / "log.txt").read_text(encoding="utf-8").strip().splitlines()
                        job["error"] = next((x for x in reversed(lines) if "rror" in x), "Подробности в log.txt")
                job["seconds"] = round(time.time() - job["began"])
            return {k: v for k, v in job.items() if k not in ("out", "began")}

    def stop(self) -> None:
        with self.lock:
            if self.job["state"] == "running":
                _kill_tree(self.process)
                self.log.close()
                self.job["state"] = "stopped"


def _kill_tree(process: subprocess.Popen) -> None:
    """The run starts its own workers and SUMO processes, so stop the whole group."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    else:
        import os
        import signal
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def make_server(panel: Panel, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            pass

        def send(self, code: int, data: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(data)
            except ConnectionError:  # the browser tab was closed
                pass

        def handle_request(self, action) -> None:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):  # blocks other sites from reaching the panel
                return self.send(403, b'{"error": "forbidden"}', "application/json")
            try:
                code, payload = 200, action()
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OSError) as err:
                code, payload = 400, {"error": str(err)}
            if isinstance(payload, bytes):
                return self.send(code, payload, "text/html")
            self.send(code, json.dumps(payload, ensure_ascii=False).encode(), "application/json")

        def do_GET(self) -> None:
            url = urllib.parse.urlsplit(self.path)

            def action():
                if url.path == "/":
                    return PAGE.read_bytes()
                if url.path == "/api/presets":
                    return [{"id": k, "title": v} for k, v in panel.presets.items()]
                if url.path == "/api/intersection":
                    return panel.form(urllib.parse.parse_qs(url.query).get("preset", [""])[0])
                if url.path == "/api/job":
                    return panel.status()
                if url.path == "/report" and panel.status()["state"] == "done":
                    return (panel.job["out"] / "report.html").read_bytes()
                raise ValueError("Страница не найдена")
            self.handle_request(action)

        def do_POST(self) -> None:
            def action():
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Нужен JSON")
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= MAX_BODY:
                    raise ValueError("Неверный размер запроса")
                body = json.loads(self.rfile.read(size))
                if self.path == "/api/run":
                    panel.start(body)
                elif self.path == "/api/stop":
                    panel.stop()
                else:
                    raise ValueError("Страница не найдена")
                return {"ok": True}
            self.handle_request(action)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(panel: Panel, port: int, open_browser: bool) -> None:
    server = make_server(panel, port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Панель: {url}\nЧтобы закрыть, нажмите Ctrl+C", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        panel.stop()
        server.server_close()
