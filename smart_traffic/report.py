"""Write CSV, JSON, PNG charts and a self-contained HTML report (in Russian)."""
from __future__ import annotations

import base64
import csv
import json
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import METRICS

MODE_RU = {"baseline": "Исходный план", "optimized_fixed": "Подобранный план",
           "adaptive_traci": "Адаптивный", "adaptive_bus": "Адаптивный + автобусы"}
PEAK_RU = {"morning": "Утренний пик", "evening": "Вечерний пик", "measured": "Измеренный поток"}
CHARTS = ("wait_mean_s", "queue_mean_veh", "throughput_veh_h", "co2_kg_h")
INK, MUTED, BLUE, GRAY = "#191919", "#666666", "#257de0", "#a3a3a3"


def num(x: float | None, sign: bool = False) -> str:
    if x is None:
        return "н/д"
    digits = 0 if abs(x) >= 100 else 1
    return f"{x:{'+' if sign else ''}.{digits}f}".replace(".", ",").replace("-", "\u2212")


def draw(result: dict, path: Path) -> None:
    modes = list(result["comparison"])
    fig, axes = plt.subplots(4, 1, figsize=(6, 10), facecolor="white")
    for ax, key in zip(axes.flat, CHARTS):
        label, unit, lower = METRICS[key]
        cells = [result["comparison"][m][key] for m in modes]
        values = [c["value"] for c in cells]
        ys = range(len(modes))
        ax.barh(ys, values, height=0.52, color=[GRAY if m == "baseline" else BLUE for m in modes])
        for y, c in zip(ys, cells):
            pct = "" if y == 0 or c["delta_pct"] is None else f"  ({num(c['delta_pct'], True)}%)"
            ax.text(c["value"] + max(values) * 0.02, y, num(c["value"]) + pct,
                    va="center", color=INK, fontsize=9)
        ax.set_yticks(list(ys), [MODE_RU[m] for m in modes], color=INK, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.35 or 1)
        ax.set_xticks([])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{label}, {unit} ({'меньше' if lower else 'больше'} лучше)",
                     loc="left", fontsize=10, color=INK)
    fig.suptitle(PEAK_RU[result["peak"]], x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def jammed(result: dict, mode: str) -> bool:
    """More than 2% of an hour's traffic never finished, so averages describe the jam, not the plan."""
    return result["comparison"][mode]["unserved_veh"]["value"] > 0.02 * result["vehicles_per_hour"]


def takeaways(result: dict) -> list[str]:
    """Plain sentences built from the numbers, including the unfavourable ones."""
    out = []
    for mode, cells in result["comparison"].items():
        if jammed(result, mode):
            left = cells["unserved_veh"]["value"]
            out.append(f"{MODE_RU[mode]}: в модели затор, не проехали {num(left)} машин. "
                       "Цифры этого режима нельзя использовать для выводов.")
        if mode == "baseline" or jammed(result, mode):
            continue
        c = cells["wait_mean_s"]
        name = MODE_RU[mode]
        if jammed(result, "baseline"):
            out.append(f"{name}: среднее ожидание {num(c['value'])} с. С исходным планом не сравнивается, там затор.")
        elif not c["significant"]:
            out.append(f"{name}: разница в среднем ожидании не доказана на этих прогонах.")
        else:
            word = "снижает" if c["delta"] < 0 else "увеличивает"
            out.append(f"{name}: {word} среднее ожидание с {num(c['baseline'])} до {num(c['value'])} с "
                       f"({num(c['delta_pct'], True)}%, 95% интервал разницы ±{num(c['ci95'])} с).")
        worse = [METRICS[k][0].lower() for k, v in cells.items()
                 if v["significant"] and (v["delta"] > 0) == METRICS[k][2]]
        if worse and not jammed(result, "baseline"):
            out.append(f"{name}, стало хуже: {', '.join(worse)}.")
        fair = result.get("vs_fixed", {}).get(mode)
        if fair and not jammed(result, "optimized_fixed"):
            d = fair["wait_mean_s"]
            verdict = "разница не доказана" if not d["significant"] else (
                f"ожидание {'меньше' if d['delta'] < 0 else 'больше'} на {num(abs(d['delta_pct']))}%")
            out.append(f"{name} против подобранного плана: {verdict}.")
    return out


HEADING_RU = {"N": "север", "E": "восток", "S": "юг", "W": "запад"}
MOVE_RU = {"through": "прямо", "left": "налево", "right": "направо"}


def recommendation(result: dict, real_plan: bool) -> str:
    """What to change, stage by stage, or a plain statement that nothing can be recommended."""
    new = result["parameters"].get("optimized_greens")
    if not new:
        return ""
    if jammed(result, "optimized_fixed"):
        return "<h3>Что изменить</h3><p>Рекомендации нет: в модели затор даже с подобранным планом.</p>"
    wait = result["comparison"]["optimized_fixed"]["wait_mean_s"]
    if not (wait["significant"] and wait["delta"] < 0):
        return "<h3>Что изменить</h3><p>Рекомендации нет: подобранный план не дал доказанного улучшения.</p>"
    old = result["parameters"]["baseline_greens"]
    rows = []
    for n, (st, a, b) in enumerate(zip(result["stages"], old, new), 1):
        groups: dict[tuple[str, str], list[str]] = {}
        for street, heading, move in st["movements"]:
            groups.setdefault((street, heading), []).append(MOVE_RU[move])
        who = "<br>".join(f"{escape(s)}, на {HEADING_RU[h]}: {', '.join(m)}" for (s, h), m in groups.items())
        change = "без изменений" if a == b else f"{b - a:+d} с".replace("-", "\u2212")
        rows.append(f"<tr><td>{n}</td><td>{who}</td><td>{a} с</td><td>{b} с</td><td><b>{change}</b></td></tr>")
    pause = sum(s["yellow"] + s["all_red"] for s in result["stages"])
    rows.append(f"<tr><td></td><td>Весь цикл</td><td>{sum(old) + pause} с</td><td>{sum(new) + pause} с</td><td></td></tr>")
    status = ("Перед включением план должны проверить службы, отвечающие за светофор." if real_plan else
              "<b>Это пример, а не совет для дороги:</b> столбец «Сейчас» условный, действующий план не задан.")
    return (f'<h3>Что изменить: длительность зелёного</h3><p>{status}</p><div class="scroll"><table>'
            f"<tr><th>Фаза</th><th>Кому зелёный</th><th>Сейчас{'' if real_plan else ' (условно)'}</th>"
            f"<th>Поставить</th><th>Изменение</th></tr>{''.join(rows)}</table></div>")


def _table(result: dict) -> str:
    modes = list(result["comparison"])
    head = "".join(f"<th>{MODE_RU[m]}</th>" for m in modes)
    rows = []
    for key, (label, unit, lower) in METRICS.items():
        cells = []
        for m in modes:
            c = result["comparison"][m][key]
            note = ""
            if m != "baseline":
                if not c["significant"]:
                    note, cls = "нет доказанной разницы", "same"
                else:
                    good = (c["delta"] < 0) == lower
                    cls = "good" if good else "bad"
                    change = num(c["delta_pct"], True) + "%" if c["delta_pct"] is not None else num(c["delta"], True)
                    note = f"{'лучше' if good else 'хуже'}: {change}"
                note = f'<small class="{cls}">{note}</small>'
            cells.append(f"<td>{num(c['value'])}{note}</td>")
        rows.append(f"<tr><th>{label}, {unit}</th>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table><tr><th></th>{head}</tr>{"".join(rows)}</table></div>'


CSS = """
body{font:16px/1.5 system-ui,sans-serif;color:#191919;background:#fff;max-width:960px;margin:0 auto;padding:20px 16px}
h1{font-size:1.6rem;line-height:1.2}h2{margin-top:2.2rem}.note{border:1px solid #c9c9c9;padding:12px 16px;border-radius:6px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.card{border:1px solid #ddd;border-radius:6px;padding:12px}.card b{display:block;font-size:1.7rem}
.card span,small{color:#666}small{display:block}.good{color:#006b12}.bad{color:#b3261e}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;padding:8px;border-bottom:1px solid #e3e3e3}img{display:block;width:100%;max-width:620px;height:auto}
"""


def write_all(summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["peak", "mode", "seed", *METRICS])
        for r in summary["results"]:
            for mode, runs in r["runs"].items():
                for seed, run in zip(r["test_seeds"], runs):
                    w.writerow([r["peak"], mode, seed, *(round(run[k], 3) for k in METRICS)])
    parts = []
    for r in summary["results"]:
        png = out / f"comparison_charts_{r['peak']}.png"
        draw(r, png)
        img = base64.b64encode(png.read_bytes()).decode()
        others = [m for m in r["comparison"] if m != "baseline"]
        cards = ""
        if others and not summary["real_plan"]:
            cards = ("<p><b>Главную цифру экономии назвать нельзя:</b> действующий план светофора не задан. "
                     "Проценты ниже сравнивают режимы с условным планом SUMO. "
                     "Полезнее смотреть на строки «против подобранного плана».</p>")
        elif others and any(jammed(r, m) for m in r["comparison"]):
            cards = "<p><b>Главную цифру экономии назвать нельзя:</b> в одном из режимов модель в заторе.</p>"
        elif others:
            best = min(others, key=lambda m: r["comparison"][m]["wait_mean_s"]["value"])
            cards = "".join(
                f'<div class="card"><span>{METRICS[k][0]}, {METRICS[k][1]}</span>'
                f'<b>{num(r["comparison"][best][k]["delta"], True)}</b>'
                f'<span>{"" if r["comparison"][best][k]["significant"] else "разница не доказана; "}'
                f'было {num(r["comparison"][best][k]["baseline"])}</span></div>'
                for k in ("wait_mean_s", "queue_mean_veh", "fuel_l_h", "co2_kg_h"))
            cards = f"<p>Изменение в режиме «{MODE_RU[best]}»:</p><div class='cards'>{cards}</div>"
        parts.append(
            f"<h2>{PEAK_RU[r['peak']]}: {r['vehicles_per_hour']} авто/ч</h2>{cards}"
            f"{recommendation(r, summary['real_plan'])}<h3>Что это даст</h3>"
            f"<ul>{''.join(f'<li>{t}</li>' for t in takeaways(r))}</ul>"
            f'<img alt="Сравнение режимов, данные в таблице ниже" src="data:image/png;base64,{img}">{_table(r)}')
    warn = "".join(f"<li>{escape(w)}</li>" for w in summary["warnings"])
    runs = len(summary["results"][0]["test_seeds"])
    (out / "report.html").write_text(
        f'<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(summary["title"])}</title><style>{CSS}</style></head><body>'
        f'<h1>{escape(summary["title"])}</h1>'
        f'<p>Сравнение режимов светофора в симуляторе SUMO {escape(summary["sumo_version"])}.</p>'
        f'<div class="note"><b>Как читать эти цифры</b><ul>{warn}</ul></div>{"".join(parts)}'
        f"<h2>Метод</h2><p>Настройки каждого режима подобраны на одних случайных потоках, а сравнение сделано "
        f"на {runs} других. Во всех режимах едут одни и те же машины. Доказанной считается разница, "
        f"у которой 95% интервал не включает ноль и которая не меньше 1%. Расход и CO2 рассчитаны моделью HBEFA3 только "
        f"для моделируемого участка дороги.</p>"
        f"<p>Повторить расчёт: <code>{escape(summary['command'])}</code></p></body></html>", encoding="utf-8")
