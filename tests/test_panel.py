import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from smart_traffic import network, panel


@pytest.fixture()
def site(tmp_path):
    def load(preset, out):
        return network.describe(network.build_demo(out)), ["note"], tmp_path / "none"
    p = panel.Panel({"demo": "Учебный"}, load, tmp_path / "панель out")
    server = panel.make_server(p, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, body=None, host=None):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}",
                                     None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"} | ({"Host": host} if host else {}))
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()
    yield call
    p.stop()
    server.shutdown()
    server.server_close()


def _body(form, **extra):
    n = len(form["movements"])
    return {"preset": "demo", "quick": True, "minutes": 15, "yellow": 3, "all_red": 4, "greens": [30, 8, 30, 8],
            "min_green": [20, 7, 20, 7], "counts": [[60, 2, None]] * n} | extra


def test_full_path_from_form_to_report(site):
    form = json.loads(site("/api/intersection?preset=demo")[1])
    assert len(form["stages"]) == 4 and len(form["movements"]) == 12
    assert site("/api/run", _body(form))[0] == 200
    assert "уже идёт" in site("/api/run", _body(form))[1]
    for _ in range(240):
        job = json.loads(site("/api/job")[1])
        if job["state"] != "running":
            break
        time.sleep(0.5)
    assert job["state"] == "done", job
    html = site("/report")[1]
    assert "Измеренный поток: 2976 авто/ч" in html  # 12 movements * 62 vehicles * 4


def test_bad_input_and_foreign_hosts_are_refused(site):
    form = json.loads(site("/api/intersection?preset=demo")[1])
    for extra, text in (({"greens": [30, None, 30, 8]}, "для всех фаз"), ({"yellow": 1}, "Жёлтый"),
                        ({"counts": [[None, 1, 1]] * 12}, "легковые"), ({"preset": "../x"}, "нет")):
        code, answer = site("/api/run", _body(form, **extra))
        assert code == 400 and text in json.loads(answer)["error"]
    assert site("/", host="evil.example")[0] == 403


def test_stop(site):
    form = json.loads(site("/api/intersection?preset=demo")[1])
    site("/api/run", _body(form, quick=False))
    assert site("/api/stop", {})[0] == 200
    assert json.loads(site("/api/job")[1])["state"] == "stopped"
