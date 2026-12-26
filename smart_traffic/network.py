"""Build a SUMO network (synthetic demo or OpenStreetMap) and describe its target signal."""
from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import sumolib

YELLOW_S = 3
ALL_RED_S = 2
DEFAULT_SPEED_KMH = 60  # assumed where OSM has no limit
UPSTREAM_M = 400.0
DOWNSTREAM_M = 100.0
POCKET_M = 40.0  # an added left lane is continued upstream until it is this long
POCKET_EDGE_MAX_M = 250.0  # longer map segments are not widened just to lengthen a pocket
MOVEMENTS = ("through", "left", "right")


@dataclass(frozen=True)
class Preset:
    """A named intersection. Streets are matched as case-insensitive substrings."""

    title: str
    bbox: tuple[float, float, float, float] | None = None  # west, south, east, north
    streets: tuple[tuple[str, ...], ...] = ()
    lanes: tuple[tuple[str, int], ...] = ()  # assumed lanes per direction where OSM has none
    # Real signal stages, if known: heading + first letter of the movement, "*" if it gives way.
    stages: tuple[str, ...] = ()
    note: str = ""
    forced_lanes: tuple[tuple[str, int], ...] = ()  # replaces OSM where counts prove it wrong


@dataclass
class Approach:
    id: str  # entry edge id
    street: str
    heading: str  # direction of travel: N, E, S, W
    lanes: int
    routes: dict[str, list[str]] = field(default_factory=dict)  # movement -> edges


@dataclass
class Intersection:
    net_file: Path
    tls_id: str
    approaches: list[Approach]
    links: list[tuple[str, str]]  # signal index -> (incoming lane, outgoing lane)
    phases: list[tuple[int, str]]  # netconvert default program

    @property
    def entry_lanes(self) -> list[str]:
        ids = {a.id for a in self.approaches}
        return sorted({i for i, _ in self.links if i.rsplit("_", 1)[0] in ids})


def _netconvert(args: list[str]) -> None:
    cmd = [sumolib.checkBinary("netconvert"), *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError(f"netconvert failed:\n{res.stderr[-2000:]}")


TLS_ARGS = [
    "--tls.yellow.time", str(YELLOW_S), "--tls.allred.time", str(ALL_RED_S),
    "--tls.left-green.time", "8", "--no-turnarounds", "true",
]


def build_demo(out: Path) -> Path:
    """Synthetic 4-arm crossing: 3-lane arterial and 2-lane street, turn pockets at the stop line."""
    out.mkdir(parents=True, exist_ok=True)
    arms = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
    nodes = ['<node id="C" x="0" y="0" type="traffic_light"/>']
    edges = []
    for name, (dx, dy) in arms.items():
        main = name in "NS"
        lanes, street = (3, "Demo Avenue") if main else (2, "Demo Street")
        speed = 16.67 if main else 13.89
        nodes.append(f'<node id="{name}" x="{dx * 600}" y="{dy * 600}" type="priority"/>')
        nodes.append(f'<node id="{name}p" x="{dx * 100}" y="{dy * 100}" type="priority"/>')
        attr = f'speed="{speed}" priority="{10 if main else 7}" name="{street}"'
        edges += [
            f'<edge id="{name}_far" from="{name}" to="{name}p" numLanes="{lanes}" {attr}/>',
            f'<edge id="{name}_in" from="{name}p" to="C" numLanes="{lanes + 1}" {attr}/>',
            f'<edge id="{name}_out" from="C" to="{name}" numLanes="{lanes}" {attr}/>',
        ]
    (out / "demo.nod.xml").write_text("<nodes>" + "".join(nodes) + "</nodes>")
    (out / "demo.edg.xml").write_text("<edges>" + "".join(edges) + "</edges>")
    net = out / "demo.net.xml"
    _netconvert(["-n", str(out / "demo.nod.xml"), "-e", str(out / "demo.edg.xml"),
                 "-o", str(net), "--output.street-names", "true", *TLS_ARGS])
    return net


def apply_lanes(osm: Path, target: Path, assumed: dict[str, int], forced: dict[str, int]) -> list[str]:
    """Set lanes per direction by street name. `assumed` fills gaps, `forced` replaces OSM tags.

    Returns the names of streets that were changed.
    """
    tree = ET.parse(osm)
    changed = set()
    for way in tree.getroot().findall("way"):
        tags = {t.get("k"): t for t in way.findall("tag")}
        if "highway" in tags and "maxspeed" not in tags:
            ET.SubElement(way, "tag", k="maxspeed", v=str(DEFAULT_SPEED_KMH))
        name = tags["name"].get("v", "") if "name" in tags else ""
        value = next((n for s, n in forced.items() if s.lower() in name.lower()), None)
        if value is None and "lanes" not in tags:
            value = next((n for s, n in assumed.items() if s.lower() in name.lower()), None)
        if value is None:
            continue
        for key, tag in tags.items():
            if key == "lanes" or key.startswith(("lanes:", "turn:lanes")):
                way.remove(tag)
        oneway = "oneway" in tags and tags["oneway"].get("v") in ("yes", "1", "-1")
        ET.SubElement(way, "tag", k="lanes", v=str(value if oneway else value * 2))
        changed.add(name)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return sorted(changed)


def build_osm(osm: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    net = out / "osm.net.xml"
    _netconvert([
        "--osm-files", str(osm), "-o", str(net), "--output.street-names", "true",
        "--geometry.remove", "true", "--junctions.join", "true", "--tls.join", "true",
        "--tls.guess-signals", "true", "--tls.discard-simple", "true",
        "--keep-edges.by-vclass", "passenger", "--remove-edges.isolated", "true", *TLS_ARGS,
    ])
    return net


def add_left_pockets(net_file: Path, tls_id: str, out: Path) -> tuple[Path, list[str]]:
    """Give each approach whose left turn shares a through lane its own left lane.

    The map often cuts the last metres into tiny edges, so the lane is continued upstream. SUMO then adds protected left phases.
    Returns the network to use and the ids of the widened edges.
    """
    prefix = out / "plain"
    _netconvert(["-s", str(net_file), "--plain-output-prefix", str(prefix)])
    con_file, edge_file = Path(f"{prefix}.con.xml"), Path(f"{prefix}.edg.xml")
    cons, edges = ET.parse(con_file), ET.parse(edge_file)
    net = sumolib.net.readNet(str(net_file))
    widened = {}
    tls_edges = {}
    for lane_in, lane_out, _ in net.getTLS(tls_id).getConnections():
        src, dst = lane_in.getEdge(), lane_out.getEdge()
        move = turn_type(_heading(src, True), _heading(dst, False))
        tls_edges.setdefault(src, {}).setdefault(move, set()).add((lane_in.getIndex(), dst.getID()))
    nodes = {e.getToNode().getID() for e in tls_edges}
    for src, moves in tls_edges.items():
        left = moves.get("left", set())
        if src.getFromNode().getID() in nodes or not left or "through" not in moves:
            continue
        if {i for i, _ in left} & {i for i, _ in moves["through"]}:
            widened[src.getID()] = (src.getLaneNumber(), {d for _, d in left},
                                    {d for _, d in moves.get(None, set())})
    if not widened:
        return net_file, []
    grown = {src: lanes for src, (lanes, _, _) in widened.items()}
    entering = []
    for src in widened:
        chain, length = [net.getEdge(src)], net.getEdge(src).getLength()
        for up_id in _extend(chain[0], UPSTREAM_M, True, nodes)[-2::-1]:
            up = net.getEdge(up_id)
            entering.append((up, chain[-1]))
            if length >= POCKET_M or up.getLength() > POCKET_EDGE_MAX_M or up_id in grown:
                break
            grown[up_id] = up.getLaneNumber()
            chain.append(up)
            length += up.getLength()
    for edge in edges.getroot().findall("edge"):
        if edge.get("id") not in grown:
            continue
        lanes = grown[edge.get("id")]
        edge.set("numLanes", str(lanes + 1))
        for lane in edge.findall("lane"):
            if lane.get("index") == str(lanes - 1):
                ET.SubElement(edge, "lane", {**lane.attrib, "index": str(lanes)})
    root = cons.getroot()
    for con in list(root):
        src = con.get("from")
        if con.tag == "connection" and src in widened and (con.get("to") in widened[src][1] | widened[src][2]):
            root.remove(con)
    for src, (lanes, targets, _) in widened.items():
        for dst in sorted(targets):
            ET.SubElement(root, "connection", {
                "from": src, "to": dst, "fromLane": str(lanes),
                "toLane": str(net.getEdge(dst).getLaneNumber() - 1)})
    for up, down in entering:  # let vehicles reach the new lane from the one before it
        ET.SubElement(root, "connection", {
            "from": up.getID(), "to": down.getID(), "toLane": str(down.getLaneNumber()),
            "fromLane": str(up.getLaneNumber() - (up.getID() not in grown))})
    cons.write(con_file, encoding="utf-8", xml_declaration=True)
    edges.write(edge_file, encoding="utf-8", xml_declaration=True)
    result = out / "pockets.net.xml"
    _netconvert(["-n", f"{prefix}.nod.xml", "-e", str(edge_file), "-x", str(con_file),
                 "-o", str(result), "--output.street-names", "true", *TLS_ARGS])
    return result, sorted(widened)


def _heading(edge, at_end: bool) -> float:
    """Compass bearing of travel (0 = north) at one end of an edge."""
    import math
    shape = edge.getShape()
    (x0, y0), (x1, y1) = (shape[-2], shape[-1]) if at_end else (shape[0], shape[1])
    return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


def turn_type(bearing_in: float, bearing_out: float) -> str | None:
    diff = (bearing_out - bearing_in + 180) % 360 - 180
    if abs(diff) <= 45:
        return "through"
    if abs(diff) >= 150:
        return None  # U-turn
    return "right" if diff > 0 else "left"


def _extend(edge, target: float, upstream: bool, stop_nodes: set[str]) -> list[str]:
    """Follow the straightest continuation until the chain is long enough."""
    chain, length = [edge], edge.getLength()
    while length < target:
        cur = chain[-1]
        node = cur.getFromNode() if upstream else cur.getToNode()
        if node.getID() in stop_nodes or node.getType() == "traffic_light":
            break
        options = cur.getIncoming() if upstream else cur.getOutgoing()

        def bend(e) -> float:
            a, b = (e, cur) if upstream else (cur, e)
            return abs((_heading(b, False) - _heading(a, True) + 180) % 360 - 180)

        options = [e for e in options if e not in chain and bend(e) < 45 and e.allows("passenger")]
        if not options:
            break
        nxt = min(options, key=lambda e: (bend(e), e.getID()))
        chain.append(nxt)
        length += nxt.getLength()
    ids = [e.getID() for e in chain]
    return ids[::-1] if upstream else ids


def _tls_streets(tls) -> str:
    names = {e.getName() or "" for c in tls.getConnections() for e in (c[0].getEdge(), c[1].getEdge())}
    return " | ".join(sorted(names)).lower()


def find_tls(net, streets: tuple[tuple[str, ...], ...] = (), tls_id: str | None = None) -> str:
    """Choose a signal by id, by crossing street names, or by size if nothing is given."""
    all_tls = net.getTrafficLights()
    if tls_id:
        if tls_id not in {t.getID() for t in all_tls}:
            raise ValueError(f"signal {tls_id!r} is not in the network")
        return tls_id
    found = [t for t in all_tls
             if all(any(alias.lower() in _tls_streets(t) for alias in group) for group in streets)]
    if not found:
        raise ValueError(f"no signal found where these streets cross: {streets}")
    return max(found, key=lambda t: (len(t.getConnections()), t.getID())).getID()


def stage_states(approaches: list[Approach], links: list[tuple[str, str]], spec: tuple[str, ...]) -> list[str]:
    """Signal states for stages written like "Nt Nr St", instead of the ones netconvert guesses."""
    code = {(a.id, r[r.index(a.id) + 1]): a.heading + m[0] for a in approaches for m, r in a.routes.items()}
    names = [code.get((a.rsplit("_", 1)[0], b.rsplit("_", 1)[0])) for a, b in links]
    known = set(names)
    states = []
    for stage in spec:
        green = {item.rstrip("*"): "g" if item.endswith("*") else "G" for item in stage.split()}
        if set(green) - known:
            raise ValueError(f"stage {stage!r}: no such movements: {sorted(set(green) - known)}")
        states.append("".join(green.get(n, "r") for n in names))
    return states


def describe(net_file: Path, streets: tuple[tuple[str, ...], ...] = (),
             tls_id: str | None = None, spec: tuple[str, ...] = ()) -> Intersection:
    net = sumolib.net.readNet(str(net_file), withPrograms=True)
    tls = net.getTLS(find_tls(net, streets, tls_id))
    conns = tls.getConnections()
    nodes = {c[0].getEdge().getToNode().getID() for c in conns}
    size = max(c[2] for c in conns) + 1
    links: list[tuple[str, str]] = [("", "")] * size
    for lane_in, lane_out, idx in conns:
        links[idx] = (lane_in.getID(), lane_out.getID())
    program = next(iter(tls.getPrograms().values()))
    phases = [(int(p.duration), p.state) for p in program.getPhases()]

    entries = {c[0].getEdge() for c in conns if c[0].getEdge().getFromNode().getID() not in nodes}
    approaches = []
    for entry in sorted(entries, key=lambda e: e.getID()):
        up = _extend(entry, UPSTREAM_M, True, nodes)
        bearing = _heading(entry, True)
        ap = Approach(entry.getID(), entry.getName() or "unnamed",
                      "NESW"[round(bearing / 90) % 4], net.getEdge(up[0]).getLaneNumber())
        queue, seen, exits = deque([[entry]]), {entry}, []
        while queue:  # cross the (possibly multi-node) junction
            path = queue.popleft()
            for nxt in sorted(path[-1].getOutgoing(), key=lambda e: e.getID()):
                if nxt in seen or not nxt.allows("passenger"):
                    continue
                seen.add(nxt)
                if nxt.getToNode().getID() in nodes:
                    queue.append([*path, nxt])
                else:
                    exits.append([*path, nxt])
        best: dict[str, tuple[float, list[str]]] = {}
        for path in exits:
            out_bearing = _heading(path[-1], False)
            move = turn_type(bearing, out_bearing)
            if move is None:
                continue
            ideal = {"through": 0, "right": 90, "left": 270}[move]
            err = abs(((out_bearing - bearing) % 360 - ideal + 180) % 360 - 180)
            route = up + [e.getID() for e in path[1:-1]] + _extend(path[-1], DOWNSTREAM_M, False, nodes)
            if move not in best or err < best[move][0]:
                best[move] = (err, route)
        ap.routes = {m: best[m][1] for m in MOVEMENTS if m in best}
        if ap.routes:
            approaches.append(ap)
    if spec:
        phases = [(30, s) for s in stage_states(approaches, links, spec)]
    return Intersection(Path(net_file), tls.getID(), approaches, links, phases)
