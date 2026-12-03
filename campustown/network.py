"""Build the Campustown road network from raw OpenStreetMap data.

Output: data/network.json with
  nodes      intersections / boundary points, with their traffic control type
  links      directed road links (polyline, length, lanes, speed limit)
  crosswalks leg crosswalks at intersections and mid-block crosswalks
  background buildings / green space / footpaths for drawing

Run:  python3 network.py
"""
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

from geo import BBOX, proj, inside, polyline_length, cumlen, bearing, turn_type

ROOT = os.path.dirname(os.path.abspath(__file__))   # the campustown/ folder
DATA = os.path.join(ROOT, "data")

DRIVABLE = {"primary", "secondary", "tertiary", "residential", "unclassified",
            "primary_link", "secondary_link", "tertiary_link"}
RANK = {"primary": 5, "primary_link": 5, "secondary": 4, "secondary_link": 4,
        "tertiary": 3, "tertiary_link": 3, "unclassified": 2, "residential": 1}
CLUSTER_M = 14.0        # segments shorter than this are collapsed into one intersection
CONTROL_NEAR_M = 35.0   # signal / stop node within this distance of a node controls it
LEG_CROSS_M = 30.0      # crossing within this distance of a node is a leg crosswalk

# Campustown segment of Green St that the scenarios close (Wright .. First)
GREEN_NAME = "East Green Street"
WRIGHT_LON, FIRST_LON = -88.22895, -88.23870


def mph(s):
    m = re.match(r"(\d+)", s or "")
    return float(m.group(1)) * 0.44704 if m else None


class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def load_osm():
    els = json.load(open(os.path.join(DATA, "osm_raw.json")))["elements"]
    nodes = {e["id"]: e for e in els if e["type"] == "node"}
    ways = []
    for e in els:
        if e["type"] != "way":
            continue
        t = e.get("tags", {})
        if t.get("highway") not in DRIVABLE:
            continue
        if t.get("access") in ("private", "no") or t.get("motor_vehicle") == "no" or t.get("area") == "yes":
            continue
        ways.append(e)
    return nodes, ways


def build():
    nodes, ways = load_osm()
    xy = {i: proj(n["lon"], n["lat"]) for i, n in nodes.items()}
    ntag = {i: n.get("tags", {}) for i, n in nodes.items()}

    # ---- 1. graph nodes: endpoints and nodes shared by several ways
    use = defaultdict(int)
    for w in ways:
        for k, i in enumerate(w["nodes"]):
            use[i] += 1 if 0 < k < len(w["nodes"]) - 1 else 2
    is_graph = {i for i, c in use.items() if c >= 2}

    # ---- 2. split ways into segments between graph nodes
    segs = []
    for w in ways:
        ids = w["nodes"]
        start = 0
        for k in range(1, len(ids)):
            if ids[k] in is_graph:
                segs.append({"ids": ids[start:k + 1], "tags": w["tags"]})
                start = k

    # ---- 3. clip to the simulation box; cut points become boundary nodes
    clipped, nb = [], 0
    for s in segs:
        ids = s["ids"]
        ins = [inside(nodes[i]["lon"], nodes[i]["lat"]) for i in ids]
        if ins[0] and ins[-1]:
            pts = [xy[i] for i in ids]
            clipped.append({**s, "pts": pts, "ids": list(ids)})
            continue
        if not ins[0] and not ins[-1]:
            continue
        rev = not ins[0]
        ids2 = ids[::-1] if rev else ids
        ins2 = ins[::-1] if rev else ins
        k = ins2.index(False)
        a, b = nodes[ids2[k - 1]], nodes[ids2[k]]
        # parametric cut against the bbox edges
        t = 1.0
        for lo, hi, ca, cb in ((BBOX[0], BBOX[2], a["lon"], b["lon"]), (BBOX[1], BBOX[3], a["lat"], b["lat"])):
            for edge in (lo, hi):
                if (ca - edge) * (cb - edge) < 0:
                    t = min(t, (edge - ca) / (cb - ca))
        cut = proj(a["lon"] + t * (b["lon"] - a["lon"]), a["lat"] + t * (b["lat"] - a["lat"]))
        nb += 1
        bid = -nb
        xy[bid] = cut
        ids_new = list(ids2[:k]) + [bid]
        pts = [xy[i] for i in ids_new]
        if rev:
            ids_new, pts = ids_new[::-1], pts[::-1]
            seg_tags = dict(s["tags"])
            seg_tags["_reversed"] = True
        clipped.append({**s, "pts": pts, "ids": ids_new, "rev": rev})
    boundary_ids = {i for i in xy if isinstance(i, int) and i < 0}

    # direction flags relative to the stored orientation
    for s in clipped:
        t = s["tags"]
        ow = t.get("oneway")
        if t.get("junction") == "roundabout":
            ow = "yes"
        fwd, bwd = True, True
        if ow in ("yes", "true", "1"):
            bwd = False
        elif ow == "-1":
            fwd = False
        if s.get("rev"):
            fwd, bwd = bwd, fwd
        lanes = t.get("lanes")
        lanes = int(lanes) if lanes and lanes.isdigit() else None
        lf, lb = t.get("lanes:forward"), t.get("lanes:backward")
        if fwd and bwd:
            if lf and lb and lf.isdigit() and lb.isdigit():
                nf, nbk = int(lf), int(lb)
            else:
                per = max(1, (lanes or 2) // 2)
                nf = nbk = per
            if s.get("rev"):
                nf, nbk = nbk, nf
        else:
            nf = nbk = lanes or 1
        s["fwd"], s["bwd"] = fwd, bwd
        s["lf"], s["lb"] = min(nf, 3), min(nbk, 3)
        v = mph(t.get("maxspeed"))
        if v is None:
            v = 25 * 0.44704 if t["highway"] in ("residential", "unclassified") else 30 * 0.44704
        s["vmax"] = v
        s["len"] = polyline_length(s["pts"])

    # ---- 4. collapse very short segments into a single intersection
    uf = UF()
    for s in clipped:
        uf.find(s["ids"][0]); uf.find(s["ids"][-1])
    for s in clipped:
        if s["len"] < CLUSTER_M and s["ids"][0] not in boundary_ids and s["ids"][-1] not in boundary_ids:
            uf.union(s["ids"][0], s["ids"][-1])
    members = defaultdict(set)
    for s in clipped:
        for end in (s["ids"][0], s["ids"][-1]):
            members[uf.find(end)].add(end)
    # interior OSM nodes of collapsed segments also belong to the cluster (for signals etc.)
    for s in clipped:
        a, b = uf.find(s["ids"][0]), uf.find(s["ids"][-1])
        if a == b:
            members[a].update(i for i in s["ids"] if i is not None)
    cpos = {c: tuple(np.mean([xy[m] for m in ms if m in xy and (m in members[c])], axis=0)) for c, ms in members.items()}

    edges = []
    for s in clipped:
        a, b = uf.find(s["ids"][0]), uf.find(s["ids"][-1])
        if a == b:
            continue
        pts = [cpos[a]] + list(s["pts"][1:-1]) + [cpos[b]]
        edges.append({**s, "u": a, "v": b, "pts": pts, "len": polyline_length(pts)})

    # ---- 5. contract degree-2 nodes that carry no control
    ctrl_osm = {i for i, t in ntag.items() if t.get("highway") in ("traffic_signals", "stop")}

    def node_has_ctrl(c):
        return bool(members[c] & ctrl_osm)

    changed = True
    while changed:
        changed = False
        inc = defaultdict(list)
        for k, e in enumerate(edges):
            inc[e["u"]].append(k)
            inc[e["v"]].append(k)
        for n, ks in inc.items():
            if len(ks) != 2 or n in boundary_ids or len(members[n]) > 1 or node_has_ctrl(n):
                continue
            e1, e2 = edges[ks[0]], edges[ks[1]]
            if e1 is None or e2 is None or ks[0] == ks[1]:
                continue
            # orient e1: u -> n, e2: n -> v
            def orient(e, n_at_end):
                if (e["v"] == n) == n_at_end:
                    return dict(e)
                r = dict(e)
                r["u"], r["v"] = e["v"], e["u"]
                r["pts"] = e["pts"][::-1]
                r["ids"] = e["ids"][::-1]
                r["fwd"], r["bwd"] = e["bwd"], e["fwd"]
                r["lf"], r["lb"] = e["lb"], e["lf"]
                return r
            a = orient(e1, True)
            b = orient(e2, False)
            if a["u"] == b["v"]:
                continue
            if a["fwd"] != b["fwd"] or a["bwd"] != b["bwd"]:
                continue
            m = dict(a)
            m["v"] = b["v"]
            m["pts"] = a["pts"] + b["pts"][1:]
            m["ids"] = a["ids"] + b["ids"][1:]
            m["lf"], m["lb"] = min(a["lf"], b["lf"]), min(a["lb"], b["lb"])
            m["vmax"] = min(a["vmax"], b["vmax"])
            m["len"] = a["len"] + b["len"]
            if RANK.get(b["tags"]["highway"], 0) > RANK.get(a["tags"]["highway"], 0):
                m["tags"] = b["tags"]
            edges[ks[0]] = m
            edges[ks[1]] = None
            edges = [e for e in edges if e is not None]
            changed = True
            break

    # ---- 6. node table
    used = sorted({e["u"] for e in edges} | {e["v"] for e in edges}, key=lambda c: (str(type(c)), c))
    nid = {c: k for k, c in enumerate(used)}
    N = [{"id": nid[c], "x": round(cpos[c][0], 2), "y": round(cpos[c][1], 2),
          "boundary": c in boundary_ids} for c in used]

    # ---- 7. directed links
    L = []
    for k, e in enumerate(edges):
        t = e["tags"]
        name = t.get("name", "")
        hw = t["highway"]
        for d in (0, 1):
            if (d == 0 and not e["fwd"]) or (d == 1 and not e["bwd"]):
                continue
            pts = e["pts"] if d == 0 else e["pts"][::-1]
            ids = e["ids"] if d == 0 else e["ids"][::-1]
            u, v = (e["u"], e["v"]) if d == 0 else (e["v"], e["u"])
            L.append({
                "id": len(L), "seg": k, "dir": d, "from": nid[u], "to": nid[v],
                "pts": [[round(p[0], 2), round(p[1], 2)] for p in pts],
                "osm": ids, "length": round(e["len"], 2),
                "lanes": e["lf"] if d == 0 else e["lb"],
                "vmax": round(e["vmax"], 3), "name": name, "hw": hw, "rank": RANK.get(hw, 1),
                "twoway": e["fwd"] and e["bwd"],
            })
    for l in L:
        l["h_start"] = bearing(l["pts"], False)
        l["h_end"] = bearing(l["pts"], True)

    # ---- 8. controls
    out_links = defaultdict(list)
    in_links = defaultdict(list)
    for l in L:
        out_links[l["from"]].append(l["id"])
        in_links[l["to"]].append(l["id"])

    cluster_of = {}
    for c, ms in members.items():
        if c in nid:
            for m in ms:
                cluster_of[m] = nid[c]

    def locate(osm_id):
        """(node index, None) if the OSM node is an intersection, else
        (link id, arc length) for every link whose polyline passes through it."""
        if osm_id in cluster_of:
            return [("node", cluster_of[osm_id], None)]
        hits = []
        for l in L:
            if osm_id in l["osm"]:
                k = l["osm"].index(osm_id)
                s = float(cumlen(l["pts"])[k])
                hits.append(("link", l["id"], s))
        return hits

    sig_nodes, stop_node_level, stop_links = set(), set(), set()
    midblock_signal = []
    # Signalised crosswalks on the legs of an intersection (how OSM maps Wright & Green,
    # Sixth & Green, ...) mean the intersection itself is signalised.
    sig_cross_legs = defaultdict(set)
    for i, t in ntag.items():
        if t.get("highway") == "crossing" and t.get("crossing") == "traffic_signals":
            for kind, ref, s in locate(i):
                if kind == "node":
                    sig_cross_legs[ref].update({"at-node-1", "at-node-2"})
                else:
                    l = L[ref]
                    if l["length"] - s <= 20:
                        sig_cross_legs[l["to"]].add(l["seg"])
                    elif s <= 20:
                        sig_cross_legs[l["from"]].add(l["seg"])
    for k, legs in sig_cross_legs.items():
        if len(legs) >= 2:
            sig_nodes.add(k)
    for i, t in ntag.items():
        hwt = t.get("highway")
        if hwt not in ("traffic_signals", "stop"):
            continue
        for kind, ref, s in locate(i):
            if kind == "node":
                (sig_nodes if hwt == "traffic_signals" else stop_node_level).add(ref)
                if hwt == "stop" and t.get("stop") == "all":
                    stop_node_level.add(ref)
                continue
            l = L[ref]
            dist_end = l["length"] - s
            if hwt == "traffic_signals":
                if dist_end <= CONTROL_NEAR_M:
                    sig_nodes.add(l["to"])
                elif s <= CONTROL_NEAR_M:
                    sig_nodes.add(l["from"])
                else:
                    midblock_signal.append((ref, s, i))
            else:
                # the directed link that ends near the stop sign is the one that stops
                if dist_end <= CONTROL_NEAR_M:
                    stop_links.add(ref)

    for n in N:
        k = n["id"]
        ins = in_links[k]
        legs = {L[i]["seg"] for i in ins} | {L[i]["seg"] for i in out_links[k]}
        n["legs"] = len(legs)
        if n["boundary"]:
            n["control"] = "none"
        elif k in sig_nodes and len(legs) >= 3:
            n["control"] = "signal"
        elif k in sig_nodes:
            n["control"] = "none"   # signal on a 2-leg node = ped signal, handled as crosswalk
        else:
            stops = [i for i in ins if i in stop_links]
            if k in stop_node_level and not stops:
                ranks = [L[i]["rank"] for i in ins]
                lo = min(ranks)
                stops = [i for i in ins if L[i]["rank"] == lo] if lo != max(ranks) else list(ins)
            if stops and len(set(stops)) == len(ins) and len(legs) >= 3:
                n["control"] = "allstop"
            elif stops:
                n["control"] = "twostop"
            else:
                n["control"] = "none"
            for i in stops:
                L[i]["stop"] = True
    for l in L:
        l.setdefault("stop", False)
        if N[l["to"]]["control"] == "allstop":
            l["stop"] = True

    # ---- 9. crosswalks
    cw = {}
    def add_cw(key, **kw):
        if key not in cw:
            cw[key] = {"id": len(cw), **kw}

    for i, t in ntag.items():
        if t.get("highway") != "crossing" and not (t.get("highway") == "traffic_signals" and "crossing" in t):
            continue
        typ = t.get("crossing", "marked")
        if typ == "no":
            continue
        weight = 0.4 if typ == "unmarked" else 1.0
        for kind, ref, s in locate(i):
            if kind == "node":
                continue
            l = L[ref]
            seg = l["seg"]
            if l["length"] - s <= LEG_CROSS_M and not N[l["to"]]["boundary"]:
                add_cw(("leg", seg, l["to"]), kind="leg", node=l["to"], seg=seg, weight=weight)
            elif s <= LEG_CROSS_M and not N[l["from"]]["boundary"]:
                add_cw(("leg", seg, l["from"]), kind="leg", node=l["from"], seg=seg, weight=weight)
            else:
                # mid-block: store position measured along the "forward" orientation of the segment
                e = edges[seg]
                fwd_pos = s if l["osm"][0] == e["ids"][0] else l["length"] - s
                add_cw(("mid", seg, round(fwd_pos)), kind="mid", seg=seg, s=round(fwd_pos, 1), weight=weight,
                       signal=typ == "traffic_signals")
    # signalised intersections always have crosswalks on every leg
    for n in N:
        if n["control"] == "signal":
            for i in in_links[n["id"]] + out_links[n["id"]]:
                add_cw(("leg", L[i]["seg"], n["id"]), kind="leg", node=n["id"], seg=L[i]["seg"], weight=1.0)

    # ---- 10. Green St closure (Wright .. First)
    xw, _ = proj(WRIGHT_LON, 40.11)
    xf, _ = proj(FIRST_LON, 40.11)
    for l in L:
        mx = float(np.mean([p[0] for p in l["pts"]]))
        l["green"] = bool(l["name"] == GREEN_NAME and xf - 3 < mx < xw + 3)

    # ---- 11. background layers for the viewer
    bg = {"buildings": [], "green": [], "foot": []}
    ctx_path = os.path.join(DATA, "osm_context.json")
    if os.path.exists(ctx_path):
        for e in json.load(open(ctx_path))["elements"]:
            if e["type"] != "way" or "geometry" not in e:
                continue
            g = e["geometry"]
            if not any(inside(p["lon"], p["lat"], (BBOX[0] - .002, BBOX[1] - .002, BBOX[2] + .002, BBOX[3] + .002)) for p in g):
                continue
            pts = [[round(v, 1) for v in proj(p["lon"], p["lat"])] for p in g]
            t = e.get("tags", {})
            if "building" in t:
                bg["buildings"].append(pts)
            elif t.get("highway") in ("footway", "pedestrian", "path"):
                bg["foot"].append(pts)
            else:
                bg["green"].append(pts)

    for l in L:
        del l["osm"]
    net = {"nodes": N, "links": L, "crosswalks": list(cw.values()),
           "midblock_signals": [{"link": a, "s": round(b, 1)} for a, b, _ in midblock_signal],
           "background": bg, "bbox": BBOX}
    return net


if __name__ == "__main__":
    net = build()
    json.dump(net, open(os.path.join(DATA, "network.json"), "w"))
    N, L = net["nodes"], net["links"]
    from collections import Counter
    print("nodes", len(N), "boundary", sum(n["boundary"] for n in N))
    print("links", len(L), "km of lane", round(sum(l["length"] * l["lanes"] for l in L) / 1000, 1))
    print("control", Counter(n["control"] for n in N))
    print("crosswalks", Counter(c["kind"] for c in net["crosswalks"]))
    print("green closure links", [(l["id"], round(l["length"])) for l in L if l["green"]])
    print("short links <15m", sum(l["length"] < 15 for l in L), "min", min(l["length"] for l in L))
    print("buildings", len(net["background"]["buildings"]))
