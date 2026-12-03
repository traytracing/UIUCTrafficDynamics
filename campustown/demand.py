"""Calibrate PM-peak traffic demand to real counts.

Data used
  * CCRPC / CUUATS turning-movement counts (PM peak hour, 2011-2017) at ~70 intersections
  * IDOT AADT (2016-2025) and CCRPC historic AADT (2006-2016) on street segments

Method
  1. Snap every count to the network: turning counts -> (in-link, out-link) movements,
     AADT -> directed links (peak hour = AADT * K * directional split).
  2. Older counts are scaled by a trend factor measured where IDOT 2021+ and CCRPC 2016
     counts overlap (campus traffic dropped after 2016).
  3. Zones = boundary entry points + 24 internal zones (k-means of interior nodes).
     A gravity model gives a prior trip table g0.
  4. Static all-or-nothing assignment on free-flow shortest paths gives an incidence
     matrix A (counted movements/links x OD pairs). We solve the bounded, regularised
     least-squares problem
            min_g  || W (A g - c) ||^2 + lam^2 || (g - g0) / s ||^2 ,   g >= 0
     (a standard "OD matrix estimation from traffic counts" formulation).
  5. Fixed-time signal plans from Webster's formula using the assigned flows,
     computed separately for each scenario (the city would retime signals after a closure).
  6. Pedestrian crossing rates per crosswalk from an activity field centred on the
     busiest Campustown corners (ASSUMPTION: no public pedestrian counts were found).

Run:  python3 demand.py
"""
import json
import math
import os
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.optimize import lsq_linear
from scipy.sparse.csgraph import dijkstra

from geo import proj, cumlen, turn_type, turn_angle, project_point

ROOT = os.path.dirname(os.path.abspath(__file__))   # the campustown/ folder
DATA = os.path.join(ROOT, "data")

K_FACTOR = 0.095     # peak-hour share of AADT (typical urban value 0.08-0.10)
SAT_FLOW = 1800.0    # veh/h/lane saturation flow for Webster
LOST_PER_PHASE = 4.0
YELLOW, ALL_RED = 3.0, 1.5
N_INTERNAL_ZONES = 24
SCENARIOS = ("baseline", "pedmall", "transit")   # transit = buses only on Green


def load_net():
    return json.load(open(os.path.join(DATA, "network.json")))


def link_free_time(l, N):
    t = l["length"] / l["vmax"]
    c = N[l["to"]]["control"]
    t += {"signal": 14.0, "allstop": 7.0}.get(c, 0.0)
    if l.get("stop") and c == "twostop":
        t += 6.0
    return t


def graph(net, closed=frozenset(), weights=None):
    N, L = net["nodes"], net["links"]
    n = len(N)
    rows, cols, vals, lid = [], [], [], {}
    for l in L:
        if l["id"] in closed:
            continue
        w = weights[l["id"]] if weights is not None else link_free_time(l, N)
        key = (l["from"], l["to"])
        if key in lid and vals[lid[key]] <= w:
            continue
        if key in lid:
            vals[lid[key]] = w
            continue
        lid[key] = len(vals)
        rows.append(l["from"]); cols.append(l["to"]); vals.append(w)
    G = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    best = {}
    for l in L:
        if l["id"] in closed:
            continue
        key = (l["from"], l["to"])
        w = weights[l["id"]] if weights is not None else link_free_time(l, N)
        if key not in best or w < best[key][0]:
            best[key] = (w, l["id"])
    return G, {k: v[1] for k, v in best.items()}


def path_links(pred_row, o, d, edge_link):
    seq = []
    cur = d
    while cur != o:
        p = pred_row[cur]
        if p < 0:
            return None
        seq.append(edge_link[(p, cur)])
        cur = p
    return seq[::-1]


# --------------------------------------------------------------------------- counts
def snap_counts(net):
    N, L = net["nodes"], net["links"]
    pts = np.array([[n["x"], n["y"]] for n in N])
    in_links = defaultdict(list)
    out_links = defaultdict(list)
    for l in L:
        in_links[l["to"]].append(l)
        out_links[l["from"]].append(l)

    # ---- turning movement counts (PM)
    tmc = json.load(open(os.path.join(DATA, "ccrpc_tmc.geojson")))["features"]
    dir_heading = {"nb": 90, "sb": -90, "eb": 0, "wb": 180}
    movements = []
    for f in tmc:
        lon, lat = f["geometry"]["coordinates"]
        x, y = proj(lon, lat)
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        k = int(np.argmin(d))
        if d[k] > 35 or N[k]["boundary"]:
            continue
        p = f["properties"]
        for ap, hdg in dir_heading.items():
            cands = [l for l in in_links[k] if abs(turn_angle(math.radians(hdg), l["h_end"])) < 40]
            if not cands:
                continue
            lin = cands[0]
            for mv, tt in (("l", "L"), ("t", "T"), ("r", "R")):
                v = p.get(f"{ap}{mv}_pm")
                if v is None:
                    continue
                outs = [l for l in out_links[k] if l["to"] != lin["from"] and turn_type(lin["h_end"], l["h_start"]) == tt]
                if len(outs) != 1:
                    continue
                movements.append({"node": k, "in": lin["id"], "out": outs[0]["id"], "count": float(v),
                                  "year": p["year"], "src": "CCRPC TMC", "tmc_id": p["intersection_id"]})

    # ---- AADT segments
    def match_segment(coords):
        P = np.array([proj(*c) for c in coords])
        if len(P) < 2:
            return []
        c = cumlen(P)
        mid = P[np.searchsorted(c, c[-1] / 2) - 1 if len(P) > 2 else 0] if len(P) > 2 else P.mean(axis=0)
        mid = (P[0] + P[-1]) / 2 if len(P) == 2 else mid
        h = math.atan2(P[-1][1] - P[0][1], P[-1][0] - P[0][0])
        hits = []
        for l in L:
            s, dist = project_point(l["pts"], mid)
            if dist > 15:
                continue
            ang = abs(turn_angle(h, math.atan2(l["pts"][-1][1] - l["pts"][0][1], l["pts"][-1][0] - l["pts"][0][0])))
            if ang < 25 or ang > 155:
                hits.append(l)
        return hits

    aadt = {}   # link id -> (value, year, src)
    ccrpc = json.load(open(os.path.join(DATA, "ccrpc_adt.geojson")))["features"]
    latest = {}
    for f in ccrpc:
        sid = f["properties"]["segment_id"]
        y = f["properties"]["year"]
        if sid not in latest or y > latest[sid]["properties"]["year"]:
            latest[sid] = f
    cc_by_link = {}
    for f in latest.values():
        g = f["geometry"]
        cs = g["coordinates"][0] if g["type"] == "MultiLineString" else g["coordinates"]
        try:
            v = float(f["properties"]["aadt"])
        except (TypeError, ValueError):
            continue
        for l in match_segment(cs):
            cc_by_link[l["id"]] = (v, f["properties"]["year"], "CCRPC AADT")
    idot = json.load(open(os.path.join(DATA, "idot_aadt.geojson")))["features"]
    id_by_link = {}
    for f in idot:
        g = f["geometry"]
        if g is None:
            continue
        lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        v = float(f["properties"]["AADT"] or 0)
        if v <= 0:
            continue
        for cs in lines:
            for l in match_segment(cs):
                id_by_link[l["id"]] = (v, f["properties"]["AADT_YR"], "IDOT AADT")

    # trend factor: recent IDOT vs CCRPC 2016 on the same links
    ratios = [id_by_link[k][0] / cc_by_link[k][0] for k in id_by_link
              if k in cc_by_link and id_by_link[k][1] >= 2021 and cc_by_link[k][1] >= 2015 and cc_by_link[k][0] > 0]
    trend = float(np.median(ratios)) if ratios else 1.0
    trend = min(max(trend, 0.6), 1.2)

    for k, (v, y, s) in cc_by_link.items():
        aadt[k] = (v * (trend if y < 2020 else 1.0), y, s)
    for k, (v, y, s) in id_by_link.items():
        aadt[k] = (v * (trend if y < 2020 else 1.0), y, s)
    for m in movements:
        m["count_raw"] = m["count"]
        m["count"] = m["count"] * trend

    link_counts = []
    for k, (v, y, s) in aadt.items():
        l = L[k]
        split = 0.5 if l["twoway"] else 1.0
        link_counts.append({"link": k, "count": v * K_FACTOR * split, "aadt": v, "year": y, "src": s})
    return movements, link_counts, trend, len(ratios)


# --------------------------------------------------------------------------- zones
def make_zones(net, seed=3):
    N, L = net["nodes"], net["links"]
    rng = np.random.default_rng(seed)
    zones = []
    for n in N:
        if n["boundary"]:
            has_in = any(l["from"] == n["id"] for l in L)
            has_out = any(l["to"] == n["id"] for l in L)
            r = max([l["rank"] for l in L if l["from"] == n["id"] or l["to"] == n["id"]] or [1])
            zones.append({"id": len(zones), "kind": "boundary", "nodes": [n["id"]], "rep": n["id"],
                          "can_origin": has_in, "can_dest": has_out, "rank": r})
    interior = [n for n in N if not n["boundary"]]
    X = np.array([[n["x"], n["y"]] for n in interior])
    C = X[rng.choice(len(X), N_INTERNAL_ZONES, replace=False)]
    for _ in range(50):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        C = np.array([X[lab == k].mean(0) if np.any(lab == k) else C[k] for k in range(len(C))])
    for k in range(len(C)):
        mem = [interior[i]["id"] for i in np.where(lab == k)[0]]
        if not mem:
            continue
        rep = mem[int(np.argmin([np.hypot(N[m]["x"] - C[k][0], N[m]["y"] - C[k][1]) for m in mem]))]
        zones.append({"id": len(zones), "kind": "internal", "nodes": mem, "rep": rep,
                      "can_origin": True, "can_dest": True, "rank": 0,
                      "cx": float(C[k][0]), "cy": float(C[k][1])})
    return zones


def campus_activity(x, y):
    """Relative activity (0..1) — high in Campustown / near the Quad (used for internal trips and peds)."""
    centres = [(437, 90, 1.0), (307, 87, 0.9), (40, 85, 0.6), (437, -60, 0.8), (437, 300, 0.55),
               (170, 85, 0.75), (-120, 85, 0.5), (300, 330, 0.5), (650, 0, 0.7)]
    return max(s * math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 190.0 ** 2)) for cx, cy, s in centres)


# --------------------------------------------------------------------------- calibration
def calibrate(net, zones, movements, link_counts):
    N, L = net["nodes"], net["links"]
    G, edge_link = graph(net)
    reps = [z["rep"] for z in zones]
    dist, pred = dijkstra(G, indices=reps, return_predecessors=True)
    zi = {z["id"]: i for i, z in enumerate(zones)}

    # productions from inbound boundary counts where available
    cnt_by_link = {c["link"]: c["count"] for c in link_counts}
    in_by_link = defaultdict(float)
    for m in movements:
        in_by_link[m["in"]] += m["count"]
    default_rank = {5: 700, 4: 450, 3: 260, 2: 80, 1: 60}
    P, A = np.zeros(len(zones)), np.zeros(len(zones))
    for z in zones:
        if z["kind"] == "boundary":
            n = z["rep"]
            lin = [l for l in L if l["from"] == n]
            lout = [l for l in L if l["to"] == n]
            def est(ls):
                v = 0.0
                for l in ls:
                    v += cnt_by_link.get(l["id"], default_rank.get(l["rank"], 60))
                return v
            P[z["id"]] = est(lin) if z["can_origin"] else 0
            A[z["id"]] = est(lout) if z["can_dest"] else 0
        else:
            act = np.mean([campus_activity(N[k]["x"], N[k]["y"]) for k in z["nodes"]])
            w = len(z["nodes"]) * (35 + 90 * act)
            P[z["id"]] = w
            A[z["id"]] = w

    pairs, g0 = [], []
    beta = 1 / 120.0
    for o in zones:
        if P[o["id"]] <= 0:
            continue
        row = []
        for d in zones:
            if d["id"] == o["id"] or A[d["id"]] <= 0:
                continue
            t = dist[zi[o["id"]], d["rep"]]
            if not np.isfinite(t) or t < 25:
                continue
            row.append((d["id"], A[d["id"]] * math.exp(-beta * t)))
        s = sum(w for _, w in row)
        for did, w in row:
            pairs.append((o["id"], did))
            g0.append(P[o["id"]] * w / s)
    g0 = np.array(g0)

    # incidence of each OD path on counted movements / links
    mv_index = {(m["in"], m["out"]): i for i, m in enumerate(movements)}
    lk_index = {c["link"]: len(movements) + i for i, c in enumerate(link_counts)}
    rows, cols = [], []
    paths = []
    for j, (o, d) in enumerate(pairs):
        p = path_links(pred[zi[o]], zones[o]["rep"], zones[d]["rep"], edge_link)
        paths.append(p)
        if p is None:
            continue
        for a in p:
            if a in lk_index:
                rows.append(lk_index[a]); cols.append(j)
        for a, b in zip(p[:-1], p[1:]):
            if (a, b) in mv_index:
                rows.append(mv_index[(a, b)]); cols.append(j)
    nobs = len(movements) + len(link_counts)
    Amat = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nobs, len(pairs)))
    c = np.array([m["count"] for m in movements] + [x["count"] for x in link_counts])
    sig = np.array([max(25.0, 0.15 * m["count"]) for m in movements] +
                   [max(60.0, 0.35 * x["count"]) for x in link_counts])
    W = sp.diags(1 / sig)
    lam = 0.35
    s = np.maximum(g0, 3.0)
    M = sp.vstack([W @ Amat, sp.diags(lam / s)]).tocsr()
    rhs = np.concatenate([W @ c, lam * g0 / s])
    res = lsq_linear(M, rhs, bounds=(0, np.inf), lsmr_tol="auto", max_iter=400, verbose=0)
    g = res.x
    model = Amat @ g
    prior_model = Amat @ g0
    return pairs, g, g0, paths, c, model, prior_model


def geh(m, c):
    return np.sqrt(2 * (m - c) ** 2 / np.maximum(m + c, 1e-9))


# --------------------------------------------------------------------------- signals
def phase_groups(net, node, closed_vehicle_links):
    L = net["links"]
    ins = [l for l in L if l["to"] == node]
    # axis of each approach (mod 180)
    ax = [(math.degrees(l["h_end"]) % 180) for l in ins]
    # split into 2 groups by the best axis pair (search reference angle)
    best = None
    for ref in range(0, 180, 3):
        grp = [0 if min(abs(a - ref), 180 - abs(a - ref)) < 45 else 1 for a in ax]
        cost = sum(min(abs(a - ref), 180 - abs(a - ref)) if g == 0 else
                   min(abs(a - ref - 90) % 180, 180 - abs(a - ref - 90) % 180) for a, g in zip(ax, grp))
        if best is None or cost < best[0]:
            best = (cost, grp, ref)
    _, grp, ref = best
    phases = [[l["id"] for l, g in zip(ins, grp) if g == k] for k in (0, 1)]
    if not phases[0] or not phases[1]:
        phases = [p for p in phases if p]
    return phases


def webster_plans(net, link_flow, closed=frozenset()):
    N, L = net["nodes"], net["links"]
    plans = {}
    for n in N:
        if n["control"] != "signal":
            continue
        phases = phase_groups(net, n["id"], closed)
        if len(phases) == 1:
            phases.append([])
        ys, peds = [], []
        for k, ph in enumerate(phases):
            y = 0.0
            for i in ph:
                if i in closed:
                    continue
                y = max(y, link_flow.get(i, 0.0) / (SAT_FLOW * L[i]["lanes"]))
            ys.append(y)
            # pedestrians walking parallel to phase k cross the *other* phase's legs
            other = phases[1 - k] if len(phases) == 2 else []
            width = max([L[i]["lanes"] * 3.3 * (2 if L[i]["twoway"] else 1) for i in other] or [7.0])
            peds.append(7.0 + width / 1.2)
        Y = min(sum(ys), 0.85)
        lost = LOST_PER_PHASE * len(phases)
        C = (1.5 * lost + 5) / (1 - Y)
        C = float(min(max(C, 60.0), 110.0))
        g_avail = C - len(phases) * (YELLOW + ALL_RED)
        ytot = sum(ys) or 1.0
        greens = [max(peds[k], g_avail * (ys[k] / ytot if sum(ys) > 0 else 0.5)) for k in range(len(phases))]
        scale = g_avail / sum(greens)
        if scale < 1:
            # cannot fit pedestrian minimums -> lengthen the cycle instead
            C = sum(greens) + len(phases) * (YELLOW + ALL_RED)
        else:
            greens = [gk * scale for gk in greens]
        plans[n["id"]] = {"cycle": round(C, 1), "phases": phases, "green": [round(gk, 1) for gk in greens],
                          "yellow": YELLOW, "allred": ALL_RED, "offset": 0.0, "y": [round(v, 3) for v in ys]}
    # simple coordination along Green / Springfield / University: offset by distance / progression speed
    for n in N:
        if n["id"] in plans:
            plans[n["id"]]["offset"] = round((n["x"] / 9.0) % plans[n["id"]]["cycle"], 1)
    return plans


def scenario_closed(net, scen):
    """Links closed to cars and to buses in each scenario."""
    green = {l["id"] for l in net["links"] if l["green"]}
    if scen == "baseline":
        return set(), set()
    if scen == "pedmall":
        return green, green
    if scen == "transit":
        return green, set()
    raise ValueError(scen)


def assign(net, zones, pairs, g, closed):
    """All-or-nothing assignment on free-flow paths of the given network -> link and movement flows."""
    G, edge_link = graph(net, closed=closed)
    reps = sorted({zones[o]["rep"] for o, _ in pairs})
    dist, pred = dijkstra(G, indices=reps, return_predecessors=True)
    ri = {r: i for i, r in enumerate(reps)}
    lf = defaultdict(float)
    for (o, d), v in zip(pairs, g):
        if v < 1e-6:
            continue
        p = path_links(pred[ri[zones[o]["rep"]]], zones[o]["rep"], zones[d]["rep"], edge_link)
        if p is None:
            continue
        for a in p:
            lf[a] += v
    return lf


# --------------------------------------------------------------------------- pedestrians
def ped_rates(net):
    """Pedestrian crossings per hour for each crosswalk (ASSUMED, see docstring)."""
    N, L = net["nodes"], net["links"]
    seg_pts = {}
    for l in L:
        seg_pts.setdefault(l["seg"], l["pts"])
    out = []
    for c in net["crosswalks"]:
        if c["kind"] == "leg":
            n = N[c["node"]]
            pts = seg_pts[c["seg"]]
            # crosswalk sits ~8 m from the node along the leg
            p0 = np.array([n["x"], n["y"]])
            far = np.array(pts[-1] if np.hypot(*(np.array(pts[0]) - p0)) < 1 else pts[0])
            d = far - p0
            q = p0 + 8 * d / (np.hypot(*d) or 1)
        else:
            from geo import point_at
            q, _ = point_at(seg_pts[c["seg"]], c["s"])
        act = campus_activity(float(q[0]), float(q[1]))
        rate = (40 + 1300 * act ** 1.3) * c["weight"]
        out.append(round(rate, 1))
    return out


def main():
    net = load_net()
    movements, link_counts, trend, n_trend = snap_counts(net)
    zones = make_zones(net)
    pairs, g, g0, paths, c, model, prior_model = calibrate(net, zones, movements, link_counts)
    n_mv = len(movements)
    gm = geh(model, c)
    stats = {
        "trend_factor": round(trend, 3), "trend_pairs": n_trend,
        "n_turning_counts": n_mv, "n_link_counts": len(link_counts),
        "trips_per_hour": round(float(g.sum())), "prior_trips_per_hour": round(float(g0.sum())),
        "GEH_lt5_turning": round(float(np.mean(gm[:n_mv] < 5)), 3),
        "GEH_lt5_links": round(float(np.mean(gm[n_mv:] < 5)), 3),
        "GEH_lt5_prior": round(float(np.mean(geh(prior_model, c) < 5)), 3),
        "R2_turning": round(float(1 - np.sum((model[:n_mv] - c[:n_mv]) ** 2) / np.sum((c[:n_mv] - c[:n_mv].mean()) ** 2)), 3),
    }
    print(json.dumps(stats, indent=1))

    plans = {}
    for scen in SCENARIOS:
        closed_car, closed_bus = scenario_closed(net, scen)
        lf = assign(net, zones, pairs, g, closed_car)
        plans[scen] = webster_plans(net, lf, closed_car)

    od = [[o, d, round(float(v), 3)] for (o, d), v in zip(pairs, g) if v > 0.05]
    out = {"zones": zones, "od": od, "stats": stats,
           "counts": {"movements": [{**m, "model_static": round(float(x), 1)} for m, x in zip(movements, model[:n_mv])],
                      "links": [{**lc, "model_static": round(float(x), 1)} for lc, x in zip(link_counts, model[n_mv:])]},
           "signal_plans": {s: {str(k): v for k, v in p.items()} for s, p in plans.items()},
           "ped_rates": ped_rates(net)}
    json.dump(out, open(os.path.join(DATA, "demand.json"), "w"))
    print("OD pairs", len(od), "signals", len(plans["baseline"]))
    for k in ("baseline", "pedmall"):
        for nid in (181, 69, 136, 216):
            p = plans[k][nid]
            print(k, nid, p["cycle"], p["green"], p["y"])


if __name__ == "__main__":
    main()
