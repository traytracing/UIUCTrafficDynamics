"""MTD buses from the real GTFS feed.

For a weekday during the semester we take every trip that drives through the study area
in the simulated window, map-match its GTFS shape onto our road network and place its
stops on the matched path. In the closure scenarios, buses whose path uses closed links
are detoured along the shortest open path and lose the stops on the closed section.

Run:  python3 transit.py
"""
import csv
import json
import math
import os
from collections import defaultdict
from datetime import date

import numpy as np
from scipy.sparse.csgraph import dijkstra

from geo import proj, inside, cumlen, project_point, BBOX
from demand import graph, path_links, scenario_closed, SCENARIOS

ROOT = os.path.dirname(os.path.abspath(__file__))   # the campustown/ folder
DATA = os.path.join(ROOT, "data")
GT = os.path.join(DATA, "gtfs")

SERVICE_DAY = date(2026, 11, 12)    # a Thursday in fall semester
T0 = 16 * 3600 + 20 * 60            # simulation clock zero = 16:20:00
T_END = T0 + 4200                   # 17:30:00


def hms(s):
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + int(x)


def active_services(day):
    ymd = int(day.strftime("%Y%m%d"))
    wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][day.weekday()]
    act = set()
    for r in csv.DictReader(open(os.path.join(GT, "calendar.txt"))):
        if r[wd] == "1" and int(r["start_date"]) <= ymd <= int(r["end_date"]):
            act.add(r["service_id"])
    for r in csv.DictReader(open(os.path.join(GT, "calendar_dates.txt"))):
        if int(r["date"]) == ymd:
            (act.add if r["exception_type"] == "1" else act.discard)(r["service_id"])
    return act


def main():
    net = json.load(open(os.path.join(DATA, "network.json")))
    N, L = net["nodes"], net["links"]
    npts = np.array([[n["x"], n["y"]] for n in N])

    services = active_services(SERVICE_DAY)
    routes = {r["route_id"]: r for r in csv.DictReader(open(os.path.join(GT, "routes.txt")))}
    trips = {r["trip_id"]: r for r in csv.DictReader(open(os.path.join(GT, "trips.txt"))) if r["service_id"] in services}
    stops = {r["stop_id"]: r for r in csv.DictReader(open(os.path.join(GT, "stops.txt")))}
    st = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(GT, "stop_times.txt"))):
        if r["trip_id"] in trips and r["arrival_time"]:
            st[r["trip_id"]].append((int(r["stop_sequence"]), hms(r["arrival_time"]), hms(r["departure_time"]), r["stop_id"]))
    shapes = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(GT, "shapes.txt"))):
        shapes[r["shape_id"]].append((int(r["shape_pt_sequence"]), float(r["shape_pt_lon"]), float(r["shape_pt_lat"])))
    for k in shapes:
        shapes[k].sort()

    # length-weighted graph for matching
    Lw = np.array([l["length"] for l in L])
    G, edge_link = graph(net, weights=Lw)

    def match(shape_xy):
        """Map-match a polyline (inside the box) to a list of link ids."""
        c = cumlen(shape_xy)
        cand = []
        for k, n in enumerate(N):
            s, d = project_point(shape_xy, npts[k])
            if d < 18:
                cand.append((s, k))
        cand.sort()
        seq = []
        for s, k in cand:
            if not seq or seq[-1] != k:
                seq.append(k)
        if len(seq) < 2:
            return None
        _, pred = dijkstra(G, indices=seq[:-1], return_predecessors=True)
        links = []
        for i in range(len(seq) - 1):
            p = path_links(pred[i], seq[i], seq[i + 1], edge_link)
            if p is None or sum(Lw[a] for a in p) > 2.5 * max(30, np.hypot(*(npts[seq[i]] - npts[seq[i + 1]]))):
                continue
            links += p
        # drop immediate U-turn pairs created by noisy matching
        clean = []
        for a in links:
            if clean and L[clean[-1]]["from"] == L[a]["to"] and L[clean[-1]]["to"] == L[a]["from"]:
                clean.pop()
                continue
            clean.append(a)
        return clean or None

    match_cache = {}
    buses = []
    for tid, tr in trips.items():
        times = sorted(st.get(tid, []))
        if not times:
            continue
        sh = shapes.get(tr["shape_id"])
        if not sh:
            continue
        stop_in = [(t_a, t_d, sid) for _, t_a, t_d, sid in times
                   if inside(float(stops[sid]["stop_lon"]), float(stops[sid]["stop_lat"]))]
        if not stop_in:
            continue
        if stop_in[-1][1] < T0 - 300 or stop_in[0][0] > T_END:
            continue
        # contiguous inside part of the shape (longest run)
        flags = [inside(lo, la) for _, lo, la in sh]
        runs, cur = [], []
        for f, p in zip(flags, sh):
            if f:
                cur.append(p)
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        run = max(runs, key=len)
        xy = np.array([proj(lo, la) for _, lo, la in run])
        key = tr["shape_id"] + f"#{len(run)}"
        if key not in match_cache:
            match_cache[key] = match(xy)
        path = match_cache[key]
        if not path:
            continue
        # place stops on the matched path
        poly = [L[path[0]]["pts"][0]]
        offs = [0.0]
        for a in path:
            poly += L[a]["pts"][1:]
            offs.append(offs[-1] + L[a]["length"])
        stop_list = []
        for t_a, t_d, sid in stop_in:
            q = np.array(proj(float(stops[sid]["stop_lon"]), float(stops[sid]["stop_lat"])))
            s, d = project_point(poly, q)
            if d > 30:
                continue
            i = int(np.searchsorted(offs, s, side="right") - 1)
            i = min(i, len(path) - 1)
            ls = s - offs[i]
            ls = min(max(ls, 6.0), L[path[i]]["length"] - 4.0)
            stop_list.append([i, round(ls, 1), stops[sid]["stop_name"], sid, t_a - T0])
        # entry time: back off from the first stop at ~6 m/s
        if stop_list:
            first = stop_list[0]
            s_first = offs[first[0]] + first[1]
            t_entry = first[4] - s_first / 6.0
        else:
            t_entry = stop_in[0][0] - T0
        if not (-200 < t_entry < T_END - T0):
            continue
        r = routes.get(tr["route_id"], {})
        buses.append({"trip": tid, "route": r.get("route_short_name") or tr["route_id"],
                      "name": r.get("route_long_name", tr["route_id"]),
                      "color": "#" + (r.get("route_color") or "1f4e8c"),
                      "headsign": tr["trip_headsign"], "t_entry": round(max(t_entry, 0.0), 1),
                      "path": path, "stops": stop_list})

    # ---- per-scenario paths with detours around closed links
    out = {"service_day": str(SERVICE_DAY), "t0": T0, "buses": buses, "scenarios": {}}
    for scen in SCENARIOS:
        _, closed_bus = scenario_closed(net, scen)
        Gs, el = graph(net, closed=closed_bus, weights=Lw)
        rows = []
        for b in buses:
            p, stops_b = b["path"], b["stops"]
            if not any(a in closed_bus for a in p):
                rows.append({"path": p, "stops": stops_b, "detour": False})
                continue
            first = next(i for i, a in enumerate(p) if a in closed_bus)
            last = max(i for i, a in enumerate(p) if a in closed_bus)
            a_node = L[p[first]]["from"]
            b_node = L[p[last]]["to"]
            _, pred = dijkstra(Gs, indices=[a_node], return_predecessors=True)
            det = path_links(pred[0], a_node, b_node, el)
            if det is None:
                continue
            newp = p[:first] + det + p[last + 1:]
            shift = len(det) - (last - first + 1)
            ns = []
            for st_ in stops_b:
                if st_[0] < first:
                    ns.append(st_)
                elif st_[0] > last:
                    ns.append([st_[0] + shift] + st_[1:])
            rows.append({"path": newp, "stops": ns, "detour": True,
                         "lost_stops": sum(first <= s[0] <= last for s in stops_b)})
        out["scenarios"][scen] = rows
    json.dump(out, open(os.path.join(DATA, "transit.json"), "w"))
    from collections import Counter
    print("services", len(services), "bus trips in window", len(buses))
    print(Counter(b["route"] for b in buses).most_common())
    on_green = [b for b in buses if any(L[a]["green"] for a in b["path"])]
    print("trips using closed Green St section:", len(on_green), Counter(b["route"] for b in on_green))


if __name__ == "__main__":
    main()
