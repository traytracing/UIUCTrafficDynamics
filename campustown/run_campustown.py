"""Run the Campustown scenarios and export data for the browser viewer.

  python3 run_campustown.py            # baseline, pedmall, transit (parallel)

Writes viewer/data/net.json, viewer/data/<scenario>.json and <scenario>.b64.txt
"""
import gzip
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Sim, T_WARM, T_TOTAL  # noqa: E402
from geo import point_at  # noqa: E402
from validate import compare  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))   # the campustown/ folder
OUT = os.path.join(ROOT, "viewer", "data")
REC_START, REC_END = 1200.0, 3000.0      # 16:40 -> 17:10 (covers the class change)
SCENS = ["baseline", "pedmall", "transit"]
SEEDS = [0, 1, 2, 3, 4]
METRICS = ["trips_completed", "trips_unfinished", "mean_travel_time_s", "median_travel_time_s", "p95_travel_time_s",
           "mean_delay_s", "vehicle_hours", "vehicle_km", "avg_speed_kmh", "bus_mean_time_s", "ped_crossings",
           "ped_mean_wait_s", "teleports"]


def summarize(s, scen):
    cars = [t for t in s.trips if t.get("typ") == 0 and t["t_req"] >= T_WARM]
    done = [t for t in cars if t["done"]]
    tt = np.array([t["t_end"] - t["t_req"] for t in done])
    delay = np.array([t["t_end"] - t["t_req"] - t["ff"] for t in done])
    buses = [t for t in s.trips if t.get("typ") == 1 and t["done"] and t.get("t_start") is not None]
    btt = [t["t_end"] - t["t_req"] for t in buses]
    peds = sum(c["n_cross"] for c in s.cw)
    pdel = sum(c["ped_delay"] for c in s.cw)
    return {
        "scenario": scen, "trips_completed": len(done), "trips_unfinished": len(cars) - len(done),
        "mean_travel_time_s": float(tt.mean()), "median_travel_time_s": float(np.median(tt)),
        "p95_travel_time_s": float(np.percentile(tt, 95)), "mean_delay_s": float(delay.mean()),
        "vehicle_hours": s.vht, "vehicle_km": s.vkt, "avg_speed_kmh": s.vkt / max(s.vht, 1e-9),
        "bus_trips": len(buses), "bus_mean_time_s": float(np.mean(btt)) if btt else None,
        "ped_crossings": peds, "ped_mean_wait_s": pdel / max(peds, 1), "teleports": getattr(s, "teleports", 0),
    }


def run_seed(args):
    scen, seed = args
    s = Sim(scen, seed=seed, record=False).run(T_TOTAL, verbose=False)
    out = summarize(s, scen)
    out["link_flow"] = (s.link_count / ((T_TOTAL - T_WARM) / 3600)).tolist()
    return out


def run(scen):
    s = Sim(scen, seed=0, record=True)
    s.run(T_TOTAL, verbose=False)
    f0, f1 = int(REC_START - T_WARM), int(REC_END - T_WARM)
    nF = f1 - f0
    starts, counts, typ, route, data = [], [], [], [], []
    for vid, tr in s.tracks.items():
        a, b = max(tr[0], f0), min(tr[0] + len(tr[1]), f1)
        if b <= a:
            continue
        i0 = a - tr[0]
        starts.append(a - f0)
        counts.append(b - a)
        typ.append(tr[3])
        route.append(tr[4] if len(tr) > 4 else "")
        arr = np.empty((b - a, 2), np.uint16)
        arr[:, 0] = tr[1][i0:i0 + b - a]
        arr[:, 1] = tr[2][i0:i0 + b - a]
        data.append(arr)
    buf = np.concatenate(data).astype("<u2").tobytes() if data else b""
    import base64
    gz = gzip.compress(buf, compresslevel=6)
    with open(os.path.join(OUT, f"{scen}.b64.txt"), "w") as fh:     # what the viewer loads
        fh.write(base64.encodebytes(gz).decode())

    summary = summarize(s, scen)
    val, (mo, ms, lo, ls) = compare(s)
    # pedestrian crossing groups inside the recorded window
    ped = []
    for k, c in enumerate(s.cw):
        for t0, t1, n in c["events"]:
            if t1 >= REC_START and t0 <= REC_END:
                ped.append([c["id"], round(t0 - REC_START, 1), round(t1 - REC_START, 1), int(n)])
    sig = {nid: {k: p[k] for k in ("cycle", "phases", "green", "yellow", "allred", "offset")} for nid, p in s.sig.items()}
    sp = np.array(s.link_speed)          # minutes x links
    meta = {"summary": summary, "validation": val,
            "val_points": {"turn_obs": [round(float(x), 1) for x in mo], "turn_sim": [round(float(x), 1) for x in ms]}, "n_frames": nF, "t0_clock": 16 * 3600 + 20 * 60 + REC_START,
            "rec_start": REC_START, "starts": starts, "counts": counts, "typ": typ, "route": route,
            "ped": ped, "signals": {str(k): v for k, v in sig.items()},
            "ts": {k: [round(float(x), 2) for x in v] for k, v in s.ts.items()},
            "link_speed": [[None if not np.isfinite(x) else round(float(x), 1) for x in row] for row in sp]}
    json.dump(meta, open(os.path.join(OUT, f"{scen}.json"), "w"))
    print(scen, "recorded", f"{len(buf) / 1e6:.1f} MB raw", json.dumps({k: round(v, 3) for k, v in val.items()}), flush=True)
    return summary


def export_net():
    net = json.load(open(os.path.join(ROOT, "data", "network.json")))
    L = net["links"]
    seg_links = {}
    for l in L:
        seg_links.setdefault(l["seg"], []).append(l)
    cws = []
    for c in net["crosswalks"]:
        links = seg_links[c["seg"]]
        width = sum(l["lanes"] for l in links) * 3.3 + 1.0
        l0 = links[0]
        if c["kind"] == "leg":
            n = net["nodes"][c["node"]]
            pts = l0["pts"] if l0["from"] == c["node"] else l0["pts"][::-1]
            q, d = point_at(pts, 8.0)
        else:
            pts = l0["pts"] if l0["dir"] == 0 else l0["pts"][::-1]
            q, d = point_at(pts, c["s"])
        cws.append({"id": c["id"], "x": round(float(q[0]), 1), "y": round(float(q[1]), 1),
                    "dx": round(float(d[0]), 3), "dy": round(float(d[1]), 3), "w": round(width, 1),
                    "green": any(l["green"] for l in links)})
    out = {
        "links": [{"pts": l["pts"], "lanes": l["lanes"], "twoway": l["twoway"], "green": l["green"],
                   "name": l["name"], "from": l["from"], "to": l["to"]} for l in L],
        "nodes": [{"x": n["x"], "y": n["y"], "c": n["control"]} for n in net["nodes"]],
        "crosswalks": cws,
        "bg": {k: [[[round(p[0]), round(p[1])] for p in poly] for poly in v] for k, v in net["background"].items()},
    }
    json.dump(out, open(os.path.join(OUT, "net.json"), "w"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    export_net()
    scens = sys.argv[1:] or SCENS
    with Pool(min(8, os.cpu_count() or 4)) as p:
        rec = p.map_async(run, scens)
        multi = p.map(run_seed, [(sc, sd) for sc in scens for sd in SEEDS])
        rec.get()
    stats = {}
    for sc in scens:
        rows = [m for m in multi if m["scenario"] == sc]
        st = {}
        for k in METRICS:
            v = np.array([r[k] for r in rows if r[k] is not None], float)
            if len(v):
                st[k] = {"mean": float(v.mean()), "ci95": float(t_dist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                         "runs": [round(float(x), 2) for x in v]}
        st["link_flow"] = [round(float(x), 1) for x in np.mean([r["link_flow"] for r in rows], axis=0)]
        stats[sc] = st
    json.dump({"seeds": SEEDS, "stats": stats}, open(os.path.join(OUT, "stats.json"), "w"))
    for sc in scens:
        print(sc, {k: f"{stats[sc][k]['mean']:.1f} ± {stats[sc][k]['ci95']:.1f}" for k in ("mean_travel_time_s", "vehicle_hours", "bus_mean_time_s", "ped_mean_wait_s", "teleports")})
