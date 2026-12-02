"""Microscopic network traffic simulator for Campustown.

Physics: the team's model (repo root), applied to a real street network
  * Car following: the team's IDM (Car.Car), via team_core.CampusCar / idm_vec
    (vectorized, verified equal in tests/test_campustown_core.py).
  * Integration: the team's semi-implicit Euler step, dt = 0.1 s.
  * Lane changing: the team's MOBIL (Car.Simulation.mobil_lane_change) on multi-lane streets.
  * Signals: the team's controls.TrafficLight, one per phase, timed by Webster plans;
    stop signs use the team's STOPPED_V / STOP_HOLD and TwoWayStop gap time.
  * Heterogeneous drivers: the team's default car (network.DEFAULT_CAR) with per-driver variation.

Network rules
  * Fixed-time signals (Webster plans from demand.py), yellow / all-red, right-turn-on-red,
    permissive left turns with gap acceptance against opposing traffic.
  * Two-way stops (gap acceptance against the major street) and all-way stops (first come, first served).
  * Pedestrians arrive at every crosswalk as a Poisson process; at signals they walk with the
    parallel phase, elsewhere they step out when approaching cars can stop. Drivers yield.
  * MTD buses follow their real GTFS paths and dwell at stops, blocking the lane.
  * Route choice: drivers pick the next link at every intersection from shortest *experienced*
    travel times, which are re-estimated every minute (dynamic, en-route assignment).

Run one scenario:  python3 engine.py baseline
"""
import json
import math
import os
import sys
import time as _time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import turn_type, turn_angle  # noqa: E402
from demand import scenario_closed, campus_activity  # noqa: E402
from team_core import (CampusCar, Simulation, TEAM_CAR, idm_vec, euler_step, make_lights,  # noqa: E402
                       PHASE_CODE, STOPPED_V, STOP_HOLD, TWO_WAY_GAP_TIME)

ROOT = os.path.dirname(os.path.abspath(__file__))   # the campustown/ folder
DATA = os.path.join(ROOT, "data")

DT = 0.1                  # team integrator step
T_TOTAL = 4200.0          # 16:20 -> 17:30
T_WARM = 600.0            # statistics and recording start at 16:30
CAP = 4000

# the team's default car; per-driver variation applied on top. v0 comes from each street's speed limit.
CAR = dict(length=TEAM_CAR["length"], a=TEAM_CAR["a"], b=TEAM_CAR["b"], s0=TEAM_CAR["s0"], T=TEAM_CAR["T"])
BUS = dict(length=12.2, a=0.9, b=1.6, s0=2.5, T=1.5)
B_STOP = 3.0              # deceleration a driver accepts to stop for yellow / pedestrians
V_TURN = {"L": 6.0, "R": 4.5, "T": 30.0, "U": 3.0}
TURN_PEN = {"L": 8.0, "R": 3.0, "T": 0.0, "U": 60.0}
ROUTE_UPDATE = 60.0
MOBIL_EVERY = 1.0         # s between lane-change decisions (team MOBIL cooldown is 2 s)
DRIVER_PATIENCE = 8.0     # s a driver waits at a busy crosswalk before nosing in; walkers then let them pass


def demand_profile(t):
    """Vehicle demand multiplier over the PM peak (mean ~1)."""
    return 0.93 + 0.14 * math.exp(-((t - 2500.0) ** 2) / (2 * 900.0 ** 2))


def ped_profile(t):
    """Pedestrian multiplier: classes end 16:50 (t=1800 s) and start 17:00 (t=2400 s)."""
    return 0.75 + 1.6 * math.exp(-((t - 2100.0) ** 2) / (2 * 260.0 ** 2))


class Sim:
    def __init__(self, scenario="baseline", seed=0, record=True, demand_scale=1.0, ped_scale=1.0):
        self.scen = scenario
        self.rng = np.random.default_rng(seed)
        self.record = record
        net = json.load(open(os.path.join(DATA, "network.json")))
        dem = json.load(open(os.path.join(DATA, "demand.json")))
        tr = json.load(open(os.path.join(DATA, "transit.json")))
        self.net, self.dem = net, dem
        N, L = net["nodes"], net["links"]
        self.N, self.L = N, L
        nL = len(L)
        self.closed_car, self.closed_bus = scenario_closed(net, scenario)

        # ---------------- static link tables (python lists for fast scalar access)
        self.Llen = [l["length"] for l in L]
        self.Lfrom = [l["from"] for l in L]
        self.Lto = [l["to"] for l in L]
        self.Lvmax = [l["vmax"] for l in L]
        self.Lnl = [l["lanes"] for l in L]
        self.Lstop = [l["stop"] for l in L]
        off = [0]
        for l in L:
            off.append(off[-1] + l["lanes"])
        self.lane_off = off
        self.n_lanes = off[-1]
        self.lane_link = np.repeat(np.arange(nL), [l["lanes"] for l in L])
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for l in L:
            self.out[l["from"]].append(l["id"])
            self.inn[l["to"]].append(l["id"])
        self.ctrl = [n["control"] for n in N]
        self.boundary = [n["boundary"] for n in N]
        self.turn = {}
        for a in range(nL):
            for o in self.out[self.Lto[a]]:
                self.turn[(a, o)] = turn_type(L[a]["h_end"], L[o]["h_start"])
        # opposing approach for permissive lefts
        self.opp = {}
        for n in range(len(N)):
            ins = self.inn[n]
            for a in ins:
                best = None
                for b in ins:
                    if b == a:
                        continue
                    d = abs(turn_angle(L[a]["h_end"], L[b]["h_end"]))
                    if d > 150 and (best is None or d > best[0]):
                        best = (d, b)
                if best:
                    self.opp[a] = best[1]

        # ---------------- crosswalks
        cws = net["crosswalks"]
        rates = dem["ped_rates"]
        seg_links = defaultdict(list)
        for l in L:
            seg_links[l["seg"]].append(l["id"])
        self.cw = []
        self.cw_end = [-1] * nL     # crosswalk at the downstream end of a link
        self.cw_start = [-1] * nL   # crosswalk at the upstream end of a link
        self.cw_mid = defaultdict(list)  # link -> [(pos, cw)]
        for c in cws:
            links = seg_links[c["seg"]]
            if any(a in self.closed_car and a in self.closed_bus for a in links):
                continue   # inside the pedestrian mall: no conflict any more
            k = len(self.cw)
            width = sum(self.Lnl[a] for a in links) * 3.3 + 1.0
            rec = {"id": c["id"], "kind": c["kind"], "rate": ped_scale * rates[c["id"]] / 3600.0, "width": width,
                   "links": links, "waiting": 0, "wait_since": [], "blocked_until": -1.0, "start": -1e9,
                   "node": c.get("node"), "walk_phase": None, "events": [], "ped_delay": 0.0,
                   "n_cross": 0, "pos": {}}
            if c["kind"] == "leg":
                n = c["node"]
                for a in links:
                    if self.Lto[a] == n:
                        self.cw_end[a] = k
                        rec["pos"][a] = self.Llen[a] - 8.0
                    elif self.Lfrom[a] == n:
                        self.cw_start[a] = k
                        rec["pos"][a] = 8.0
            else:
                for a in links:
                    p = c["s"] if L[a]["dir"] == 0 else self.Llen[a] - c["s"]
                    rec["pos"][a] = p
                    self.cw_mid[a].append((p, k))
            self.cw.append(rec)
        self.stopline = []
        for a in range(nL):
            back = 11.0 if self.cw_end[a] >= 0 else 4.0
            if self.ctrl[self.Lto[a]] == "none" and not self.Lstop[a]:
                back = 11.0 if self.cw_end[a] >= 0 else 0.5
            self.stopline.append(max(self.Llen[a] - back, 0.5 * self.Llen[a]))

        # ---------------- signals
        plans = dem["signal_plans"][scenario]
        self.sig = {}
        self.link_phase = {}
        for nid, p in plans.items():
            nid = int(nid)
            starts, t0 = [], 0.0
            for g in p["green"]:
                starts.append(t0)
                t0 += g + p["yellow"] + p["allred"]
            p = dict(p, starts=starts, lights=make_lights(p))
            self.sig[nid] = p
            for k, ph in enumerate(p["phases"]):
                for a in ph:
                    self.link_phase[a] = (nid, k)
        self.sig_state = [0] * nL   # 0 uncontrolled, 1 G, 2 Y, 3 R
        # walk phase of leg crosswalks at signals = phase most perpendicular to the leg
        for c in self.cw:
            if c["kind"] != "leg" or c["node"] not in self.sig:
                continue
            p = self.sig[c["node"]]
            a0 = c["links"][0]
            leg_axis = L[a0]["h_start"]
            best = None
            for k, ph in enumerate(p["phases"]):
                if not ph:
                    continue
                ang = np.mean([abs(math.sin(L[b]["h_end"] - leg_axis)) for b in ph])
                if best is None or ang > best[0]:
                    best = (ang, k)
            c["walk_phase"] = best[1] if best else 0

        # ---------------- demand
        zones = dem["zones"]
        self.zones = zones
        od = dem["od"]
        self.orig_rate = defaultdict(float)
        self.dest_choice = defaultdict(lambda: ([], []))
        for o, d, v in od:
            self.orig_rate[o] += v * demand_scale
            self.dest_choice[o][0].append(d)
            self.dest_choice[o][1].append(v)
        self.dest_p = {o: (np.array(ds), np.array(ws) / np.sum(ws)) for o, (ds, ws) in self.dest_choice.items()}
        self.zone_out_nodes = {}
        self.zone_in_nodes = {}
        for z in zones:
            self.zone_out_nodes[z["id"]] = [n for n in z["nodes"] if any(a not in self.closed_car for a in self.out[n])]
            self.zone_in_nodes[z["id"]] = [n for n in z["nodes"] if any(a not in self.closed_car for a in self.inn[n])]

        # ---------------- buses
        self.buses = []
        brows = tr["scenarios"][scenario]
        for b, row in zip(tr["buses"], brows):
            self.buses.append({**b, "path": row["path"], "stops": row["stops"], "detour": row.get("detour", False),
                               "lost_stops": row.get("lost_stops", 0)})
        self.buses.sort(key=lambda b: b["t_entry"])
        self.bus_ptr = 0

        # ---------------- vehicle arrays
        self.alive = np.zeros(CAP, bool)
        self.typ = np.zeros(CAP, np.int8)
        self.link = np.zeros(CAP, np.int32)
        self.lane = np.zeros(CAP, np.int32)
        self.pos = np.zeros(CAP)
        self.v = np.zeros(CAP)
        self.vlen = np.zeros(CAP)
        self.p_a = np.zeros(CAP)
        self.p_b = np.zeros(CAP)
        self.p_s0 = np.zeros(CAP)
        self.p_T = np.zeros(CAP)
        self.p_v0f = np.zeros(CAP)
        self.nxt = np.full(CAP, -1, np.int32)
        self.dest = np.zeros(CAP, np.int32)
        self.vid = np.zeros(CAP, np.int64)
        self.commit = np.zeros(CAP, bool)
        self.stopped_at = np.full(CAP, -1.0)
        self.wait_t = np.zeros(CAP)
        self.link_t_in = np.zeros(CAP)
        self.free = list(range(CAP - 1, -1, -1))
        self.carobj = [None] * CAP
        self.k = 0
        self.meta = {}           # vid -> dict (trip info)
        self.next_vid = 0
        self.queues = defaultdict(list)   # origin node -> list of pending vehicle dicts

        # ---------------- routing state
        self.ff = np.array([self.Llen[a] / self.Lvmax[a] + {"signal": 12.0, "allstop": 6.0}.get(self.ctrl[self.Lto[a]], 0.0)
                            + (5.0 if self.Lstop[a] and self.ctrl[self.Lto[a]] == "twostop" else 0.0) for a in range(nL)])
        self.tt = self.ff.copy()
        self.tt_obs = defaultdict(list)
        self.last_route = -1e9
        self.D = None
        self.last_entry = defaultdict(lambda: -1e9)

        # ---------------- statistics
        self.t = 0.0
        self.trips = []
        self.frames = []          # (t, list of (vid, lane, pos))
        self.tracks = {}          # vid -> [start_frame, lanes[], pos[]]
        self.frame_k = 0
        self.ts = defaultdict(list)
        self.link_stat_n = np.zeros(len(L))      # vehicle-seconds per minute bucket
        self.link_stat_d = np.zeros(len(L))      # metres per minute bucket
        self.link_speed = []                     # list per minute of arrays
        self.link_occ = []
        self.mv_count = defaultdict(int)         # (in, out) -> vehicles in stats window
        self.link_count = np.zeros(len(L))
        self.conflicts = 0                       # times a driver had to stop for pedestrians
        self.vht = 0.0
        self.vkt = 0.0

    # ------------------------------------------------------------------ helpers
    def lane_id(self, a, k):
        return self.lane_off[a] + k

    def routes(self):
        """All-pairs shortest experienced travel times (cars); edges out of boundary nodes removed
        so routes never pass *through* the edge of the map."""
        n = len(self.N)
        best = {}
        for a in range(len(self.L)):
            if a in self.closed_car or self.boundary[self.Lfrom[a]]:
                continue
            k = (self.Lfrom[a], self.Lto[a])
            if k not in best or self.tt[a] < best[k]:
                best[k] = self.tt[a]
        r, c, w = zip(*[(k[0], k[1], v) for k, v in best.items()])
        G = sp.csr_matrix((w, (r, c)), shape=(n, n))
        self.D = dijkstra(G, directed=True)

    def choose_next(self, a, dest):
        """Next link after link a for a car heading to node dest (-1 = arrive at end of a)."""
        u = self.Lto[a]
        if u == dest:
            return -1
        best, bo = 1e18, -1
        outs = self.out[u]
        for o in outs:
            if o in self.closed_car:
                continue
            w = self.Lto[o]
            if self.boundary[w] and w != dest:
                continue
            tt = self.turn.get((a, o), "T")
            if tt == "U" and len(outs) > 1:
                continue
            c = self.tt[o] + TURN_PEN[tt] + (0.0 if w == dest else self.D[w, dest])
            if c < best:
                best, bo = c, o
        return bo if best < 1e17 else -1

    def first_link(self, u, dest):
        best, bo = 1e18, -1
        for o in self.out[u]:
            if o in self.closed_car:
                continue
            w = self.Lto[o]
            if self.boundary[w] and w != dest:
                continue
            c = self.tt[o] + (0.0 if w == dest else self.D[w, dest])
            if c < best:
                best, bo = c, o
        return bo

    def pick_lane(self, a, nxt, occ):
        n = self.Lnl[a]
        if n == 1:
            return 0
        tt = self.turn.get((a, nxt), "T") if nxt >= 0 else "T"
        if tt == "L" or tt == "U":
            return n - 1
        if tt == "R":
            return 0
        base = self.lane_off[a]
        return int(min(range(n), key=lambda k: (occ.get(base + k, 0), k)))

    def new_vehicle(self, typ, a, lane_k, pos, v, dest, nxt, meta):
        i = self.free.pop()
        self.alive[i] = True
        self.typ[i] = typ
        self.link[i] = a
        self.lane[i] = self.lane_id(a, lane_k)
        self.pos[i] = pos
        self.v[i] = v
        P = BUS if typ == 1 else CAR
        r = self.rng
        self.vlen[i] = P["length"]
        if typ == 1:
            self.p_a[i], self.p_b[i], self.p_s0[i], self.p_T[i], self.p_v0f[i] = P["a"], P["b"], P["s0"], P["T"], 0.92
        else:
            self.p_a[i] = P["a"] * r.uniform(0.8, 1.25)
            self.p_b[i] = P["b"]
            self.p_s0[i] = P["s0"] * r.uniform(0.85, 1.2)
            self.p_T[i] = P["T"] * r.uniform(0.8, 1.35)
            self.p_v0f[i] = r.normal(1.05, 0.08)
        self.dest[i] = dest
        self.nxt[i] = nxt
        self.commit[i] = False
        self.stopped_at[i] = -1
        self.wait_t[i] = 0
        self.link_t_in[i] = self.t
        vid = self.next_vid
        self.next_vid += 1
        self.vid[i] = vid
        self.carobj[i] = CampusCar(x=pos, v=v, v0=max(self.p_v0f[i] * self.Lvmax[a], 0.1), s0=self.p_s0[i],
                                   T=self.p_T[i], a=self.p_a[i], b=self.p_b[i], length=self.vlen[i], lane=0)
        meta.update(vid=vid, t_start=self.t, dist=-pos, ff=-pos / self.Lvmax[a], links=[a])
        self.meta[vid] = meta
        return i

    def kill(self, i, arrived=True):
        m = self.meta.pop(int(self.vid[i]))
        a = int(self.link[i])
        m["dist"] += self.pos[i] if not arrived else self.Llen[a]
        m["ff"] += (self.pos[i] if not arrived else self.Llen[a]) / self.Lvmax[a]
        m["t_end"] = self.t
        m["done"] = arrived
        self.trips.append(m)
        self.alive[i] = False
        if i in self.bus_state:
            bs = self.bus_state.pop(i)
            m["dwells"] = bs.get("dwells", [])
        self.free.append(i)

    # ------------------------------------------------------------------ signals & peds
    def update_signals(self):
        t = self.t
        for nid, p in self.sig.items():
            tau = (t + p["offset"]) % p["cycle"]
            states = [PHASE_CODE[light.phase(t)] for light in p["lights"]]   # team TrafficLight
            p["state"] = states
            p["tau"] = tau
            for k, ph in enumerate(p["phases"]):
                for a in ph:
                    self.sig_state[a] = states[k]

    def walk_open(self, c):
        p = self.sig[c["node"]]
        k = c["walk_phase"]
        s0 = p["starts"][k]
        g = p["green"][k]
        walk_len = max(g - c["width"] / 1.2, 5.0)
        return s0 <= p["tau"] < s0 + walk_len

    def cw_safe(self, c, lanes_sorted):
        """Can pedestrians step out without a car being unable to stop?"""
        for a in c["links"]:
            p = c["pos"][a]
            base = self.lane_off[a]
            for k in range(self.Lnl[a]):
                arr = lanes_sorted.get(base + k)
                if arr is None:
                    continue
                idx, ps = arr
                # nearest vehicle whose front has not passed the far edge of the crosswalk
                j = int(np.searchsorted(ps, p + 2.0))
                for jj in (j - 1, j):
                    if 0 <= jj < len(idx):
                        i = idx[jj]
                        front = ps[jj]
                        rear = front - self.vlen[i]
                        if rear < p + 2.0 and front > p - 2.0:
                            return False      # vehicle physically on the crosswalk
                        if front <= p - 2.0:
                            v = self.v[i]
                            d = p - 2.0 - front
                            if v < 0.5 and d < 6.0 and self.wait_t[i] > DRIVER_PATIENCE:
                                return False   # driver has waited long enough and is edging forward
                            if v > 1.0 and d < v * v / (2 * B_STOP) + v * 0.8 + 2.0:
                                return False
                            if self.commit[i] and d < 15:
                                return False
            # cars about to turn into this link through the crosswalk
            if self.cw_start[a] >= 0 and self.cw[self.cw_start[a]] is c:
                u = self.Lfrom[a]
                for b in self.inn[u]:
                    arr = self.front_of_link.get(b)
                    if arr is None:
                        continue
                    for i in arr:
                        if self.nxt[i] != a:
                            continue
                        if self.commit[i] or (self.Llen[b] - self.pos[i] < 12 and self.v[i] > 1.5):
                            return False
                        if self.Llen[b] - self.pos[i] < 14 and self.v[i] < 0.5 and self.wait_t[i] > DRIVER_PATIENCE:
                            return False
        return True

    def update_peds(self, lanes_sorted):
        t = self.t
        f = ped_profile(t)
        rng = self.rng
        for c in self.cw:
            lam = c["rate"] * f * DT
            n_new = rng.poisson(lam) if lam > 0 else 0
            if n_new:
                c["waiting"] += n_new
                c["wait_since"] += [t] * n_new
            crossing = t < c["blocked_until"]
            if c["waiting"] == 0:
                continue
            if c["node"] in self.sig and c["kind"] == "leg":
                allowed = self.walk_open(c)
            else:
                allowed = True
            if not allowed:
                continue
            # pedestrians join a group that has just started, otherwise wait for a safe gap
            if crossing and t - c["start"] < 3.0:
                ok = True
            else:
                ok = self.cw_safe(c, lanes_sorted)
            if not ok:
                continue
            n = c["waiting"]
            dur = 2.0 + c["width"] / 1.25 + 0.15 * min(n, 30)
            if not crossing or t - c["start"] >= 3.0:
                c["start"] = t
                c["events"].append([round(t, 1), round(t + dur, 1), n])
            else:
                c["events"][-1][1] = round(max(c["events"][-1][1], t + dur), 1)
                c["events"][-1][2] += n
            c["blocked_until"] = max(c["blocked_until"], t + dur)
            if t >= T_WARM:
                c["ped_delay"] += sum(t - s for s in c["wait_since"])
                c["n_cross"] += n
            c["waiting"] = 0
            c["wait_since"] = []

    # ------------------------------------------------------------------ demand
    def spawn(self):
        t = self.t
        rng = self.rng
        fv = demand_profile(t)
        for o, rate in self.orig_rate.items():
            lam = rate / 3600.0 * fv * DT
            k = rng.poisson(lam)
            for _ in range(k):
                ds, ps = self.dest_p[o]
                dz = int(rng.choice(ds, p=ps))
                on = self.zone_out_nodes[o]
                dn = self.zone_in_nodes[dz]
                if not on or not dn:
                    continue
                u = int(on[rng.integers(len(on))])
                d = int(dn[rng.integers(len(dn))])
                if u == d:
                    continue
                self.queues[u].append({"typ": 0, "oz": o, "dz": dz, "dest": d, "t_req": t,
                                       "internal": self.zones[o]["kind"] == "internal"})
        while self.bus_ptr < len(self.buses) and self.buses[self.bus_ptr]["t_entry"] <= t:
            b = self.buses[self.bus_ptr]
            self.bus_ptr += 1
            if not b["path"]:
                continue
            u = self.Lfrom[b["path"][0]]
            self.queues[("bus", u)].append({"typ": 1, "bus": b, "t_req": t, "oz": -1, "dz": -1, "dest": -1,
                                            "internal": False})

    def release(self, tails, occ):
        for key, q in self.queues.items():
            if not q:
                continue
            m = q[0]
            if m["typ"] == 1:
                b = m["bus"]
                a = b["path"][0]
                nxt = b["path"][1] if len(b["path"]) > 1 else -1
                k = 0
                pos0 = 0.0
            else:
                u = key
                a = self.first_link(u, m["dest"])
                if a < 0:
                    q.pop(0)
                    continue
                nxt = self.choose_next(a, m["dest"])
                k = self.pick_lane(a, nxt, occ)
                pos0 = 0.5 * self.Llen[a] if m["internal"] else 0.0
            ln = self.lane_id(a, k)
            # space check around the insertion point
            arr = tails.get(ln)
            ok = True
            v0 = 0.0
            if arr is not None:
                idx, ps = arr
                j = int(np.searchsorted(ps, pos0))
                if j < len(idx):
                    ahead = idx[j]
                    if ps[j] - self.vlen[ahead] - pos0 < 8.0:
                        ok = False
                    v0 = min(self.v[ahead], self.Lvmax[a] * 0.7)
                if j > 0 and pos0 - ps[j - 1] < 10.0:
                    ok = False
            else:
                v0 = 0.0 if m["internal"] else self.Lvmax[a] * 0.7
            if not ok:
                continue
            q.pop(0)
            if m["typ"] == 1:
                b = m["bus"]
                i = self.new_vehicle(1, a, 0, pos0, v0, -1, nxt, {"typ": 1, "oz": -1, "dz": -1, "t_req": m["t_req"],
                                                                   "route": b["route"], "trip": b["trip"],
                                                                   "detour": b["detour"]})
                self.bus_state[i] = {"bus": b, "pi": 0, "si": 0, "dwell_until": -1.0}
            else:
                self.new_vehicle(0, a, k, pos0, v0, m["dest"], nxt, {"typ": 0, "oz": m["oz"], "dz": m["dz"],
                                                                     "t_req": m["t_req"]})

    # ------------------------------------------------------------------ one time step
    def step(self):
        t = self.t
        self.update_signals()
        if t - self.last_route >= ROUTE_UPDATE:
            self.update_tt()
            self.routes()
            self.last_route = t

        act = np.nonzero(self.alive)[0]
        # ---- sort by lane / position
        if len(act):
            order = act[np.lexsort((self.pos[act], self.lane[act]))]
            ls = self.lane[order]
            brk = np.nonzero(np.diff(ls))[0] + 1
            starts = np.concatenate([[0], brk])
            ends = np.concatenate([brk, [len(order)]])
        else:
            order = act
            starts = ends = np.array([], int)
        lanes_sorted = {}
        occ = {}
        self.front_of_link = defaultdict(list)
        for s, e in zip(starts, ends):
            ln = int(self.lane[order[s]])
            idx = order[s:e]
            lanes_sorted[ln] = (idx, self.pos[idx])
            occ[ln] = e - s
            self.front_of_link[int(self.lane_link[ln])].append(int(order[e - 1]))

        self.update_peds(lanes_sorted)
        self.spawn()
        self.release(lanes_sorted, occ)
        act = np.nonzero(self.alive)[0]
        if len(act) == 0:
            self.k += 1
            self.t = self.k * DT
            return
        # re-sort after insertions
        order = act[np.lexsort((self.pos[act], self.lane[act]))]
        ls = self.lane[order]
        same = np.zeros(len(order), bool)
        same[:-1] = ls[1:] == ls[:-1]
        leader = np.full(CAP, -1)
        leader[order[:-1][same[:-1]]] = order[1:][same[:-1]]
        brk = np.nonzero(np.diff(ls))[0] + 1
        starts = np.concatenate([[0], brk])
        ends = np.concatenate([brk, [len(order)]])
        tail_of_lane = {}
        lanes_sorted = {}
        fronts = []
        for s, e in zip(starts, ends):
            ln = int(ls[s])
            tail_of_lane[ln] = int(order[s])
            idx = order[s:e]
            lanes_sorted[ln] = (idx, self.pos[idx])
            fronts.append(int(order[e - 1]))
        self.front_of_link = defaultdict(list)
        for i in fronts:
            self.front_of_link[int(self.link[i])].append(i)

        gap = np.full(CAP, 1e4)
        vl = self.v.copy()
        has = leader[act] >= 0
        ia = act[has]
        la = leader[ia]
        gap[ia] = self.pos[la] - self.vlen[la] - self.pos[ia]
        vl[ia] = self.v[la]
        v0 = self.p_v0f * np.array(self.Lvmax)[self.link]

        # ---- lane-front vehicles: what happens at the end of their link
        for i in fronts:
            g, vo, vcap = self.front_obstacle(i, tail_of_lane)
            if g < gap[i]:
                gap[i] = g
                vl[i] = vo
            if vcap < v0[i]:
                v0[i] = vcap

        # ---- buses: stop at bus stops
        for i, bs in list(self.bus_state.items()):
            g = self.bus_obstacle(i, bs)
            if g < gap[i]:
                gap[i] = g
                vl[i] = 0.0

        # ---- blocked mid-block crosswalks
        for a, lst in self.cw_mid.items():
            for p, k in lst:
                c = self.cw[k]
                if t >= c["blocked_until"]:
                    continue
                base = self.lane_off[a]
                for kk in range(self.Lnl[a]):
                    arr = lanes_sorted.get(base + kk)
                    if arr is None:
                        continue
                    idx, ps = arr
                    j = int(np.searchsorted(ps, p - 1.5)) - 1
                    if j >= 0:
                        i = idx[j]
                        g = p - 2.0 - ps[j]
                        if g < gap[i]:
                            gap[i] = max(g, 0.05)
                            vl[i] = 0.0

        # ---- IDM
        A = act
        v = self.v[A]
        g = np.maximum(gap[A], 0.05)
        dv = v - vl[A]
        acc = idm_vec(v, g, dv, v0[A], self.p_a[A], self.p_b[A], self.p_s0[A], self.p_T[A])   # team IDM
        self._dbg = (A, gap, vl, v0)
        # bus dwelling: hold still
        for i, bs in self.bus_state.items():
            if bs["dwell_until"] > t:
                j = np.searchsorted(A, i)
                acc[j] = -9.0
        x_new, vn = euler_step(self.pos[A], v, acc, DT)          # team integrator
        dx = x_new - self.pos[A]
        self.pos[A] = x_new
        self.v[A] = vn
        if t >= T_WARM:
            self.vht += len(A) * DT / 3600.0
            self.vkt += float(dx.sum()) / 1000.0
            np.add.at(self.link_stat_n, self.link[A], DT)
            np.add.at(self.link_stat_d, self.link[A], dx)
        # waiting time bookkeeping (for deadlock breaking)
        stopped = vn < 0.1
        self.wait_t[A] = np.where(stopped, self.wait_t[A] + DT, 0.0)

        # ---- gridlock breaker (as in SUMO): vehicles stuck > 300 s are removed and counted
        stuck = A[self.wait_t[A] > 300.0]
        for i in stuck:
            self.teleports = getattr(self, "teleports", 0) + 1
            self.kill(int(i), arrived=False)
        if len(stuck):
            A = np.nonzero(self.alive)[0]
        # ---- link transitions
        over = A[self.pos[A] >= np.array(self.Llen)[self.link[A]]]
        for i in over:
            self.transition(int(i))

        self.k += 1
        self.t = self.k * DT
        per_s = int(round(1 / DT))
        if self.k % per_s == 0:
            if self.record and self.t >= T_WARM:
                self.record_frame()
            if self.k % int(round(MOBIL_EVERY / DT)) == 0:
                self.mobil(lanes_sorted)
        if self.k % int(round(60 / DT)) == 0:
            self.minute_stats()

    def front_obstacle(self, i, tail_of_lane):
        """Returns (gap, obstacle speed, speed cap) for a lane-front vehicle."""
        t = self.t
        a = int(self.link[i])
        L = self.Llen[a]
        pos = self.pos[i]
        v = self.v[i]
        nxt = int(self.nxt[i])
        if nxt < 0:
            return 1e4, v, 1e4
        turn = self.turn.get((a, nxt), "T")
        rem = L - pos
        vcap = math.sqrt(V_TURN[turn] ** 2 + 2 * 1.5 * max(rem, 0.0))
        # physical leader across the intersection
        if self.typ[i] == 1:
            k_next = 0
        else:
            k_next = self.pick_lane_cached(i, nxt)
        tl = tail_of_lane.get(self.lane_id(nxt, k_next))
        if tl is not None:
            g_phys = rem + self.pos[tl] - self.vlen[tl]
            v_phys = self.v[tl]
        else:
            g_phys = rem + self.Llen[nxt]
            v_phys = self.Lvmax[nxt]
        sl = self.stopline[a]
        dsl = sl - pos
        if self.commit[i] or dsl < -0.5:
            return g_phys, v_phys, vcap
        must_stop = False
        u = self.Lto[a]
        ctrl = self.ctrl[u]
        # pedestrians on the crosswalks we must cross
        ce, cs = self.cw_end[a], self.cw_start[nxt]
        ped_block = (ce >= 0 and t < self.cw[ce]["blocked_until"]) or (cs >= 0 and t < self.cw[cs]["blocked_until"])
        if ctrl == "signal" and a in self.link_phase:
            st = self.sig_state[a]
            if st == 3:
                must_stop = True
                if turn == "R" and dsl < 3.0 and v < 0.5 and self.wait_t[i] > 1.5 and not ped_block:
                    if not self.conflict_merge(i, a, nxt, u):
                        must_stop = False
            elif st == 2:
                if turn == "L" and dsl < 3.0 and v < 1.0 and self.wait_t[i] > 1.0:
                    must_stop = False   # left-turn "sneaker": clears on yellow once oncoming traffic stops
                elif dsl > v * v / (2 * B_STOP) + 1.0:
                    must_stop = True
            elif turn == "L":
                if self.opposing_conflict(a):
                    must_stop = True
            if not must_stop and not ped_block and dsl < max(v * v / (2 * B_STOP) + 2.0, 3.0):
                self.commit[i] = True
        elif self.Lstop[a]:
            if self.stopped_at[i] < 0:
                if dsl < 3.0 and v <= STOPPED_V:          # team StopSign: stopped when v <= 0.5 m/s
                    self.stopped_at[i] = t
                must_stop = True
            else:
                if t - self.stopped_at[i] < STOP_HOLD or ped_block:   # team 1 s hold
                    must_stop = True
                elif ctrl == "allstop":
                    must_stop = not self.allstop_turn(i, u)
                else:
                    must_stop = self.major_conflict(i, a, u) or t - self.last_entry[u] < 1.5
                if not must_stop:
                    self.commit[i] = True
            if self.wait_t[i] > 60 and self.stopped_at[i] >= 0 and not ped_block:
                must_stop = False   # impatient driver eventually forces the gap
                self.commit[i] = True
        else:
            # uncontrolled / major approach: lefts yield to oncoming, everyone yields to peds
            if turn == "L" and self.opposing_conflict(a) and self.wait_t[i] < 40:
                must_stop = True
            elif not ped_block and dsl < max(v * v / (2 * B_STOP) + 2.0, 3.0):
                self.commit[i] = True
        if ped_block:
            must_stop = True
            if dsl < 25 and v > 0.5 and t >= T_WARM:
                self.conflicts += 0  # counted when the car actually comes to a stop (below)
            if v < 0.2 and dsl < 3 and t >= T_WARM:
                self.ped_hold = getattr(self, "ped_hold", 0.0) + DT
        if must_stop:
            g = min(dsl, g_phys)
            return g, (0.0 if dsl <= g_phys else v_phys), vcap
        return g_phys, v_phys, vcap

    def mobil(self, lanes_sorted):
        """Team MOBIL lane changing on every multi-lane link. Buses, turning cars (already in their
        turn lane), committed cars and cars within 40 m of the junction keep their lane, as in the
        team's intersection model."""
        by_link = defaultdict(list)
        for ln, (idx, _) in lanes_sorted.items():
            a = int(self.lane_link[ln])
            if self.Lnl[a] >= 2:
                by_link[a].extend(int(i) for i in idx if self.alive[i])
        for a, members in by_link.items():
            if len(members) < 2:
                continue
            n = self.Lnl[a]
            members.sort(key=lambda i: self.pos[i])          # rear to front, as the team's code expects
            group, lanes = [], []
            for i in members:
                c = self.carobj[i]
                k = int(self.lane[i]) - self.lane_off[a]
                c.lane = n - 1 - k                            # team convention: lane 0 = leftmost
                c.x, c.v = self.pos[i], self.v[i]
                nxt = int(self.nxt[i])
                turning = nxt >= 0 and self.turn.get((a, nxt), "T") != "T"
                if self.typ[i] == 1 or turning or self.commit[i] or self.Llen[a] - self.pos[i] < 40:
                    c.lc_timer = max(c.lc_timer, MOBIL_EVERY + 1e-6)
                group.append(c)
                lanes.append(c.lane)
            xs = np.array([self.pos[i] for i in members])
            vs = np.array([self.v[i] for i in members])
            with np.errstate(divide="ignore", invalid="ignore"):
                Simulation.mobil_lane_change(Simulation, group, xs, vs, lanes, n, None, self.rng, MOBIL_EVERY)
            for i, c in zip(members, group):
                k_new = n - 1 - c.lane
                if self.lane_off[a] + k_new != self.lane[i]:
                    self.lane[i] = self.lane_off[a] + k_new
                    self.lane_changes = getattr(self, "lane_changes", 0) + 1

    def pick_lane_cached(self, i, nxt):
        """Lane the vehicle will take on its next link (decided on entry, kept stable)."""
        key = int(self.vid[i])
        m = self.meta[key]
        if m.get("next_lane_for") != nxt:
            nn = self.choose_next(nxt, int(self.dest[i])) if self.typ[i] == 0 else -1
            m["next_lane_for"] = nxt
            m["nn"] = nn
            occ = {}
            m["next_lane"] = self.pick_lane(nxt, nn, occ) if self.typ[i] == 0 else 0
        return m["next_lane"]

    def opposing_conflict(self, a):
        o = self.opp.get(a)
        if o is None:
            return False
        for j in self.front_of_link.get(o, []):
            if self.nxt[j] >= 0 and self.turn.get((o, int(self.nxt[j])), "T") == "L":
                continue
            d = self.Llen[o] - self.pos[j]
            vj = self.v[j]
            if self.sig_state[o] in (1, 2) or self.ctrl[self.Lto[o]] != "signal":
                if d < 4.0 + vj * 4.5 and (vj > 0.8 or self.commit[j]):
                    return True
        return False

    def conflict_merge(self, i, a, nxt, u):
        for b in self.inn[u]:
            if b == a:
                continue
            for j in self.front_of_link.get(b, []):
                if self.nxt[j] != nxt and self.turn.get((b, int(self.nxt[j])), "T") != "T":
                    continue
                d = self.Llen[b] - self.pos[j]
                if self.sig_state[b] in (1, 2) and d < 5.0 + self.v[j] * 4.0:
                    return True
        return False

    def major_conflict(self, i, a, u):
        """Team TwoWayStop rule: wait while any main-road car would reach the junction within gap_time."""
        for b in self.inn[u]:
            if b == a or self.Lstop[b]:
                continue
            for j in self.front_of_link.get(b, []):
                d = self.Llen[b] - self.pos[j]
                if d / max(self.v[j], 0.1) < TWO_WAY_GAP_TIME or (self.commit[j] and d < 10):
                    return True
        return False

    def allstop_turn(self, i, u):
        if self.t - self.last_entry[u] < 2.0:
            return False
        mine = self.stopped_at[i]
        for b in self.inn[u]:
            for j in self.front_of_link.get(b, []):
                if j == i:
                    continue
                if self.commit[j] and self.Llen[b] - self.pos[j] < 12:
                    return False
                sj = self.stopped_at[j]
                if sj >= 0 and (sj < mine or (sj == mine and j < i)):
                    return False
        return True

    def bus_obstacle(self, i, bs):
        b = bs["bus"]
        stops = b["stops"]
        if bs["si"] >= len(stops):
            return 1e4
        pi, s = stops[bs["si"]][0], stops[bs["si"]][1]
        if pi != bs["pi"]:
            return 1e4
        pos = self.pos[i]
        if bs["dwell_until"] > 0:
            if self.t >= bs["dwell_until"]:
                bs["si"] += 1
                bs["dwell_until"] = -1.0
                return 1e4
            return 0.05
        if s - pos < 2.0 and self.v[i] < 0.8:
            x, y = self.N[self.Lto[self.link[i]]]["x"], self.N[self.Lto[self.link[i]]]["y"]
            act = campus_activity(x, y)
            board = self.rng.poisson(1.5 + 10 * act)
            bs["dwell_until"] = self.t + 6.0 + 2.2 * board
            bs.setdefault("dwells", []).append(round(6.0 + 2.2 * board, 1))
            return 0.05
        return max(s - pos + BUS["s0"], 0.05)   # obstacle placed so the bus front stops at s

    def transition(self, i):
        while self.alive[i]:
            a = int(self.link[i])
            L = self.Llen[a]
            if self.pos[i] < L:
                return
            nxt = int(self.nxt[i])
            m = self.meta[int(self.vid[i])]
            if self.t >= T_WARM:
                self.tt_obs[a].append(self.t - self.link_t_in[i])
                self.link_count[a] += 1
            if nxt < 0:
                self.kill(i, arrived=True)
                return
            if self.t >= T_WARM:
                self.mv_count[(a, nxt)] += 1
            self.last_entry[self.Lto[a]] = self.t
            m["dist"] += L
            m["ff"] += L / self.Lvmax[a]
            m["links"].append(nxt)
            self.pos[i] -= L
            self.link[i] = nxt
            self.link_t_in[i] = self.t
            self.commit[i] = False
            self.stopped_at[i] = -1.0
            if self.typ[i] == 1:
                bs = self.bus_state[i]
                bs["pi"] += 1
                p = bs["bus"]["path"]
                self.nxt[i] = p[bs["pi"] + 1] if bs["pi"] + 1 < len(p) else -1
                # skip stops that were on links we already left
                st = bs["bus"]["stops"]
                while bs["si"] < len(st) and st[bs["si"]][0] < bs["pi"]:
                    bs["si"] += 1
                k = 0
            else:
                if m.get("next_lane_for") == nxt:
                    k = m["next_lane"]
                    nn = m["nn"]
                else:
                    nn = self.choose_next(nxt, int(self.dest[i]))
                    k = self.pick_lane(nxt, nn, {})
                self.nxt[i] = nn
                m.pop("next_lane_for", None)
            self.lane[i] = self.lane_id(nxt, k)
        return

    def update_tt(self):
        for a, obs in self.tt_obs.items():
            if obs:
                self.tt[a] = 0.6 * self.tt[a] + 0.4 * max(np.mean(obs), self.ff[a] * 0.8)
        self.tt_obs = defaultdict(list)
        # links with long-stuck vehicles: at least the age of the oldest vehicle on them
        act = np.nonzero(self.alive)[0]
        if len(act):
            age = self.t - self.link_t_in[act]
            lk = self.link[act]
            mx = np.zeros(len(self.L))
            np.maximum.at(mx, lk, age)
            self.tt = np.maximum(self.tt, mx)

    def record_frame(self):
        act = np.nonzero(self.alive)[0]
        fk = self.frame_k
        for i in act:
            vid = int(self.vid[i])
            tr = self.tracks.get(vid)
            if tr is None:
                tr = self.tracks[vid] = [fk, [], [], int(self.typ[i])]
                if self.typ[i] == 1:
                    tr.append(self.bus_state[i]["bus"]["route"])
            tr[1].append(int(self.lane[i]))
            tr[2].append(int(round(min(self.pos[i], 6500.0) * 10)))
        self.frame_k += 1

    def minute_stats(self):
        t = self.t
        n_act = int(self.alive.sum())
        n_q = sum(len(q) for q in self.queues.values())
        sp_ = np.where(self.link_stat_n > 0, self.link_stat_d / np.maximum(self.link_stat_n, 1e-9), np.nan)
        if t > T_WARM:
            self.link_speed.append(sp_)
            self.link_occ.append(self.link_stat_n / 60.0)
        v = self.v[self.alive]
        waiting_peds = sum(c["waiting"] for c in self.cw)
        self.ts["t"].append(t)
        self.ts["active"].append(n_act)
        self.ts["queued"].append(n_q)
        self.ts["mean_speed"].append(float(v.mean()) if len(v) else 0.0)
        self.ts["stopped_frac"].append(float((v < 0.5).mean()) if len(v) else 0.0)
        self.ts["arrived"].append(sum(1 for tr in self.trips if tr["done"] and t - 60 <= tr["t_end"] < t))
        self.ts["peds_waiting"].append(waiting_peds)
        self.link_stat_n[:] = 0
        self.link_stat_d[:] = 0

    # ------------------------------------------------------------------ main loop
    def run(self, t_end=T_TOTAL, verbose=True):
        self.bus_state = {}
        tic = _time.time()
        n_steps = int(round(t_end / DT))
        for k in range(n_steps):
            self.step()
            if verbose and k % 6000 == 0:
                print(f"[{self.scen}] t={self.t:6.0f}s active={int(self.alive.sum()):4d} "
                      f"queued={sum(len(q) for q in self.queues.values()):4d} "
                      f"done={len(self.trips):5d}  ({_time.time() - tic:5.1f}s)", flush=True)
        # vehicles still in the network at the end
        for i in np.nonzero(self.alive)[0]:
            m = self.meta[int(self.vid[i])]
            m_copy = dict(m)
            m_copy["t_end"] = self.t
            m_copy["done"] = False
            m_copy["dist"] += self.pos[i]
            self.trips.append(m_copy)
        for q in self.queues.values():
            for m in q:
                self.trips.append({**{k: v for k, v in m.items() if k != "bus"}, "t_start": None, "t_end": self.t,
                                   "done": False, "dist": 0.0, "ff": 0.0, "typ": m["typ"]})
        self.wall = _time.time() - tic
        return self


if __name__ == "__main__":
    scen = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    t_end = float(sys.argv[2]) if len(sys.argv) > 2 else T_TOTAL
    s = Sim(scen, seed=0, record=False).run(t_end)
    done = [tr for tr in s.trips if tr["done"] and tr["t_req"] >= T_WARM]
    tt = np.array([tr["t_end"] - tr["t_req"] for tr in done])
    print(f"wall {s.wall:.1f}s trips done {len(done)} mean tt {tt.mean():.1f}s VHT {s.vht:.1f} VKT {s.vkt:.1f} "
          f"ped crossings {sum(c['n_cross'] for c in s.cw)}")
