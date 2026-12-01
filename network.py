#one four-way intersection with open roads, 2 lanes per direction, and routed cars.
import numpy as np

from Car import Car, Simulation
from controls import AllWayStop, TwoWayStop, SignalController, OPPOSITE, turn_of

#unit vector pointing toward each compass side
DIRS = {
    "N": np.array([0.0, 1.0]),
    "S": np.array([0.0, -1.0]),
    "E": np.array([1.0, 0.0]),
    "W": np.array([-1.0, 0.0]),
}
LANE_W = 3.5
SPAWN_GAP = 12.0

#default entry -> exit probabilities: mostly straight, some turns
DEFAULT_OD = {
    e: {OPPOSITE[e]: 0.6, **{x: 0.2 for x in DIRS if x not in (e, OPPOSITE[e])}}
    for e in DIRS
}
DEFAULT_CAR = dict(v0=13.9, a=1.5, b=2.0, s0=2.0, T=1.2, length=4.5)


class Intersection:
    #plus-shaped intersection at the origin; inbound s runs from the edge (0) to the stop line
    #(road_length), outbound s runs from the box edge (0) to the far edge (road_length).

    def __init__(self, road_length=120.0, n_lanes=2, lane_w=LANE_W):
        self.road_length = float(road_length)
        self.n_lanes = n_lanes
        self.lane_w = lane_w
        self.half = n_lanes * lane_w
        self._paths = {}

    def _offset(self, heading, lane):
        #lane 0 is next to the center line, higher lanes are further right.
        right = np.array([heading[1], -heading[0]])
        return right * (lane + 0.5) * self.lane_w

    def inbound_xy(self, entry, s, lane):
        d = -DIRS[entry]
        return -d * (self.half + self.road_length) + d * s + self._offset(d, lane)

    def outbound_xy(self, exit_, s, lane):
        d = DIRS[exit_]
        return d * (self.half + s) + self._offset(d, lane)

    def _path(self, entry, exit_, lane):
        #quadratic bezier through the box, sampled with cumulative arc length.
        key = (entry, exit_, lane)
        if key not in self._paths:
            a = self.inbound_xy(entry, self.road_length, lane)
            b = self.outbound_xy(exit_, 0.0, lane)
            d_in = -DIRS[entry]
            c = a + d_in * np.dot(b - a, d_in)
            u = np.linspace(0.0, 1.0, 41)[:, None]
            pts = (1 - u) ** 2 * a + 2 * (1 - u) * u * c + u ** 2 * b
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            self._paths[key] = (pts, cum)
        return self._paths[key]

    def path_length(self, car):
        return self._path(car.route[0], car.route[1], car.lane)[1][-1]

    def seg_length(self, car):
        return self.path_length(car) if car.segment == "box" else self.road_length

    def to_xy(self, car):
        if car.segment == "in":
            return self.inbound_xy(car.route[0], car.s, car.lane)
        if car.segment == "out":
            return self.outbound_xy(car.route[1], car.s, car.lane)
        pts, cum = self._path(car.route[0], car.route[1], car.lane)
        return np.array([np.interp(car.s, cum, pts[:, 0]), np.interp(car.s, cum, pts[:, 1])])


class Spawner:
    #random arrivals per approach; exit drawn from the od table; waits for room at the edge.

    def __init__(self, rates, od=None, rng=None, car_kw=None):
        self.rates = dict(rates)
        self.od = od or DEFAULT_OD
        self.rng = rng or np.random.default_rng()
        self.car_kw = car_kw or DEFAULT_CAR
        self.pending = {e: [] for e in self.rates}
        self.next_uid = 0

    def spawn(self, t, dt, cars, net):
        for entry, rate in self.rates.items():
            queue = self.pending[entry]
            if self.rng.random() < rate * dt:
                exits = list(self.od[entry])
                exit_ = exits[self.rng.choice(len(exits), p=[self.od[entry][x] for x in exits])]
                lanes = allowed_lanes(entry, exit_, net.n_lanes)
                queue.append((exit_, lanes[self.rng.integers(len(lanes))]))
            if not queue:
                continue
            exit_, lane = queue[0]
            behind = [c for c in cars if c.segment == "in" and c.route[0] == entry and c.lane == lane]
            nearest = min(behind, key=lambda c: c.s, default=None)
            if nearest is not None and nearest.s < SPAWN_GAP:
                continue
            v0 = self.car_kw.get("v0", 13.9)
            v = v0 if nearest is None or nearest.s > 50.0 else min(v0, nearest.v)
            car = Car(x=0.0, v=v, lane=lane, **self.car_kw)
            car.route, car.segment, car.s = (entry, exit_), "in", 0.0
            car.released, car.stop_t = False, None
            car.uid, car.born = self.next_uid, t
            self.next_uid += 1
            cars.append(car)
            queue.pop(0)


def _leader(car, cars, net):
    #(gap, leader speed) to the nearest car ahead along this car's route, or None.
    L = net.road_length
    entry, exit_ = car.route
    if car.segment == "in":
        chain = [("in", -car.s), ("box", L - car.s), ("out", L - car.s + net.path_length(car))]
    elif car.segment == "box":
        chain = [("box", -car.s), ("out", net.path_length(car) - car.s)]
    else:
        chain = [("out", -car.s)]

    best = None
    for seg, base in chain:
        for o in cars:
            if o is car or o.segment != seg or o.lane != car.lane:
                continue
            if seg == "in" and o.route[0] != entry:
                continue
            if seg == "box" and (o.route[0] != entry or (car.segment == "box" and o.route != car.route)):
                continue
            if seg == "out" and o.route[1] != exit_:
                continue
            ahead = base + o.s
            if seg == car.segment and ahead <= 0:
                continue
            gap = ahead - o.length
            if best is None or gap < best[0]:
                best = (gap, o.v)
        if best is not None:
            return best
    return None


def allowed_lanes(entry, exit_, n_lanes):
    #left turns only from the left lane (0), right turns only from the right lane.
    turn = turn_of(entry, exit_)
    if turn == "left":
        return [0]
    if turn == "right":
        return [n_lanes - 1]
    return list(range(n_lanes))


def _lane_changes(cars, net, rng, dt):
    #mobil on each straight inbound/outbound road; released and turning inbound cars stay in lane.
    for c in cars:
        if c.segment == "in" and (c.released or turn_of(*c.route) != "straight"):
            c.lc_timer = max(c.lc_timer, dt)
    for seg, side in (("in", 0), ("out", 1)):
        for key in DIRS:
            group = [c for c in cars if c.segment == seg and c.route[side] == key]
            if len(group) < 2:
                continue
            #neighbors() keeps the last car behind that it iterates over, so order rear to front.
            group.sort(key=lambda c: c.s)
            xs = np.array([c.s for c in group])
            vs = np.array([c.v for c in group])
            lanes = [c.lane for c in group]
            with np.errstate(divide="ignore", invalid="ignore"):
                Simulation.mobil_lane_change(Simulation, group, xs, vs, lanes, net.n_lanes, None, rng, dt)


def step_network(cars, dt, controller, t, net, rng=None):
    #one euler step; returns the cars still on the map.
    controller.update(t, dt, cars, net.road_length)

    accels = []
    for car in cars:
        lead = _leader(car, cars, net)
        if car.segment == "in" and not car.released:
            #virtual stopped car just past the line so the idm stop lands on the line.
            line = (net.road_length - car.s + car.s0, 0.0)
            if lead is None or line[0] < lead[0]:
                lead = line
        if lead is None:
            accels.append(car.idm_accel(car.v, 1.0, 0.0, True))
        else:
            accels.append(car.idm_accel(car.v, max(lead[0], 0.1), car.v - lead[1], False))

    alive = []
    for car, a in zip(cars, accels):
        car.v = max(car.v + a * dt, 0.0)
        car.s += car.v * dt
        if car.segment == "in" and not car.released:
            car.s = min(car.s, net.road_length)
        elif car.segment == "in" and car.s >= net.road_length:
            car.s -= net.road_length
            car.segment = "box"
        if car.segment == "box" and car.s >= net.path_length(car):
            car.s -= net.path_length(car)
            car.segment = "out"
        if car.segment == "out" and car.s >= net.road_length:
            continue
        car.x = car.s
        alive.append(car)

    if rng is not None:
        _lane_changes(alive, net, rng, dt)
    return alive


CONTROLLERS = {
    "all_way": lambda: AllWayStop(),
    "two_way": lambda: TwoWayStop(main_axis="EW"),
    "signal": lambda: SignalController(),
}
DEFAULT_RATES = {
    "all_way": {"N": 0.04, "S": 0.04, "E": 0.04, "W": 0.04},
    "two_way": {"N": 0.03, "S": 0.03, "E": 0.12, "W": 0.12},
    "signal": {"N": 0.1, "S": 0.1, "E": 0.1, "W": 0.1},
}


def run_intersection_simulation(mode="all_way", t_total=240.0, dt=0.1, rates=None, od=None,
                                road_length=120.0, seed=0):
    #history keeps one entry per frame since cars spawn and exit.
    rng = np.random.default_rng(seed)
    net = Intersection(road_length=road_length)
    controller = CONTROLLERS[mode]()
    spawner = Spawner(rates or DEFAULT_RATES[mode], od=od, rng=rng)

    cars = []
    frames = []
    n_steps = int(t_total / dt)
    for k in range(n_steps + 1):
        t = k * dt
        if k > 0:
            spawner.spawn(t, dt, cars, net)
            cars = step_network(cars, dt, controller, t, net, rng)
        xy = np.array([net.to_xy(c) for c in cars]).reshape(-1, 2)
        frames.append({
            "t": t,
            "xy": xy,
            "v": np.array([c.v for c in cars]),
            "uid": [c.uid for c in cars],
            "lane": [c.lane for c in cars],
            "box": [(c.route[0], c.route[1], c.lane) for c in cars if c.segment == "box"],
            "at_line": [(c.uid, c.route[0]) for c in cars
                        if c.segment == "in" and net.road_length - c.s <= 1.5 and c.v <= 0.5],
            "phase": {e: controller.phase(t, e) for e in DIRS},
        })

    return {
        "mode": mode,
        "net": net,
        "controller": controller,
        "frames": frames,
        "t": np.array([f["t"] for f in frames]),
    }
