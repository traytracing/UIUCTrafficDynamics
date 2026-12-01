#stop signs and lights as virtual stop-lines for idm (lane_id hooks for multilane later).
"""
control api for campustown later:
  road_id  — segment name, e.g. "green_st_eb"
  lane_id  — None = all lanes until multilane lands
  x_stop   — position along that segment (m)
"""

import numpy as np

STOPPED_V = 0.5
STOP_HOLD = 1.0
CLEAR_GAP = 15.0


def fwd_dist(x_from, x_to, road_length):
    #forward distance along a loop of length road_length.
    return (x_to - x_from) % road_length


class TrafficLight:
    #timed green/yellow/red stop-line; only red (and yellow) block.

    def __init__(
        self,
        x_stop,
        green=30.0,
        yellow=3.0,
        red=30.0,
        offset=0.0,
        road_id=None,
        lane_id=None,
        block_yellow=True,
    ):
        self.x_stop = float(x_stop)
        self.green = float(green)
        self.yellow = float(yellow)
        self.red = float(red)
        self.offset = float(offset)
        self.road_id = road_id
        self.lane_id = lane_id
        self.block_yellow = block_yellow
        self.cycle = self.green + self.yellow + self.red

    def phase(self, t):
        u = (t + self.offset) % self.cycle
        if u < self.green:
            return "green"
        if u < self.green + self.yellow:
            return "yellow"
        return "red"

    def is_blocking(self, t):
        p = self.phase(t)
        if p == "red":
            return True
        if p == "yellow" and self.block_yellow:
            return True
        return False

    def applies_to_lane(self, lane_id):
        #none means every lane until friend adds multilane.
        return self.lane_id is None or self.lane_id == lane_id

    def blocking_gap(self, t, car_x, road_length, lane_id=None):
        #gap to this light ahead on the loop, or none if not blocking.
        if not self.applies_to_lane(lane_id):
            return None
        if not self.is_blocking(t):
            return None
        gap = fwd_dist(car_x, self.x_stop, road_length)
        #treat nearly-full-lap as just-passed so the car can clear the line.
        if gap > road_length * 0.5:
            return None
        return max(gap, 0.1)


class StopSign:
    #per-car stop then short hold then clear; re-arms each lap on a loop.

    def __init__(self, x_stop, road_id=None, lane_id=None, hold=STOP_HOLD):
        self.x_stop = float(x_stop)
        self.road_id = road_id
        self.lane_id = lane_id
        self.hold = float(hold)
        #car id -> approach/stopped/cleared state
        self._cars = {}

    def applies_to_lane(self, lane_id):
        return self.lane_id is None or self.lane_id == lane_id

    def _key(self, car):
        return id(car)

    def update_car(self, car, dt, gap_ahead, road_length):
        #advance this car's approach/stopped/cleared state on a loop.
        if not self.applies_to_lane(getattr(car, "lane", None)):
            return
        key = self._key(car)
        gap = fwd_dist(car.x, self.x_stop, road_length)
        st = self._cars.get(key)
        if st is None:
            self._cars[key] = {"state": "approach", "hold_left": self.hold}
            st = self._cars[key]

        if st["state"] == "cleared":
            #re-arm once the sign is ahead again next lap.
            if 2.0 < gap < road_length * 0.5:
                st["state"] = "approach"
                st["hold_left"] = self.hold
            return

        if st["state"] == "approach":
            if gap <= 2.0 and car.v <= STOPPED_V:
                st["state"] = "stopped"
                st["hold_left"] = self.hold
            return

        if st["state"] == "stopped":
            st["hold_left"] -= dt
            if st["hold_left"] <= 0.0 and gap_ahead >= CLEAR_GAP:
                st["state"] = "cleared"

    def blocking_gap(self, t, car, road_length, lane_id=None):
        if not self.applies_to_lane(lane_id if lane_id is not None else getattr(car, "lane", None)):
            return None
        key = self._key(car)
        st = self._cars.get(key)
        if st is not None and st["state"] == "cleared":
            return None
        gap = fwd_dist(car.x, self.x_stop, road_length)
        if gap > road_length * 0.5:
            return None
        return max(gap, 0.1)


def real_leader_gap(i, xs, vs, cars, road_length):
    #nearest car ahead on the loop (works every lap).
    n = len(cars)
    best = None
    for j in range(n):
        if j == i:
            continue
        gap = fwd_dist(xs[i], xs[j], road_length) - cars[j].length
        if gap <= 0:
            gap = 0.1
        #ignore the car almost a full lap ahead (that is behind us).
        if gap > road_length * 0.5:
            continue
        if best is None or gap < best[0]:
            best = (gap, vs[i] - vs[j], False)
    return best


def effective_leader(i, cars, xs, vs, controls, t, road_length):
    #pick nearer of real leader and any blocking control stop-line.
    car = cars[i]
    lane_id = getattr(car, "lane", None)
    best = real_leader_gap(i, xs, vs, cars, road_length)

    for ctrl in controls:
        if isinstance(ctrl, TrafficLight):
            gap = ctrl.blocking_gap(t, xs[i], road_length, lane_id)
        elif isinstance(ctrl, StopSign):
            gap = ctrl.blocking_gap(t, car, road_length, lane_id)
        else:
            gap = None
        if gap is None:
            continue
        cand = (gap, vs[i], False)
        if best is None or cand[0] < best[0]:
            best = cand

    if best is None:
        return 1.0, 0.0, True
    return best


def step_with_controls(cars, xs, vs, dt, controls, t, road_length):
    #euler step on a loop using car.idm_accel; wraps x each step.
    n = len(cars)
    xs = np.asarray(xs, dtype=float) % road_length
    for i, car in enumerate(cars):
        car.x = xs[i]
        car.v = vs[i]

    #update stop-sign state using gap to the real leader ahead.
    for ctrl in controls:
        if not isinstance(ctrl, StopSign):
            continue
        for i, car in enumerate(cars):
            lead = real_leader_gap(i, xs, vs, cars, road_length)
            gap_ahead = lead[0] if lead is not None else road_length
            ctrl.update_car(car, dt, gap_ahead, road_length)

    dvdt = np.zeros(n)
    for i, car in enumerate(cars):
        s, del_v, free = effective_leader(i, cars, xs, vs, controls, t, road_length)
        dvdt[i] = car.idm_accel(vs[i], s, del_v, free)

    vs_new = np.maximum(vs + dvdt * dt, 0.0)
    xs_new = (xs + vs_new * dt) % road_length
    for i, car in enumerate(cars):
        car.x = xs_new[i]
        car.v = vs_new[i]
    return xs_new, vs_new


#four-way intersection right-of-way. approaches are "N", "E", "S", "W" (where the car comes from);
#a movement is (entry, exit, lane). cars need .route, .lane, .segment, .s, .v, .released, .stop_t.
CW = ["N", "E", "S", "W"]
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
STOP_ZONE = 1.5
DECIDE_DIST = 40.0


def turn_of(entry, exit_):
    #straight, left, or right for a car entering from entry and leaving toward exit_.
    if exit_ == OPPOSITE[entry]:
        return "straight"
    i = CW.index(entry)
    return "right" if exit_ == CW[(i - 1) % 4] else "left"


def movement(car):
    return (car.route[0], car.route[1], car.lane)


def conflicts(m1, m2):
    #true if two movements can't be inside the box at the same time.
    e1, x1, l1 = m1
    e2, x2, l2 = m2
    if e1 == e2:
        #same approach: lefts only from the left lane and rights only from the right lane, so
        #paths never cross; same lane just follows.
        return False
    if e1 == OPPOSITE[e2]:
        return turn_of(e1, x1) == "left" or turn_of(e2, x2) == "left"
    return True


def box_free(car, active):
    #box lock: no conflicting car is released and not yet out of the box.
    m = movement(car)
    return not any(o is not car and conflicts(m, movement(o)) for o in active)


def front_cars(cars):
    #nearest unreleased inbound car in each (approach, lane).
    fronts = {}
    for c in cars:
        if c.segment != "in" or c.released:
            continue
        key = (c.route[0], c.lane)
        if key not in fronts or c.s > fronts[key].s:
            fronts[key] = c
    return list(fronts.values())


class _IntersectionController:
    #shared release bookkeeping; subclasses decide who goes in _decide.

    def __init__(self, hold=STOP_HOLD):
        self.hold = float(hold)
        self.release_log = []

    def phase(self, t, entry):
        return None

    def stops(self, entry):
        #approaches that get a stop sign marker in the animation.
        return False

    def update(self, t, dt, cars, road_length):
        active = [c for c in cars if c.released and c.segment in ("in", "box")]
        self._decide(t, cars, front_cars(cars), active, road_length)

    def _release(self, car, t, active):
        car.released = True
        active.append(car)
        self.release_log.append((t, car.uid, car.stop_t, car.route[0]))

    def _mark_stopped(self, car, t, road_length):
        if car.stop_t is None and road_length - car.s <= STOP_ZONE and car.v <= STOPPED_V:
            car.stop_t = t

    def _done_holding(self, car, t):
        return car.stop_t is not None and t - car.stop_t >= self.hold


class AllWayStop(_IntersectionController):
    #every car stops; one queue in arrival order across all approaches.

    def stops(self, entry):
        return True

    def _decide(self, t, cars, fronts, active, road_length):
        for c in fronts:
            self._mark_stopped(c, t, road_length)
        queue = sorted((c for c in fronts if c.stop_t is not None), key=lambda c: c.stop_t)
        if queue and self._done_holding(queue[0], t) and box_free(queue[0], active):
            self._release(queue[0], t, active)


class TwoWayStop(_IntersectionController):
    #main road never stops; side road stops and waits for a gap in main-road traffic.

    def __init__(self, main_axis="EW", hold=STOP_HOLD, gap_time=6.0):
        super().__init__(hold)
        self.main = set(main_axis)
        self.gap_time = float(gap_time)

    def stops(self, entry):
        return entry not in self.main

    def _main_coming(self, cars, road_length):
        for c in cars:
            if c.segment == "in" and c.route[0] in self.main:
                if (road_length - c.s) / max(c.v, 0.1) < self.gap_time:
                    return True
        return False

    def _decide(self, t, cars, fronts, active, road_length):
        for c in fronts:
            if c.route[0] in self.main and road_length - c.s <= DECIDE_DIST and box_free(c, active):
                self._release(c, t, active)
        for c in fronts:
            if c.route[0] in self.main:
                continue
            self._mark_stopped(c, t, road_length)
            if (self._done_holding(c, t) and box_free(c, active)
                    and not self._main_coming(cars, road_length)):
                self._release(c, t, active)


class SignalController(_IntersectionController):
    #north-south and east-west lights with opposite phases (east-west red covers ns green+yellow).

    def __init__(self, green=20.0, yellow=3.0, offset=0.0):
        super().__init__()
        red = green + yellow
        self.ns = TrafficLight(0.0, green, yellow, red, offset)
        self.ew = TrafficLight(0.0, green, yellow, red, offset + green + yellow)

    def phase(self, t, entry):
        return (self.ns if entry in "NS" else self.ew).phase(t)

    def _decide(self, t, cars, fronts, active, road_length):
        for c in fronts:
            if (self.phase(t, c.route[0]) == "green" and road_length - c.s <= DECIDE_DIST
                    and box_free(c, active)):
                self._release(c, t, active)
