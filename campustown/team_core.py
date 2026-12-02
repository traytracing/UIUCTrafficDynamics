"""Bridge between the team's traffic model (repo root) and the Campustown network engine.

The Campustown engine runs on the team's foundation:

  * Car.Car            the Intelligent Driver Model (IDM) and its parameters
  * Car.Simulation     MOBIL lane changing (mobil_lane_change)
  * controls           TrafficLight timing, stop-sign constants (STOPPED_V, STOP_HOLD),
                       TwoWayStop gap acceptance (gap_time)
  * network.DEFAULT_CAR the team's default car parameters

Scaling to ~1,000 vehicles needs a vectorized IDM. `idm_vec` computes exactly the same
equation as `CampusCar.idm_accel`; tests/test_campustown_core.py checks they agree to
machine precision, and that CampusCar equals the team's Car wherever the safeguards
below are inactive.

CampusCar = team Car + three standard safeguards needed on a real street network:
  1. s* = s0 + max(0, vT + v dv / 2 sqrt(ab))   (Treiber & Kesting 2013): without the max,
     a much faster leader makes s* negative, which the squared term turns into braking.
  2. Above the desired speed (v > v0, e.g. when v0 drops on the approach to a turn) the
     free-road term uses -b (1 - (v0/v)^(a delta / b)) instead of a (1 - (v/v0)^delta),
     which would otherwise demand unphysically hard braking.
  3. Acceleration is clipped at -9 m/s^2 (tyre-road friction limit).
"""
import importlib.util
import os
import sys

import numpy as np

TEAM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TEAM_ROOT not in sys.path:
    sys.path.append(TEAM_ROOT)

from Car import Car, Simulation  # noqa: E402  (team code)
from controls import TrafficLight, TwoWayStop, STOPPED_V, STOP_HOLD  # noqa: E402  (team code)

# the team's network.py shares its name with campustown/network.py, so load it by path
_spec = importlib.util.spec_from_file_location("team_network", os.path.join(TEAM_ROOT, "network.py"))
team_network = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(team_network)

TEAM_CAR = dict(team_network.DEFAULT_CAR)          # v0=13.9, a=1.5, b=2.0, s0=2.0, T=1.2, length=4.5
TEAM_DELTA = Car().delta                            # 4
TWO_WAY_GAP_TIME = TwoWayStop().gap_time            # 6.0 s
A_MIN = -9.0


class CampusCar(Car):
    """Team Car with the three safeguards described in the module docstring."""

    def idm_accel(self, v, s, del_v, free):
        if free:
            s_star = 0.0
        else:
            s_star = self.s0 + max(0.0, v * self.T + (v * del_v) / (2 * np.sqrt(self.a * self.b)))
        z = v / self.v0
        if z <= 1:
            a_free = self.a * (1 - z ** self.delta)
        else:
            a_free = -self.b * (1 - (1 / z) ** (self.a * self.delta / self.b))
        return max(a_free - self.a * (s_star / s) ** 2, A_MIN)


def idm_vec(v, s, dv, v0, a, b, s0, T, delta=TEAM_DELTA):
    """Vectorized CampusCar.idm_accel (interacting case) for arrays of vehicles."""
    v0 = np.maximum(v0, 0.1)
    s = np.maximum(s, 0.05)
    s_star = s0 + np.maximum(0.0, v * T + v * dv / (2 * np.sqrt(a * b)))
    z = v / v0
    a_free = np.where(z <= 1, a * (1 - z ** delta), -b * (1 - (1 / np.maximum(z, 1e-12)) ** (a * delta / b)))
    return np.maximum(a_free - a * (s_star / s) ** 2, A_MIN)


def euler_step(x, v, acc, dt):
    """The team's integrator (controls.step_with_controls / network.step_network):
    semi-implicit Euler, v <- max(v + a dt, 0), then x <- x + v_new dt."""
    v_new = np.maximum(v + acc * dt, 0.0)
    return x + v_new * dt, v_new


def make_lights(plan):
    """One team TrafficLight per signal phase, reproducing a Webster plan
    (cycle, greens, yellow, all-red, offset). Phase k is green from starts[k] in the cycle."""
    lights, t0 = [], 0.0
    C = plan["cycle"]
    for g in plan["green"]:
        red = C - g - plan["yellow"]
        # TrafficLight is green while (t + offset) % cycle < green; shift so green begins at t0
        lights.append(TrafficLight(0.0, green=g, yellow=plan["yellow"], red=red,
                                   offset=plan["offset"] - t0))
        t0 += g + plan["yellow"] + plan["allred"]
    return lights


PHASE_CODE = {"green": 1, "yellow": 2, "red": 3}
