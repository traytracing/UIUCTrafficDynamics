"""The Campustown engine runs on the team's physics. These tests check that claim.

  python3 tests/test_campustown_core.py   (from the campustown/ folder)
"""
import os
import sys

import numpy as np

CAMPUS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CAMPUS)   # team repo root
sys.path.insert(0, CAMPUS)
sys.path.append(ROOT)

from Car import Car  # noqa: E402  team model
import team_core as tc  # noqa: E402


def random_states(n=200_000, seed=1):
    r = np.random.default_rng(seed)
    v = r.uniform(0, 20, n)
    s = r.uniform(0.1, 150, n)
    dv = r.uniform(-15, 15, n)
    v0 = r.uniform(5, 20, n)
    a = r.uniform(0.5, 2.5, n)
    b = r.uniform(1.0, 3.0, n)
    s0 = r.uniform(1.0, 3.0, n)
    T = r.uniform(0.8, 2.0, n)
    return v, s, dv, v0, a, b, s0, T


def test_vectorized_idm_equals_campuscar():
    """idm_vec (used for ~1,000 cars per step) == CampusCar.idm_accel, car by car."""
    v, s, dv, v0, a, b, s0, T = random_states(20_000)
    fast = tc.idm_vec(v, s, dv, v0, a, b, s0, T)
    ref = np.array([tc.CampusCar(v0=v0[i], s0=s0[i], T=T[i], a=a[i], b=b[i]).idm_accel(v[i], s[i], dv[i], False)
                    for i in range(len(v))])
    assert np.max(np.abs(fast - ref)) < 1e-12


def test_campuscar_equals_team_car_where_safeguards_inactive():
    """CampusCar == the team's Car whenever v <= v0, s* >= s0 and the result is above -9 m/s^2."""
    v, s, dv, v0, a, b, s0, T = random_states(200_000)
    team = np.array([Car(v=v[i], v0=v0[i], s0=s0[i], T=T[i], a=a[i], b=b[i]).idm_accel(s[i], dv[i], False)
                     for i in range(len(v))])
    ours = tc.idm_vec(v, s, dv, v0, a, b, s0, T)
    active = (v <= v0) & (v * T + v * dv / (2 * np.sqrt(a * b)) >= 0) & (team >= tc.A_MIN)
    print(f'  safeguards inactive in {active.mean():.0%} of {len(v):,} random states; compared there')
    assert active.sum() > 10_000
    assert np.max(np.abs(team[active] - ours[active])) < 1e-12


def test_free_road_matches_team_car():
    for v in np.linspace(0, 13.9, 15):
        assert abs(tc.CampusCar().idm_accel(v, 1.0, 0.0, True) - Car(v=v).idm_accel(1.0, 0.0, True)) < 1e-12


def test_integrator_is_team_semi_implicit_euler():
    x, v, acc, dt = np.array([0.0, 5.0]), np.array([10.0, 0.2]), np.array([1.0, -5.0]), 0.1
    xn, vn = tc.euler_step(x, v, acc, dt)
    assert np.allclose(vn, [10.1, 0.0]) and np.allclose(xn, [1.01, 5.0])


def test_traffic_lights_reproduce_plan():
    import json
    plans = json.load(open(os.path.join(CAMPUS, "data", "demand.json")))["signal_plans"]["baseline"]
    for p in plans.values():
        lights = tc.make_lights(p)
        starts, t0 = [], 0.0
        for g in p["green"]:
            starts.append(t0)
            t0 += g + p["yellow"] + p["allred"]
        def want(t, k):
            tau = (t + p["offset"]) % p["cycle"]
            g = p["green"][k]
            return "green" if starts[k] <= tau < starts[k] + g else (
                "yellow" if starts[k] + g <= tau < starts[k] + g + p["yellow"] else "red")
        for t in np.arange(0, 600, 0.5):
            for k, light in enumerate(lights):
                if want(t - 0.2, k) != want(t + 0.2, k):
                    continue   # within 0.2 s of a change (float rounding of plan times)
                assert light.phase(t) == want(t, k)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
