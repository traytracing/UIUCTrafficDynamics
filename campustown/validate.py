"""Compare simulated peak-hour flows with the real counts (GEH statistic).

GEH = sqrt(2 (m - c)^2 / (m + c)), the standard traffic-model calibration metric;
guidelines ask for GEH < 5 on ~85% of counts.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Sim, T_WARM, T_TOTAL

ROOT = os.path.dirname(os.path.abspath(__file__))   # the campustown/ folder


def compare(sim):
    dem = sim.dem
    hrs = (T_TOTAL - T_WARM) / 3600.0
    mv = dem["counts"]["movements"]
    lk = dem["counts"]["links"]
    m_obs = np.array([m["count"] for m in mv]); m_sim = np.array([sim.mv_count.get((m["in"], m["out"]), 0) / hrs for m in mv])
    l_obs = np.array([c["count"] for c in lk]); l_sim = np.array([sim.link_count[c["link"]] / hrs for c in lk])
    geh = lambda a, b: np.sqrt(2 * (a - b) ** 2 / np.maximum(a + b, 1e-9))
    r2 = lambda o, m: 1 - np.sum((m - o) ** 2) / np.sum((o - o.mean()) ** 2)
    return {
        "turning_GEH_lt5": float(np.mean(geh(m_sim, m_obs) < 5)), "turning_R2": float(r2(m_obs, m_sim)),
        "turning_ratio_sim_obs": float(m_sim.sum() / m_obs.sum()),
        "link_GEH_lt5": float(np.mean(geh(l_sim, l_obs) < 5)), "link_R2": float(r2(l_obs, l_sim)),
        "link_ratio_sim_obs": float(l_sim.sum() / l_obs.sum()),
    }, (m_obs, m_sim, l_obs, l_sim)


if __name__ == "__main__":
    s = Sim("baseline", seed=0, record=False).run(T_TOTAL, verbose=False)
    st, _ = compare(s)
    print(json.dumps({k: round(v, 3) for k, v in st.items()}, indent=1))
    print("teleports", getattr(s, "teleports", 0), "active at end", int(s.alive.sum()))
