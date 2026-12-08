#ring-road plots that treat the cars as a 1d fluid: density, flow, waves, and stability.
#run: python3 presentation/fluid_plots.py   (figures go to presentation/results/fluid/)
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from Car import Car

OUT = os.path.join(HERE, "results", "fluid")
DT = 0.1
CAR = Car(v0=15.0, length=5.0)
KERNEL = 15.0


def idm(car, v, s, dv, free=False):
    #Car.idm_accel reads car.v; this takes v explicitly so whole arrays of speeds work at once.
    s_star = 0 if free else car.s0 + v * car.T + v * dv / (2 * np.sqrt(car.a * car.b))
    return car.a * (1 - (v / car.v0) ** car.delta - (s_star / s) ** 2)


def ring_run(road_length, n_cars, t_total, noise=0.5, seed=0, car=CAR, kick=None):
    #single-lane ring with no overtaking, so car i's leader is always car i+1.
    #kick = (start, duration, slow_v0) makes car 0 briefly want to drive slower.
    rng = np.random.default_rng(seed)
    slow = Car(v0=kick[2], length=car.length) if kick else None
    spacing = road_length / n_cars
    v_eq = equilibrium_speed(spacing - car.length, car)
    xs = np.arange(n_cars) * spacing + rng.uniform(-noise, noise, n_cars)
    vs = np.full(n_cars, v_eq)
    n_steps = int(t_total / DT)
    x_hist = np.zeros((n_steps + 1, n_cars))
    v_hist = np.zeros((n_steps + 1, n_cars))
    x_hist[0], v_hist[0] = xs, vs
    for k in range(n_steps):
        lead = np.roll(np.arange(n_cars), -1)
        gap = (xs[lead] - xs) % road_length - car.length
        acc = idm(car, vs, np.maximum(gap, 0.1), vs - vs[lead], False)
        if kick and kick[0] <= k * DT < kick[0] + kick[1]:
            acc[0] = idm(slow, vs[0], max(gap[0], 0.1), vs[0] - vs[1], False)
        vs = np.maximum(vs + acc * DT, 0.0)
        xs = xs + vs * DT
        x_hist[k + 1], v_hist[k + 1] = xs, vs
    return np.arange(n_steps + 1) * DT, x_hist, v_hist


def equilibrium_speed(gap, car=CAR):
    #steady speed where idm acceleration is zero for a given bumper gap.
    if gap <= car.s0:
        return 0.0
    lo, hi = 0.0, car.v0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if idm(car, mid, gap, 0.0, False) > 0:
            lo = mid
        else:
            hi = mid
    return lo


def fields(x_hist, v_hist, road_length, n_bins=200, width=KERNEL):
    #smooth density rho (veh/km) and flow q (veh/h) on a grid with a periodic gaussian kernel.
    grid = np.linspace(0, road_length, n_bins, endpoint=False)
    d = (grid[None, None, :] - (x_hist % road_length)[:, :, None] + road_length / 2) % road_length - road_length / 2
    k = np.exp(-0.5 * (d / width) ** 2) / (np.sqrt(2 * np.pi) * width)
    rho = k.sum(axis=1)
    q = (k * v_hist[:, :, None]).sum(axis=1)
    return grid, rho * 1000.0, q * 3600.0, k, d


def stability_margin(gap, car=CAR):
    #wilson string stability, f_v^2/2 - f_v*f_dvlead - f_s >= 0 with dvlead = v_leader - v;
    #idm takes dv = v - v_leader, so f_dvlead = -f_dv and the middle term flips sign.
    v = equilibrium_speed(gap, car)
    h = 1e-4
    f = lambda s, vv, dv: idm(car, vv, s, dv, False)
    f_s = (f(gap + h, v, 0) - f(gap - h, v, 0)) / (2 * h)
    f_v = (f(gap, v + h, 0) - f(gap, v - h, 0)) / (2 * h)
    f_dv = (f(gap, v, h) - f(gap, v, -h)) / (2 * h)
    return f_v ** 2 / 2 + f_v * f_dv - f_s


def fig_spacetime(t, x_hist, v_hist, road_length):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    norm = plt.Normalize(0, CAR.v0)
    segs, speeds = [], []
    for i in range(0, x_hist.shape[1], 2):
        xw = x_hist[:, i] % road_length
        pts = np.column_stack([xw, t])
        keep = np.abs(np.diff(xw)) < road_length / 2
        segs.append(np.stack([pts[:-1], pts[1:]], axis=1)[keep])
        speeds.append(v_hist[:-1, i][keep])
    lc = LineCollection(np.concatenate(segs), cmap="RdYlGn", norm=norm, linewidths=0.6)
    lc.set_array(np.concatenate(speeds))
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, label="speed (m/s)")
    ax.set_xlabel("position on ring (m)")
    ax.set_ylabel("time (s)")
    ax.set_title("car trajectories: cars move right, the red jam drifts left (upstream)")
    ax.set_xlim(0, road_length)
    ax.set_ylim(t[0], t[-1])
    return fig


def fig_fields(t, grid, rho, q, road_length):
    v_field = np.divide(q, rho, out=np.zeros_like(q), where=rho > 1e-6) / 3.6
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, data, label, cmap in ((axes[0], rho, "density (veh/km)", "viridis"),
                                  (axes[1], v_field, "fluid speed q/rho (m/s)", "RdYlGn")):
        im = ax.imshow(data, aspect="auto", origin="lower", cmap=cmap,
                       extent=[0, road_length, t[0], t[-1]], interpolation="nearest")
        fig.colorbar(im, ax=ax, label=label)
        ax.set_xlabel("position on ring (m)")
    axes[0].set_ylabel("time (s)")
    axes[0].set_title("continuum density field rho(x, t)")
    axes[1].set_title("continuum velocity field v(x, t)")
    return fig


def fig_fundamental(samples):
    gaps = np.linspace(CAR.s0 + 0.01, 200.0, 600)
    rho_eq = 1000.0 / (gaps + CAR.length)
    v_eq = np.array([equilibrium_speed(g) for g in gaps])
    q_eq = rho_eq * v_eq * 3.6
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(rho_eq, q_eq, "k-", lw=2, label="equilibrium (idm steady state)")
    for (rho, q, label, color) in samples:
        ax.scatter(rho, q, s=12, alpha=0.15, color=color, label=label, zorder=3)
    i_cap = np.argmax(q_eq)
    ax.axvline(rho_eq[i_cap], color="0.5", ls=":", lw=1)
    ax.annotate(f"capacity {q_eq[i_cap]:.0f} veh/h\nat {rho_eq[i_cap]:.0f} veh/km",
                (rho_eq[i_cap], q_eq[i_cap]), xytext=(12, -40), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.text(8, 200, "free flow\n(waves move\ndownstream)", fontsize=9)
    ax.text(110, 200, "congested\n(waves move\nupstream)", fontsize=9)
    ax.set_xlabel("density rho (veh/km)")
    ax.set_ylabel("flow q = rho v (veh/h)")
    ax.set_title("fundamental diagram: the traffic 'equation of state'")
    ax.set_xlim(0, 1000.0 / (CAR.s0 + CAR.length))
    ax.set_ylim(0, None)
    leg = ax.legend(loc="upper right", markerscale=2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return fig


def fig_wave(t, grid, rho, q, road_length, t_start):
    v_field = np.divide(q, rho, out=np.zeros_like(q), where=rho > 1e-6) / 3.6
    m = t >= t_start
    jam_x = grid[np.argmin(v_field[m], axis=1)]
    jam_unwrapped = np.unwrap(jam_x * 2 * np.pi / road_length) * road_length / (2 * np.pi)
    slope, icpt = np.polyfit(t[m], jam_unwrapped, 1)

    last = np.where(m)[0][-1]
    i_jam = np.argmax(rho[last])
    i_free = np.argmin(rho[last])
    rho_j, q_j = rho[last, i_jam], q[last, i_jam]
    rho_f, q_f = rho[last, i_free], q[last, i_free]
    c_rh = (q_j - q_f) / (rho_j - rho_f) / 3.6

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(t[m], jam_unwrapped, color="tab:red", lw=1.5, label="jam center (slowest point)")
    ax.plot(t[m], slope * t[m] + icpt, "k--", lw=1, label=f"fit: {slope:.2f} m/s")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("jam position, unwrapped (m)")
    ax.set_title("the jam moves backward at a steady speed")
    ax.legend()

    ax = axes[1]
    ax.plot(grid, rho[last], color="tab:blue")
    ax.set_xlabel("position on ring (m)")
    ax.set_ylabel("density (veh/km)", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(grid, q[last], color="tab:orange")
    ax2.set_ylabel("flow (veh/h)", color="tab:orange")
    ax.set_title(f"shock speed (q_jam - q_free)/(rho_jam - rho_free) = {c_rh:.2f} m/s")
    return fig, slope, c_rh


def fig_continuity(t, x_hist, v_hist, road_length, i, t_total, rho_total):
    #d(rho)/dt from finite differences in time vs -d(q)/dx from the kernel derivative.
    grid, rho, _, k, d = fields(x_hist[i - 1:i + 2], v_hist[i - 1:i + 2], road_length)
    drho_dt = (rho[2] - rho[0]) / (2 * DT)
    dk_dx = -d[1] / KERNEL ** 2 * k[1]
    dq_dx = (dk_dx * v_hist[i][:, None]).sum(axis=0) * 1000.0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(grid, drho_dt, label="d(rho)/dt", lw=2)
    ax.plot(grid, -dq_dx, "--", label="-d(q)/dx", lw=1.5)
    ax.set_xlabel("position on ring (m)")
    ax.set_ylabel("veh/km per s")
    ax.set_title(f"continuity at t = {t[i]:.0f} s: the two curves match")
    ax.legend()
    ax = axes[1]
    ax.plot(t_total, rho_total)
    ax.set_ylim(x_hist.shape[1] - 1, x_hist.shape[1] + 1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cars on ring = integral of rho dx")
    ax.set_title("no cars are created or destroyed")
    return fig


def fig_stability(road_length, counts, t_total):
    gaps = np.linspace(3.0, 60.0, 300)
    margin = np.array([stability_margin(g) for g in gaps])
    rho_axis = 1000.0 / (gaps + CAR.length)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    cmap = plt.cm.plasma
    for j, n in enumerate(counts):
        t, _, v_hist = ring_run(road_length, n, t_total, noise=0.5, seed=1)
        rho_n = 1000.0 * n / road_length
        ax.semilogy(t, v_hist.std(axis=1) + 1e-6, color=cmap(j / (len(counts) - 1)),
                    label=f"{rho_n:.0f} veh/km")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("spread of car speeds (m/s)")
    ax.set_title("same tiny bump: decays at some densities, grows into a jam at others")
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1]
    ax.plot(rho_axis, margin, "k-")
    ax.axhline(0, color="0.5", lw=1)
    ax.fill_between(rho_axis, margin, 0, where=margin < 0, color="tab:red", alpha=0.25, label="string unstable")
    ax.fill_between(rho_axis, margin, 0, where=margin >= 0, color="tab:green", alpha=0.25, label="string stable")
    for n in counts:
        ax.axvline(1000.0 * n / road_length, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("density (veh/km)")
    ax.set_ylabel("stability margin (1/s^2)")
    ax.set_title("linear stability of the idm (dotted = runs on the left)")
    ax.legend()
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    road_length, n_cars, t_total = 1000.0, 70, 600.0
    t, x_hist, v_hist = ring_run(road_length, n_cars, t_total, kick=(20.0, 10.0, 1.0))

    figs = {}
    figs["1_spacetime"] = fig_spacetime(t, x_hist, v_hist, road_length)

    step = 5
    grid, rho, q, _, _ = fields(x_hist[::step], v_hist[::step], road_length)
    figs["2_density_velocity_fields"] = fig_fields(t[::step], grid, rho, q, road_length)

    samples = []
    for n, color in ((20, "tab:green"), (40, "tab:red"), (70, "tab:purple")):
        tt, xh, vh = ring_run(road_length, n, 400.0, seed=2)
        late = tt >= 200.0
        width = max(KERNEL, road_length / n)
        _, r, qq, _, _ = fields(xh[late][::20], vh[late][::20], road_length, n_bins=100, width=width)
        samples.append((r.ravel(), qq.ravel(), f"ring with {n} cars ({1000 * n / road_length:.0f} veh/km)", color))
    figs["3_fundamental_diagram"] = fig_fundamental(samples)

    fig, c_fit, c_rh = fig_wave(t[::step], grid, rho, q, road_length, t_start=300.0)
    figs["4_jam_wave_speed"] = fig
    print(f"jam speed: fitted {c_fit:.2f} m/s, rankine-hugoniot {c_rh:.2f} m/s")

    cars_total = rho.sum(axis=1) * (grid[1] - grid[0]) / 1000.0
    figs["5_continuity"] = fig_continuity(t, x_hist, v_hist, road_length, i=2500,
                                          t_total=t[::step], rho_total=cars_total)
    figs["6_stability"] = fig_stability(road_length, [15, 25, 40, 60, 90, 120], 400.0)

    for name, fig in figs.items():
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=110)
        print("saved", os.path.join(OUT, f"{name}.png"))


if __name__ == "__main__":
    main()
