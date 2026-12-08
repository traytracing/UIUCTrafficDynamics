#why did the chicken cross the road? to start a phantom traffic jam on the ring.
#run: python3.10 presentation/chicken_jam.py   (gif + wave plots go to presentation/results/chicken/)
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

from fluid_plots import CAR, DT, KERNEL, equilibrium_speed, fields, stability_margin

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "chicken")
ROAD = 400.0
N_JAM = 22
N_CALM = 12
T_TOTAL = 150.0
B_MAX = 8.0
FPS = 15
DPI = 80
#red = stopped, blue = fast, with no pale middle so lines show on white
SPEED_CMAP = plt.cm.turbo_r

RADIUS = ROAD / (2 * np.pi)
ROAD_HALF = 4.0
#chicken walks from the outside grass to the road center, pecks, then walks to the infield
CH_START, CH_MID, CH_PAUSE, CH_END = 6.0, 14.0, 4.0, 26.0
CH_REACH = 22.0
CH_SCALE = 1.7
#playback speed per stretch of sim time, slow while the chicken is out
PLAYBACK = [(0.0, CH_START, 2.0), (CH_START, CH_END + 2.0, 1.5), (CH_END + 2.0, T_TOTAL, 8.0)]


def chicken_r(t):
    #radial position of the chicken's feet; the road is the band radius +- road_half.
    return np.interp(t, [CH_START, CH_MID, CH_MID + CH_PAUSE, CH_END],
                     [RADIUS + CH_REACH, RADIUS, RADIUS, RADIUS - CH_REACH])


def chicken_on_road(t):
    return abs(chicken_r(t) - RADIUS) < ROAD_HALF


def block_window():
    ts = np.arange(0.0, T_TOTAL, DT)
    on = ts[[chicken_on_road(t) for t in ts]]
    return on[0], on[-1]


def ring_chicken(n_cars, road=ROAD, t_total=T_TOTAL):
    #steady ring flow, then the chicken acts as a stopped obstacle while it is on the road.
    spacing = road / n_cars
    gap0 = spacing - CAR.length
    v_eq = equilibrium_speed(gap0)
    t_on, t_off = block_window()
    #put the chicken in the middle of a gap so the first driver can stop in time
    x_c = (v_eq * t_on + gap0 / 2) % road

    xs = np.arange(n_cars) * spacing
    vs = np.full(n_cars, v_eq)
    lead = np.roll(np.arange(n_cars), -1)
    n_steps = int(round(t_total / DT))
    x_hist = np.zeros((n_steps + 1, n_cars))
    v_hist = np.zeros((n_steps + 1, n_cars))
    x_hist[0], v_hist[0] = xs, vs
    for k in range(n_steps):
        t = k * DT
        gap = (xs[lead] - xs) % road - CAR.length
        acc = CAR.idm_accel(vs, np.maximum(gap, 0.1), vs - vs[lead], False)
        if chicken_on_road(t):
            g = (x_c - xs) % road
            sees = (g < gap) & (g < road / 2)
            acc_c = CAR.idm_accel(vs, np.maximum(g - 0.5, 0.1), vs, False)
            acc = np.where(sees, np.minimum(acc, acc_c), acc)
        #real brakes top out around 8 m/s^2
        acc = np.maximum(acc, -B_MAX)
        vs = np.maximum(vs + acc * DT, 0.0)
        xs = xs + vs * DT
        x_hist[k + 1], v_hist[k + 1] = xs, vs
    return {
        "t": np.arange(n_steps + 1) * DT, "x": x_hist, "v": v_hist, "road": road,
        "x_c": x_c, "v_eq": v_eq, "rho0": 1000.0 * n_cars / road, "block": (t_on, t_off),
    }


def rel_x(x, run):
    #position measured from the chicken's crossing point, in (-road/2, road/2].
    road = run["road"]
    return (x - run["x_c"] + road / 2) % road - road / 2


def trajectory_segments(run, every=1):
    #one short segment per car per step, skipping the jump where a car wraps around.
    t, road = run["t"], run["road"]
    xr = rel_x(run["x"], run)
    segs, speeds, times = [], [], []
    for i in range(0, xr.shape[1], every):
        pts = np.column_stack([xr[:, i], t])
        keep = np.abs(np.diff(xr[:, i])) < road / 2
        segs.append(np.stack([pts[:-1], pts[1:]], axis=1)[keep])
        speeds.append(run["v"][:-1, i][keep])
        times.append(t[1:][keep])
    return np.concatenate(segs), np.concatenate(speeds), np.concatenate(times)


def draw_chicken(ax, k=CH_SCALE, z=10):
    #cartoon chicken built from patches (k scales it); returns a function that moves it.
    body = Ellipse((0, 0), 6.0 * k, 4.6 * k, fc="white", ec="k", lw=1.2, zorder=z)
    tail = Polygon(k * np.array([[-2.6, 0.6], [-4.4, 2.6], [-3.6, -0.4]]), closed=True,
                   fc="white", ec="k", lw=1.2, zorder=z - 0.1)
    wing = Ellipse((0, 0), 3.2 * k, 2.0 * k, angle=-15, fc="#eeeeee", ec="k", lw=0.8, zorder=z + 0.1)
    head = Circle((0, 0), 1.6 * k, fc="white", ec="k", lw=1.2, zorder=z + 0.2)
    comb = Polygon(k * np.array([[-0.9, 1.2], [-0.5, 2.3], [0.0, 1.5], [0.4, 2.4], [0.9, 1.3]]), closed=True,
                   fc="#d62728", ec="k", lw=0.8, zorder=z + 0.1)
    beak = Polygon(k * np.array([[1.4, 0.3], [2.7, -0.1], [1.4, -0.5]]), closed=True,
                   fc="#ff9f1c", ec="k", lw=0.8, zorder=z + 0.3)
    wattle = Ellipse((0, 0), 0.7 * k, 1.1 * k, fc="#d62728", ec="k", lw=0.6, zorder=z + 0.25)
    eye = Circle((0, 0), 0.3 * k, fc="k", zorder=z + 0.4)
    leg_l, = ax.plot([], [], color="#ff9f1c", lw=2.5, zorder=z - 0.2, solid_capstyle="round")
    leg_r, = ax.plot([], [], color="#ff9f1c", lw=2.5, zorder=z - 0.2, solid_capstyle="round")
    for p in (tail, body, wing, head, comb, beak, wattle, eye):
        ax.add_patch(p)
    tail_xy, comb_xy, beak_xy = tail.get_xy().copy(), comb.get_xy().copy(), beak.get_xy().copy()

    def move(cx, cy, head_dy=0.0, stride=0.0):
        #(cx, cy) is the point between the feet.
        by = cy + 4.6 * k
        body.set_center((cx, by))
        wing.set_center((cx - 0.4 * k, by - 0.2 * k))
        tail.set_xy(tail_xy + [cx, by])
        hx, hy = cx + 2.4 * k, by + (2.6 + head_dy) * k
        head.set_center((hx, hy))
        comb.set_xy(comb_xy + [hx, hy])
        beak.set_xy(beak_xy + [hx, hy])
        wattle.set_center((hx + 1.3 * k, hy - 1.0 * k))
        eye.set_center((hx + 0.5 * k, hy + 0.3 * k))
        leg_l.set_data([cx - 0.8 * k, cx + (stride - 0.8) * k], [by - 2.1 * k, cy])
        leg_r.set_data([cx + 0.8 * k, cx + (0.8 - stride) * k], [by - 2.1 * k, cy])

    return move


def frame_times():
    out = []
    for t0, t1, speed in PLAYBACK:
        out += [(t, speed) for t in np.arange(t0, t1, speed / FPS)]
    return out


def caption(t, t_on, t_off):
    if t < t_on:
        return "steady flow: every car drives the same speed"
    if t < t_off + 2.0:
        return "a chicken steps onto the road, so one driver brakes hard"
    if t < 50.0:
        return "the chicken is gone, but the braking keeps spreading backward car by car"
    return "phantom jam: a stop-and-go wave that drifts backward with no cause left on the road"


def ring_theta(x, run):
    #cars drive clockwise, so at the top they move left to right like the space-time plot.
    return np.pi / 2 - 2 * np.pi * (x - run["x_c"]) / run["road"]


def ring_view(ax, run, norm, joke=True, car_size=90):
    #draws grass, road, cars, and chicken; returns a function that redraws them at time tt.
    half = RADIUS + 26
    #extra headroom on top for the chicken
    y_lo, y_hi = -RADIUS - 12, RADIUS + 40
    ax.set_xlim(-half, half)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-half, y_lo), 2 * half, y_hi - y_lo, fc="#a8d08d", zorder=0))
    ax.add_patch(Circle((0, 0), RADIUS + ROAD_HALF, fc="#5b5b5b", zorder=1))
    ax.add_patch(Circle((0, 0), RADIUS - ROAD_HALF, fc="#a8d08d", zorder=2))
    if joke:
        ax.text(0, -16, "why did the chicken\ncross the road?", ha="center", va="center", fontsize=13,
                color="#3d5a2a", style="italic", zorder=3)
    scat = ax.scatter([], [], s=car_size, c=[], cmap=SPEED_CMAP, norm=norm, edgecolors="k",
                      linewidths=0.6, zorder=5)
    move_chicken = draw_chicken(ax)
    x_hist, v_hist = run["x"], run["v"]

    def update(tt):
        k = min(int(round(tt / DT)), len(run["t"]) - 1)
        th = ring_theta(x_hist[k], run)
        scat.set_offsets(np.column_stack([RADIUS * np.cos(th), RADIUS * np.sin(th)]))
        scat.set_array(v_hist[k])
        walking = CH_START < tt < CH_MID or CH_MID + CH_PAUSE < tt < CH_END
        pecking = CH_MID <= tt <= CH_MID + CH_PAUSE
        stride = 0.9 * np.sin(2 * np.pi * 2.0 * tt) if walking else 0.0
        head_dy = -1.8 * abs(np.sin(2 * np.pi * 1.2 * tt)) if pecking else 0.0
        move_chicken(0.0, chicken_r(tt), head_dy, stride)

    return update, half, y_hi


def make_gif(run, path):
    t, road = run["t"], run["road"]
    t_on, t_off = run["block"]
    norm = plt.Normalize(0, float(run["v"].max()))
    cmap = SPEED_CMAP

    fig = plt.figure(figsize=(12, 5.8))
    ax = fig.add_axes([0.02, 0.1, 0.44, 0.84])
    ax_st = fig.add_axes([0.53, 0.16, 0.36, 0.74])
    cax = fig.add_axes([0.91, 0.16, 0.015, 0.74])

    update_ring, half, y_hi = ring_view(ax, run, norm)
    clock = ax.text(-half + 4, y_hi - 4, "", fontsize=11, va="top", zorder=12)
    speed_txt = ax.text(half - 4, y_hi - 4, "", fontsize=11, va="top", ha="right", zorder=12)

    #space-time panel fills in as time passes
    segs, speeds, seg_t = trajectory_segments(run)
    lc = LineCollection([], cmap=cmap, norm=norm, linewidths=0.9)
    ax_st.add_collection(lc)
    bar, = ax_st.plot([], [], color="#ff9f1c", lw=5, solid_capstyle="butt", zorder=4,
                      label="chicken on the road")
    now = ax_st.axhline(0, color="k", lw=0.8, alpha=0.6)
    ax_st.set_xlim(-road / 2, road / 2)
    ax_st.set_ylim(0, t[-1])
    ax_st.set_xlabel("position on ring, measured from the chicken (m)")
    ax_st.set_ylabel("time (s)")
    ax_st.set_title("space-time: each line is one car (driving right)")
    ax_st.legend(loc="upper right", fontsize=9)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, label="speed (m/s)")
    cap = fig.text(0.5, 0.03, "", ha="center", fontsize=13)

    frames = frame_times()

    def update(fi):
        tt, speed = frames[fi]
        update_ring(tt)
        shown = seg_t <= tt
        lc.set_segments(segs[shown])
        lc.set_array(speeds[shown])
        if tt >= t_on:
            bar.set_data([0, 0], [t_on, min(tt, t_off)])
        now.set_ydata([tt, tt])
        clock.set_text(f"t = {tt:5.1f} s")
        speed_txt.set_text(f"playback {speed:g}x")
        cap.set_text(caption(tt, t_on, t_off))
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=DPI)
    plt.close(fig)


def arc_arrow(ax, a0, a1, color, label, r=RADIUS - 11, label_r=RADIUS - 30, fontsize=9):
    #curved arrow inside the ring from angle a0 to a1 (radians), with a label in the infield.
    a = np.linspace(a0, a1, 40)
    ax.plot(r * np.cos(a[:-3]), r * np.sin(a[:-3]), color=color, lw=3, zorder=6, solid_capstyle="round")
    ax.annotate("", xy=(r * np.cos(a[-1]), r * np.sin(a[-1])), xytext=(r * np.cos(a[-4]), r * np.sin(a[-4])),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3, mutation_scale=22), zorder=6)
    mid = 0.5 * (a0 + a1)
    ax.text(label_r * np.cos(mid), label_r * np.sin(mid), label, ha="center", va="center", fontsize=fontsize,
            color=color, fontweight="bold", zorder=7)


def slide_moments(run, slope, icpt):
    #(time, header, equations, note, arrow drawer) for the three slide panels.
    w = wave_numbers(run)
    t_late = 60.0
    jam_theta = ring_theta(slope * t_late + icpt, run)
    return [
        (10.0, "1  Steady flow",
         [r"$\dot v=0\ \Rightarrow\ s_e=\dfrac{s_0+v_eT}{\sqrt{1-(v_e/v_0)^{\delta}}}$",
          r"$\rho_0=\dfrac{1}{s_e+\ell}=%.0f\ \mathrm{veh/km}$" % w["rho0"],
          r"$q_0=\rho_0\,V_e(\rho_0)=%.0f\ \mathrm{veh/h}$" % w["q0"]],
         f"every gap {w['s_e']:.1f} m, every car {w['v_e']:.1f} m/s",
         lambda ax: arc_arrow(ax, np.radians(35), np.radians(-35), "#1f4e9c", "traffic")),
        (17.0, "2  A wave starts",
         [r"$\partial_t\rho+\partial_x q=0$",
          r"$c=Q'(\rho)=V_e+\rho\,V_e'(\rho)$",
          r"$c(\rho_0)=%.2f\ \mathrm{m/s}$" % w["c_lin"]],
         "waves are slower than cars, backward when dense",
         lambda ax: arc_arrow(ax, np.radians(100), np.radians(160), "#a50f15", "braking\nspreads back",
                              label_r=RADIUS - 40)),
        (t_late, "3  The jam stays",
         [r"$\frac{1}{2}f_v^2+f_v f_{\Delta v}-f_s=%.3f<0$" % w["margin"],
          r"$\rho_0=%.0f\ >\ \rho_c=%.0f\ \mathrm{veh/km}$" % (w["rho0"], w["rho_crit"]),
          r"$c_s=\dfrac{q_{\mathrm{out}}-q_{\mathrm{jam}}}{\rho_{\mathrm{out}}-\rho_{\mathrm{jam}}}=%.2f\ \mathrm{m/s}$"
          % w["c_rh"]],
         f"measured in the space-time plot: {slope:.2f} m/s",
         lambda ax: arc_arrow(ax, jam_theta + 0.15, jam_theta + 0.95, "#a50f15", "jam drifts\nbackward")),
    ]


def make_slide(run, path, slope, icpt):
    #slide for after the gif: three moments of the run, each with the equations behind it.
    norm = plt.Normalize(0, float(run["v"].max()))
    fig = plt.figure(figsize=(13.333, 7.5))
    fig.text(0.04, 0.93, "What just happened, in equations", fontsize=30, fontweight="bold", va="center")
    fig.text(0.04, 0.868, f"{N_JAM} cars on a {ROAD:.0f} m ring, one chicken on the road for "
             f"{run['block'][1] - run['block'][0]:.0f} s", fontsize=16, color="0.35", va="center")
    cax = fig.add_axes([0.80, 0.915, 0.14, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SPEED_CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([])
    cb.outline.set_visible(False)
    fig.text(0.80, 0.955, "car speed", fontsize=12, color="0.35")
    fig.text(0.80, 0.895, "stopped", fontsize=11, va="top")
    fig.text(0.94, 0.895, "fast", fontsize=11, va="top", ha="right")

    pw, lefts = 0.29, [0.04, 0.355, 0.67]
    for (tt, head, eqs, note, mark), x0 in zip(slide_moments(run, slope, icpt), lefts):
        ax = fig.add_axes([x0, 0.5, pw, 0.34])
        update, _, _ = ring_view(ax, run, norm, joke=False, car_size=40)
        update(tt)
        mark(ax)
        fig.text(x0 + 0.005, 0.462, head, fontsize=16, fontweight="bold", va="center")
        fig.add_artist(FancyBboxPatch((x0, 0.15), pw, 0.28, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc="#f2f3f5", ec="none"))
        for j, eq in enumerate(eqs):
            fig.text(x0 + 0.015, 0.385 - 0.075 * j, eq, fontsize=15, va="center")
        fig.text(x0 + 0.015, 0.168, note, fontsize=11, color="0.4", va="center", style="italic")
    for x0 in lefts[:2]:
        fig.text(x0 + pw + 0.0125, 0.67, "\u2192", fontsize=30, color="0.55", ha="center", va="center")

    fig.add_artist(Rectangle((0.04, 0.03), 0.92, 0.09, transform=fig.transFigure, fc="#fff3d6", ec="none"))
    fig.add_artist(Rectangle((0.04, 0.03), 0.006, 0.09, transform=fig.transFigure, fc="#ff9f1c", ec="none"))
    fig.text(0.5, 0.075, "Above the critical density the dent grows instead of healing: "
             f"a phantom jam drifting back at {abs(slope):.1f} m/s.", fontsize=15, ha="center", va="center")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def jam_track(run, t_start=40.0, step=5):
    #jam center = slowest point of the smoothed velocity field, unwrapped and fit with a line.
    road = run["road"]
    t = run["t"][::step]
    grid, rho, q, _, _ = fields(run["x"][::step], run["v"][::step], road, n_bins=200, width=KERNEL)
    v_field = np.divide(q, rho, out=np.zeros_like(q), where=rho > 1e-6) / 3.6
    m = t >= t_start
    jam_x = grid[np.argmin(v_field[m], axis=1)]
    unwrapped = np.unwrap(jam_x * 2 * np.pi / road) * road / (2 * np.pi)
    slope, icpt = np.polyfit(t[m], unwrapped, 1)
    return t[m], slope, icpt


def equilibrium_curve(n=400):
    #idm steady state in closed form: s_e(v) = (s0 + v T) / sqrt(1 - (v/v0)^delta).
    v = np.linspace(0.0, CAR.v0 * 0.999, n)
    s = (CAR.s0 + v * CAR.T) / np.sqrt(1 - (v / CAR.v0) ** CAR.delta)
    rho = 1000.0 / (s + CAR.length)
    return rho, rho * v * 3.6


def car_states(run, t_start=60.0):
    #per-car density from its own headway, and per-car flow q = rho v.
    m = run["t"] >= t_start
    x, v, road = run["x"][m], run["v"][m], run["road"]
    gap = (np.roll(x, -1, axis=1) - x) % road - CAR.length
    rho = 1000.0 / (gap + CAR.length)
    return rho.ravel(), (rho * v * 3.6).ravel(), v.ravel()


def fig_spacetime(run, slope, icpt, t_fit):
    road = run["road"]
    t_on, t_off = run["block"]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    segs, speeds, _ = trajectory_segments(run)
    lc = LineCollection(segs, cmap=SPEED_CMAP, norm=plt.Normalize(0, run["v"].max()), linewidths=0.7)
    lc.set_array(speeds)
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, label="speed (m/s)")
    ax.plot([0, 0], [t_on, t_off], color="#ff9f1c", lw=6, solid_capstyle="butt", label="chicken on the road")
    fit_x = rel_x(slope * t_fit + icpt, run)
    fit_x[np.abs(np.diff(fit_x, prepend=fit_x[0])) > road / 2] = np.nan
    ax.plot(fit_x, t_fit, "k--", lw=1.6, label=f"jam center, fit speed c = {slope:.2f} m/s")
    ax.set_xlim(-road / 2, road / 2)
    ax.set_ylim(0, run["t"][-1])
    ax.set_xlabel("position on ring, measured from the chicken (m)")
    ax.set_ylabel("time (s)")
    ax.set_title(f"cars drive right at ~{run['v_eq']:.0f} m/s, the jam they leave behind drifts left")
    ax.legend(loc="upper right", fontsize=9)
    return fig


def wave_numbers(run):
    #every number quoted on the plots, slide, and equation sheet, computed from one run.
    rho_e, q_e = equilibrium_curve()
    rho_c, q_c, v_c = car_states(run)
    jam = v_c <= np.quantile(v_c, 0.2)
    out = v_c >= np.quantile(v_c, 0.8)
    rj, qj = rho_c[jam].mean(), q_c[jam].mean()
    ro, qo = rho_c[out].mean(), q_c[out].mean()
    rho0 = run["rho0"]
    i0 = np.argmin(np.abs(rho_e - rho0))
    s_e = 1000.0 / rho0 - CAR.length
    return {
        "rho0": rho0, "v_e": run["v_eq"], "s_e": s_e, "q0": rho0 * run["v_eq"] * 3.6,
        "c_lin": np.gradient(q_e, rho_e)[i0] / 3.6, "c_rh": (qo - qj) / (ro - rj) / 3.6,
        "states": (rj, qj, ro, qo), "margin": stability_margin(s_e), "rho_crit": stability_curve()[2],
    }


def idm_partials(s, v):
    #analytic idm derivatives at equilibrium (dv = 0), matching the equation sheet.
    a, b, s_star = CAR.a, CAR.b, CAR.s0 + v * CAR.T
    f_s = 2 * a * s_star ** 2 / s ** 3
    f_v = -a * CAR.delta * v ** (CAR.delta - 1) / CAR.v0 ** CAR.delta - 2 * a * s_star * CAR.T / s ** 2
    f_dv = -(s_star * v / s ** 2) * np.sqrt(a / b)
    return f_s, f_v, f_dv, s_star


def equation_list(run, c_fit):
    #(file name, latex body) for every equation on the sheet and slide.
    w = wave_numbers(run)
    f_s, f_v, f_dv, s_star = idm_partials(w["s_e"], w["v_e"])
    rj, qj, ro, qo = w["states"]
    u = lambda x: r"\ \mathrm{" + x + "}"
    return [
        ("01_idm_acceleration", r"\dot v_i=a\Big[1-\Big(\frac{v_i}{v_0}\Big)^{\delta}-\Big(\frac{s^*}{s_i}\Big)^2\Big]"),
        ("02_desired_gap", r"s^*=s_0+v_iT+\frac{v_i\,\Delta v_i}{2\sqrt{ab}}"),
        ("03_ring_gap", r"s_i=(x_{i+1}-x_i)\bmod L-\ell\qquad\Delta v_i=v_i-v_{i+1}"),
        ("04_chicken_obstacle", r"s_i\to\min\big(s_i,\,(x_c-x_i)\bmod L\big)\qquad\Delta v_i\to v_i"),
        ("05_equilibrium_condition", r"0=1-\Big(\frac{v}{v_0}\Big)^{\delta}-\Big(\frac{s_0+vT}{s}\Big)^2"),
        ("06_equilibrium_gap", r"s_e(v)=\frac{s_0+vT}{\sqrt{1-(v/v_0)^{\delta}}}"),
        ("07_density", r"\rho=\frac{1}{s+\ell}"),
        ("08_fundamental_diagram", r"Q(\rho)=\rho\,V_e(\rho)"),
        ("09_steady_state_values", r"\rho_0=%.0f%s\qquad V_e(\rho_0)=%.2f%s\qquad q_0=%.0f%s"
         % (w["rho0"], u("veh/km"), w["v_e"], u("m/s"), w["q0"], u("veh/h"))),
        ("10_continuity", r"\frac{\partial\rho}{\partial t}+\frac{\partial q}{\partial x}=0"),
        ("11_kinematic_wave_equation", r"\frac{\partial\rho}{\partial t}+Q'(\rho)\,\frac{\partial\rho}{\partial x}=0"),
        ("12_wave_speed", r"\frac{dx}{dt}=c(\rho)=Q'(\rho)=V_e(\rho)+\rho\,V_e'(\rho)"),
        ("13_wave_speed_value", r"c(\rho_0)=%.2f%s" % (w["c_lin"], u("m/s"))),
        ("14_integral_conservation", r"\frac{d}{dt}\int_{x_1}^{x_2}\rho\,dx=q(x_1)-q(x_2)"),
        ("15_shock_speed", r"c_s=\frac{q_2-q_1}{\rho_2-\rho_1}"),
        ("16_shock_speed_value", r"c_s=\frac{q_{\mathrm{out}}-q_{\mathrm{jam}}}{\rho_{\mathrm{out}}-\rho_{\mathrm{jam}}}"
         r"=\frac{%.0f-%.0f}{%.1f-%.1f}%s=%.2f%s" % (qo, qj, ro, rj, u("km/h"), w["c_rh"], u("m/s"))),
        ("17_measured_jam_speed", r"c_{\mathrm{measured}}=%.2f%s" % (c_fit, u("m/s"))),
        ("18_departure_picture", r"c\approx-\frac{\text{spacing in the jam}}{\text{time between departures}}"),
        ("19_wave_speed_limit", r"|c|\le\frac{s_0+\ell}{T}=%.1f%s" % ((CAR.s0 + CAR.length) / CAR.T, u("m/s"))),
        ("20_linearized_speed", r"\dot{\tilde v}_i=f_s\,\tilde s_i+f_v\,\tilde v_i+f_{\Delta v}(\tilde v_i-\tilde v_{i+1})"),
        ("21_linearized_gap", r"\dot{\tilde s}_i=\tilde v_{i+1}-\tilde v_i"),
        ("22_wave_ansatz", r"\tilde v_i\propto e^{\lambda t+i\theta i}"),
        ("23_dispersion_relation", r"\lambda^2-\lambda\big[f_v+f_{\Delta v}(1-e^{i\theta})\big]-f_s(e^{i\theta}-1)=0"),
        ("24_long_wave_expansion", r"\lambda=\lambda_1 i\theta+\lambda_2\theta^2+\dots"),
        ("25_lambda_1", r"\lambda_1=-\frac{f_s}{f_v}"),
        ("26_lambda_2", r"\lambda_2=\frac{f_s/2-\lambda_1^2-\lambda_1 f_{\Delta v}}{f_v}"),
        ("27_stability_condition", r"\frac{f_v^2}{2}+f_v f_{\Delta v}-f_s\ge0\quad\text{(stable)}"),
        ("28_f_s", r"f_s=\frac{2a\,s^{*2}}{s_e^3}"),
        ("29_f_v", r"f_v=-\frac{a\delta\,v_e^{\delta-1}}{v_0^{\delta}}-\frac{2a\,s^*T}{s_e^2}"),
        ("30_f_dv", r"f_{\Delta v}=-\frac{s^*v_e}{s_e^2}\sqrt{\frac{a}{b}}"),
        ("31_derivative_values", r"f_s=%.3f%s\qquad f_v=%.3f%s\qquad f_{\Delta v}=%.3f%s"
         % (f_s, u("s^{-2}"), f_v, u("s^{-1}"), f_dv, u("s^{-1}"))),
        ("32_stability_margin_value", r"\frac{f_v^2}{2}+f_v f_{\Delta v}-f_s=%.4f%s<0\quad\text{(unstable)}"
         % (w["margin"], u("s^{-2}"))),
        ("33_critical_density", r"\rho_c=%.0f%s" % (w["rho_crit"], u("veh/km"))),
        ("34_above_critical", r"\rho_0=%.0f>\rho_c=%.0f%s" % (w["rho0"], w["rho_crit"], u("veh/km"))),
    ]


#symbolic versions of the slide equations (no numbers), with the sound speed in panel 2
SLIDE_EQS = [
    [("equilibrium_gap", r"\dot v=0\ \Rightarrow\ s_e=\dfrac{s_0+v_eT}{\sqrt{1-(v_e/v_0)^{\delta}}}"),
     ("density", r"\rho=\dfrac{1}{s_e+\ell}"),
     ("flow", r"q=\rho\,V_e(\rho)")],
    [("continuity", r"\partial_t\rho+\partial_x q=0"),
     ("wave_speed", r"c=Q'(\rho)=V_e+\rho\,V_e'(\rho)"),
     ("sound_speed", r"c-V_e=\rho\,V_e'(\rho)")],
    [("stability_margin", r"\frac{1}{2}f_v^2+f_v f_{\Delta v}-f_s<0"),
     ("above_critical", r"\rho>\rho_c"),
     ("shock_speed", r"c_s=\dfrac{q_{\mathrm{out}}-q_{\mathrm{jam}}}{\rho_{\mathrm{out}}-\rho_{\mathrm{jam}}}")],
]


def slide_equation_list():
    #one entry per slide equation plus one left-aligned stack per panel.
    out = []
    for i, eqs in enumerate(SLIDE_EQS, 1):
        for j, (name, eq) in enumerate(eqs, 1):
            out.append((f"panel{i}_{j}_{name}", eq))
        rows = r"\\[18pt]".join("&" + eq for _, eq in eqs)
        out.append((f"panel{i}_stack", r"\begin{aligned}" + rows + r"\end{aligned}"))
    return out


def make_equation_pngs(run, c_fit, folder):
    #one tightly cropped png per equation, rendered by real latex, black on white.
    jobs = [(folder, equation_list(run, c_fit)), (os.path.join(folder, "slide"), slide_equation_list())]
    rc = {"text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{amsmath}"}
    with plt.rc_context(rc):
        for sub, eqs in jobs:
            os.makedirs(sub, exist_ok=True)
            for name, body in eqs:
                fig = plt.figure(figsize=(1, 1))
                fig.text(0, 0, r"$\displaystyle " + body + "$", fontsize=22, color="black")
                fig.savefig(os.path.join(sub, f"{name}.png"), dpi=300, facecolor="white",
                            bbox_inches="tight", pad_inches=0.12)
                plt.close(fig)
                print("saved", os.path.join(sub, f"{name}.png"))


def fig_fundamental(run, c_fit):
    rho_e, q_e = equilibrium_curve()
    rho_c, q_c, _ = car_states(run)
    w = wave_numbers(run)
    rj, qj, ro, qo = w["states"]
    c_rh, c_lin, rho0, q0 = w["c_rh"], w["c_lin"], w["rho0"], w["q0"]

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.plot(rho_e, q_e, "k-", lw=2, label="equilibrium Q(rho) from the idm")
    ax.scatter(rho_c[::7], q_c[::7], s=6, alpha=0.12, color="tab:purple", label="every car after the chicken")
    ax.plot([rj, ro], [qj, qo], "-", color="tab:red", lw=2.5,
            label=f"chord jam -> outflow: slope {c_rh:.2f} m/s")
    ax.scatter([rj, ro], [qj, qo], s=60, color="tab:red", zorder=5)
    ax.scatter([rho0], [q0], s=80, color="k", zorder=6, label="steady flow before the chicken")
    span = np.array([-15.0, 15.0])
    ax.plot(rho0 + span, q0 + c_lin * 3.6 * span, "--", color="tab:blue", lw=1.8,
            label=f"tangent Q'(rho0): small-wave speed {c_lin:.2f} m/s")
    ax.annotate("jam", (rj, qj), xytext=(8, 8), textcoords="offset points", color="tab:red")
    ax.annotate("outflow", (ro, qo), xytext=(-20, 10), textcoords="offset points", color="tab:red")
    ax.set_xlabel("density rho (veh/km)")
    ax.set_ylabel("flow q = rho v (veh/h)")
    ax.set_title(f"fundamental diagram: measured jam speed {c_fit:.2f} m/s")
    ax.set_xlim(0, 1000.0 / (CAR.s0 + CAR.length))
    ax.set_ylim(0, None)
    leg = ax.legend(loc="lower center", fontsize=8.5)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return fig, c_rh, c_lin, (rj, qj, ro, qo)


def draw_calm_spacetime(fig, ax, calm, jam):
    t_on, t_off = jam["block"]
    segs, speeds, _ = trajectory_segments(calm)
    lc = LineCollection(segs, cmap=SPEED_CMAP, norm=plt.Normalize(0, jam["v"].max()), linewidths=0.8)
    lc.set_array(speeds)
    ax.add_collection(lc)
    ax.plot([0, 0], [t_on, t_off], color="#ff9f1c", lw=6, solid_capstyle="butt")
    ax.set_xlim(-calm["road"] / 2, calm["road"] / 2)
    ax.set_ylim(0, calm["t"][-1])
    ax.set_xlabel("position on ring, measured from the chicken (m)")
    ax.set_ylabel("time (s)")
    ax.set_title(f"{calm['rho0']:.0f} veh/km: same chicken, the dent heals")
    fig.colorbar(lc, ax=ax, label="speed (m/s)")


def draw_speed_spread(ax, calm, jam):
    t_on, t_off = jam["block"]
    for run, color in ((calm, "tab:green"), (jam, "tab:red")):
        ax.semilogy(run["t"], run["v"].std(axis=1) + 1e-4, color=color, lw=1.8,
                    label=f"{run['rho0']:.0f} veh/km")
    ax.axvspan(t_on, t_off, color="#ff9f1c", alpha=0.3, label="chicken on the road")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("spread of car speeds (m/s)")
    ax.set_title("the disturbance dies out below the critical density and survives above it")
    ax.legend()


def fig_two_densities(calm, jam):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    draw_calm_spacetime(fig, axes[0], calm, jam)
    draw_speed_spread(axes[1], calm, jam)
    return fig


def stability_curve():
    #margin vs density plus the first density (going up) where it turns negative.
    gaps = np.linspace(3.0, 80.0, 400)
    margin = np.array([stability_margin(g) for g in gaps])
    rho = 1000.0 / (gaps + CAR.length)
    #the curve is not monotonic, so look for the first sign change from low density
    order = np.argsort(rho)
    r_up, m_up = rho[order], margin[order]
    i = np.where((m_up[:-1] >= 0) & (m_up[1:] < 0))[0][0]
    rho_crit = np.interp(0.0, [m_up[i + 1], m_up[i]], [r_up[i + 1], r_up[i]])
    return rho, margin, rho_crit


def fig_stability(calm, jam):
    rho, margin, rho_crit = stability_curve()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(rho, margin, "k-")
    ax.axhline(0, color="0.5", lw=1)
    ax.fill_between(rho, margin, 0, where=margin < 0, color="tab:red", alpha=0.25, label="unstable: jams grow")
    ax.fill_between(rho, margin, 0, where=margin >= 0, color="tab:green", alpha=0.25, label="stable: jams heal")
    ax.axvline(rho_crit, color="k", ls=":", lw=1)
    ax.annotate(f"critical density ~ {rho_crit:.0f} veh/km", (rho_crit, 0), xytext=(10, 30),
                textcoords="offset points")
    for run, color in ((calm, "tab:green"), (jam, "tab:red")):
        ax.axvline(run["rho0"], color=color, lw=2, alpha=0.8)
        ax.text(run["rho0"] + 1, ax.get_ylim()[0] * 0.9, f"{run['rho0']:.0f}", color=color)
    ax.set_xlabel("density (veh/km)")
    ax.set_ylabel("stability margin (1/s^2)")
    ax.set_title("linear string stability of the idm (colored lines = the two chicken runs)")
    ax.legend(loc="upper right")
    return fig, rho_crit


def fig_followers(run, n_show=6):
    #car 0 meets the chicken; car -1 follows it, car -2 follows that, and so on.
    t_on, _ = run["block"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cmap = plt.cm.viridis
    m = run["t"] <= 60.0
    for j in range(n_show):
        ax.plot(run["t"][m], run["v"][m, -j], color=cmap(j / n_show), lw=1.8,
                label="first car to see the chicken" if j == 0 else f"{j} car{'s' if j > 1 else ''} behind")
    ax.axvline(t_on, color="#ff9f1c", lw=2, label="chicken steps on")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (m/s)")
    ax.set_title("each driver brakes a little later than the one ahead: that delay is the wave")
    ax.legend(fontsize=8.5, ncol=2)
    return fig


RING_SNAPSHOTS = [(4.0, "steady_flow"), (10.0, "chicken_walks_up"), (17.0, "chicken_on_road"),
                  (24.0, "chicken_leaves"), (35.0, "wave_spreading"), (60.0, "phantom_jam"),
                  (120.0, "jam_still_there")]


def make_image_pngs(calm, jam, c_fit, icpt, t_fit, folder):
    #every visual element on its own white png: ring snapshots, slide panels, chicken, colorbar, plots.
    os.makedirs(folder, exist_ok=True)
    norm = plt.Normalize(0, float(jam["v"].max()))

    def save(fig, name, tight=True):
        path = os.path.join(folder, f"{name}.png")
        if tight:
            fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.05)
        else:
            fig.tight_layout()
            fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        print("saved", path)

    for i, (tt, label) in enumerate(RING_SNAPSHOTS, 1):
        fig, ax = plt.subplots(figsize=(6, 6))
        update, _, _ = ring_view(ax, jam, norm, joke=False)
        update(tt)
        save(fig, f"ring_{i:02d}_{label}_t{tt:.0f}s")

    for i, (tt, head, _, _, mark) in enumerate(slide_moments(jam, c_fit, icpt), 1):
        fig, ax = plt.subplots(figsize=(6, 6))
        update, _, _ = ring_view(ax, jam, norm, joke=False)
        update(tt)
        mark(ax)
        save(fig, f"slide_panel_{i}_{head[3:].lower().replace(' ', '_')}")

    fig, ax = plt.subplots(figsize=(3, 3))
    ax.set_xlim(-12, 12)
    ax.set_ylim(-1, 20)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_chicken(ax)(0.0, 0.0)
    clear = os.path.join(folder, "chicken_transparent.png")
    fig.savefig(clear, dpi=400, transparent=True)
    #crop the empty margin so only the chicken (plus a few pixels) is left
    img = Image.open(clear)
    l, t, r, b = img.getchannel("A").getbbox()
    img.crop((max(l - 8, 0), max(t - 8, 0), min(r + 8, img.width), min(b + 8, img.height))).save(clear)
    print("saved", clear)
    save(fig, "chicken")

    for orient, size in (("horizontal", (5, 0.9)), ("vertical", (1.2, 5))):
        fig = plt.figure(figsize=size)
        cax = fig.add_axes([0.1, 0.5, 0.8, 0.3] if orient == "horizontal" else [0.2, 0.05, 0.25, 0.9])
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SPEED_CMAP), cax=cax, orientation=orient,
                     label="speed (m/s)")
        save(fig, f"speed_colorbar_{orient}")

    save(fig_spacetime(jam, c_fit, icpt, t_fit), "plot_spacetime_jam", tight=False)
    save(fig_fundamental(jam, c_fit)[0], "plot_fundamental_diagram", tight=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    draw_calm_spacetime(fig, ax, calm, jam)
    save(fig, "plot_spacetime_calm", tight=False)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    draw_speed_spread(ax, calm, jam)
    ax.set_title("disturbance dies below the critical density, survives above")
    save(fig, "plot_speed_spread", tight=False)
    save(fig_stability(calm, jam)[0], "plot_stability", tight=False)
    save(fig_followers(jam), "plot_followers", tight=False)


def main(slide_only=False, equations_only=False, images_only=False):
    os.makedirs(OUT, exist_ok=True)
    jam = ring_chicken(N_JAM)
    t_fit, c_fit, icpt = jam_track(jam)
    make_equation_pngs(jam, c_fit, os.path.join(OUT, "equations"))
    if equations_only:
        return
    calm = ring_chicken(N_CALM)
    make_image_pngs(calm, jam, c_fit, icpt, t_fit, os.path.join(OUT, "images"))
    if images_only:
        return
    slide = os.path.join(OUT, "slide_what_happened.png")
    make_slide(jam, slide, c_fit, icpt)
    print("saved", slide)
    if slide_only:
        return

    figs = {"1_spacetime": fig_spacetime(jam, c_fit, icpt, t_fit)}
    figs["2_fundamental_diagram"], c_rh, c_lin, states = fig_fundamental(jam, c_fit)
    figs["3_two_densities"] = fig_two_densities(calm, jam)
    figs["4_stability"], rho_crit = fig_stability(calm, jam)
    figs["5_followers"] = fig_followers(jam)
    for name, fig in figs.items():
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=130)
        plt.close(fig)
        print("saved", os.path.join(OUT, f"{name}.png"))

    print(f"ring {ROAD:.0f} m, {N_JAM} cars = {jam['rho0']:.0f} veh/km, steady speed {jam['v_eq']:.2f} m/s")
    print(f"chicken on road {jam['block'][0]:.1f}-{jam['block'][1]:.1f} s")
    print(f"critical density {rho_crit:.1f} veh/km")
    print(f"jam speed: fit {c_fit:.2f} m/s, chord {c_rh:.2f} m/s, tangent at rho0 {c_lin:.2f} m/s")
    print("jam rho %.1f q %.0f, outflow rho %.1f q %.0f" % states)

    gif = os.path.join(OUT, "chicken_jam.gif")
    make_gif(jam, gif)
    print("saved", gif, f"({os.path.getsize(gif) / 1e6:.1f} MB)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="chicken-triggered phantom jam: gif, wave plots, explainer slide")
    parser.add_argument("--slide", action="store_true", help="only rebuild the equation/image pngs and slide (fast)")
    parser.add_argument("--equations", action="store_true", help="only rebuild the equation pngs (fast)")
    parser.add_argument("--images", action="store_true", help="only rebuild the equation and image pngs (fast)")
    args = parser.parse_args()
    main(slide_only=args.slide, equations_only=args.equations, images_only=args.images)
