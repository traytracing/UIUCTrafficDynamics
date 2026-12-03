import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
from Car import Car, Simulation
from controls import TrafficLight, StopSign, step_with_controls
from network import DIRS, run_intersection_simulation

#default scenario parameters (build upon these)
ROAD_LENGTH = 300.0
N_CARS = 10
DT = 0.1
T_TOTAL = 60.0
LEADER_SLOW_V0 = 5.0
LEADER_SLOW_START = 10.0
LEADER_SLOW_DURATION = 10.0

#one city block: side length (m); perimeter is the road
BLOCK_SIDE = 80.0
BLOCK_ROAD = 4.0 * BLOCK_SIDE
#light at se corner, stop at ne corner (ccw from sw)
BLOCK_LIGHT_X = BLOCK_SIDE
BLOCK_STOP_X = 2.0 * BLOCK_SIDE
BLOCK_N_CARS = 8
BLOCK_T_TOTAL = 90.0

#straight multilane road with a slow truck that polite cars merge around
MERGE_N_CARS = 16       #including the truck
MERGE_N_LANES = 2
MERGE_T_TOTAL = 100.0
MERGE_TRUCK_V0 = 10.0
MERGE_CAR_V0 = 25.0
MERGE_POLITENESS = 0.5  #between selfish (0) and balanced (1)

#politeness game: same multilane ring, same drivers, only the politeness factor differs
POLITE_ROAD = 800.0         #ring circumference (m)
POLITE_N_LANES = 3
POLITE_N_CARS = 36
POLITE_T_TOTAL = 120.0
POLITE_WARMUP = 20.0        #seconds ignored in the summary stats (initial spacing settles)
POLITE_P_GENEROUS = 1.0
POLITE_P_AGGRESSIVE = -0.2  #0: selfish, ignores others; p < 0 also gains from making others brake
POLITE_V0_AGGRESSIVE = 32.0 #desired speed (m/s) of the fast group (the 'many' drivers, in every scenario)
POLITE_FRAC_MANY = 0.5      #share of aggressive drivers in the "many" scenario


def step(cars, xs, vs, dt, road_length=None):
    #one euler step using simulation.simulate; if road_length is given the road is a
    #ring (front car follows car 0) and positions are stored unwrapped.
    for i, car in enumerate(cars):
        car.x = xs[i]
        car.v = vs[i]

    y = np.column_stack([xs, vs])
    lanes = [car.lane for car in cars]
    dxdt, dvdt = Simulation.simulate(0.0, y, cars, lanes, road_length)

    vs_new = np.maximum(vs + dvdt * dt, 0.0)
    xs_new = xs + vs_new * dt
    for i, car in enumerate(cars):
        car.x = xs_new[i]
        car.v = vs_new[i]
    return xs_new, vs_new


def run_jam_simulation(
    road_length=ROAD_LENGTH,
    n_cars=N_CARS,
    dt=DT,
    t_total=T_TOTAL,
    leader_slow_v0=LEADER_SLOW_V0,
    leader_slow_start=LEADER_SLOW_START,
    leader_slow_duration=LEADER_SLOW_DURATION,
):
    #straight-line jam with a brief leader slowdown; road_length is for curved display.
    spacing = road_length / n_cars
    v0 = 15.0
    cars = [
        Car(x=i * spacing, v=v0, v0=v0, length=5.0)
        for i in range(n_cars)
    ]
    leader_idx = n_cars - 1
    leader_v0_nominal = cars[leader_idx].v0

    n_steps = int(t_total / dt)
    xs = np.array([c.x for c in cars], dtype=float)
    vs = np.array([c.v for c in cars], dtype=float)

    t_hist = np.zeros(n_steps + 1)
    x_hist = np.zeros((n_steps + 1, n_cars))
    v_hist = np.zeros((n_steps + 1, n_cars))
    x_hist[0], v_hist[0] = xs.copy(), vs.copy()

    for k in range(n_steps):
        t = (k + 1) * dt
        if leader_slow_start <= t < leader_slow_start + leader_slow_duration:
            cars[leader_idx].v0 = leader_slow_v0
        else:
            cars[leader_idx].v0 = leader_v0_nominal

        xs, vs = step(cars, xs, vs, dt, road_length)
        t_hist[k + 1] = t
        x_hist[k + 1] = xs
        v_hist[k + 1] = vs

    cars[leader_idx].v0 = leader_v0_nominal
    history = {
        "t": t_hist,
        "x": x_hist,
        "v": v_hist,
        "road_length": road_length,
        "controls": [],
    }
    return cars, history


def run_control_simulation(
    road_length=BLOCK_ROAD,
    n_cars=BLOCK_N_CARS,
    dt=DT,
    t_total=BLOCK_T_TOTAL,
    light_x=BLOCK_LIGHT_X,
    stop_x=BLOCK_STOP_X,
    side=BLOCK_SIDE,
):
    #one block: cars approach a light, then a stop, then continue around.
    #pack all cars on the south approach so everyone meets the light.
    approach_end = max(light_x - 8.0, 5.0 * n_cars)
    spacing = approach_end / n_cars
    v0 = 12.0
    cars = [
        Car(x=i * spacing, v=v0, v0=v0, length=4.5)
        for i in range(n_cars)
    ]
    light = TrafficLight(
        x_stop=light_x,
        green=10.0,
        yellow=3.0,
        red=12.0,
        offset=6.0,
        road_id="block_eb",
        lane_id=None,
    )
    sign = StopSign(x_stop=stop_x, road_id="block_nb", lane_id=None, hold=1.2)
    controls = [light, sign]

    n_steps = int(t_total / dt)
    xs = np.array([c.x for c in cars], dtype=float)
    vs = np.array([c.v for c in cars], dtype=float)

    t_hist = np.zeros(n_steps + 1)
    x_hist = np.zeros((n_steps + 1, n_cars))
    v_hist = np.zeros((n_steps + 1, n_cars))
    phase_hist = []
    x_hist[0], v_hist[0] = xs.copy(), vs.copy()
    phase_hist.append(light.phase(0.0))

    for k in range(n_steps):
        t = (k + 1) * dt
        xs, vs = step_with_controls(cars, xs, vs, dt, controls, t, road_length)
        t_hist[k + 1] = t
        x_hist[k + 1] = xs
        v_hist[k + 1] = vs
        phase_hist.append(light.phase(t))

    history = {
        "t": t_hist,
        "x": x_hist,
        "v": v_hist,
        "road_length": road_length,
        "controls": controls,
        "light_phase": phase_hist,
        "light_x": light_x,
        "stop_x": stop_x,
        "block_side": side,
    }
    return cars, history


def run_merge_simulation(
    n_cars=MERGE_N_CARS,
    n_lanes=MERGE_N_LANES,
    dt=DT,
    t_total=MERGE_T_TOTAL,
    truck_v0=MERGE_TRUCK_V0,
    car_v0=MERGE_CAR_V0,
    p=MERGE_POLITENESS,
    seed=0,
):
    #open straight road, a slow truck in the right lane and polite cars behind it.
    #cars use mobil to merge left, pass the truck, and (symmetric rules) may drift back.
    rng = np.random.default_rng(seed)

    #car 0 is the truck, in the rightmost lane well ahead of the pack
    truck = Car(x=250.0, v=truck_v0, v0=truck_v0, length=12.0, lane=n_lanes - 1, p=p)
    cars = [truck]

    #remaining cars spread over all lanes behind the truck, slightly varied desired speeds
    per_lane = int(np.ceil((n_cars - 1) / n_lanes))
    spacing = 220.0 / per_lane
    for k in range(n_cars - 1):
        lane = k % n_lanes
        x = (k // n_lanes) * spacing + lane * spacing / 2  #stagger lanes so cars aren't side by side
        v0 = car_v0 + rng.normal(0.0, 1.5)
        cars.append(Car(x=x, v=0.8 * v0, v0=v0, length=5.0, lane=lane, p=p))

    n = len(cars)
    n_steps = int(t_total / dt)
    xs = np.array([c.x for c in cars], dtype=float)
    vs = np.array([c.v for c in cars], dtype=float)
    lanes = np.array([c.lane for c in cars], dtype=int)

    t_hist = np.zeros(n_steps + 1)
    x_hist = np.zeros((n_steps + 1, n))
    v_hist = np.zeros((n_steps + 1, n))
    lane_hist = np.zeros((n_steps + 1, n), dtype=int)
    x_hist[0], v_hist[0], lane_hist[0] = xs, vs, lanes

    for k in range(n_steps):
        xs, vs = step(cars, xs, vs, dt, road_length=None)
        lanes = np.array([c.lane for c in cars], dtype=int)
        Simulation.mobil(Simulation, cars, xs, vs, lanes, n_lanes, None, rng, dt)
        t_hist[k + 1] = (k + 1) * dt
        x_hist[k + 1] = xs
        v_hist[k + 1] = vs
        lane_hist[k + 1] = [c.lane for c in cars]

    history = {
        "t": t_hist,
        "x": x_hist,
        "v": v_hist,
        "lane": lane_hist,
        "n_lanes": n_lanes,
        "truck_idx": 0,
        "road_length": None,
        "controls": [],
    }
    return cars, history


def _smooth_lanes(lane_hist, dt, change_time=1.5):
    #lane changes are instant in the model; slide the drawn position over change_time seconds.
    y = lane_hist.astype(float).copy()
    max_step = dt / change_time
    for k in range(1, len(y)):
        y[k] = y[k - 1] + np.clip(lane_hist[k] - y[k - 1], -max_step, max_step)
    return y


def animate_merge(history, interval=30, behind=250.0, ahead=200.0, save_path=None):
    #straight multilane road, camera follows the truck. left lane (0) is drawn on top.
    x_hist, v_hist = history["x"], history["v"]
    n_lanes = history["n_lanes"]
    truck = history["truck_idx"]
    t = history["t"]
    dt = t[1] - t[0]
    n_frames, n_cars = x_hist.shape
    stride = max(1, n_frames // 400)
    frames = np.arange(0, n_frames, stride)

    lane_w = 3.7  #m, standard us lane width
    y_hist = (n_lanes - 1 - _smooth_lanes(history["lane"], dt)) * lane_w
    is_car = np.arange(n_cars) != truck

    vmax = max(float(np.max(v_hist)), 1.0)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn

    fig, ax = plt.subplots(figsize=(12, 3.5))
    x_lo, x_hi = float(np.min(x_hist)) - behind, float(np.max(x_hist)) + ahead
    top = n_lanes * lane_w - lane_w / 2
    ax.fill_between([x_lo, x_hi], -lane_w / 2, top, color="0.75", zorder=0)
    for edge in (-lane_w / 2, top):
        ax.plot([x_lo, x_hi], [edge, edge], color="0.2", lw=2, zorder=1)
    for k in range(1, n_lanes):
        y = k * lane_w - lane_w / 2
        ax.plot([x_lo, x_hi], [y, y], color="white", lw=1.5, ls=(0, (6, 9)), zorder=1)

    scat = ax.scatter([], [], s=90, c=[], cmap=cmap, norm=norm, marker="s",
                      edgecolors="k", zorder=3)
    truck_dot = ax.scatter([], [], s=420, c="0.25", marker="s", edgecolors="k", zorder=3)
    title = ax.set_title(" ")  #placeholder so tight_layout leaves room
    ax.set_ylim(-lane_w, top + lane_w / 2)
    ax.set_yticks([])
    ax.set_xlabel("position along road (m)")
    cbar = fig.colorbar(scat, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("speed (m/s)")

    n_changes = np.concatenate([[0], np.cumsum(np.abs(np.diff(history["lane"], axis=0)).sum(axis=1))])

    def update(fi):
        i = frames[fi]
        xt = x_hist[i, truck]
        ax.set_xlim(xt - behind, xt + ahead)
        scat.set_offsets(np.column_stack([x_hist[i, is_car], y_hist[i, is_car]]))
        scat.set_array(v_hist[i, is_car])
        truck_dot.set_offsets([[xt, y_hist[i, truck]]])
        title.set_text(f"merging past a slow truck  t = {t[i]:.1f} s  "
                       f"lane changes so far: {n_changes[i]}")
        return scat, truck_dot, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval,
                         blit=False, repeat=True)
    fig._traffic_anim = anim
    plt.tight_layout()
    if save_path is not None:
        anim.save(save_path, writer="pillow", fps=30)
        print(f"saved {save_path}")
    plt.show()
    return anim


def run_politeness_simulation(
    n_aggressive,
    p_generous=POLITE_P_GENEROUS,
    p_aggressive=POLITE_P_AGGRESSIVE,
    road_length=POLITE_ROAD,
    n_lanes=POLITE_N_LANES,
    n_cars=POLITE_N_CARS,
    dt=DT,
    t_total=POLITE_T_TOTAL,
    v0_aggressive=POLITE_V0_AGGRESSIVE,
    n_fast=None,
    seed=0,
):
    #multilane ring road with varied desired speeds so drivers have reasons to change lanes.
    #n_fast drivers (default: the "many" group) want v0_aggressive in every scenario, aggressive or not,
    #so scenarios differ only in p. the seed fixes positions, speeds and who is fast/aggressive.
    if n_fast is None:
        n_fast = int(round(POLITE_FRAC_MANY * n_cars))
    setup = np.random.default_rng(seed)
    v0s = np.clip(setup.normal(25.0, 3.0, n_cars), 18.0, 32.0)

    #nested sets from one ranking: the first n_aggressive are aggressive, the first n_fast are fast.
    #the "one" driver is a median-speed car, "many" adds random others.
    median_car = int(np.argsort(v0s)[n_cars // 2])
    ranking = [median_car] + [j for j in setup.permutation(n_cars) if j != median_car]
    aggressive = np.zeros(n_cars, dtype=bool)
    aggressive[ranking[:n_aggressive]] = True
    fast = np.zeros(n_cars, dtype=bool)
    fast[ranking[: max(n_fast, n_aggressive)]] = True

    per_lane = int(np.ceil(n_cars / n_lanes))
    spacing = road_length / per_lane
    cars = []
    for k in range(n_cars):
        lane = k % n_lanes
        x = (k // n_lanes) * spacing + lane * spacing / n_lanes  #stagger lanes
        p = p_aggressive if aggressive[k] else p_generous
        v0 = v0_aggressive if fast[k] else v0s[k]
        cars.append(Car(x=x, v=20.0, v0=v0, length=5.0, lane=lane, p=p))

    rng = np.random.default_rng(seed + 1)  #lane-change order; same stream in every scenario
    n_steps = int(t_total / dt)
    xs = np.array([c.x for c in cars], dtype=float)
    vs = np.array([c.v for c in cars], dtype=float)

    t_hist = np.zeros(n_steps + 1)
    x_hist = np.zeros((n_steps + 1, n_cars))
    v_hist = np.zeros((n_steps + 1, n_cars))
    lane_hist = np.zeros((n_steps + 1, n_cars), dtype=int)
    x_hist[0], v_hist[0], lane_hist[0] = xs, vs, [c.lane for c in cars]

    for k in range(n_steps):
        xs, vs = step(cars, xs, vs, dt, road_length)
        lanes = np.array([c.lane for c in cars], dtype=int)
        Simulation.mobil(Simulation, cars, xs, vs, lanes, n_lanes, road_length, rng, dt)
        t_hist[k + 1] = (k + 1) * dt
        x_hist[k + 1] = xs
        v_hist[k + 1] = vs
        lane_hist[k + 1] = [c.lane for c in cars]

    n_aggr = int(aggressive.sum())
    label = ("all generous" if n_aggr == 0 else
             "one aggressive driver" if n_aggr == 1 else f"{n_aggr} aggressive drivers")
    return {
        "t": t_hist,
        "x": x_hist,
        "v": v_hist,
        "lane": lane_hist,
        "n_lanes": n_lanes,
        "road_length": road_length,
        "aggressive": aggressive,
        "label": label,
        "p_generous": p_generous,
        "p_aggressive": p_aggressive,
    }


def run_politeness_comparison(frac_many=POLITE_FRAC_MANY, n_cars=POLITE_N_CARS, **kwargs):
    #same road and drivers three times: nobody, one, and many drivers aggressive.
    #the same "many" cars are fast in all three, so only politeness changes.
    n_many = int(round(frac_many * n_cars))
    return [run_politeness_simulation(n, n_cars=n_cars, n_fast=n_many, **kwargs) for n in (0, 1, n_many)]


def politeness_stats(history, t_from=POLITE_WARMUP, t_to=None):
    #per-group outcomes: mean speed, lane changes per driver, hard-braking events per driver.
    t = history["t"]
    k0 = int(np.searchsorted(t, t_from))
    k1 = len(t) if t_to is None else int(np.searchsorted(t, t_to, side="right"))
    k1 = max(k1, k0 + 2)
    v = history["v"][k0:k1]
    lane = history["lane"][k0:k1]
    dt = t[1] - t[0]
    changes = np.abs(np.diff(lane, axis=0)).sum(axis=0)
    hard = np.diff(v, axis=0) / dt < -3.0                     #braking harder than 3 m/s^2
    hard_events = (hard[1:] & ~hard[:-1]).sum(axis=0)         #count onsets, not every step

    out = {}
    for name, mask in (("generous", ~history["aggressive"]), ("aggressive", history["aggressive"]),
                       ("all", np.ones_like(history["aggressive"]))):
        if mask.any():
            out[name] = {
                "n": int(mask.sum()),
                "speed": float(v[:, mask].mean()),
                "changes": float(changes[mask].mean()),
                "hard_brakes": float(hard_events[mask].mean()),
            }
    return out


def print_politeness_summary(histories, t_from=POLITE_WARMUP):
    print(f"\npoliteness comparison (stats after t = {t_from:.0f} s; "
          f"p generous = {histories[0]['p_generous']}, p aggressive = {histories[0]['p_aggressive']})")
    print(f"{'scenario':24s} {'group':11s} {'drivers':>7s} {'mean v (m/s)':>13s} "
          f"{'lane chg/driver':>16s} {'hard brakes/driver':>19s}")
    for h in histories:
        for group, s in politeness_stats(h, t_from).items():
            print(f"{h['label']:24s} {group:11s} {s['n']:7d} {s['speed']:13.2f} "
                  f"{s['changes']:16.2f} {s['hard_brakes']:19.2f}")


def show_politeness_table(histories, t_from=POLITE_WARMUP, save_path=None):
    #summary table in its own window: one row per group that exists in each scenario.
    #the speed change column compares each group with the same drivers in the all-generous run.
    base = histories[0]
    k0 = int(np.searchsorted(base["t"], t_from))

    def mean_v(h, mask):
        return float(h["v"][k0:, mask].mean())

    rows, aggr_rows = [], []
    for h in histories:
        stats = politeness_stats(h, t_from)
        groups = ["aggressive", "generous"] if "aggressive" in stats else ["generous"]
        for g in groups:
            s = stats[g]
            name = g if "aggressive" in stats else "everyone"
            if g == "generous" and "aggressive" in stats:
                name = "everyone else" if stats["aggressive"]["n"] == 1 else "generous"
            if g == "aggressive":
                aggr_rows.append(len(rows))
            mask = h["aggressive"] if g == "aggressive" else ~h["aggressive"]
            delta = "—" if h is base else f"{mean_v(h, mask) - mean_v(base, mask):+.2f}"
            rows.append([h["label"], name, f"{s['n']}", f"{s['speed']:.2f}", delta,
                         f"{s['changes']:.2f}", f"{s['hard_brakes']:.2f}"])

    cols = ["Scenario", "Group", "Drivers", "Mean speed (m/s)", "Speed vs all generous",
            "Lane changes / driver", "Hard brakes / driver"]
    fig, ax = plt.subplots(figsize=(11, 0.32 * (len(rows) + 1) + 0.75))
    ax.axis("off")
    #bbox makes the table fill the axes exactly, so there is no empty band above or below it
    table = ax.table(cellText=rows, colLabels=cols, cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(list(range(len(cols))))
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.88")
        elif r - 1 in aggr_rows:
            cell.set_facecolor("#f7d6ea")  #matches the magenta outline of aggressive cars
    h0 = histories[0]
    ax.set_title(f"politeness game results (after t = {t_from:.0f} s;  p generous = {h0['p_generous']},  "
                 f"p aggressive = {h0['p_aggressive']};  hard brake = braking harder than 3 m/s²)\n"
                 f"speed vs all generous: the same drivers' mean speed change from the all-generous run "
                 f"(fast cars want {POLITE_V0_AGGRESSIVE:.0f} m/s in every scenario)",
                 fontsize=10)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"saved {save_path}")
    plt.show()
    return fig, ax


def animate_politeness(histories, interval=30, save_path=None):
    #one panel per scenario, stacked; the ring is unrolled into a straight strip.
    #aggressive drivers are triangles with a magenta outline, everyone is colored by speed.
    n_panels = len(histories)
    L = histories[0]["road_length"]
    n_lanes = histories[0]["n_lanes"]
    t = histories[0]["t"]
    dt = t[1] - t[0]
    n_frames = len(t)
    stride = max(1, n_frames // 400)
    frames = np.arange(0, n_frames, stride)

    lane_w = 3.7
    vmax = max(max(float(h["v"].max()) for h in histories), 1.0)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn
    aggr_edge = "#d01c8b"

    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 2.4 * n_panels + 0.6), sharex=True, squeeze=False)
    axes = axes[:, 0]
    panels = []
    top = n_lanes * lane_w - lane_w / 2
    for ax, h in zip(axes, histories):
        y_hist = (n_lanes - 1 - _smooth_lanes(h["lane"], dt)) * lane_w
        ax.fill_between([0, L], -lane_w / 2, top, color="0.75", zorder=0)
        for edge in (-lane_w / 2, top):
            ax.plot([0, L], [edge, edge], color="0.2", lw=2, zorder=1)
        for k in range(1, n_lanes):
            y = k * lane_w - lane_w / 2
            ax.plot([0, L], [y, y], color="white", lw=1.2, ls=(0, (6, 9)), zorder=1)
        gen = ax.scatter([], [], s=55, c=[], cmap=cmap, norm=norm, marker="s",
                         edgecolors="k", linewidths=0.6, zorder=3)
        agg = ax.scatter([], [], s=150, c=[], cmap=cmap, norm=norm, marker=">",
                         edgecolors=aggr_edge, linewidths=2.2, zorder=4)
        ax.set_xlim(0, L)
        ax.set_ylim(-lane_w, top + lane_w / 2)
        ax.set_yticks([])
        title = ax.set_title(" ", fontsize=10, loc="left")
        panels.append((h, y_hist, gen, agg, title))
    axes[-1].set_xlabel("position around the ring (m, unrolled)")

    #legend once, on the top panel
    axes[0].scatter([], [], s=55, marker="s", c="0.6", edgecolors="k", label="generous")
    axes[0].scatter([], [], s=150, marker=">", c="0.6", edgecolors=aggr_edge, linewidths=2.2,
                    label="aggressive")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)

    cbar = fig.colorbar(panels[0][2], ax=list(axes), fraction=0.025, pad=0.01)
    cbar.set_label("speed (m/s)")
    fig.suptitle("politeness game: same drivers, same road, only p changes", fontsize=12)

    def update(fi):
        i = frames[fi]
        artists = []
        for h, y_hist, gen, agg, title in panels:
            x = h["x"][i] % L
            a = h["aggressive"]
            gen.set_offsets(np.column_stack([x[~a], y_hist[i, ~a]]))
            gen.set_array(h["v"][i, ~a])
            agg.set_offsets(np.column_stack([x[a], y_hist[i, a]]) if a.any() else np.empty((0, 2)))
            agg.set_array(h["v"][i, a])
            s = politeness_stats(h, t_from=0.0, t_to=t[i])  #running totals so far
            text = f"{h['label']}   t = {t[i]:5.1f} s   "
            text += "   ".join(f"{g}: {s[g]['speed']:.1f} m/s, {s[g]['changes']:.1f} lane chg"
                               for g in ("generous", "aggressive") if g in s)
            title.set_text(text)
            artists += [gen, agg, title]
        return artists

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False, repeat=True)
    fig._traffic_anim = anim
    if save_path is not None:
        anim.save(save_path, writer="pillow", fps=30)
        print(f"saved {save_path}")
    plt.show()
    return anim


def _curve_to_circle(xs, road_length):
    #map straight-line positions onto a circle of circumference road_length.
    radius = road_length / (2 * np.pi)
    theta = 2 * np.pi * (np.asarray(xs) % road_length) / road_length
    return radius * np.cos(theta), radius * np.sin(theta), radius


def _block_xy(s, side):
    #map arc-length s (ccw from sw) onto a square block perimeter.
    s = np.asarray(s, dtype=float) % (4.0 * side)
    edge = (s // side).astype(int)
    u = s - edge * side
    x = np.select([edge == 0, edge == 1, edge == 2], [u, side, side - u], 0.0)
    y = np.select([edge == 0, edge == 1, edge == 2], [0.0, u, side], side - u)
    return x, y


def animate_block(history, interval=30):
    #square-block view: dots for cars, a colored dot for the light, a red octagon for the stop.
    side = history.get("block_side", BLOCK_SIDE)
    x_hist = history["x"]
    v_hist = history["v"]
    phases = history.get("light_phase")
    n_frames, n_cars = x_hist.shape
    stride = max(1, n_frames // 400)
    frames = np.arange(0, n_frames, stride)

    vmax = max(float(np.max(v_hist)), 1.0)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn
    phase_color = {"green": "tab:green", "yellow": "gold", "red": "tab:red"}

    road_x = [0, side, side, 0, 0]
    road_y = [0, 0, side, side, 0]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.plot(road_x, road_y, color="0.7", lw=6, zorder=0)
    ax.plot(road_x, road_y, color="0.35", lw=1, ls="--", zorder=1)

    lx, ly = _block_xy([history.get("light_x", BLOCK_LIGHT_X)], side)
    sx, sy = _block_xy([history.get("stop_x", BLOCK_STOP_X)], side)
    lamp = ax.scatter(lx, ly, s=250, c=phase_color["green"], marker="s", edgecolors="k", zorder=2)
    ax.scatter(sx, sy, s=250, c="tab:red", marker="8", edgecolors="k", zorder=2)

    scat = ax.scatter([], [], s=120, c=[], cmap=cmap, norm=norm, zorder=3, edgecolors="k")
    title = ax.set_title("")
    pad = 0.15 * side
    ax.set_xlim(-pad, side + pad)
    ax.set_ylim(-pad, side + pad)
    ax.axis("off")
    cbar = fig.colorbar(scat, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("speed (m/s)")

    def init():
        scat.set_offsets(np.zeros((n_cars, 2)))
        return scat, lamp, title

    def update(fi):
        i = frames[fi]
        px, py = _block_xy(x_hist[i], side)
        scat.set_offsets(np.column_stack([px, py]))
        scat.set_array(v_hist[i])
        phase = phases[i] if phases is not None else "green"
        lamp.set_color(phase_color.get(phase, "tab:green"))
        lamp.set_edgecolor("k")
        title.set_text(f"block view  t = {history['t'][i]:.1f} s  light={phase}")
        return scat, lamp, title

    anim = FuncAnimation(
        fig, update, frames=len(frames), init_func=init,
        interval=interval, blit=False, repeat=True,
    )
    fig._traffic_anim = anim
    plt.tight_layout()
    plt.show()
    return anim


def animate_circle(history, road_length=None, interval=30, trail=False):
    #curve the straight-line trajectory onto a circular track for display.
    if road_length is None:
        road_length = history["road_length"]

    x_hist = history["x"]
    v_hist = history["v"]
    n_frames, n_cars = x_hist.shape
    stride = max(1, n_frames // 400)
    frames = np.arange(0, n_frames, stride)

    _, _, radius = _curve_to_circle([0.0], road_length)
    theta_road = np.linspace(0, 2 * np.pi, 256)
    road_x = radius * np.cos(theta_road)
    road_y = radius * np.sin(theta_road)

    vmax = max(float(np.max(v_hist)), 1.0)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.plot(road_x, road_y, color="0.7", lw=6, zorder=0)
    ax.plot(road_x, road_y, color="0.35", lw=1, ls="--", zorder=1)
    scat = ax.scatter([], [], s=120, c=[], cmap=cmap, norm=norm, zorder=3, edgecolors="k")
    title = ax.set_title("")
    ax.set_xlim(-radius * 1.3, radius * 1.3)
    ax.set_ylim(-radius * 1.3, radius * 1.3)
    ax.axis("off")
    cbar = fig.colorbar(scat, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("speed (m/s)")

    phases = history.get("light_phase")

    def init():
        scat.set_offsets(np.zeros((n_cars, 2)))
        return scat, title

    def update(fi):
        i = frames[fi]
        px, py, _ = _curve_to_circle(x_hist[i], road_length)
        scat.set_offsets(np.column_stack([px, py]))
        scat.set_array(v_hist[i])
        extra = ""
        if phases is not None:
            extra = f"  light={phases[i]}"
        title.set_text(f"curved view  t = {history['t'][i]:.1f} s{extra}")
        return scat, title

    anim = FuncAnimation(
        fig, update, frames=len(frames), init_func=init,
        interval=interval, blit=False, repeat=True,
    )
    fig._traffic_anim = anim
    plt.tight_layout()
    anim.save("ring.gif", writer="pillow", fps=30) 
    plt.show()
    return anim


def animate_grid(history, road_length=None, n_bins=120):
    #space-time diagram with optional control stop-line markers.
    if road_length is None:
        road_length = history["road_length"]

    t = history["t"]
    x_hist = history["x"]
    v_hist = history["v"]
    n_frames, n_cars = x_hist.shape
    side = history.get("block_side")

    grid = np.full((n_frames, n_bins), np.nan)
    bin_w = road_length / n_bins
    for k in range(n_frames):
        for i in range(n_cars):
            b = int((x_hist[k, i] % road_length) / bin_w) % n_bins
            prev = grid[k, b]
            grid[k, b] = v_hist[k, i] if np.isnan(prev) else max(prev, v_hist[k, i])

    fig, ax = plt.subplots(figsize=(9, 6))
    vmax = max(float(np.nanmax(v_hist)), 1.0)
    im = ax.imshow(
        grid,
        aspect="auto",
        origin="lower",
        extent=[0, road_length, t[0], t[-1]],
        cmap="RdYlGn",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
    )
    if history.get("light_x") is not None:
        ax.axvline(history["light_x"] % road_length, color="red", ls="--", lw=1, label="light")
    if history.get("stop_x") is not None:
        ax.axvline(history["stop_x"] % road_length, color="orange", ls="--", lw=1, label="stop")
    if side is not None:
        for k, name in enumerate(["se", "ne", "nw", "sw"]):
            ax.axvline((k * side) % road_length, color="0.5", ls=":", lw=0.8, alpha=0.7)
    ax.set_xlabel("position along block perimeter (m)")
    ax.set_ylabel("time (s)")
    ax.set_title("space-time traffic flow (color = speed)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("speed (m/s)")
    if history.get("light_x") is not None or history.get("stop_x") is not None:
        ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
    return fig, ax


def animate_intersection(history, interval=30, view=50.0):
    #four-way view: one line per lane, dots for cars, light squares or stop octagons at each line.
    net = history["net"]
    controller = history["controller"]
    frames_data = history["frames"]
    stride = max(1, len(frames_data) // 600)
    frames = np.arange(0, len(frames_data), stride)

    vmax = max(max((float(f["v"].max()) for f in frames_data if len(f["v"])), default=1.0), 1.0)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn
    phase_color = {"green": "tab:green", "yellow": "gold", "red": "tab:red"}

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    L, H = net.road_length, net.half
    for e in DIRS:
        for lane in range(net.n_lanes):
            for pts in ([net.inbound_xy(e, 0.0, lane), net.inbound_xy(e, L, lane)],
                        [net.outbound_xy(e, 0.0, lane), net.outbound_xy(e, L, lane)]):
                pts = np.array(pts)
                ax.plot(pts[:, 0], pts[:, 1], color="0.7", lw=3, zorder=0)
        d = DIRS[e]
        ax.plot([d[0] * H, d[0] * (H + L)], [d[1] * H, d[1] * (H + L)], color="0.35", lw=1, ls="--", zorder=1)
    ax.plot([-H, H, H, -H, -H], [-H, -H, H, H, -H], color="0.35", lw=1, zorder=1)

    lamps = {}
    for e in DIRS:
        mx, my = net.inbound_xy(e, L, net.n_lanes)
        if controller.phase(0.0, e) is not None:
            lamps[e] = ax.scatter([mx], [my], s=120, c=phase_color["green"], marker="s", edgecolors="k", zorder=2)
        elif controller.stops(e):
            ax.scatter([mx], [my], s=120, c="tab:red", marker="8", edgecolors="k", zorder=2)

    scat = ax.scatter([], [], s=40, c=[], cmap=cmap, norm=norm, zorder=3, edgecolors="k", linewidths=0.5)
    title = ax.set_title("")
    lim = H + min(view, L)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis("off")
    cbar = fig.colorbar(scat, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("speed (m/s)")

    def update(fi):
        f = frames_data[frames[fi]]
        scat.set_offsets(f["xy"])
        scat.set_array(f["v"])
        for e, lamp in lamps.items():
            lamp.set_color(phase_color[f["phase"][e]])
            lamp.set_edgecolor("k")
        extra = ""
        if lamps:
            extra = f"  NS={f['phase']['N']} EW={f['phase']['E']}"
        title.set_text(f"{history['mode']}  t = {f['t']:.1f} s  cars={len(f['v'])}{extra}")
        return [scat, title, *lamps.values()]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False, repeat=True)
    fig._traffic_anim = anim
    plt.tight_layout()
    plt.show()
    return anim


def demo_circle(grid=True):
    #leader-slowdown jam on a straight line, shown curved into a circle.
    _cars, history = run_jam_simulation()
    animate_circle(history)
    if grid:
        animate_grid(history)
    return history


def demo_block(grid=True):
    #one block with a traffic light and a stop sign.
    _cars, history = run_control_simulation()
    animate_block(history)
    if grid:
        animate_grid(history)
    return history


def demo_merge(grid=True, save_path=None):
    #polite cars on a two-lane straight road merging around a slow truck.
    #grid is ignored: the folded space-time plot needs a ring road.
    _cars, history = run_merge_simulation()
    animate_merge(history, save_path=save_path)
    return history


def demo_politeness(grid=True, save_path=None):
    #all generous vs one aggressive vs many aggressive drivers, stacked in one window.
    #grid=True shows the results table after the animation window is closed (like the space-time plot).
    histories = run_politeness_comparison()
    print_politeness_summary(histories)
    animate_politeness(histories, save_path=save_path)
    if grid:
        table_path = None if save_path is None else save_path.rsplit(".", 1)[0] + "_table.png"
        show_politeness_table(histories, save_path=table_path)
    return histories


def demo_intersection(mode, grid=True):
    #four-way intersection with routed cars; grid is ignored (cars spawn and leave).
    history = run_intersection_simulation(mode)
    animate_intersection(history)
    return history


#add new demos here so they show up on the command line
DEMOS = {
    "circle": demo_circle,
    "block": demo_block,
    "merge": demo_merge,
    "politeness": demo_politeness,
    "intersection_stop": lambda grid=True: demo_intersection("all_way", grid),
    "intersection_twoway": lambda grid=True: demo_intersection("two_way", grid),
    "intersection_light": lambda grid=True: demo_intersection("signal", grid),
}

#demos that can save their animation as a gif with --save
SAVEABLE = {"merge", "politeness"}


def animate(name="block", grid=True, save_path=None):
    #run one demo by name, or every demo with "all".
    if name == "all":
        return [demo(grid=grid) for demo in DEMOS.values()]
    if name not in DEMOS:
        raise ValueError(f"unknown demo {name!r}, pick from {list(DEMOS) + ['all']}")
    if save_path is not None:
        if name not in SAVEABLE:
            raise ValueError(f"--save works for {sorted(SAVEABLE)}, not {name!r}")
        return DEMOS[name](grid=grid, save_path=save_path)
    return DEMOS[name](grid=grid)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="run a traffic animation demo")
    parser.add_argument("demo", nargs="?", default="block", choices=list(DEMOS) + ["all"])
    parser.add_argument("--no-grid", action="store_true", help="skip the space-time grid")
    parser.add_argument("--save", nargs="?", const="", default=None, metavar="FILE.gif",
                        help="also save the animation as a gif (default name: <demo>.gif)")
    args = parser.parse_args()
    save = None if args.save is None else (args.save or f"{args.demo}.gif")
    animate(args.demo, grid=not args.no_grid, save_path=save)
