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


def demo_intersection(mode, grid=True):
    #four-way intersection with routed cars; grid is ignored (cars spawn and leave).
    history = run_intersection_simulation(mode)
    animate_intersection(history)
    return history


#add new demos here so they show up on the command line
DEMOS = {
    "circle": demo_circle,
    "block": demo_block,
    "intersection_stop": lambda grid=True: demo_intersection("all_way", grid),
    "intersection_twoway": lambda grid=True: demo_intersection("two_way", grid),
    "intersection_light": lambda grid=True: demo_intersection("signal", grid),
}


def animate(name="block", grid=True):
    #run one demo by name, or every demo with "all".
    if name == "all":
        return [demo(grid=grid) for demo in DEMOS.values()]
    if name not in DEMOS:
        raise ValueError(f"unknown demo {name!r}, pick from {list(DEMOS) + ['all']}")
    return DEMOS[name](grid=grid)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="run a traffic animation demo")
    parser.add_argument("demo", nargs="?", default="block", choices=list(DEMOS) + ["all"])
    parser.add_argument("--no-grid", action="store_true", help="skip the space-time grid")
    args = parser.parse_args()
    animate(args.demo, grid=not args.no_grid)
