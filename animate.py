import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
from Car import Car, Simulation

# Default scenario parameters (build upon these)
ROAD_LENGTH = 300.0
N_CARS = 10
DT = 0.1
T_TOTAL = 60.0
LEADER_SLOW_V0 = 5.0
LEADER_SLOW_START = 10.0
LEADER_SLOW_DURATION = 10.0


def step(cars, xs, vs, dt, road_length=None):
    """
    One Euler step. Vehicle dynamics come entirely from
    Car.Simulation.simulate / Car.idm_accel. If road_length is given the
    road is a ring (front car follows car 0); positions are stored unwrapped.
    """
    for i, car in enumerate(cars):
        car.x = xs[i]
        car.v = vs[i]

    y = np.column_stack([xs, vs])
    dxdt, dvdt = Simulation.simulate(0.0, y, cars, road_length)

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
    """
    Straight-line jam: cars equally spaced; the front car (last index)
    briefly drops desired speed so a stop-and-go wave forms.
    road_length is only used later to bend the line into a circle for display.

    Returns
    -------
    cars : list[Car]
    history : dict with keys
        t : (T,) times
        x : (T, n) positions (straight-line, unwrapped)
        v : (T, n) velocities
        road_length : float
    """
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
    }
    return cars, history


def _curve_to_circle(xs, road_length):
    """Map straight-line positions onto a circle of circumference road_length."""
    radius = road_length / (2 * np.pi)
    theta = 2 * np.pi * (np.asarray(xs) % road_length) / road_length
    return radius * np.cos(theta), radius * np.sin(theta), radius


def animate_circle(history, road_length=None, interval=30, trail=False):
    """
    Curve the straight-line trajectory onto a circular track for display.
    Color encodes speed (green→red). Physics stay linear; only the view bends.
    """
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

    def init():
        scat.set_offsets(np.zeros((n_cars, 2)))
        return scat, title

    def update(fi):
        i = frames[fi]
        px, py, _ = _curve_to_circle(x_hist[i], road_length)
        scat.set_offsets(np.column_stack([px, py]))
        scat.set_array(v_hist[i])
        title.set_text(f"curved view of straight-line sim  t = {history['t'][i]:.1f} s")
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
    """
    Space–time diagram of the straight-line sim, positions folded by
    road_length so the curved-view flow is visible (color = speed).
    """
    if road_length is None:
        road_length = history["road_length"]

    t = history["t"]
    x_hist = history["x"]
    v_hist = history["v"]
    n_frames, n_cars = x_hist.shape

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
    ax.set_xlabel("position along road (m, folded)")
    ax.set_ylabel("time (s)")
    ax.set_title("space-time traffic flow (color = speed)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("speed (m/s)")
    plt.tight_layout()
    plt.show()
    return fig, ax


def animate():
    """
    Entry point to build upon: run the straight-line jam, then show
    animate_circle (curved view) and animate_grid.
    """
    _cars, history = run_jam_simulation()
    animate_circle(history, road_length=history["road_length"])
    animate_grid(history, road_length=history["road_length"])
    return history


if __name__ == "__main__":
    animate()
