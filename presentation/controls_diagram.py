#flowcharts for the stop sign and four-way intersection logic in controls.py.
#run: python3.10 presentation/controls_diagram.py   (pngs go to presentation/results/controls/)
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from controls import CLEAR_GAP, DECIDE_DIST, STOP_HOLD, STOP_ZONE, STOPPED_V

OUT = os.path.join(HERE, "results", "controls")
GREEN = ("#d9f0d3", "#238b45")
YELLOW = ("#fff3b0", "#b8860b")
RED = ("#fcd5c5", "#cb181d")
BLUE = ("#dbe9f6", "#2b6cb0")
GRAY = ("#eeeeee", "#555555")
DEC = ("#ffffff", "#333333")
LINE = "0.3"


def state(ax, x, y, title, sub, colors, w=3.6, h=1.5):
    #rounded state box with a bold name and a short description.
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=fc, ec=ec, lw=2.4, zorder=2))
    ax.text(x, y + 0.27, title, ha="center", va="center", fontsize=13, fontweight="bold", color=ec, zorder=3)
    ax.text(x, y - 0.3, sub, ha="center", va="center", fontsize=9.5, color="0.2", zorder=3)


def pill(ax, x, y, text, w=4.2, h=0.9):
    #start / end terminal.
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc="#333333", ec="#333333", zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, color="white", fontweight="bold", zorder=3)


def decision(ax, x, y, text, w=4.0, h=1.7):
    #yes/no diamond.
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                         fc=DEC[0], ec=DEC[1], lw=1.8, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color="0.1", zorder=3)


def arrow(ax, pts, label=None, at=None, ha="center"):
    #polyline with an arrowhead on the last segment and an optional small label.
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=LINE, lw=1.8, zorder=1, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=16, lw=1.8, color=LINE,
                                 shrinkA=0, shrinkB=0, zorder=1))
    if label:
        ax.text(*at, label, ha=ha, va="center", fontsize=9.5, color="0.15", style="italic", zorder=3)


def wait_loop(ax, x, y, w, h, side=1, label="no: wait", out=0.6):
    #loop out of a diamond's side vertex and back into the arrow feeding its top.
    ex, top = x + side * (w / 2 + out), y + h / 2 + 0.35
    arrow(ax, [(x + side * w / 2, y), (ex, y), (ex, top), (x + side * 0.05, top)])
    ax.text(x + side * (w / 2 + 0.1), y - 0.3, label, ha="left" if side > 0 else "right", va="center",
            fontsize=9, color="0.35", style="italic")


def setup(ax, title, xmax, ymax, ymin=0.0):
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", pad=2)


def draw_stop_sign(ax):
    setup(ax, "Stop sign (each car, every lap)", 10.5, 16)
    x = 5.25
    pill(ax, x, 15.2, "car heads toward sign")
    state(ax, x, 13.4, "APPROACH", "line acts as a parked car", BLUE)
    decision(ax, x, 11.1, f"stopped at line?\n\u2264 2 m, v \u2264 {STOPPED_V}")
    state(ax, x, 8.8, "STOPPED", f"{STOP_HOLD:.0f} s hold timer", RED)
    decision(ax, x, 6.5, f"held {STOP_HOLD:.0f} s and\n\u2265 {CLEAR_GAP:.0f} m free ahead?")
    state(ax, x, 4.2, "CLEARED", "line ignored, drive on", GREEN)
    decision(ax, x, 1.9, "sign ahead\nagain (next lap)?")

    arrow(ax, [(x, 14.75), (x, 14.15)])
    arrow(ax, [(x, 12.65), (x, 11.95)])
    arrow(ax, [(x, 10.25), (x, 9.55)], "yes", (x + 0.25, 9.9), "left")
    arrow(ax, [(x + 2.0, 11.1), (9.4, 11.1), (9.4, 13.4), (x + 1.8, 13.4)], "no: keep braking", (9.55, 12.25),
          "left")
    arrow(ax, [(x, 8.05), (x, 7.35)])
    arrow(ax, [(x, 5.65), (x, 4.95)], "yes", (x + 0.25, 5.3), "left")
    arrow(ax, [(x + 2.0, 6.5), (9.4, 6.5), (9.4, 8.8), (x + 1.8, 8.8)], "no: wait", (9.55, 7.65), "left")
    arrow(ax, [(x, 3.45), (x, 2.75)])
    arrow(ax, [(x - 2.0, 1.9), (1.0, 1.9), (1.0, 13.4), (x - 1.8, 13.4)], "yes: re-arm", (0.85, 7.65), "right")
    wait_loop(ax, x, 1.9, 4.0, 1.7, side=1, label="no")


def draw_intersection(ax):
    setup(ax, "Four-way intersection (each car)", 16.5, 16, ymin=-1.5)
    cx, lx, rx = 8.25, 2.7, 13.5
    pill(ax, cx, 15.2, "car reaches the line")
    state(ax, cx, 13.5, "INBOUND", "held at the line", BLUE)
    decision(ax, cx, 11.4, "which control?", w=3.6, h=1.5)
    decision(ax, lx, 9.0, "light green?", w=3.4, h=1.4)
    decision(ax, cx, 9.0, f"main road,\n\u2264 {DECIDE_DIST:.0f} m away?", w=3.6, h=1.6)
    decision(ax, rx, 9.0, f"stopped at line?\n\u2264 {STOP_ZONE} m, v \u2264 {STOPPED_V}", w=4.4, h=1.7)
    state(ax, rx, 6.9, "STOPPED", "stop time recorded", RED, w=3.4, h=1.4)
    decision(ax, rx, 4.75, f"held {STOP_HOLD:.0f} s and\nmy turn?", w=3.6, h=1.6)
    ax.text(rx, 3.75, "all-way: first to stop\ntwo-way: main road clear", ha="center", va="top", fontsize=8.5,
            color="0.35", style="italic")
    decision(ax, cx, 3.0, "box free of\ncrossing paths?", w=3.8, h=1.6)
    state(ax, cx, 0.6, "RELEASED", "crosses the line", GREEN, w=3.4, h=1.4)
    state(ax, lx, 0.6, "IN BOX", "follows turn path", YELLOW, w=3.4, h=1.4)
    pill(ax, lx, -0.9, "drives off the map", w=4.0, h=0.6)

    arrow(ax, [(cx, 14.75), (cx, 14.25)])
    arrow(ax, [(cx, 12.75), (cx, 12.15)])
    arrow(ax, [(cx - 1.8, 11.4), (lx, 11.4), (lx, 9.7)], "signal", (lx + 0.2, 11.65), "left")
    arrow(ax, [(cx, 10.65), (cx, 9.8)], "two-way, main road", (cx + 0.2, 10.25), "left")
    arrow(ax, [(cx + 1.8, 11.4), (rx, 11.4), (rx, 9.8)], "stop sign", (rx - 0.2, 11.65), "right")
    wait_loop(ax, lx, 9.0, 3.4, 1.4, side=-1, out=0.4)
    wait_loop(ax, cx, 9.0, 3.6, 1.6, side=-1, out=0.4)
    wait_loop(ax, rx, 9.0, 4.4, 1.7, side=1, label="no", out=0.3)
    arrow(ax, [(rx, 8.2), (rx, 7.6)], "yes", (rx + 0.2, 7.9), "left")
    arrow(ax, [(rx, 6.2), (rx, 5.55)])
    wait_loop(ax, rx, 4.75, 3.6, 1.6, side=1, out=0.4)

    #every yes path merges just above the box check
    merge = 4.75
    ax.plot([lx, lx, cx], [8.3, merge, merge], color=LINE, lw=1.8, zorder=1)
    ax.plot([rx - 1.8, cx], [merge, merge], color=LINE, lw=1.8, zorder=1)
    ax.plot([cx, cx], [8.2, merge], color=LINE, lw=1.8, zorder=1)
    ax.text(lx + 0.2, 7.9, "yes", fontsize=9.5, color="0.15", style="italic", va="center")
    ax.text(cx + 0.2, 7.9, "yes", fontsize=9.5, color="0.15", style="italic", va="center")
    ax.text(rx - 2.0, merge + 0.25, "yes", fontsize=9.5, color="0.15", style="italic", ha="right")
    arrow(ax, [(cx, merge), (cx, 3.8)])
    wait_loop(ax, cx, 3.0, 3.8, 1.6, side=-1, out=0.4)
    arrow(ax, [(cx, 2.2), (cx, 1.3)], "yes", (cx + 0.2, 1.75), "left")
    arrow(ax, [(cx - 1.7, 0.6), (lx + 1.7, 0.6)])
    arrow(ax, [(lx, -0.1), (lx, -0.6)])


DIAGRAMS = {"stop_sign": (draw_stop_sign, (6.2, 9.4)), "intersection": (draw_intersection, (9.4, 9.4))}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in ("traffic_light", "machines"):
        old = os.path.join(OUT, f"state_{name}.png")
        if os.path.exists(old):
            os.remove(old)
    for name, (draw, size) in DIAGRAMS.items():
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        path = os.path.join(OUT, f"flow_{name}.png")
        fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
        print("saved", path)

    #both flowcharts side by side as one 16:9 slide
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.5, 0.955, "How cars decide to go", ha="center", va="center", fontsize=28, fontweight="bold")
    draw_stop_sign(fig.add_axes([0.03, 0.01, 0.36, 0.86]))
    draw_intersection(fig.add_axes([0.42, 0.01, 0.56, 0.86]))
    path = os.path.join(OUT, "flowcharts.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
