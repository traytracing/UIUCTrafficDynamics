# UIUC Traffic Dynamics

Microscopic traffic simulation: every car follows the Intelligent Driver Model (IDM) and changes lanes with MOBIL.
We use it to study phantom jams, stop signs vs. lights, braking energy, and what closing Green St would do to Campustown traffic.

## Repo layout

| Path | What it is |
|---|---|
| `Car.py` | `Car` (IDM car-following, MOBIL lane changes) and `Simulation` (ring/straight-road stepping) |
| `controls.py` | Traffic lights, stop signs, and the four-way intersection controllers |
| `network.py` | One four-way intersection: roads, turn lanes, routes, spawning, and the integrator |
| `animate.py` | All the demos (ring jam, block, merge, politeness, intersections) |
| `energy.py` | Braking-energy study across intersection types, traffic volume, driver type and green split |
| `campustown/` | The same model on Champaign's real streets, testing a Green St closure ([details](campustown/README.md)) |
| `presentation/` | Chicken phantom-jam presentation: scripts, figures, slides and LaTeX writeup |
| `results/` | Saved figures from the demos and the energy study |

## Setup

Use Python 3.10+. Works on macOS and Windows.

**macOS** (Terminal):

```bash
pip3 install numpy matplotlib scipy pillow
```

**Windows** (PowerShell):

```powershell
py -m pip install numpy matplotlib scipy pillow
```

`scipy` is only needed for Campustown, and `pillow` only for `--save` gifs and the presentation.

The commands below are written for macOS. On Windows, type `py` instead of `python3`, and use PowerShell rather than Command Prompt (Command Prompt doesn't treat the `#` notes as comments).
Run every command from the repo root.

## Demos

```bash
python3 animate.py            #block demo (default)
python3 animate.py block      #1 block with traffic light + stop sign
python3 animate.py circle     #leader slowdown jam on a circle
python3 animate.py merge      #2-lane straight road, polite cars merge around a slow truck (MOBIL)
python3 animate.py politeness #politeness game: all generous vs one vs many aggressive drivers
python3 animate.py intersection_stop    #4-way all-way stop, first to arrive goes first
python3 animate.py intersection_twoway  #E-W main road, N-S side road stops and waits for a gap
python3 animate.py intersection_light   #N-S and E-W lights with opposite phases
python3 animate.py all        #every demo, one after another
python3 animate.py circle --no-grid   #skip the space-time grid
python3 animate.py merge --save       #also save the animation as merge.gif
python3 animate.py politeness --save game.gif   #save under your own name
```

Each demo shows its animation, then the space-time grid (close the window to move on).
The intersection demos skip the grid since cars spawn and leave; their roads, routes, and spawning live in `network.py`.

## Braking energy

```bash
python3 energy.py   #prints braking energy per run and saves the plots below to results/
```

Kinetic energy lost to braking (1500 kg cars), compared across:

- all-way stop vs. two-way stop vs. signal (`results/energy per car - intersections.png`)
- traffic volume (`results/energy vs traffic volume.png`)
- driver type (`results/energy by driver type.png`)
- green-time split on a light with a busy and a quiet road, with trip times (`results/energy vs green split.png`)

## Campustown: Green St closure

**Question:** what happens to PM-peak traffic if Green St becomes pedestrian-only between Wright and First?

`campustown/` runs the root model (`Car.py` IDM and MOBIL, `controls.py` light timing, `network.py` car parameters and integrator) on a street network built from OpenStreetMap.
It adds car demand fitted to CCRPC traffic counts, MTD buses, pedestrians at crosswalks, rerouting, and a browser viewer.

**Result:** over 5 random seeds, closing Green St made no detectable difference to driving time (mean car trip 263 s → 262 s, −1 ± 13 s at 95% confidence). Diverted cars mostly use Healey St.

**Live demo:** https://campustown-traffic-lab.vercel.app

```bash
python3 campustown/tests/test_campustown_core.py   #checks the campustown physics match Car.py
python3 -m http.server 8766 --directory campustown/viewer   #view saved results at localhost:8766 (Ctrl+C to stop)
python3 campustown/run_campustown.py   #optional: re-simulate all scenarios (~5 min on 8 cores)
```

Data sources, fit quality, limits, and how to rebuild the inputs are in [`campustown/README.md`](campustown/README.md).

## Presentation: why did the chicken cross the road?

A chicken briefly blocks a ring road and starts a phantom jam that outlives it.
The scripts compare the simulation with fluid traffic theory (fundamental diagram, kinematic wave speed, string stability).

```bash
python3 presentation/chicken_jam.py   #chicken ring sim: gif and wave plots in presentation/results/chicken/
python3 presentation/fluid_plots.py   #ring sims as a 1d fluid: density, flow, wave and stability plots in presentation/results/fluid/
python3 presentation/controls_diagram.py   #flowcharts for the stop sign and intersection logic in presentation/results/controls/
```

`chicken_jam.py` also draws its equations with real LaTeX, so it needs a LaTeX install: [MacTeX](https://www.tug.org/mactex/) on macOS or [MiKTeX](https://miktex.org/) on Windows. The other two scripts don't.

## Controls API

Each `TrafficLight` / `StopSign` has:

- `road_id` — segment name (e.g. `"green_st_eb"`)
- `lane_id` — `None` = all lanes
- `x_stop` — position along that segment (m)

They act as virtual stop lines that IDM brakes for. The logic lives in `controls.py`, separate from `Car.py`.
