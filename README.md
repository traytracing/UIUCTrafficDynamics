# UIUC Traffic Dynamics

## Setup

```bash
pip3 install numpy matplotlib
```

use python 3.10+ with numpy (e.g. `python3.10`).

## Run

```bash
python3.10 animate.py            #block demo (default)
python3.10 animate.py block      #1 block with traffic light + stop sign
python3.10 animate.py circle     #leader slowdown jam on a circle
python3.10 animate.py merge      #2-lane straight road, polite cars merge around a slow truck (MOBIL)
python3.10 animate.py politeness #politeness game: all generous vs one vs many aggressive drivers
python3.10 animate.py intersection_stop    #4-way all-way stop, first to arrive goes first
python3.10 animate.py intersection_twoway  #E-W main road, N-S side road stops and waits for a gap
python3.10 animate.py intersection_light   #N-S and E-W lights with opposite phases
python3.10 animate.py all        #every demo, one after another
python3.10 animate.py circle --no-grid   #skip the space-time grid
python3.10 animate.py merge --save       #also save the animation as merge.gif
python3.10 animate.py politeness --save game.gif   #save under your own name
```

each demo shows its animation, then the space-time grid (close the window to move on).
the intersection demos skip the grid since cars spawn and leave; their roads, routes, and spawning live in `network.py`.

```bash
python3.10 presentation/chicken_jam.py   #chicken crosses the ring and starts a phantom jam; gif, wave plots, and equations in presentation/results/chicken/
python3.10 presentation/chicken_jam.py --slide   #only rebuild the equation/image pngs and explainer slide (fast)
python3.10 presentation/chicken_jam.py --images   #only rebuild the equation pngs and one png per visual element in presentation/results/chicken/images/
python3.10 presentation/chicken_jam.py --equations   #only rebuild one latex png per equation in presentation/results/chicken/equations/ (slide ones in equations/slide/)
```

## Controls api (for multilane / campustown later)

each `TrafficLight` / `StopSign` has:

- `road_id` — segment name (e.g. `"green_st_eb"`)
- `lane_id` — `None` = all lanes until multilane lands
- `x_stop` — position along that segment (m)

logic lives in `controls.py`; `Car.py` is untouched.

```bash
python3.10 presentation/controls_diagram.py   #flowcharts for the stop sign and intersection logic in presentation/results/controls/
```
