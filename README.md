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
python3.10 animate.py all        #every demo, one after another
python3.10 animate.py circle --no-grid   #skip the space-time grid
```

each demo shows its animation, then the space-time grid (close the window to move on).

## Controls api (for multilane / campustown later)

each `TrafficLight` / `StopSign` has:
- `road_id` — segment name (e.g. `"green_st_eb"`)
- `lane_id` — `None` = all lanes until multilane lands
- `x_stop` — position along that segment (m)

logic lives in `controls.py`; `Car.py` is untouched.
