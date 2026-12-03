# Campustown: our traffic model on real streets

**Question:** what happens to PM-peak traffic if Green St becomes pedestrian-only between Wright and First?

This folder applies the model in the repo root to Champaign's Campustown.
**Live demo:** https://campustown-traffic-lab.vercel.app

## Result

Over 5 random seeds, closing Green St made **no detectable difference** to driving time.

| | Today | Green St closed | Change (95% CI) |
|---|---|---|---|
| Mean car trip | 263 s | 262 s | −1 ± 13 s |
| Mean bus time in area | 635 s | 631 s | −5 ± 44 s |
| Mean pedestrian wait | 10.3 s | 10.8 s | +0.5 ± 1.2 s |

Effects smaller than these margins can't be ruled out. Diverted cars mostly use Healey St.

## How it builds on the root model

| From the root | Used here for |
|---|---|
| `Car.py`: IDM | Car-following (vectorized in `team_core.py`) |
| `Car.py`: MOBIL | Lane changes on multi-lane streets |
| `controls.py` | `TrafficLight` timing and stop-sign constants |
| `network.py` | Default car parameters and the integrator (semi-implicit Euler, Δt = 0.1 s) |

We add three safeguards to IDM (listed in `team_core.py`). The tests check that it equals `Car.idm_accel` wherever they're inactive. Intersections are simplified here: cars jump across the junction, without the root model's turning paths and conflict box.

**Added here:** street network, fitted car trips, rerouting, pedestrians, buses and the viewer.

## Run

From the repo root, with Python 3.10+:

```bash
cd campustown
pip3 install -r requirements.txt
python3 tests/test_campustown_core.py          # physics checks
python3 -m http.server 8766 --directory viewer  # view saved results at localhost:8766 (Ctrl+C to stop)
python3 run_campustown.py                      # optional: re-simulate (~5 min, 8 cores)
```

The built inputs are included. To rebuild them, run `network.py`, `demand.py`, then `transit.py`, which needs [MTD's GTFS feed](https://developer.mtd.org/gtfs/google_transit.zip) unzipped into `data/gtfs/`.

## Files

| File | Purpose |
|---|---|
| `engine.py`, `team_core.py` | Simulation, and its bridge to the root model |
| `network.py`, `demand.py`, `transit.py` | Build streets, car trips and buses |
| `run_campustown.py`, `validate.py` | Run scenarios and compare with counts |
| `cam_profile.py` | Webcam pedestrian counts (also needs `ultralytics`, `opencv-python` and downloaded clips) |
| `viewer/`, `data/` | Results page and input data |

## Data and limits

- **Data:** OpenStreetMap (© contributors, ODbL), CCRPC turning counts at 49 intersections (2011–17), IDOT/CCRPC daily counts, MTD schedules for 12 Nov 2026.
- **Fit:** turning flows have R² = 0.77 and 62% meet GEH < 5 (usual target: 85%). These counts were also used to fit demand, so this isn't an independent test.
- **Volume:** the model carries about 84% of counted turns, and congestion builds through the hour. Trust comparisons between scenarios more than absolute times.
- **Pedestrians:** crosswalk volumes are assumed. One day of Quad webcam counts roughly supports the class-change surge, but not the volumes.
- **Gridlock:** 2–3 stuck cars per run are removed.

Developed with AI assistance (Claude Code).
