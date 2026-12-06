# Formula 1 Lap Time Analysis

Where does the gap between two F1 drivers come from? This project pulls real car telemetry with the
[FastF1](https://docs.fastf1.dev/) library, finds every braking zone on each driver's fastest lap, and
compares the two drivers corner by corner.

The main write-up is [`analysis.ipynb`](analysis.ipynb). It is a case study of Ferrari teammates Charles Leclerc
and Carlos Sainz in Monaco 2022 qualifying. Same car, same track and same session, so the differences point
to driving technique.

## What it measures

For each braking zone (roughly, each corner) it computes:

| Metric | Meaning |
|---|---|
| Braking point | Distance into the lap where the driver first touches the brake |
| Braking distance | Length of the braking zone, in metres |
| Minimum speed | Slowest speed through the corner |
| Throttle pickup | Where the driver gets back on the power after braking |

Throttle pickup uses a hysteresis detector (the throttle must rise above 50% and stay above 20%) on a smoothed
trace. Noisy traces fall back to three simpler methods. It also plots:

- full-lap speed traces
- the speed difference between the drivers along the lap (one trace interpolated onto the other's distance axis)
- throttle and brake overlays
- a close-up of the corner where the drivers differ most

## How to run it

Python 3.10 or newer.

```bash
pip install -r requirements.txt

# Command line: corner table plus three plots for any session FastF1 has
python main.py 2022 Monaco Q LEC SAI
python main.py 2023 Silverstone Q VER PER --no-plots

# Notebook: the full Monaco 2022 case study
jupyter lab analysis.ipynb
```

The first run downloads the session from the F1 timing feed. Later runs read from the local `cache/` folder.

## Project layout

```
main.py                 command-line comparison of two drivers
analysis.ipynb           Monaco 2022 case study (Leclerc vs Sainz)
src/data_loader.py      load a session, get a driver's fastest-lap telemetry
src/corner_map.py       detect braking zones, slice out one corner
src/metrics.py          the four per-corner metrics
src/diagnostics.py      build the per-corner comparison table for two drivers
src/visualizations.py   speed, speed-difference and throttle/brake plots
```

## Limitations

- **Sampling rate.** FastF1 car data comes in about every 240 ms (~4 Hz), which is 5 to 20 m of track
  depending on speed. Differences smaller than that are noise.
- **The brake signal is on/off,** not pressure. Light trail-braking and full braking look the same.
- **Corners are matched by zone number,** not by track position. If one driver has an extra braking event,
  the zones after it are misaligned. GPS-based matching would fix this.
- **One lap per driver.** A single qualifying lap can be unusual. Averaging over several sessions would give
  a steadier picture of each driver's style.
