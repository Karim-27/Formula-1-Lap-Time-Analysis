# Formula 1 Lap Time Analysis

[![tests](https://github.com/Karim-27/Formula-1-Lap-Time-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/Karim-27/Formula-1-Lap-Time-Analysis/actions/workflows/tests.yml)

**Where on the lap does one driver beat another?** This project takes real car telemetry from
[FastF1](https://docs.fastf1.dev/), finds every braking zone on two drivers' fastest laps, matches the corners
by their position on track, and splits the lap-time gap into the time won or lost in each corner.

![Speed traces and the running gap, Leclerc vs Sainz, Monaco 2022 qualifying](docs/speed_and_gap.png)

## Example: Leclerc vs Sainz, Monaco 2022 qualifying

```
$ python -m f1_analysis 2022 Monaco Q LEC SAI --no-plots

LEC was 0.225 s faster than SAI over the lap.
  T4: LEC gained 0.197 s (min speed 144 vs 138 km/h)
  T15: LEC gained 0.149 s (min speed 125 vs 122 km/h)
  T8: LEC gained 0.133 s (min speed 83 vs 83 km/h)
```

Same car, same track, same session, so the gap points to driving technique. The full write-up is in
[`analysis.ipynb`](analysis.ipynb). One finding: at T4, Leclerc holds about 70–75% throttle in the lead-up
where Sainz holds about 40%. He arrives about 15 km/h faster, brakes later, and still carries more speed
through the corner.

| Time won and lost, corner by corner | Zoom on T4 |
|---|---|
| ![](docs/time_by_corner.png) | ![](docs/corner_zoom.png) |

## How it works

1. **Braking zones.** Each continuous run of brake application of at least 2 samples is a zone, roughly one
   per corner. Single-sample taps are ignored.
2. **Matching corners by position.** Zones are paired by their position as a fraction of the lap, within
   1.5% (about 50 m at Monaco). Pairing by order would fail: one stray brake tap would misalign every corner
   after it. Unmatched zones are dropped, and a test covers this case.
3. **Running time gap.** Lap B's time is interpolated onto lap A's distance axis. Car samples arrive about
   every 240 ms, so neither lap has a sample exactly on the start or finish line. Both laps are pinned to
   the timing line using the official lap times, so the gap finishes exactly on the official difference
   (0.225 s here).
4. **Per-corner metrics.** For each corner: braking point, braking distance, minimum speed, throttle pickup
   (first point after the apex with ≥ 20% throttle for two samples in a row), and time gained. Time gained
   is the change in the gap from this corner's braking point to the next one. That segment includes the exit
   and the straight after it, which is where a better exit pays off. All segments plus the run to the first
   corner add up to the lap time gap.
5. **Corner names** (T1, T4, ...) come from FastF1's circuit data.

## Usage

```bash
pip install -e ".[dev]"     # Python 3.10+

python -m f1_analysis 2022 Monaco Q LEC SAI                  # table, summary and plots
python -m f1_analysis 2023 Silverstone Q VER PER --save out  # also writes corners.csv + PNGs
jupyter lab analysis.ipynb                                   # the full case study
pytest                                                       # tests, no network needed
```

As a library:

```python
from f1_analysis import load_session, fastest_lap_telemetry, compare_laps

session = load_session(2022, "Monaco", "Q")
lec, sai = fastest_lap_telemetry(session, "LEC"), fastest_lap_telemetry(session, "SAI")
cmp = compare_laps(lec, sai, "LEC", "SAI", circuit_corners=session.get_circuit_info().corners)
cmp.corners    # one row per corner (DataFrame)
cmp.gap        # running gap along the lap
print(cmp.summary())
```

The first run downloads the session. Later runs read it from `cache/`.

## Layout

```
f1_analysis/
  telemetry.py   load a session; fastest-lap telemetry with elapsed seconds and official lap time
  corners.py     braking zones, position-based matching, per-corner metrics, corner names
  compare.py     running time gap pinned to official timing; per-corner comparison table
  plots.py       figures (each returns a matplotlib Figure)
  __main__.py    command line
tests/           pytest on synthetic laps with known answers
analysis.ipynb   Monaco 2022 case study
```

## Limitations

- **Sampling rate.** Car data comes in about every 240 ms (~4 Hz), which is 5–20 m of track depending on speed.
  Braking-point differences smaller than that are noise, and per-corner time splits are good to roughly
  ±0.05 s. The full-lap gap is exact.
- **The brake signal is on/off,** not pressure. Trail-braking and full braking look the same.
- **One lap per driver.** A single qualifying lap can be unusual. Averaging across sessions would show
  stable driving-style differences.
