"""Tests on synthetic laps, so they run offline and the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from f1_analysis import compare_laps, find_braking_zones, match_zones, prepare, time_gap
from f1_analysis.corners import label_corners, throttle_pickup

STEP = 10.0  # metres between samples


def make_lap(corners, length=3000.0, top=300.0, slow_scale=1.0, extra_brake_at=None):
    """A lap with a V-shaped speed dip at each corner start distance.

    `slow_scale` multiplies minimum corner speed, so < 1 makes a driver slower in the corners only.
    """
    dist = np.arange(0, length + STEP, STEP)
    speed = np.full_like(dist, top)
    brake = np.zeros_like(dist, dtype=bool)
    throttle = np.full_like(dist, 100.0)
    for c in corners:
        brake_zone = (dist >= c) & (dist < c + 100)  # brake for 100 m
        exit_zone = (dist >= c + 100) & (dist < c + 250)
        speed[brake_zone] = np.linspace(top, 100 * slow_scale, brake_zone.sum())
        speed[exit_zone] = np.linspace(100 * slow_scale, top, exit_zone.sum())
        brake[brake_zone] = True
        throttle[brake_zone] = 0.0
        throttle[exit_zone & (dist < c + 120)] = 0.0
    if extra_brake_at is not None:
        brake[(dist >= extra_brake_at) & (dist < extra_brake_at + 3 * STEP)] = True
    seconds = np.concatenate(([0.0], np.cumsum(STEP / (speed[1:] / 3.6))))
    df = pd.DataFrame({"Distance": dist, "Speed": speed, "Throttle": throttle, "Brake": brake, "Seconds": seconds})
    return prepare(df)


CORNERS = [500.0, 1200.0, 2200.0]


def test_finds_one_zone_per_corner():
    zones = find_braking_zones(make_lap(CORNERS))
    assert [z.start_m for z in zones] == CORNERS
    assert all(z.length_m == pytest.approx(90.0) for z in zones)


def test_ignores_single_sample_blips():
    tel = make_lap(CORNERS)
    tel.loc[150, "Brake"] = True
    assert len(find_braking_zones(tel)) == len(CORNERS)


def test_zone_at_end_of_lap_is_found():
    tel = make_lap(CORNERS)
    tel.loc[len(tel) - 3 :, "Brake"] = True
    assert find_braking_zones(tel)[-1].end == len(tel) - 1


def test_extra_braking_zone_does_not_shift_matching():
    a, b = make_lap(CORNERS), make_lap(CORNERS, extra_brake_at=800.0)
    za, zb = find_braking_zones(a), find_braking_zones(b)
    assert len(zb) == len(za) + 1
    pairs = match_zones(za, zb, 3000.0, 3000.0)
    assert [(x.start_m, y.start_m) for x, y in pairs] == [(c, c) for c in CORNERS]


def test_identical_laps_have_zero_gap():
    tel = make_lap(CORNERS)
    assert np.allclose(time_gap(tel, tel)["Gap_s"], 0.0)


def test_time_gained_per_corner_adds_up_to_lap_gap():
    a, b = make_lap(CORNERS), make_lap(CORNERS, slow_scale=0.9)
    cmp = compare_laps(a, b, "A", "B")
    assert cmp.lap_time_gap_s > 0  # B is slower
    assert (cmp.corners["Time_gained_s"] > 0).all()  # A gains in every corner
    assert list(cmp.corners["Min_speed_delta"]) == pytest.approx([10.0] * len(CORNERS))
    run_to_first_corner = np.interp(CORNERS[0], cmp.gap["Distance"], cmp.gap["Gap_s"])
    total = run_to_first_corner + cmp.corners["Time_gained_s"].sum()
    assert total == pytest.approx(cmp.lap_time_gap_s, abs=1e-6)


def test_throttle_pickup_needs_a_sustained_press():
    tel = make_lap(CORNERS)
    zone = find_braking_zones(tel)[0]
    apex = zone.end
    assert throttle_pickup(tel, apex, apex + 20) == pytest.approx(620.0)
    tel.loc[apex + 1, "Throttle"] = 50.0  # one-sample flick before the real pickup
    assert throttle_pickup(tel, apex, apex + 20) == pytest.approx(620.0)
    assert throttle_pickup(tel, apex, apex + 1) is None


def test_corner_labels_use_circuit_info():
    circuit = pd.DataFrame({"Number": [1, 5], "Letter": ["", "A"], "Distance": [560.0, 1290.0]})
    assert label_corners([500.0, 1200.0, 2200.0], circuit) == ["T1", "T5A", "C3"]
    assert label_corners([500.0], None) == ["C1"]


def test_summary_names_the_biggest_corner():
    cmp = compare_laps(make_lap(CORNERS), make_lap(CORNERS, slow_scale=0.9), "LEC", "SAI")
    assert cmp.summary().startswith("LEC was")


def test_gap_ends_on_official_lap_time_difference():
    full_a, full_b = make_lap(CORNERS), make_lap(CORNERS, slow_scale=0.9)

    def sampled(tel):
        # Like real ~4 Hz data: no sample exactly on the start or finish line.
        out = tel.iloc[1:-1].reset_index(drop=True)
        out["Distance"] -= out["Distance"].iloc[0]  # add_distance() counts from the first sample
        out.attrs["lap_time_s"] = tel["Seconds"].iloc[-1]
        return out

    cmp = compare_laps(sampled(full_a), sampled(full_b))
    official = full_b["Seconds"].iloc[-1] - full_a["Seconds"].iloc[-1]
    assert cmp.lap_time_gap_s == pytest.approx(official)
