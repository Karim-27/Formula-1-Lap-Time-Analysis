"""Finding braking zones, matching them between two laps, and measuring each corner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BrakingZone:
    """A continuous stretch of brake application. Indices are inclusive row positions."""

    start: int
    end: int
    start_m: float
    end_m: float

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


@dataclass(frozen=True)
class CornerMetrics:
    brake_point_m: float
    brake_distance_m: float
    min_speed_kph: float
    apex_m: float
    throttle_pickup_m: float | None


def find_braking_zones(tel: pd.DataFrame, min_samples: int = 2) -> list[BrakingZone]:
    """Return every run of `Brake == True` at least `min_samples` long.

    Single-sample blips are usually noise (a brush of the pedal), not a corner.
    """
    brake = tel["Brake"].to_numpy(dtype=bool)
    # Pad with False so zones touching either end of the lap still have a rising and falling edge.
    edges = np.diff(np.concatenate(([False], brake, [False])).astype(int))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    dist = tel["Distance"].to_numpy()
    return [
        BrakingZone(int(s), int(e), float(dist[s]), float(dist[e]))
        for s, e in zip(starts, ends, strict=True)
        if e - s + 1 >= min_samples
    ]


def match_zones(
    zones_a: list[BrakingZone],
    zones_b: list[BrakingZone],
    lap_length_a: float,
    lap_length_b: float,
    tolerance: float = 0.015,
) -> list[tuple[BrakingZone, BrakingZone]]:
    """Pair up braking zones from two laps by where they are on track.

    Positions are compared as a fraction of each lap's length, since two drivers' integrated
    distances differ by a few metres. Zones further apart than `tolerance` (1.5% of a lap,
    ~50 m in Monaco) stay unpaired, so a stray brake tap by one driver cannot shift every
    comparison after it, which is what happens when zones are paired by index.
    """
    pairs = []
    j = 0
    for za in zones_a:
        pa = za.start_m / lap_length_a
        # Zones are sorted by distance, so we only ever move forward through B.
        while j < len(zones_b) and zones_b[j].start_m / lap_length_b < pa - tolerance:
            j += 1
        if j < len(zones_b) and abs(zones_b[j].start_m / lap_length_b - pa) <= tolerance:
            pairs.append((za, zones_b[j]))
            j += 1
    return pairs


def throttle_pickup(
    tel: pd.DataFrame, after: int, until: int, threshold: float = 20.0, hold: int = 2
) -> float | None:
    """Distance where the driver gets back on the power after the apex.

    The first sample after row `after` where throttle reaches `threshold` % and stays there for
    `hold` samples (a hysteresis check, so a flick of the pedal doesn't count). `None` if the
    driver never commits to the throttle before row `until`.
    """
    thr = tel["Throttle"].to_numpy()[after : until + 1]
    above = thr >= threshold
    for i in range(len(above) - hold + 1):
        if above[i : i + hold].all():
            return float(tel["Distance"].iloc[after + i])
    return None


def corner_metrics(tel: pd.DataFrame, zone: BrakingZone, next_zone_start: int | None = None) -> CornerMetrics:
    """Measure one corner: from the braking point to the start of the next braking zone."""
    stop = (next_zone_start - 1) if next_zone_start is not None else len(tel) - 1
    window = tel.iloc[zone.start : stop + 1]
    apex_row = zone.start + int(np.argmin(window["Speed"].to_numpy()))
    return CornerMetrics(
        brake_point_m=zone.start_m,
        brake_distance_m=zone.length_m,
        min_speed_kph=float(tel["Speed"].iloc[apex_row]),
        apex_m=float(tel["Distance"].iloc[apex_row]),
        throttle_pickup_m=throttle_pickup(tel, apex_row, stop),
    )


def label_corners(
    brake_points_m: list[float], circuit_corners: pd.DataFrame | None, max_gap_m: float = 400
) -> list[str]:
    """Name each braking zone after the first marked corner after it, e.g. 'T10'.

    `circuit_corners` is FastF1's `session.get_circuit_info().corners`. Falls back to 'C1', 'C2', ...
    """
    if circuit_corners is None or circuit_corners.empty:
        return [f"C{i + 1}" for i in range(len(brake_points_m))]
    dists = circuit_corners["Distance"].to_numpy()
    letters = circuit_corners["Letter"].fillna("")
    names = [f"T{n}{letter}" for n, letter in zip(circuit_corners["Number"], letters, strict=True)]
    labels = []
    for i, bp in enumerate(brake_points_m):
        ahead = np.flatnonzero((dists >= bp) & (dists <= bp + max_gap_m))
        labels.append(names[ahead[0]] if len(ahead) else f"C{i + 1}")
    return labels
