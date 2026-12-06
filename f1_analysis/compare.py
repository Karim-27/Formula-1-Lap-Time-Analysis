"""Comparing two drivers' laps: the running time gap and a per-corner table."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .corners import corner_metrics, find_braking_zones, label_corners, match_zones


@dataclass
class Comparison:
    """Result of `compare_laps`. Driver A is the reference; positive numbers favour A."""

    driver_a: str
    driver_b: str
    gap: pd.DataFrame      # Distance (on A's lap) and Gap_s = how far B is behind A at that point
    corners: pd.DataFrame  # one row per matched corner
    lap_time_gap_s: float  # B's lap time minus A's (official timing when available)

    def summary(self, top: int = 3) -> str:
        """A few sentences saying where the lap time gap came from."""
        leader, trailer = (self.driver_a, self.driver_b) if self.lap_time_gap_s >= 0 else (self.driver_b, self.driver_a)
        lines = [f"{leader} was {abs(self.lap_time_gap_s):.3f} s faster than {trailer} over the lap."]
        ranked = self.corners.reindex(self.corners["Time_gained_s"].abs().sort_values(ascending=False).index)
        for _, row in ranked.head(top).iterrows():
            who = self.driver_a if row["Time_gained_s"] > 0 else self.driver_b
            lines.append(
                f"  {row['Corner']}: {who} gained {abs(row['Time_gained_s']):.3f} s "
                f"(min speed {row['Min_speed_A']:.0f} vs {row['Min_speed_B']:.0f} km/h)"
            )
        return "\n".join(lines)


def _anchored(tel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distance and time arrays pinned to the timing line at both ends.

    Car samples arrive every ~240 ms, so the first one comes slightly after the lap starts and the
    last one slightly before it ends. When the official lap time is known (`attrs["lap_time_s"]`),
    add the start line (0 m, 0 s) and the finish line (lap time, distance extrapolated at the last
    speed), so the running gap ends exactly on the official lap-time difference.
    """
    dist = tel["Distance"].to_numpy(dtype=float)
    secs = tel["Seconds"].to_numpy(dtype=float)
    lap_time = tel.attrs.get("lap_time_s")
    if lap_time is None:
        return dist, secs
    speed = tel["Speed"].to_numpy(dtype=float) / 3.6
    dist = dist + speed[0] * secs[0]  # add_distance() starts counting at the first sample
    finish = dist[-1] + speed[-1] * max(lap_time - secs[-1], 0.0)
    return np.concatenate(([0.0], dist, [finish])), np.concatenate(([0.0], secs, [lap_time]))


def time_gap(tel_a: pd.DataFrame, tel_b: pd.DataFrame) -> pd.DataFrame:
    """How far B is behind A (in seconds) at every point of A's lap.

    B's distance is rescaled to A's lap length first, so both laps start and finish at the same
    place even though their integrated distances differ by a few metres.
    """
    dist_a, secs_a = _anchored(tel_a)
    dist_b, secs_b = _anchored(tel_b)
    dist_b = dist_b * (dist_a[-1] / dist_b[-1])
    return pd.DataFrame({"Distance": dist_a, "Gap_s": np.interp(dist_a, dist_b, secs_b) - secs_a})


def compare_laps(
    tel_a: pd.DataFrame,
    tel_b: pd.DataFrame,
    driver_a: str = "A",
    driver_b: str = "B",
    circuit_corners: pd.DataFrame | None = None,
) -> Comparison:
    """Compare two laps corner by corner.

    Each corner's segment runs from A's braking point to A's next braking point, so it includes the
    exit and the straight that follows (where a good exit pays off). Summed over all segments plus
    the run to the first corner, `Time_gained_s` adds up to the gap at the end of the lap.
    """
    zones_a, zones_b = find_braking_zones(tel_a), find_braking_zones(tel_b)
    pairs = match_zones(zones_a, zones_b, tel_a["Distance"].iloc[-1], tel_b["Distance"].iloc[-1])
    gap = time_gap(tel_a, tel_b)

    def gap_at(distance_m: float) -> float:
        return float(np.interp(distance_m, gap["Distance"], gap["Gap_s"]))

    labels = label_corners([za.start_m for za, _ in pairs], circuit_corners)
    rows = []
    for k, ((za, zb), label) in enumerate(zip(pairs, labels, strict=True)):
        next_a = pairs[k + 1][0].start if k + 1 < len(pairs) else None
        next_b = pairs[k + 1][1].start if k + 1 < len(pairs) else None
        ma, mb = corner_metrics(tel_a, za, next_a), corner_metrics(tel_b, zb, next_b)
        seg_end_m = pairs[k + 1][0].start_m if k + 1 < len(pairs) else gap["Distance"].iloc[-1]
        rows.append({
            "Corner": label,
            "Distance_m": round(za.start_m),
            "Brake_point_A": ma.brake_point_m, "Brake_point_B": mb.brake_point_m,
            "Brake_dist_A": ma.brake_distance_m, "Brake_dist_B": mb.brake_distance_m,
            "Min_speed_A": ma.min_speed_kph, "Min_speed_B": mb.min_speed_kph,
            "Throttle_A": ma.throttle_pickup_m, "Throttle_B": mb.throttle_pickup_m,
            "Time_gained_s": gap_at(seg_end_m) - gap_at(za.start_m),
        })
    corners = pd.DataFrame(rows)
    if not corners.empty:
        corners["Min_speed_delta"] = corners["Min_speed_A"] - corners["Min_speed_B"]
        corners["Brake_point_delta"] = corners["Brake_point_A"] - corners["Brake_point_B"]

    return Comparison(driver_a, driver_b, gap, corners, float(gap["Gap_s"].iloc[-1]))
