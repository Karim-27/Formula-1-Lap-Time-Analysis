"""Loading sessions and lap telemetry from FastF1."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Columns every function in this package relies on.
REQUIRED_COLUMNS = ("Distance", "Speed", "Throttle", "Brake", "Seconds")


def load_session(year: int, gp: str | int, kind: str, cache_dir: str | Path = "cache"):
    """Load a FastF1 session (laps + telemetry), caching downloads on disk."""
    import fastf1  # imported lazily so the analysis code can be used and tested offline

    fastf1.set_log_level("ERROR")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache_dir))
    session = fastf1.get_session(year, gp, kind)
    session.load(weather=False, messages=False)
    return session


def fastest_lap_telemetry(session, driver: str) -> pd.DataFrame:
    """Car telemetry for a driver's fastest lap, with distance and elapsed seconds added."""
    lap = session.laps.pick_drivers(driver).pick_fastest()
    if lap is None or (hasattr(lap, "empty") and lap.empty):
        raise ValueError(f"No timed lap found for {driver!r} in this session")
    tel = prepare(lap.get_car_data().add_distance())
    # Car samples arrive every ~240 ms, so the first and last ones miss the timing line by up to a
    # quarter second. Keep the official lap time for headline numbers.
    tel.attrs["lap_time_s"] = lap["LapTime"].total_seconds()
    return tel


def prepare(tel: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw telemetry frame: clean index, boolean brake, elapsed time in seconds."""
    tel = tel.reset_index(drop=True).copy()
    tel["Brake"] = tel["Brake"].astype(bool)
    tel["Throttle"] = tel["Throttle"].astype(float)
    if "Seconds" not in tel.columns:
        tel["Seconds"] = tel["Time"].dt.total_seconds()
    missing = [c for c in REQUIRED_COLUMNS if c not in tel.columns]
    if missing:
        raise ValueError(f"Telemetry is missing columns: {missing}")
    return tel
