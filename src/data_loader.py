import os

import fastf1

CACHE_DIR = "cache"


def load_session(year, gp, session):
    # Cache downloads so re-running the same session is fast and works offline.
    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)
    session = fastf1.get_session(year, gp, session)
    session.load()
    return session

def get_fastest_lap(session, driver):
    lap = session.laps.pick_drivers(driver).pick_fastest()
    data = lap.get_car_data().add_distance()
    return data
