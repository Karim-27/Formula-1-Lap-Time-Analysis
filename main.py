"""Compare two drivers' fastest laps from one F1 session, corner by corner.

Example:
    python main.py 2022 Monaco Q LEC SAI
"""
import argparse

import pandas as pd

from src.corner_map import find_braking_points
from src.data_loader import load_session, get_fastest_lap
from src.diagnostics import run_diagnostics
from src.visualizations import plot_corner_speed, plot_delta, plot_throttle_brake


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int, help="season, e.g. 2022")
    parser.add_argument("gp", help="Grand Prix name or round number, e.g. Monaco")
    parser.add_argument("session", help="session code: Q, R, FP1, FP2, FP3, S, ...")
    parser.add_argument("driver1", help="three-letter driver code, e.g. LEC")
    parser.add_argument("driver2", help="three-letter driver code, e.g. SAI")
    parser.add_argument("--no-plots", action="store_true", help="print the corner table only")
    args = parser.parse_args()

    session = load_session(args.year, args.gp, args.session)
    d1_df = get_fastest_lap(session, args.driver1)
    d2_df = get_fastest_lap(session, args.driver2)

    diagnostic = run_diagnostics(d1_df, d2_df, find_braking_points(d1_df), find_braking_points(d2_df))

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.float_format", "{:.1f}".format)
    print(f"D1 = {args.driver1}, D2 = {args.driver2}. Positive deltas mean D1 has the higher value.")
    print(diagnostic)

    if not args.no_plots:
        plot_corner_speed(d1_df, d2_df, args.driver1, args.driver2)
        plot_delta(d1_df, d2_df, args.driver1, args.driver2)
        plot_throttle_brake(d1_df, d2_df, args.driver1, args.driver2)


if __name__ == "__main__":
    main()
