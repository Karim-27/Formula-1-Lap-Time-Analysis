"""Command line: python -m f1_analysis 2022 Monaco Q LEC SAI [--save out/]"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import compare_laps, fastest_lap_telemetry, load_session, plots


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m f1_analysis", description="Compare two drivers' fastest laps.")
    p.add_argument("year", type=int)
    p.add_argument("gp", help="Grand Prix name or round, e.g. Monaco")
    p.add_argument("session", help="Q, R, S, FP1, ...")
    p.add_argument("driver_a", help="three-letter code, e.g. LEC (the reference)")
    p.add_argument("driver_b", help="three-letter code, e.g. SAI")
    p.add_argument("--save", type=Path, help="write the corner table (CSV) and figures (PNG) here")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    session = load_session(args.year, args.gp, args.session)
    tel_a = fastest_lap_telemetry(session, args.driver_a)
    tel_b = fastest_lap_telemetry(session, args.driver_b)
    cmp = compare_laps(tel_a, tel_b, args.driver_a, args.driver_b, session.get_circuit_info().corners)

    with pd.option_context("display.max_columns", None, "display.width", 200, "display.float_format", "{:.2f}".format):
        print(cmp.corners[["Corner", "Min_speed_A", "Min_speed_B", "Brake_point_delta", "Time_gained_s"]])
    print()
    print(cmp.summary())

    if args.no_plots and not args.save:
        return
    import matplotlib.pyplot as plt

    figs = {"speed_and_gap": plots.speed_and_gap(tel_a, tel_b, cmp), "time_by_corner": plots.time_by_corner(cmp)}
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        cmp.corners.to_csv(args.save / "corners.csv", index=False)
        for name, fig in figs.items():
            fig.savefig(args.save / f"{name}.png", dpi=120)
        print(f"\nSaved to {args.save}/")
    if not args.no_plots:
        plt.show()


if __name__ == "__main__":
    main()
