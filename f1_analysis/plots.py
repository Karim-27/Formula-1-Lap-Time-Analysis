"""Figures for a two-driver comparison. Every function returns a Figure; nothing calls plt.show()."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .compare import Comparison

COLOR_A, COLOR_B = "#E8002D", "#1F77B4"


def speed_and_gap(tel_a: pd.DataFrame, tel_b: pd.DataFrame, cmp: Comparison):
    """Speed traces on top, the running time gap below, corners marked on both."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(tel_a["Distance"], tel_a["Speed"], color=COLOR_A, lw=1.4, label=cmp.driver_a)
    ax1.plot(tel_b["Distance"], tel_b["Speed"], color=COLOR_B, lw=1.4, alpha=0.85, label=cmp.driver_b)
    ax1.set_ylabel("Speed (km/h)")
    ax1.set_title(f"{cmp.driver_a} vs {cmp.driver_b}: speed and running time gap")
    ax1.legend(loc="lower right")

    gap = cmp.gap
    ax2.plot(gap["Distance"], gap["Gap_s"], color="black", lw=1.2)
    ax2.fill_between(gap["Distance"], gap["Gap_s"], 0, where=gap["Gap_s"] >= 0, color=COLOR_A, alpha=0.25)
    ax2.fill_between(gap["Distance"], gap["Gap_s"], 0, where=gap["Gap_s"] < 0, color=COLOR_B, alpha=0.25)
    ax2.axhline(0, color="grey", lw=0.8)
    ax2.set_ylabel(f"{cmp.driver_a} ahead by (s)")
    ax2.set_xlabel("Distance (m)")

    ymax = ax1.get_ylim()[1]
    for _, row in cmp.corners.iterrows():
        for ax in (ax1, ax2):
            ax.axvline(row["Distance_m"], color="grey", lw=0.5, ls=":")
        ax1.text(row["Distance_m"], ymax, row["Corner"], fontsize=8, ha="center", va="bottom")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def time_by_corner(cmp: Comparison):
    """Bar chart of time gained (A over B) in each corner segment."""
    fig, ax = plt.subplots(figsize=(13, 4.5))
    vals = cmp.corners["Time_gained_s"]
    ax.bar(cmp.corners["Corner"], vals, color=[COLOR_A if v >= 0 else COLOR_B for v in vals])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Time gained (s)")
    ax.set_title(f"Where the lap was won: up = {cmp.driver_a} gained, down = {cmp.driver_b} gained")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def corner_zoom(tel_a: pd.DataFrame, tel_b: pd.DataFrame, cmp: Comparison, corner: str, before_m=150, after_m=250):
    """Speed, throttle and brake around one corner."""
    row = cmp.corners.set_index("Corner").loc[corner]
    lo, hi = row["Distance_m"] - before_m, row["Distance_m"] + after_m
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1]})
    for tel, color, name in ((tel_a, COLOR_A, cmp.driver_a), (tel_b, COLOR_B, cmp.driver_b)):
        seg = tel[(tel["Distance"] >= lo) & (tel["Distance"] <= hi)]
        axes[0].plot(seg["Distance"], seg["Speed"], color=color, lw=2, marker=".", label=name)
        axes[1].plot(seg["Distance"], seg["Throttle"], color=color, lw=2)
        axes[2].step(seg["Distance"], seg["Brake"].astype(int), color=color, where="post")
    axes[0].set_title(f"{corner}: {cmp.driver_a} gained {row['Time_gained_s']:+.3f} s (dots are telemetry samples)")
    axes[0].set_ylabel("Speed (km/h)")
    axes[0].legend()
    axes[1].set_ylabel("Throttle (%)")
    axes[2].set_ylabel("Brake")
    axes[2].set_yticks([0, 1])
    axes[2].set_xlabel("Distance (m)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
