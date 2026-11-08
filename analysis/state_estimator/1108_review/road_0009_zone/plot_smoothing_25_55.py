"""Compare raw and smoothed distance/speed in the 25-55 s road_0009 interval."""

from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "road_0009_1108_15_60_tracker_zones_state.csv"
OUTPUT_IMAGE = HERE / "road_0009_25_55_smoothing_comparison.png"
OUTPUT_DATA = HERE / "road_0009_25_55_smoothing_comparison.csv"
START_S, END_S = 25.0, 55.0
TRACKS = {28: "#28", 33: "#33", 42: "#42"}
COLORS = {28: "#008f8c", 33: "#d17b18", 42: "#7551b5"}


def raw_trend_speed(times, distances):
    """Causal 3 s least-squares slope of unfiltered distance, in km/h."""
    window = deque()
    output = []
    for time_s, distance_m in zip(times, distances):
        window.append((time_s, distance_m))
        while window and time_s - window[0][0] > 3.0:
            window.popleft()
        if len(window) < 2:
            output.append(np.nan)
            continue
        t = np.asarray([item[0] for item in window])
        d = np.asarray([item[1] for item in window])
        centered_t = t - t.mean()
        denominator = np.dot(centered_t, centered_t)
        output.append(
            3.6 * np.dot(centered_t, d - d.mean()) / denominator
            if denominator > 0 else np.nan
        )
    return output


def main():
    source = pd.read_csv(SOURCE)
    selected = []
    for track_id in TRACKS:
        track = source.loc[
            (source.track_id == track_id) & (source.matched == 1)
        ].sort_values("source_time_s").copy()
        track["raw_instant_speed_kmh"] = (
            track.raw_distance_m.diff() / track.source_time_s.diff() * 3.6
        )
        consecutive_and_measured = (
            (track.source_frame.diff() == 1)
            & (track.distance_extrapolated == 0)
            & (track.distance_extrapolated.shift() == 0)
        )
        track.loc[~consecutive_and_measured, "raw_instant_speed_kmh"] = np.nan
        track["raw_trend_speed_kmh"] = raw_trend_speed(
            track.source_time_s, track.raw_distance_m
        )
        track = track.loc[
            (track.source_time_s >= START_S)
            & (track.source_time_s < END_S)
            & (track.distance_extrapolated == 0)
        ].copy()
        selected.append(track)

    data = pd.concat(selected, ignore_index=True)
    data = data.rename(columns={
        "filtered_relative_speed_kmh": "smoothed_trend_speed_kmh"
    })
    columns = [
        "source_frame", "source_time_s", "track_id", "class_name",
        "contact_y_px", "raw_distance_m", "smoothed_distance_m",
        "raw_instant_speed_kmh", "raw_trend_speed_kmh",
        "smoothed_trend_speed_kmh",
    ]
    data[columns].to_csv(OUTPUT_DATA, index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(
        3, 1, figsize=(13, 10), sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1, 1]},
    )
    fig.suptitle(
        "Distance and relative speed: raw vs smoothed | road_0009, 25–55 s",
        fontsize=16, fontweight="bold",
    )

    clipped_count = 0
    for track_id, label in TRACKS.items():
        track = data.loc[data.track_id == track_id]
        time_s = track.source_time_s
        color = COLORS[track_id]
        axes[0].scatter(
            time_s, track.raw_distance_m, s=10, color=color, alpha=0.35,
            rasterized=True,
        )
        axes[0].plot(
            time_s, track.smoothed_distance_m, color=color, lw=2.1,
            label="Car " + label,
        )
        raw_speed = track.raw_instant_speed_kmh
        clipped_count += int((raw_speed.abs() > 250).sum())
        axes[1].scatter(
            time_s, raw_speed, s=12, color=color, alpha=0.40,
            rasterized=True,
        )
        axes[1].plot(
            time_s, track.smoothed_trend_speed_kmh, color=color, lw=1.8,
        )
        axes[2].plot(
            time_s, track.raw_trend_speed_kmh, color=color, lw=1.2,
            ls="--", alpha=0.65,
        )
        axes[2].plot(
            time_s, track.smoothed_trend_speed_kmh, color=color, lw=2.0,
        )

    axes[0].set_ylabel("Forward distance (m)")
    axes[0].set_ylim(0, 40)
    axes[0].set_title("Dots: raw box-bottom distance   |   Lines: current smoothed distance", loc="left")
    axes[0].legend(ncol=3, frameon=False, loc="upper right")

    axes[1].set_ylabel("Relative speed (km/h)")
    axes[1].set_ylim(-250, 250)
    axes[1].set_title(
        "Dots: adjacent-frame raw difference   |   Lines: current smoothed estimate",
        loc="left",
    )
    axes[1].text(
        0.01, 0.96, f"{clipped_count} raw spikes beyond ±250 km/h",
        transform=axes[1].transAxes, va="top", color="#555555", fontsize=9,
    )

    axes[2].set_ylabel("Relative speed (km/h)")
    axes[2].set_ylim(-100, 100)
    axes[2].set_title(
        "Same 3 s trend window: raw distance (dashed) vs smoothed distance (solid)",
        loc="left",
    )
    axes[2].set_xlabel("Source video time (s)")
    axes[2].legend(
        handles=[
            Line2D([0], [0], color="#555555", ls="--", label="Raw 3 s trend"),
            Line2D([0], [0], color="#555555", lw=2, label="Current smoothed 3 s trend"),
        ],
        ncol=2, frameon=False, loc="upper right",
    )
    for axis in axes:
        axis.set_xlim(START_S, END_S)
        axis.set_xticks(np.arange(START_S, END_S + 0.1, 5))
        axis.grid(axis="both", color="#e1e5e9", lw=0.7)
        axis.set_axisbelow(True)
    for axis in axes[1:]:
        axis.axhline(0, color="#555555", lw=0.8)

    fig.tight_layout(rect=(0.015, 0.08, 0.99, 0.96))
    fig.text(
        0.5, 0.025,
        "Only current detections below the y=202 px cutoff are plotted. "
        "Distance calibration is provisional; these are not ground-truth errors.",
        ha="center", fontsize=9, color="#555555",
    )
    fig.savefig(OUTPUT_IMAGE, dpi=180, facecolor="white")
    plt.close(fig)
    print(OUTPUT_IMAGE)
    print(OUTPUT_DATA)
    print("rows:", len(data), "raw speed spikes beyond chart range:", clipped_count)


if __name__ == "__main__":
    main()
