"""Figure: estimated 1/TTC in three approaches (garage, road by day, road at night).

    python -B report/scripts/plot_ttc_approach.py [png preview]

Replays the model_04 detections through code/M6 Warning/m6_warning_256.py in
memory and writes report/figures/ttc_approach.pdf. No log file is changed.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "M7 Replay"))
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m5_cipv_replay as m5r  # noqa: E402
import m6_warning_replay as m6r  # noqa: E402

V = ROOT / "videos" / "openmv_n6"
DETECTIONS = V / "yolo_compare_1129" / "m04_256"
PANELS = [(V / "1121_m4_ttc_parkinglot_test" / "car_approach", 211, "(a) Parked car, garage"),
          (V / "1130_m6_warning_256", 210, "(b) Motorcycle, road, day"),
          (V / "1204_m1_recorder_256", 276, "(c) Car, road, night")]
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def replay(trip, track_id):
    """[(t, lam, sigma, reference)] on the track's measured frames and
    {level: t of its first warning}."""
    m6 = m6r.load_m6()
    size = m0.frame_size(m0.load_meta(trip))
    pipeline, widths = m6r.WarningPipeline(m6), m6r.Widths(m6, size[0])
    samples, onsets = [], {}
    for prefix in m0.clip_prefixes(trip):
        detections = m1.load_detections(str(DETECTIONS / trip.name / Path(prefix).name))
        imu = m5r.load_imu(prefix)
        for row in m0.read_rows(prefix + "_frames.csv"):
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            before = pipeline.warning.level
            tracks, _, _ = pipeline.step(t_ms, detections.get(frame, []), imu.get(frame, []), size)
            widths.add(t_ms, tracks)
            scale = pipeline.ttc.filters.get(track_id)
            if scale is not None and pipeline.ttc.status.get(track_id) == 1:
                samples.append((t_ms, scale.lam, scale.sigma_lambda()))
            if pipeline.warning.level > before and pipeline.cipv.id == track_id:
                onsets.setdefault(pipeline.warning.level, t_ms)
    rows = []
    for t_ms, lam, sigma in samples:
        ttc = widths.reference_ttc(track_id, t_ms)
        rows.append((t_ms, lam, sigma, None if ttc is None else 1.0 / ttc))
    first = widths.widths[track_id][0][0] * 1000.0
    return rows, onsets, first


plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
for ax, (trip, track_id, title) in zip(axes, PANELS):
    rows, onsets, first = replay(trip, track_id)
    zero = min(onsets.values())
    t = [(r[0] - zero) / 1000.0 for r in rows]
    lam, low = [r[1] for r in rows], [r[1] - r[2] for r in rows]
    for ttc in (3, 2):
        ax.axhline(1 / ttc, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.fill_between(t, low, lam, color=BLUE, alpha=0.18, lw=0, zorder=2)
    ax.plot(t, lam, color=BLUE, lw=0.9, zorder=3, label=r"Filter estimate $\lambda$")
    ax.plot(t, low, color=BLUE, lw=2.0, zorder=4,
            label=r"Conservative value $\lambda_c=\lambda-\sigma_\lambda$")
    ref = [((r[0] - zero) / 1000.0, r[3]) for r in rows if r[3] is not None]
    ax.plot([p[0] for p in ref], [p[1] for p in ref], color=ORANGE, lw=1.6, ls=(0, (5, 1.5)),
            zorder=5, label="Reference (non-causal fit)")
    for level, t_ms in onsets.items():
        x = (t_ms - zero) / 1000.0
        ax.axvline(x, color=INK, lw=0.8, ymax=0.87, zorder=2)
        ax.text(x, 1.2, "L%d" % level, ha="right" if level == 1 else "left", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlim(-3.3, 1.08)
    ax.set_ylim(-0.4, 1.4)
    ax.set_xlabel("Time from the first warning (s)")
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(width=0.6, length=3)
    print(trip.name, track_id, "onsets", {k: round((v - zero) / 1000, 2) for k, v in onsets.items()},
          "first box", round((first - zero) / 1000, 2),
          "ref at the first warning", next((1 / r[3] for r in rows if r[0] == zero and r[3]), None))
axes[0].set_ylabel(r"1/TTC  (s$^{-1}$)")
for ttc in (3, 2):
    axes[-1].text(1.16, 1 / ttc, "TTC %d s" % ttc, fontsize=7.5, color=MUTED, va="center")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, -0.02), handlelength=2.4)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
out = ROOT / "report" / "figures" / "ttc_approach.pdf"
fig.savefig(out)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=200)
print(out)
