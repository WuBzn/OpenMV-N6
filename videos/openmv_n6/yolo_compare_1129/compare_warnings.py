"""Run M6 on the board's boxes and on the desktop arms' boxes, compare the warnings.

    python -B videos/openmv_n6/yolo_compare_1129/compare_warnings.py [arm ...]   (from the repo root)

Arms (only the boxes differ; frames, t_ms, IMU reads and code/M6 Warning/
m6_warning_256.py are the same):
  board   the trip's own road_NNNN_detections.csv (the 192 model on the 192 trips)
  v2_256  detect_desktop.py v2_256: the board's 256x160 int8 model on the JPEGs
  pt_640  detect_desktop.py pt_640: the same training data at 640x640, FP32

Prints per trip and arm the box and track counts, CIPV class changes and
width jitter, frames and onsets per level, then every warning event: onsets
of any arm within EVENT_SECONDS of each other, with what each arm did there.
Writes onsets.csv, events.csv and frames.pkl (per frame level, CIPV, range,
lambda_c; for picking segments) next to this script.
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "code/M7 Replay")
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m5_cipv_replay as m5r  # noqa: E402
import m6_warning_replay as w  # noqa: E402

HERE = Path(__file__).resolve().parent
V = Path("videos/openmv_n6")
TRIPS = [V / "1119_m0_recorder_192", V / "1119_m0_recorder_256",
         V / "1121_m2_tracker_192", V / "1121_m2_tracker_256"]
ARMS = tuple(sys.argv[1:]) or ("board", "v2_256", "pt_640")
EVENT_SECONDS = 2.0  # Onsets this close (any arm) are one event.


def detections(arm, trip, prefix):
    if arm == "board":
        return m1.load_detections(prefix)
    return m1.load_detections(str(HERE / arm / trip.name / Path(prefix).name))


def run(arm, trip):
    """Per frame records and onsets of one arm on one trip."""
    m6 = w.load_m6()
    size = m0.frame_size(m0.load_meta(trip))
    pipeline = w.WarningPipeline(m6)
    widths = w.Widths(m6, size[0])
    frames, onsets, confirmed, boxes = [], [], set(), 0
    for prefix in m0.clip_prefixes(trip):
        clip = m0.clip_number(prefix)
        dets, imu = detections(arm, trip, prefix), m5r.load_imu(prefix)
        for row in m0.read_rows(prefix + "_frames.csv"):
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            found = dets.get(frame, [])
            boxes += len(found)
            previous = pipeline.warning.level
            tracks, _, _ = pipeline.step(t_ms, found, imu.get(frame, []), size)
            ttc, cipv, warning = pipeline.ttc, pipeline.cipv, pipeline.warning
            widths.add(t_ms, tracks)
            confirmed.update(t.id for t in tracks if t.confirmed)
            track = next((t for t in tracks if t.id == cipv.id), None)
            geometry = cipv.geometry.get(cipv.id)
            frames.append(dict(
                clip=clip, frame=frame, t=t_ms / 1000.0, level=warning.level, cipv=cipv.id,
                state=cipv.state, cls=None if track is None else track.class_id,
                width=None if track is None else m6.scale_width(track, size[0]),
                range=None if geometry is None else geometry[1],
                gap=None if geometry is None else geometry[0],
                lam_c=warning.lambda_c, inside=cipv.id in cipv.inside))
            if warning.level > previous:
                scale = ttc.filters.get(cipv.id)
                onsets.append(dict(
                    clip=clip, frame=frame, t=t_ms / 1000.0, level=warning.level,
                    cipv=cipv.id, label=m1.LABELS[track.class_id] if track else "?",
                    ttc=scale.ttc(), ttc_c=w.ttc_of(warning.lambda_c), range=cipv.range_m,
                    kmh=cipv.range_m * scale.lam * 3.6))
    for onset in onsets:
        onset["ref"] = widths.reference_ttc(onset["cipv"], int(round(onset["t"] * 1000)))
    return dict(frames=frames, onsets=onsets, confirmed=len(confirmed), boxes=boxes)


def stats(result):
    """Summary numbers of one arm on one trip."""
    frames = result["frames"]
    measured = [f for f in frames if f["cipv"] is not None and f["state"] == 1]
    flips = jumps = switches = 0
    steps = []
    for a, b in zip(frames, frames[1:]):
        if b["cipv"] is not None and a["cipv"] is not None and b["cipv"] != a["cipv"]:
            switches += 1
        if b["cipv"] is None or a["cipv"] != b["cipv"]:
            continue
        if a["cls"] is not None and b["cls"] is not None and a["cls"] != b["cls"]:
            flips += 1
        if a["width"] and b["width"]:
            step = abs(math.log(b["width"] / a["width"]))
            steps.append(step)
            jumps += step > 0.2
    levels = [sum(f["level"] == k for f in frames) for k in (1, 2)]
    onsets = [sum(o["level"] == k for o in result["onsets"]) for k in (1, 2)]
    return dict(frames=len(frames), boxes_per_frame=result["boxes"] / max(len(frames), 1),
                tracks=result["confirmed"], cipv_frames=len(measured), switches=switches,
                class_changes=flips, width_step_med=float(np.median(steps)) if steps else 0,
                width_step_p90=float(np.percentile(steps, 90)) if steps else 0,
                width_jumps=jumps, l1_frames=levels[0], l2_frames=levels[1],
                l1_onsets=onsets[0], l2_onsets=onsets[1])


def events(results, trip):
    """Onsets of all arms grouped by time; per arm what it did around them."""
    onsets = sorted(((o["t"], arm, o) for arm in ARMS for o in results[(trip, arm)]["onsets"]),
                    key=lambda item: item[0])
    groups = []
    for t, arm, onset in onsets:
        if groups and t - groups[-1][0] <= EVENT_SECONDS:
            groups[-1][1].append((arm, onset))
        else:
            groups.append((t, [(arm, onset)]))
    table = []
    for t0, members in groups:
        t1 = max(o["t"] for _, o in members)
        row = dict(t0=t0, clip=members[0][1]["clip"], frame=members[0][1]["frame"])
        for arm in ARMS:
            mine = [o for a, o in members if a == arm]
            window = [f for f in results[(trip, arm)]["frames"]
                      if t0 - EVENT_SECONDS <= f["t"] <= t1 + EVENT_SECONDS]
            top = max((f["level"] for f in window), default=0)
            if mine:
                first = mine[0]
                row[arm] = "L%d %+.1fs %s #%d %.1fm TTCc %s ref %s" % (
                    max(o["level"] for o in mine), first["t"] - t0, first["label"],
                    first["cipv"], first["range"], w._seconds(first["ttc_c"]),
                    w._seconds(first["ref"]))
            else:
                row[arm] = "(already L%d)" % top if top else "-"
            row[arm + "_level"] = max([o["level"] for o in mine] + [0])
        table.append(row)
    return table


def main():
    jobs = [(trip, arm) for trip in TRIPS for arm in ARMS]
    with ProcessPoolExecutor() as pool:  # One job per (trip, arm), single-threaded each.
        results = dict(zip(jobs, pool.map(run, [a for _, a in jobs], [t for t, _ in jobs])))
    lines = []
    keys = ("boxes_per_frame", "tracks", "cipv_frames", "switches", "class_changes",
            "width_step_med", "width_step_p90", "width_jumps", "l1_frames", "l2_frames",
            "l1_onsets", "l2_onsets")
    with open(HERE / "onsets.csv", "w", newline="") as f_on, \
            open(HERE / "events.csv", "w", newline="") as f_ev:
        on_writer = csv.writer(f_on)
        on_writer.writerow(("trip", "arm", "clip", "frame", "t", "level", "cipv", "label",
                            "ttc", "ttc_c", "ref", "range", "kmh"))
        ev_writer = csv.writer(f_ev)
        ev_writer.writerow(("trip", "clip", "frame", "t") + ARMS)
        for trip in TRIPS:
            lines.append("== %s (%d frames)" % (trip.name, len(results[(trip, "board")]["frames"])))
            lines.append("  %-8s " % "arm" + " ".join("%14s" % k for k in keys))
            for arm in ARMS:
                s = stats(results[(trip, arm)])
                lines.append("  %-8s " % arm + " ".join(
                    ("%14.3f" if isinstance(s[k], float) else "%14d") % s[k] for k in keys))
                for o in results[(trip, arm)]["onsets"]:
                    on_writer.writerow((trip.name, arm, o["clip"], o["frame"], "%.2f" % o["t"],
                                        o["level"], o["cipv"], o["label"], w._seconds(o["ttc"]),
                                        w._seconds(o["ttc_c"]), w._seconds(o["ref"]),
                                        "%.1f" % o["range"], "%.0f" % o["kmh"]))
            lines.append("  events (onsets within %.0f s; offset from the first onset):"
                         % EVENT_SECONDS)
            for row in events(results, trip):
                lines.append("    c%d f%d" % (row["clip"], row["frame"]))
                for arm in ARMS:
                    lines.append("      %-7s %s" % (arm, row[arm]))
                ev_writer.writerow((trip.name, row["clip"], row["frame"], "%.2f" % row["t0"])
                                   + tuple(row[arm] for arm in ARMS))
    text = "\n".join(lines)
    print(text)
    (HERE / "summary.txt").write_text(text + "\n", encoding="utf-8")
    with open(HERE / "frames.pkl", "wb") as f:
        pickle.dump({(trip.name, arm): results[(trip, arm)]["frames"]
                     for trip in TRIPS for arm in ARMS}, f)


if __name__ == "__main__":
    main()
