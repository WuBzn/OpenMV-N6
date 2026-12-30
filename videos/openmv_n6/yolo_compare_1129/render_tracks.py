"""Render model comparison segments with the M2 tracks only (no CIPV, no warning).

    python -B videos/openmv_n6/yolo_compare_1129/render_tracks.py --only E1   (from the repo root)

The segments and arms of render_compare.py. Each arm's camera view shows its
confirmed M2 tracks as on the board ("car #3"; gray "pred" = no box in that
frame), with its box and track counts below. The tracker (code/M2 Tracking/
m2_tracker_256.py) runs from the trip's first frame without a reset, as on
the board; the "so far" counts start with the segment. Writes
<name>_tracks.mp4 and <name>_tracks.jpg next to this script.
"""
import argparse
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, "code/M7 Replay")
sys.path.insert(0, "videos/openmv_n6/m6_review_1128")
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m2_tracker_replay as m2r  # noqa: E402
import render_segments as rs  # noqa: E402
import render_compare as rc  # noqa: E402

INFO_H = 118  # White area under each camera view.


def track(arm, trip, parts):
    """{(clip, frame): record} of the M2 tracker on the arm's boxes."""
    tracker = m2r.load_tracker("m2_tracker_256")
    manager = tracker.TrackManager()
    size = m0.frame_size(m0.load_meta(trip))
    last_clip = max(c for c, _, _ in parts)
    records, last_t_ms = {}, None
    for prefix in m0.clip_prefixes(trip):
        clip = m0.clip_number(prefix)
        if clip > last_clip:
            break
        dets = rc.detections(arm, trip, prefix)
        for row in m0.read_rows(prefix + "_frames.csv"):
            f, t_ms = int(row["frame"]), int(row["t_ms"])
            dt = None if last_t_ms is None else (t_ms - last_t_ms) / 1000.0
            last_t_ms = t_ms
            found = dets.get(f, [])
            tracks = manager.step(found, size[0], size[1], dt)
            if any(c == clip and a <= f <= b for c, a, b in parts):
                records[(clip, f)] = dict(
                    t=t_ms / 1000.0, clip=clip, frame=f, size=size, boxes=len(found),
                    shown=m2r.snapshot(tracker, tracks, size),
                    tracks=[(t.id, t.class_id, t.matched) for t in tracks if t.confirmed])
    return records


def add_counts(seg):
    """Per record: track ids and class changes since the segment's start."""
    ids, last_class, changes = set(), {}, 0
    for rec in seg:
        for track_id, class_id, matched in rec["tracks"]:
            ids.add(track_id)
            if not matched:
                continue
            if track_id in last_class and last_class[track_id] != class_id:
                changes += 1
            last_class[track_id] = class_id
        rec["ids"], rec["changes"] = len(ids), changes


def info(rec, title, trip, seg_start, seg_end, fps, width):
    canvas = rs.Canvas(width, INFO_H)
    canvas.text(16, 28, title, 17, rs.TEXT, "ls", "bold")
    canvas.text(16, 50, "%s   clip %d   frame %d   t %.1f / %.1f s   %.1f fps" % (
        Path(trip).name, rec["clip"], rec["frame"], rec["t"] - seg_start, seg_end - seg_start,
        fps), 13, rs.MUTED)
    cv2.line(canvas.img, (16, 62), (width - 16, 62), rs.GRID, 1)
    predicted = sum(not matched for _, _, matched in rec["tracks"])
    rows = (("now", "%d boxes   %d tracks%s" % (
                rec["boxes"], len(rec["tracks"]),
                "  (%d predicted, no box)" % predicted if predicted else "")),
            ("so far", "%d track IDs   %d class changes" % (rec["ids"], rec["changes"])))
    for i, (key, value) in enumerate(rows):
        y = 86 + 22 * i
        canvas.text(16, y, key, 13, rs.MUTED)
        canvas.text(88, y, value, 14, rs.TEXT)
    return canvas.finish()


def render(name, trip, parts, arms=None):
    shown = rc.arms_of(trip, arms)
    records = {arm: track(arm, trip, parts) for arm in shown}
    items = []
    for clip, first, last in parts:
        jpegs = m0.mjpeg_frames(rs.mjpeg_path(trip, clip))
        items += [(clip, f, jpegs[f]) for f in range(first, last + 1)
                  if (clip, f) in records[shown[0]] and f < len(jpegs)]
    segs = {arm: [records[arm][(clip, f)] for clip, f, _ in items] for arm in shown}
    rc.close_gaps(segs)
    for seg in segs.values():
        add_counts(seg)
    seg = segs[shown[0]]
    fps = m0.rate_hz([int(rec["t"] * 1000) for rec in seg]) or 8.0
    width, height = seg[0]["size"]
    total_h = height + INFO_H
    out = rc.HERE / (name + "_tracks.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(out), (len(shown) * width, total_h), fps=fps, codec="libx264",
        pix_fmt_out="yuv420p", quality=None, macro_block_size=1, ffmpeg_log_level="error",
        output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
    writer.send(None)
    # Still: the frame where the arms' track counts differ most.
    key = max(range(len(seg)), key=lambda i: (
        max(len(segs[arm][i]["tracks"]) for arm in shown)
        - min(len(segs[arm][i]["tracks"]) for arm in shown), i))
    still = None
    try:
        for i, (clip, f, jpeg) in enumerate(items):
            columns = []
            for arm in shown:
                rec = segs[arm][i]
                img = cv2.resize(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR),
                                 (width, height))
                for box, color, label in rec["shown"]:
                    m1.draw_box(img, box, color, label)
                columns.append(np.vstack([img, info(rec, rc.ARM_TITLE[arm], trip, seg[0]["t"],
                                                    seg[-1]["t"], fps, width)]))
            frame = np.hstack(columns)
            for k in range(1, len(shown)):
                cv2.line(frame, (k * width, 0), (k * width, total_h - 1), rs.AXIS, 2)
            if i == key:
                still = frame
            writer.send(np.ascontiguousarray(frame[:, :, ::-1]).tobytes())
    finally:
        writer.close()
    # cv2.imwrite cannot open the non-ASCII repo path (桌面).
    (rc.HERE / (name + "_tracks.jpg")).write_bytes(cv2.imencode(".jpg", still)[1].tobytes())
    return out, len(items), fps


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", required=True)
    args = parser.parse_args()
    for name, trip, parts, *arms in rc.SEGMENTS:
        if not any(name.startswith(p) for p in args.only):
            continue
        out, count, fps = render(name, trip, parts, *arms)
        print("%s: %d frames at %.1f fps (%.0f s) -> %s" % (name, count, fps, count / fps, out))


if __name__ == "__main__":
    main()
