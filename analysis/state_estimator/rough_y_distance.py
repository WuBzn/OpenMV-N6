"""Exploratory y-to-ground-distance fit from two November 7 road clips.

This is a visual estimate, not a measured camera calibration or FCW threshold.
Taiwan's lane-line specification says 4 m painted segments and 6 m gaps:
https://law.moj.gov.tw/LawClass/LawAll.aspx?PCode=K0040014 (Article 182).
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


HERE = Path(__file__).resolve().parent
VIDEO = HERE / "road_0005_1107_roll_corrected.mp4"
PREFIX = HERE / "road_0005_1107_y_distance_rough"

# road_0005 frame 0: near dash bottom/top, then next dash bottom/top.
# road_0016 at about source 28 s: a separate dash bottom/top. All y coordinates
# refer to the same 4.9-degree, 560x350 rectification.
OBSERVED_Y = np.array([215.0, 190.0, 176.0, 170.0, 201.0, 184.0])
DISTANCE_OFFSETS_M = np.array([0.0, 4.0, 10.0, 14.0, 0.0, 4.0])
CLIP_INDEX = np.array([0, 0, 0, 0, 1, 1])
IGNORE_ABOVE_Y = 160


def fit_mapping():
    # On a planar road, the exact pinhole mapping is a fractional linear
    # function of y. This approximate form drops its small additive term.
    def residual(parameters):
        near_0005, near_0016, scale, horizon_y = parameters
        near = np.where(CLIP_INDEX == 0, near_0005, near_0016)
        return horizon_y + scale / (near + DISTANCE_OFFSETS_M) - OBSERVED_Y

    result = least_squares(
        residual, [6.6, 8.4, 430.0, 149.0],
        bounds=([0.01, 0.01, 1.0, 0.0], [100.0, 100.0, 10000.0, 169.5]))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, result.fun


def main():
    capture = cv2.VideoCapture(str(VIDEO))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame.shape[:2] != (350, 560):
        raise ValueError("Expected the 560x350 corrected source frame")

    (near_0005, near_0016, scale, horizon_y), residual = fit_mapping()

    def distance(y):
        return scale / (y - horizon_y)

    with PREFIX.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("y_px", "approx_ground_forward_distance_m", "use"))
        for y in range(frame.shape[0]):
            if y < IGNORE_ABOVE_Y:
                writer.writerow((y, "", "ignore_far_or_unstable"))
            else:
                quality = "very_rough" if y < 170 else "rough"
                writer.writerow((y, round(distance(y), 1), quality))

    metadata = {
        "source_video": str(VIDEO.resolve()),
        "image_size_wh": [560, 350],
        "coordinate_origin": "top left; y increases downward",
        "anchor_y_px_near_to_far": {
            "road_0005_source_23s": OBSERVED_Y[:4].tolist(),
            "road_0016_source_28s": OBSERVED_Y[4:].tolist(),
        },
        "anchor_distance_offsets_m": {
            "road_0005_source_23s": DISTANCE_OFFSETS_M[:4].tolist(),
            "road_0016_source_28s": DISTANCE_OFFSETS_M[4:].tolist(),
        },
        "assumed_lane_dash_m": 4.0,
        "assumed_lane_gap_m": 6.0,
        "nearest_dash_distance_m": {
            "road_0005_source_23s": float(near_0005),
            "road_0016_source_28s": float(near_0016),
        },
        "model": "D_m(y) = scale / (y - horizon_y)",
        "scale_m_px": float(scale),
        "horizon_y_px": float(horizon_y),
        "fit_residual_y_px": residual.tolist(),
        "ignore_if_y_less_than": IGNORE_ABOVE_Y,
        "note": "Uncalibrated visual estimate for the central road plane in this clip. "
                "Do not use these numbers as validated FCW warning distances.",
    }
    PREFIX.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    panel = np.full((350, 230, 3), (32, 32, 32), dtype=np.uint8)
    preview = np.hstack((frame, panel))
    line_rows = [160, 170, 180, 200, 240, 300]
    table_rows = [160, 165, 170, 175, 180, 190, 200, 215, 240, 300]
    for y in line_rows:
        color = (0, 170, 255) if y == IGNORE_ABOVE_Y else (100, 230, 100)
        cv2.line(preview, (0, y), (559, y), color, 1, cv2.LINE_AA)
    cv2.putText(preview, "Rough estimate", (570, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(preview, "Ignore above y=160", (570, 45),
                cv2.FONT_HERSHEY_SIMPLEX, .44, (0, 170, 255), 1, cv2.LINE_AA)
    for index, y in enumerate(table_rows):
        color = (0, 170, 255) if y == IGNORE_ABOVE_Y else (100, 230, 100)
        cv2.putText(preview, "y={:3d}  ~{:4.1f} m".format(y, distance(y)),
                    (575, 81 + index * 26), cv2.FONT_HERSHEY_SIMPLEX, .48,
                    color, 1, cv2.LINE_AA)
    encoded, image = cv2.imencode(".png", preview)
    if not encoded:
        raise OSError("Could not write preview")
    image.tofile(PREFIX.with_suffix(".png"))
    print("horizon_y={:.2f}; scale={:.2f}; near_0005={:.2f} m; "
          "near_0016={:.2f} m".format(
              horizon_y, scale, near_0005, near_0016))
    print("Saved", PREFIX)


if __name__ == "__main__":
    main()
