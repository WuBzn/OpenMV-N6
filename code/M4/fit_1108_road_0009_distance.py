"""Fit a provisional 1108 y-to-ground-distance map from lane-dash endpoints.

The four endpoint rows were read from road_0009.mp4 frame 504. Taiwan's Road
Traffic Signs, Markings, and Signals Installation Rules, Article 182, specify
4 m painted lane segments and 6 m gaps:
https://law.moj.gov.tw/LawClass/LawAll.aspx?PCode=K0040014

This is a local visual estimate, not measured camera calibration.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "analysis/state_estimator/1108_review/road_0009_zone"
SOURCE = ROOT / "videos/openmv_n6/1108/road_0009.mp4"
FRAME_INDEX = 504
ENDPOINT_Y_PX = np.array([385.0, 284.0, 240.0, 227.0])
DISTANCE_OFFSETS_M = np.array([0.0, 4.0, 10.0, 14.0])
ENDPOINT_X_PX = (623, 464, 381, 359)
IGNORE_ABOVE_Y = 202


def fit(observed_y):
    def residual(parameters):
        nearest_distance, scale, horizon = parameters
        return (horizon + scale / (nearest_distance + DISTANCE_OFFSETS_M)
                - observed_y)

    result = least_squares(
        residual, [4.0, 830.0, 181.0],
        bounds=([0.1, 1.0, 100.0], [30.0, 10000.0, 220.0]))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, result.fun


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(SOURCE))
    if not capture.isOpened():
        raise OSError(SOURCE)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.set(cv2.CAP_PROP_POS_FRAMES, FRAME_INDEX)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame.shape[:2] != (400, 640):
        raise ValueError("Expected frame 504 at 640 x 400")

    (nearest, scale, horizon), residual = fit(ENDPOINT_Y_PX)
    rng = np.random.default_rng(42)
    perturbation_std_px = np.array([3.0, 2.0, 2.0, 2.0])
    samples = np.array([fit(ENDPOINT_Y_PX + rng.normal(0, perturbation_std_px))[0]
                        for _ in range(1200)])
    sensitivity = {}
    for y in (220, 240, 260, 280, 300, 350):
        estimates = samples[:, 1] / (y - samples[:, 2])
        sensitivity[str(y)] = {
            "nominal_m": float(scale / (y - horizon)),
            "endpoint_reading_5th_95th_m": np.quantile(
                estimates, [0.05, 0.95]).tolist(),
        }

    metadata = {
        "source_video": str(SOURCE),
        "source_frame": FRAME_INDEX,
        "source_time_s": FRAME_INDEX / fps,
        "image_size_wh": [640, 400],
        "coordinate_origin": "top left; y increases downward",
        "anchor_y_px_near_to_far": ENDPOINT_Y_PX.tolist(),
        "anchor_distance_offsets_m": DISTANCE_OFFSETS_M.tolist(),
        "assumed_lane_dash_m": 4.0,
        "assumed_lane_gap_m": 6.0,
        "marking_specification": "https://law.moj.gov.tw/LawClass/LawAll.aspx?PCode=K0040014#182",
        "nearest_dash_distance_m": float(nearest),
        "model": "forward_ground_distance_m = scale_m_px / (y_px - horizon_y_px)",
        "scale_m_px": float(scale),
        "horizon_y_px": float(horizon),
        "fit_residual_y_px": residual.tolist(),
        "ignore_if_y_less_than": IGNORE_ABOVE_Y,
        "endpoint_reading_std_px_near_to_far": perturbation_std_px.tolist(),
        "pixel_reading_sensitivity_only": sensitivity,
        "arrow_tip_y_px_approx": 267,
        "arrow_tip_distance_m_approx": float(scale / (267 - horizon)),
        "note": "Local visual fit for 1108 road_0009 around 46.74 s. The farther dash "
                "is partly obscured by a car. Pixel sensitivity excludes road-marking "
                "size differences, camera pitch/height changes, lens distortion, and "
                "camera-to-bumper offset. Do not use as validated warning distances.",
    }
    (OUTPUT / "road_0009_1108_distance_fit.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    with (OUTPUT / "road_0009_1108_distance_lookup.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("y_px", "approx_forward_ground_distance_m", "status"))
        for y in range(frame.shape[0]):
            if y < IGNORE_ABOVE_Y or y <= horizon:
                writer.writerow((y, "", "ignore"))
            else:
                writer.writerow((y, round(float(scale / (y - horizon)), 3),
                                 "provisional"))

    evidence = frame.copy()
    colours = ((0, 220, 255), (0, 220, 255), (255, 120, 90), (255, 120, 90))
    for index, (x, y, colour) in enumerate(zip(
            ENDPOINT_X_PX, ENDPOINT_Y_PX, colours), start=1):
        cv2.circle(evidence, (int(x), int(y)), 5, colour, -1, cv2.LINE_AA)
        cv2.putText(evidence, "{} y={}".format(index, int(y)),
                    (max(5, int(x) - 90), max(18, int(y) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (12, 18, 22), 3,
                    cv2.LINE_AA)
        cv2.putText(evidence, "{} y={}".format(index, int(y)),
                    (max(5, int(x) - 90), max(18, int(y) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, colour, 1, cv2.LINE_AA)
    encoded, buffer = cv2.imencode(".png", evidence)
    if not encoded:
        raise OSError("Could not encode calibration marks")
    buffer.tofile(str(OUTPUT / "road_0009_1108_calibration_marks.png"))
    print("horizon={:.2f}, scale={:.2f}, nearest_dash={:.2f} m".format(
        horizon, scale, nearest))


if __name__ == "__main__":
    main()
