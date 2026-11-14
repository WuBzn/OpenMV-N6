"""Fit a y-to-ground-distance map from the measured road_0002 calibration lines.

Coordinates: y is measured from the bottom of the 640 x 400 frame, so the
bottom row is y = 0 and the top row is y = 399 (y = 399 - y_top, where y_top is
the usual image row with 0 at the top).

Two painted lines were measured with a tape from the ground point below the
camera. Their edges were read from
analysis/camera_calibration/road_0002_four_line_edges.png:

    edge                      y_px   y_top_px   distance_m
    near line, near edge      103    296        2.56
    near line, far edge       113    286        2.66
    far line, near edge       242    157        7.71
    far line, far edge        245    154        7.81

A 10 cm line spans about 1 px at 7.8 m, but the far line reads as 3 px wide,
so blur widens both lines. The fit therefore uses each line's centre. The
third line's far edge (y = 270, 12.96 m if the next cell is also 525 cm; it is
partly hidden by a car) is held out as a check rather than fitted.

Primary model (flat road, pinhole camera):
    distance_m = scale_m_px / (horizon_y_px - y_px)

Camera-height estimate: the same pinhole with the IMU pitch fixed at 12.3 deg
and the optical centre assumed at the middle row gives the focal length and
camera height that the two lines imply.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "analysis/camera_calibration"
STEM = "road_0002_distance_fit"

IMAGE_W, IMAGE_H = 640, 400
TOP_ROW = IMAGE_H - 1
EDGE_Y_PX = np.array([103.0, 113.0, 242.0, 245.0])
EDGE_DISTANCE_M = np.array([2.56, 2.66, 7.71, 7.81])
LINE_Y_PX = np.array([108.0, 243.5])          # centres of the two lines
LINE_DISTANCE_M = np.array([2.61, 7.76])
CHECK_Y_PX = 270.0                            # third line, far edge
CHECK_DISTANCE_M = 12.96
IMU_PITCH_DEG = 12.3
ASSUMED_CY_PX = TOP_ROW / 2                   # middle row, 199.5
TODO_HEIGHT_M = 0.78
READING_STD_PX = 1.0
MAX_DISTANCE_M = 30.0
SENSITIVITY_Y_PX = (0, 49, 108, 149, 199, 244, 259, 270, 279, 289)
PITCH_STEPS_DEG = (-1.0, -0.5, 0.0, 0.5, 1.0)
CY_STEPS_PX = (-20.0, -10.0, 0.0, 10.0, 20.0)


def fit_inverse(y, d):
    """Exact two-point solution of d = scale / (horizon - y)."""
    (y1, y2), (d1, d2) = y, d
    horizon = (d2 * y2 - d1 * y1) / (d2 - d1)
    scale = d1 * (horizon - y1)
    return scale, horizon


def inverse(y, scale, horizon):
    return scale / (horizon - np.asarray(y, dtype=float))


def pinhole(y, focal_px, height_m, pitch_deg, cy=ASSUMED_CY_PX):
    """Ground distance for a bottom-origin row, camera pitched down."""
    angle = np.radians(pitch_deg) + np.arctan((cy - np.asarray(y, float)) / focal_px)
    return height_m / np.tan(angle)


def fit_pinhole_fixed_pitch(pitch_deg, cy=ASSUMED_CY_PX):
    result = least_squares(
        lambda p: pinhole(LINE_Y_PX, p[0], p[1], pitch_deg, cy) - LINE_DISTANCE_M,
        [500.0, 1.0], bounds=([100.0, 0.1], [3000.0, 5.0]))
    return result.x


def fit_pinhole_fixed_height(height_m):
    result = least_squares(
        lambda p: pinhole(LINE_Y_PX, p[0], height_m, p[1]) - LINE_DISTANCE_M,
        [500.0, 12.0], bounds=([100.0, 0.0], [3000.0, 45.0]))
    return result.x


def fit_pinhole_fixed_height_pitch(height_m, pitch_deg):
    result = least_squares(
        lambda p: pinhole(LINE_Y_PX, p[0], height_m, pitch_deg, p[1]) - LINE_DISTANCE_M,
        [600.0, 150.0], bounds=([100.0, 0.0], [3000.0, TOP_ROW]))
    return result.x


def height_estimate():
    focal_px, height_m = fit_pinhole_fixed_pitch(IMU_PITCH_DEG)
    grid = {}
    for dp in PITCH_STEPS_DEG:
        pitch = IMU_PITCH_DEG + dp
        grid["pitch_%.1f" % pitch] = {
            "cy_%.1f" % (ASSUMED_CY_PX + dc): round(float(
                fit_pinhole_fixed_pitch(pitch, ASSUMED_CY_PX + dc)[1]), 3)
            for dc in CY_STEPS_PX}
    focal_h_px, pitch_h_deg = fit_pinhole_fixed_height(TODO_HEIGHT_M)
    focal_c_px, cy_c_px = fit_pinhole_fixed_height_pitch(TODO_HEIGHT_M, IMU_PITCH_DEG)
    return focal_px, height_m, {
        "assumptions": "flat road, no lens distortion, square pixels, optical "
                       "centre on row y=%.1f, IMU pitch equals optical-axis pitch, "
                       "tape origin directly below the lens" % ASSUMED_CY_PX,
        "pitch_fixed_deg": IMU_PITCH_DEG,
        "estimated_camera_height_m": round(float(height_m), 3),
        "implied_focal_px": round(float(focal_px), 1),
        "implied_horizon_y_px": round(float(
            ASSUMED_CY_PX + focal_px * np.tan(np.radians(IMU_PITCH_DEG))), 1),
        "implied_horizontal_fov_deg": round(float(
            np.degrees(2 * np.arctan(IMAGE_W / 2 / focal_px))), 1),
        "check_y270_m": round(float(pinhole(CHECK_Y_PX, focal_px, height_m,
                                            IMU_PITCH_DEG)), 3),
        "height_m_by_pitch_and_cy": grid,
        "to_reach_0.78_m": {
            "pitch_deg_if_cy_is_middle": round(float(pitch_h_deg), 2),
            "focal_px_then": round(float(focal_h_px), 1),
            "cy_px_if_pitch_is_12.3": round(float(cy_c_px), 1),
            "focal_px_then_": round(float(focal_c_px), 1),
        },
    }


def main():
    scale, horizon = fit_inverse(LINE_Y_PX, LINE_DISTANCE_M)
    edge_residual_m = inverse(EDGE_Y_PX, scale, horizon) - EDGE_DISTANCE_M
    check_pred_m = float(inverse(CHECK_Y_PX, scale, horizon))
    check_pred_y = float(horizon - scale / CHECK_DISTANCE_M)

    rng = np.random.default_rng(42)
    samples = np.array([
        fit_inverse(LINE_Y_PX + rng.normal(0, READING_STD_PX, 2), LINE_DISTANCE_M)
        for _ in range(4000)])
    sensitivity = {}
    for y in SENSITIVITY_Y_PX:
        draws = samples[:, 0] / (samples[:, 1] - y)
        sensitivity[str(y)] = {
            "nominal_m": round(float(inverse(y, scale, horizon)), 3),
            "p05_p95_m": [round(float(v), 3) for v in np.quantile(draws, [0.05, 0.95])],
            "m_per_px": round(float(scale / (horizon - y) ** 2), 4),
        }

    focal_px, height_m, camera = height_estimate()

    far_cutoff_y = horizon - scale / MAX_DISTANCE_M
    metadata = {
        "source_frame": "road_0002, 640 x 400 (analysis/camera_calibration/"
                        "road_0002_57_640x400_marked.png)",
        "coordinate_origin": "bottom row is y=0, top row is y=399; "
                             "y = 399 - y_top",
        "distance_origin": "ground point directly below the camera (tape origin)",
        "model": "forward_ground_distance_m = scale_m_px / (horizon_y_px - y_px)",
        "model_top_origin": "forward_ground_distance_m = scale_m_px / "
                            "(y_top_px - (399 - horizon_y_px))",
        "scale_m_px": round(float(scale), 3),
        "horizon_y_px": round(float(horizon), 3),
        "fitted_points": {"y_px": LINE_Y_PX.tolist(),
                          "distance_m": LINE_DISTANCE_M.tolist(),
                          "note": "line centres; edges are widened by blur"},
        "edge_residual_m": {str(int(y)): round(float(r), 3)
                            for y, r in zip(EDGE_Y_PX, edge_residual_m)},
        "held_out_check": {
            "y_px": CHECK_Y_PX, "assumed_distance_m": CHECK_DISTANCE_M,
            "predicted_distance_m": round(check_pred_m, 3),
            "predicted_y_px_for_assumed_distance": round(check_pred_y, 2),
            "note": "assumes the next cell is also 525 cm; line partly hidden",
        },
        "reading_std_px": READING_STD_PX,
        "sensitivity": sensitivity,
        "camera_height_estimate": camera,
        "lookup_far_cutoff": {"max_distance_m": MAX_DISTANCE_M,
                              "ignore_if_y_at_least": round(float(far_cutoff_y), 2)},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / (STEM + ".json")).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with (OUTPUT / "road_0002_distance_lookup.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("y_px", "y_top_px", "forward_ground_distance_m", "status"))
        for y in range(IMAGE_H):
            if y >= far_cutoff_y:
                writer.writerow((y, TOP_ROW - y, "", "ignore"))
                continue
            if EDGE_Y_PX.min() <= y <= EDGE_Y_PX.max():
                status = "measured_span"
            elif EDGE_Y_PX.max() < y <= CHECK_Y_PX:
                status = "checked_span"
            else:
                status = "extrapolated"
            writer.writerow((y, TOP_ROW - y,
                             round(float(inverse(y, scale, horizon)), 3), status))

    plot(scale, horizon, samples)
    print("scale={:.2f} m*px, horizon y={:.2f} (bottom origin)".format(scale, horizon))
    print("check y=270 -> {:.2f} m (assumed {:.2f}); 12.96 m -> y={:.1f}".format(
        check_pred_m, CHECK_DISTANCE_M, check_pred_y))
    print("camera height {:.3f} m (f={:.0f} px) at pitch {:.1f} deg, cy={:.1f}".format(
        height_m, focal_px, IMU_PITCH_DEG, ASSUMED_CY_PX))


def plot(scale, horizon, samples):
    blue = "#2a78d6"
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    y = np.linspace(0, 294, 600)
    band = np.quantile(samples[:, :1] / (samples[:, 1:] - y[None, :]),
                       [0.05, 0.95], axis=0)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax.fill_between(y, band[0], band[1], color=blue, alpha=0.12, linewidth=0,
                    label="±1 px reading (5–95%)")
    ax.plot(y, inverse(y, scale, horizon), color=blue, linewidth=2,
            label="Fit: d = {:.0f} / ({:.1f} − y)".format(scale, horizon))
    ax.scatter(EDGE_Y_PX, EDGE_DISTANCE_M, s=40, color=ink, zorder=5,
               edgecolors="white", linewidths=1.5, label="Measured line edges")
    ax.scatter([CHECK_Y_PX], [CHECK_DISTANCE_M], s=48, facecolors="white",
               edgecolors=ink, linewidths=1.5, zorder=5,
               label="Third line (held out)")

    notes = ((108, 2.61, "2.61 m", (-8, 12)), (243.5, 7.76, "7.76 m", (-48, 8)),
             (CHECK_Y_PX, CHECK_DISTANCE_M, "12.96 m (check)", (-98, 2)))
    for x0, y0, text, offset in notes:
        ax.annotate(text, (x0, y0), xytext=offset, textcoords="offset points",
                    fontsize=9, color=muted)

    ax.set_xlim(0, 300)
    ax.set_ylim(0, 20)
    ax.set_xlabel("Contact-point y from image bottom, 640 × 400 (px)", color=ink)
    ax.set_ylabel("Forward ground distance (m)", color=ink)
    ax.grid(True, color=grid, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT / (STEM + ".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
