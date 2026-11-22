"""Desktop tests for the scale-method TTC in m4_ttc_256.py.

    python -B -m unittest discover -s "code/M4 TTC" -p test_scale_ttc.py -v
"""

import importlib.util
import math
from pathlib import Path
import random
import unittest

SCRIPT = Path(__file__).resolve().parent / "m4_ttc_256.py"
SPEC = importlib.util.spec_from_file_location("m4_ttc", SCRIPT)
m4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m4)

CAR = 2
WIDTH, HEIGHT = 640, 400
FOCAL_PX, CAR_WIDTH_M = 544.0, 1.8


def approach(z0, speed_mps, dt, noise_px=0.0, seed=0):
    """(time, true TTC, box width) of a car closing in at a constant speed."""
    rng = random.Random(seed)
    t, z = 0.0, z0
    while z > 3.0:
        yield t, z / speed_mps, FOCAL_PX * CAR_WIDTH_M / z + rng.gauss(0.0, noise_px)
        t, z = t + dt, z - speed_mps * dt


def run_filter(samples, dt):
    scale = None
    for t, ttc_true, width in samples:
        if scale is None:
            scale = m4.ScaleTTCFilter(width)
        else:
            scale.predict(dt)
            scale.update(width)
        yield t, ttc_true, scale


def car_track(track_id, box):
    return m4.Track(track_id, CAR, 0.9, box, WIDTH, HEIGHT)


class ScaleTTCFilterTests(unittest.TestCase):
    def test_prediction_counts_the_ttc_down(self):
        scale = m4.ScaleTTCFilter(50.0)
        scale.lam = 0.5  # TTC 2 s.
        ell = scale.ell
        scale.predict(0.2)
        self.assertAlmostEqual(scale.ttc(), 1.8)
        self.assertAlmostEqual(scale.ell - ell, math.log(2.0 / 1.8))

    def test_constant_speed_approach_converges(self):
        # 30 km/h from 30 m at 7 fps, exact widths: within 0.1 s by TTC 3 s.
        dt = 1.0 / 7.0
        for t, ttc_true, scale in run_filter(approach(30.0, 30 / 3.6, dt), dt):
            if ttc_true <= 3.0:
                self.assertLess(abs(scale.ttc() - ttc_true), 0.1, "t=%.2f" % t)

    def test_noisy_approach_is_not_late(self):
        # 2 px noise: the median error at TTC 2-2.5 s over 50 runs is under
        # 0.1 s (the linear model of the design draft was ~0.25 s late).
        dt = 1.0 / 7.0
        errors = []
        for seed in range(50):
            for _, ttc_true, scale in run_filter(
                    approach(30.0, 20 / 3.6, dt, noise_px=2.0, seed=seed), dt):
                if 2.0 <= ttc_true <= 2.5:
                    errors.append((scale.ttc() or 99.0) - ttc_true)
        errors.sort()
        self.assertLess(abs(errors[len(errors) // 2]), 0.1)

    def test_receding_target_has_no_ttc(self):
        scale = m4.ScaleTTCFilter(100.0)
        for i in range(1, 15):
            scale.predict(0.15)
            self.assertTrue(scale.update(100.0 * 0.95 ** i))
        self.assertLess(scale.lam, -0.2)
        self.assertIsNone(scale.ttc())

    def test_steady_jitter_does_not_look_like_closing_in(self):
        # A lead car 100 px wide with 2.5 px jitter: never a confident TTC < 3 s.
        rng = random.Random(1)
        scale = m4.ScaleTTCFilter(100.0)
        for frame in range(200):
            scale.predict(0.14)
            scale.update(100.0 + rng.gauss(0.0, 2.5))
            if frame >= 7:
                self.assertLess(scale.lam - scale.sigma_lambda(), 1 / 3.0)

    def test_contact_step_is_capped_and_finite(self):
        scale = m4.ScaleTTCFilter(200.0)
        scale.lam = 5.0  # TTC 0.2 s, then a 1 s gap.
        scale.predict(1.0)
        self.assertAlmostEqual(scale.lam, 10.0)
        for value in (scale.ell, scale.lam, scale.p00, scale.p01, scale.p11):
            self.assertTrue(math.isfinite(value))
        scale.lam = -50.0  # Receding very fast never flips to closing in.
        scale.predict(1.0)
        self.assertLess(scale.lam, 0.0)

class TTCManagerTests(unittest.TestCase):
    def step(self, ttc, track, box, matched=True, dt=0.15):
        track.matched, track.last_detection_box = matched, box
        ttc.step([track], dt, WIDTH, HEIGHT)
        return ttc.status[track.id]

    def test_only_clean_widths_are_used(self):
        ttc = m4.TTCManager()
        track = car_track(1, (300, 200, 60, 40))
        self.assertEqual(self.step(ttc, track, (300, 200, 60, 40)), m4.SCALE_STARTED)
        self.assertEqual(self.step(ttc, track, (300, 200, 60, 40)), m4.SCALE_UPDATED)
        edge = m4.TTC_EDGE_PX
        for box, matched in (((300, 200, 60, 40), False),          # No detection.
                             ((5, 200, 60, 40), True),  # Cut off: 2 grid steps (2.5 px) in.
                             ((edge - 1, 200, 60, 40), True),       # Left edge.
                             ((581 - edge, 200, 60, 40), True),     # Right edge.
                             ((300, 200, 15, 40), True)):           # Too narrow.
            self.assertEqual(self.step(ttc, track, box, matched), m4.SCALE_PREDICTED)
        self.assertEqual(self.step(ttc, track, (edge, 200, 60, 40)), m4.SCALE_UPDATED)
        self.assertEqual(self.step(ttc, track, (580 - edge, 200, 60, 40)), m4.SCALE_UPDATED)

    def test_a_jump_is_rejected_then_restarts(self):
        # Another object's box (e.g. an ID swap) must not become a TTC.
        ttc = m4.TTCManager()
        track = car_track(1, (300, 200, 40, 30))
        for _ in range(10):
            self.step(ttc, track, (300, 200, 40, 30))
        lam = ttc.filters[1].lam
        self.assertEqual(self.step(ttc, track, (250, 180, 120, 90)), m4.SCALE_REJECTED)
        self.assertAlmostEqual(ttc.filters[1].lam, lam)
        self.assertEqual(self.step(ttc, track, (300, 200, 40, 30)), m4.SCALE_UPDATED)
        self.assertEqual(self.step(ttc, track, (250, 180, 120, 90)), m4.SCALE_REJECTED)
        self.assertEqual(self.step(ttc, track, (250, 180, 120, 90)), m4.SCALE_STARTED)
        self.assertEqual(ttc.filters[1].lam, 0.0)

    def test_a_shape_change_is_not_a_scale_measurement(self):
        # A car coming out from behind another: the box widens, its height
        # stays. That width is skipped; the next box is compared with it.
        ttc = m4.TTCManager()
        track = car_track(1, (300, 200, 60, 45))
        for _ in range(8):
            self.step(ttc, track, (300, 200, 60, 45))
        updates = ttc.filters[1].updates
        self.assertEqual(self.step(ttc, track, (290, 200, 80, 45)), m4.SCALE_SHAPE)
        self.assertEqual(ttc.filters[1].updates, updates)
        # Same shape again: a width measurement (far off, so the gate rejects it).
        self.assertEqual(self.step(ttc, track, (290, 200, 80, 45)), m4.SCALE_REJECTED)

    def test_a_box_cut_at_the_top_or_bottom_is_not_shape_checked(self):
        # The frame cuts the box: its height is not the car's.
        ttc = m4.TTCManager()
        track = car_track(1, (200, 200, 200, 140))
        for _ in range(4):
            self.step(ttc, track, (200, 200, 200, 140))
        self.assertEqual(self.step(ttc, track, (200, 200, 200, 199)), m4.SCALE_UPDATED)
        self.assertEqual(self.step(ttc, track, (200, 200, 200, 140)), m4.SCALE_UPDATED)
        self.assertEqual(self.step(ttc, track, (200, 200, 200, 190)), m4.SCALE_SHAPE)

    def test_ttc_is_ready_after_the_warm_up(self):
        ttc = m4.TTCManager()
        track = car_track(1, (300, 200, 60, 45))
        self.assertEqual(self.step(ttc, track, (300, 200, 60, 45)), m4.SCALE_STARTED)
        ready = []
        for _ in range(8):  # 0.15 s frames: 5 widths take 0.75 s, 1.0 s decides.
            self.step(ttc, track, (300, 200, 60, 45))
            ready.append(ttc.filters[1].ready())
        self.assertEqual(ready, [False] * 6 + [True] * 2)
        for _ in range(2):  # Another object's box twice: restart, warm-up again.
            self.step(ttc, track, (250, 180, 120, 90))
        self.assertEqual(ttc.status[1], m4.SCALE_STARTED)
        self.assertFalse(ttc.filters[1].ready())
        ready = []
        for _ in range(5):  # 0.5 s frames: 1.0 s passes first, 5 widths decide.
            self.step(ttc, track, (250, 180, 120, 90), dt=0.5)
            ready.append(ttc.filters[1].ready())
        self.assertEqual(ready, [False] * 4 + [True])

    def test_a_filter_without_widths_is_dropped(self):
        # Closing in, then cut by the edge for over a second: no stale TTC.
        ttc = m4.TTCManager()
        track = car_track(1, (300, 200, 60, 40))
        for i in range(10):
            self.step(ttc, track, (300, 200, 60 * 1.06 ** i, 40))
        self.assertIsNotNone(ttc.filters[1].ttc())
        for _ in range(7):
            self.assertEqual(self.step(ttc, track, (0, 200, 90, 40)), m4.SCALE_PREDICTED)
        self.assertNotIn(1, ttc.filters)
        self.assertEqual(self.step(ttc, track, (300, 200, 90, 60)), m4.SCALE_STARTED)

    def test_a_filter_predicting_contact_is_dropped(self):
        # A box growing 20% a frame (a car passing close by), then no width:
        # predicting alone doubles lambda every frame once the step is capped.
        # The filter is dropped when its TTC falls below TTC_MIN_SECONDS, long
        # before TTC_MAX_IDLE_SECONDS, and the next width starts a new one.
        ttc = m4.TTCManager()
        track = car_track(1, (290, 200, 60, 45))
        for i in range(8):
            width = 60 * 1.2 ** i
            box = (320 - width / 2, 200, width, width * 0.75)
            self.assertIn(self.step(ttc, track, box, dt=0.12), (m4.SCALE_STARTED, m4.SCALE_UPDATED))
        self.assertGreater(ttc.filters[1].lam, 1.0)
        for _ in range(3):
            self.assertEqual(self.step(ttc, track, (0, 0, 1, 1), False, dt=0.12), m4.SCALE_PREDICTED)
            if 1 in ttc.filters:
                self.assertLessEqual(ttc.filters[1].lam * m4.TTC_MIN_SECONDS, 1.0)
        self.assertNotIn(1, ttc.filters)
        self.assertEqual(self.step(ttc, track, (170, 150, 300, 225), dt=0.12), m4.SCALE_STARTED)
        self.assertEqual(ttc.filters[1].lam, 0.0)

    def test_irregular_input_stays_finite(self):
        rng = random.Random(2)
        ttc = m4.TTCManager()
        track = car_track(1, (300, 200, 60, 40))
        for _ in range(5000):
            width = rng.uniform(5.0, 600.0)
            box = (rng.uniform(-50.0, 600.0), 100.0, width, 50.0)
            self.step(ttc, track, box, rng.random() < 0.8, rng.uniform(0.02, 1.0))
            scale = ttc.filters.get(1)
            if scale is None:
                continue
            for value in (scale.ell, scale.lam, scale.p00, scale.p01, scale.p11):
                self.assertTrue(math.isfinite(value))
            self.assertGreater(scale.p00 * scale.p11 - scale.p01 ** 2, 0.0)
            self.assertLess(scale.p11, 1e6)

    def test_follows_the_tracker(self):
        # A car closing in from TTC 4 s to 1.5 s through the real tracker; a
        # second track appears halfway. A long gap then clears both.
        manager, ttc = m4.TrackManager(), m4.TTCManager()
        dt, frames = 0.14, 19
        for frame in range(frames):
            width = 60.0 * 4.0 / (4.0 - frame * dt)  # w ~ 1/Z.
            box = (round(320 - width / 2), 200, round(width), round(width * 0.75))
            detections = [(CAR, 0.9, box)]
            if frame >= 9:
                detections.append((CAR, 0.9, (40, 150, 30, 22)))
            step_dt = None if frame == 0 else dt
            tracks = manager.step(detections, WIDTH, HEIGHT, step_dt)
            ttc.step(tracks, step_dt, WIDTH, HEIGHT)
        self.assertEqual(sorted(ttc.filters), [1, 2])
        self.assertLess(abs(ttc.filters[1].ttc() - (4.0 - (frames - 1) * dt)), 0.25)
        manager.step([], WIDTH, HEIGHT, 2.0)  # A long gap clears every track.
        ttc.step(manager.tracks, 2.0, WIDTH, HEIGHT)
        self.assertEqual(ttc.filters, {})

    def test_log_row_fields(self):
        ttc = m4.TTCManager()
        tracks = [car_track(1, (300, 200, 60, 40)), car_track(2, (0, 200, 60, 40))]
        ttc.step(tracks, None, WIDTH, HEIGHT)
        rows = m4.track_rows(7, 1000, tracks, ttc).splitlines()
        self.assertEqual(len(rows), 2)
        first, second = (row.split(",") for row in rows)
        self.assertEqual(len(first), len(m4.TRACK_COLUMNS))
        named = dict(zip(m4.TRACK_COLUMNS, first))
        self.assertAlmostEqual(float(named["ell"]), math.log(60), places=4)
        self.assertEqual((named["lambda"], named["ttc_scale"], named["scale_status"],
                          named["ttc_ready"]), ("0.000000", "", str(m4.SCALE_STARTED), "0"))
        named = dict(zip(m4.TRACK_COLUMNS, second))  # At the edge: no filter yet.
        self.assertEqual((named["ell"], named["lambda"], named["scale_status"],
                          named["ttc_ready"]), ("", "", str(m4.SCALE_PREDICTED), ""))


if __name__ == "__main__":
    unittest.main()
