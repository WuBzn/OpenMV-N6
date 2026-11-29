"""Desktop tests for WarningLogic in m6_warning_256.py.

    python -B -m unittest discover -s "code/M6 Warning" -p test_warning.py -v
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SCRIPT = Path(__file__).resolve().parent / "m6_warning_256.py"
SPEC = importlib.util.spec_from_file_location("m6_warning", SCRIPT)
m6 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m6)

DT = 0.125
SIGMA = 0.1
T1, T2 = m6.WARN_TTC_SECONDS
HOLD_FRAMES = round(m6.WARN_MIN_HOLD_SECONDS / DT)


def warns_at(threshold):
    """A TTC (of lambda) whose conservative TTC 1 / (lambda - k sigma) is 2 %
    below `threshold`."""
    return 1.0 / (1.0 / (0.98 * threshold) + m6.WARN_K * SIGMA)


class Run:
    """Feeds WarningLogic one CIPV (id 1 unless changed), inside the path, with
    a ready filter; each frame sets its TTC."""

    def __init__(self, **settings):
        self.warning = m6.WarningLogic(**settings)
        self.ttc = m6.TTCManager()
        self.scale = m6.ScaleTTCFilter(60.0)
        self.scale.updates, self.scale.age_seconds = 20, 5.0
        self.scale.p11 = SIGMA * SIGMA
        self.first = True

    def frame(self, ttc_seconds, status=m6.SCALE_UPDATED, state=m6.CIPV_MEASURED, cipv_id=1,
              inside=True):
        """lambda = 1 / ttc_seconds (None: not closing)."""
        self.scale.lam = 0.0 if ttc_seconds is None else 1.0 / ttc_seconds
        if cipv_id is not None:
            self.ttc.filters = {cipv_id: self.scale}
            self.ttc.status = {cipv_id: status}
        cipv = SimpleNamespace(id=cipv_id, state=m6.CIPV_NONE if cipv_id is None else state,
                               inside={cipv_id} if inside else set(), range_m=10.0)
        self.warning.step(cipv, self.ttc, None if self.first else DT)
        self.first = False
        return self.warning.level

    def frames(self, count, ttc_seconds, **kwargs):
        return [self.frame(ttc_seconds, **kwargs) for _ in range(count)]


class WarningLogicTests(unittest.TestCase):
    def test_level_2_after_the_persistence_time(self):
        run = Run()
        levels = run.frames(4, warns_at(T2))
        # Frames at 0, 0.125, 0.25 s: the condition has held 0.2 s at the
        # third.
        self.assertEqual(levels, [0, 0, 2, 2])

    def test_slow_close_approach_warns(self):
        # 1121 c5 f390: red SUV #253 at 5.3 m, 11 km/h, TTC 1.8 s. The
        # braking-needed rule (1.4 m/s2 needed) stayed at level 0.
        run = Run()
        self.assertEqual(run.frames(8, 1.8)[-1], 1)

    def test_conservative_estimate_counts_not_lambda(self):
        run = Run()
        # lambda alone is below the level-2 TTC, lambda - sigma is not.
        self.assertEqual(run.frames(8, T2 - 0.05)[-1], 1)

    def test_level_1_between_the_thresholds(self):
        run = Run()
        self.assertEqual(run.frames(5, warns_at(T1))[-1], 1)

    def test_not_closing_never_warns(self):
        run = Run()
        self.assertEqual(run.frames(8, None), [0] * 8)
        self.assertEqual(run.frames(8, -2.0), [0] * 8)  # Moving away.

    def test_outside_the_path_never_raises(self):
        # 1121 c6 f169: kept as CIPV by the exit margin, outside the path.
        run = Run()
        self.assertEqual(run.frames(8, 1.2, inside=False), [0] * 8)

    def test_a_frame_outside_the_warning_zone_restarts_the_timer(self):
        # 1121 c8 f397-399 #549: inside, at the path edge, inside again gave
        # level 2 from two frames.
        run = Run()
        seconds = warns_at(T2)
        run.frame(seconds)
        run.frame(seconds, inside=False)
        self.assertEqual(run.frames(3, seconds), [0, 0, 2])

    def test_not_ready_filter_never_warns(self):
        run = Run()
        run.scale.updates = m6.TTC_READY_UPDATES - 1
        self.assertEqual(run.frames(10, 1.0), [0] * 10)
        self.assertIsNone(run.warning.lambda_c)

    def test_frames_without_a_measurement_do_not_raise(self):
        run = Run()
        seconds = warns_at(T2)
        run.frame(seconds)
        levels = run.frames(4, seconds, status=m6.SCALE_PREDICTED)
        self.assertEqual(levels, [0, 0, 0, 0])
        # They keep the timer: the next measured frame completes it.
        self.assertEqual(run.frame(seconds), 2)

    def test_held_cipv_keeps_but_does_not_raise(self):
        run = Run()
        run.frames(4, warns_at(T1))
        self.assertEqual(run.warning.level, 1)
        self.assertEqual(run.frames(4, 1.0, state=m6.CIPV_HELD), [1] * 4)

    def test_measured_frame_below_the_threshold_restarts_the_timer(self):
        run = Run()
        seconds = warns_at(T2)
        run.frames(2, seconds)
        run.frame(10.0)
        self.assertEqual(run.frames(2, seconds), [0, 0])
        self.assertEqual(run.frame(seconds), 2)

    def test_release_after_hold_and_release_time(self):
        run = Run()
        run.frames(3 + HOLD_FRAMES, warns_at(T2))  # Level 2 at t = 0.25 s, held 1 s.
        level_frames = 0
        while run.frame(None) == 2:
            level_frames += 1
        seconds = level_frames * DT
        self.assertGreaterEqual(seconds, m6.WARN_RELEASE_SECONDS - 1e-6)
        self.assertLess(seconds, m6.WARN_RELEASE_SECONDS + DT)
        self.assertEqual(run.warning.level, 0)

    def test_minimum_hold(self):
        run = Run(release_seconds=0.25)
        run.frames(3, warns_at(T2))  # Level 2 at the third frame.
        levels = run.frames(10, None)
        self.assertEqual(levels.index(0) + 1, round(m6.WARN_MIN_HOLD_SECONDS / DT))

    def test_release_follows_the_conservative_estimate(self):
        run = Run()
        run.frames(3 + HOLD_FRAMES, warns_at(T2))  # Level 2, held 1 s.
        # The conservative TTC still below the level-2 threshold keeps it.
        self.assertEqual(run.frames(20, warns_at(T2)), [2] * 20)
        # lambda alone below it does not: level 1 after the release time
        # (1121 c7 #425: the ego crept up behind it at a lambda TTC of 2-3 s).
        release_frames = round(m6.WARN_RELEASE_SECONDS / DT)
        levels = run.frames(8, T2 - 0.05)
        self.assertEqual(levels, [2] * release_frames + [1] * (8 - release_frames))
        # A point TTC of 3 s is 4.3 s conservative: level 0.
        self.assertEqual(run.frames(12, T1)[-1], 0)

    def test_leaving_the_path_releases(self):
        run = Run()
        run.frames(4, warns_at(T2))
        levels = run.frames(20, 1.2, inside=False)
        self.assertEqual(levels[0], 2)
        self.assertEqual(levels[-1], 0)

    def test_lost_cipv_releases(self):
        run = Run()
        run.frames(4, warns_at(T2))
        levels = run.frames(12, None, cipv_id=None)
        self.assertEqual(levels[0], 2)
        self.assertEqual(levels[-1], 0)

    def test_another_cipv_restarts_the_timers_but_a_handover_does_not(self):
        seconds = warns_at(T2)
        run = Run()
        run.frames(2, seconds)
        self.assertEqual(run.frame(seconds, cipv_id=2), 0)
        run = Run()
        run.frames(2, seconds)
        self.assertEqual(run.frame(seconds, cipv_id=2, state=m6.CIPV_HANDOVER), 2)

    def test_level_does_not_move_to_another_cipv(self):
        # 1121 c5 f398-407: the passed SUV's level 2 stayed 1.4 s on a
        # receding car that became the CIPV.
        seconds = warns_at(T2)
        run = Run()
        run.frames(4, seconds)
        self.assertEqual(run.frame(None, cipv_id=2), 0)
        # One the new CIPV still supports stays.
        run = Run()
        run.frames(4, seconds)
        self.assertEqual(run.frame(warns_at(T2), cipv_id=2), 2)
        # A handover keeps it whatever the new track's lambda.
        run = Run()
        run.frames(4, seconds)
        self.assertEqual(run.frame(None, cipv_id=2, state=m6.CIPV_HANDOVER), 2)
        # So does a gap without a CIPV, but not the next object (1119 c7 f82).
        run = Run()
        run.frames(4, seconds)
        self.assertEqual(run.frames(3, None, cipv_id=None), [2, 2, 2])
        self.assertEqual(run.frame(None, cipv_id=2), 0)

    def test_first_frame_resets(self):
        run = Run()
        run.frames(4, warns_at(T2))
        run.first = True
        self.assertEqual(run.frame(None), 0)


if __name__ == "__main__":
    unittest.main()
