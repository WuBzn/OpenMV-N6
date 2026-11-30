"""Desktop tests for EgoMotion and the CIPV choice in m5_cipv_256.py.

    python -B -m unittest discover -s "code/M5 CIPV" -p test_cipv.py -v
"""

import importlib.util
import math
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parent / "m5_cipv_256.py"
SPEC = importlib.util.spec_from_file_location("m5_cipv", SCRIPT)
m5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m5)

CAR, PERSON, MOTORCYCLE = 2, 4, 3
WIDTH, HEIGHT = 640, 400
DT = 0.125


def object_box(z, x_m, class_id=CAR, horizon=m5.HORIZON_V0_PX, path_u=m5.PATH_U0_PX,
               width_m=None):
    """Box of an object z metres ahead, its centre x_m metres left (-) or
    right (+) of the ego path, on a flat road (rear view). Its width is the
    class's CIPV width unless width_m is given."""
    w = m5.FOCAL_PX * (width_m or m5.CIPV_CLASS_WIDTH_M[class_id]) / z
    bottom = horizon + m5.FOCAL_PX * m5.CAMERA_HEIGHT_M / z
    h = 0.8 * w
    return (path_u + m5.FOCAL_PX * x_m / z - w / 2, bottom - h, w, h)


def beside(z, near_side_m, class_id=CAR):
    """Box of an object whose side nearer the path is near_side_m right of it."""
    return object_box(z, near_side_m + m5.CIPV_CLASS_WIDTH_M[class_id] / 2, class_id)


def track(track_id, box, class_id=CAR, confirmed=True):
    result = m5.Track(track_id, class_id, 0.9, box, WIDTH, HEIGHT)
    result.confirmed = confirmed
    return result


def missed(result, seconds):
    result.matched = False
    result.missing_seconds = seconds
    return result


def ego(yaw_left=0.0, horizon=m5.HORIZON_V0_PX):
    result = m5.EgoMotion()
    result.yaw_left, result.horizon = yaw_left, horizon
    return result


def ready_filter(width_px, lam):
    scale = m5.ScaleTTCFilter(width_px)
    scale.lam, scale.updates, scale.age_seconds = lam, 20, 3.0
    return scale


class Frames:
    """Runs a CIPVSelector over hand-made frames; ttc holds no filters unless
    a test adds them."""

    def __init__(self):
        self.ego = m5.EgoMotion()
        self.ttc = m5.TTCManager()
        self.cipv = m5.CIPVSelector()
        self.first = True

    def step(self, *tracks):
        for item in tracks:
            self.ttc.status.setdefault(item.id, m5.SCALE_PREDICTED)
        self.cipv.step(list(tracks), self.ttc, self.ego, None if self.first else DT,
                       WIDTH, HEIGHT)
        self.first = False
        return self.cipv.id


class EgoMotionTests(unittest.TestCase):
    def cars(self, horizon, aspect=0.8):
        """Rear-view 1.75 m cars at 6-30 m on a road whose horizon is at
        `horizon` (HORIZON_CAR_RATIO = camera height / 1.75 m)."""
        result = []
        for i, z in enumerate((6.0, 9.0, 14.0, 20.0, 30.0)):
            x, y, w, h = object_box(z, 0.5 * i - 1.0, horizon=horizon, width_m=1.75)
            result.append(track(i + 1, (x, y + h - aspect * w, w, aspect * w)))
        return [item for item in result if item.last_detection_box[2] >= 30]

    def test_horizon_starts_at_the_reference(self):
        self.assertEqual(m5.EgoMotion().horizon, m5.HORIZON_V0_PX)

    def test_first_car_boxes_set_the_horizon(self):
        # 1130: the mount put the horizon ~100 px above the 1121 start value;
        # stepping 0.5 px per box took 41 s of driving to get there.
        motion = m5.EgoMotion()
        motion.step(self.cars(120.0), m5.TTCManager(), [], WIDTH, HEIGHT)
        self.assertLess(abs(motion.horizon - 120.0), 1.0)

    def test_the_seed_is_a_median(self):
        # 1130 c3: the first box read 202, the next ones 98-122.
        motion, ttc = m5.EgoMotion(), m5.TTCManager()
        odd, good = self.cars(200.0)[0], self.cars(120.0)[0]
        for item in (odd, good, good):
            motion.step([item], ttc, [], WIDTH, HEIGHT)
        self.assertLess(abs(motion.horizon - 120.0), 1.0)

    def test_horizon_follows_a_sagging_mount(self):
        # 1119: 147 falling to 131 during the trip. After the seed each box
        # moves the horizon by one step.
        motion, ttc = m5.EgoMotion(), m5.TTCManager()
        cars = self.cars(147.0)
        while len(motion.horizon_seed) < m5.HORIZON_SEED_BOXES:
            motion.step(cars, ttc, [], WIDTH, HEIGHT)
        self.assertLess(abs(motion.horizon - 147.0), 1.0)
        cars = self.cars(131.0)
        before = motion.horizon
        motion.step(cars, ttc, [], WIDTH, HEIGHT)
        self.assertAlmostEqual(before - motion.horizon, len(cars) * m5.HORIZON_STEP_PX)
        for _ in range(10):
            motion.step(cars, ttc, [], WIDTH, HEIGHT)
        for _ in range(20):  # Then it stays within a step of the median.
            motion.step(cars, ttc, [], WIDTH, HEIGHT)
            self.assertLess(abs(motion.horizon - 131.0), len(cars) * m5.HORIZON_STEP_PX)

    def test_side_views_and_other_classes_are_ignored(self):
        motion = m5.EgoMotion()
        side = self.cars(145.0, aspect=0.5)
        person = track(9, object_box(8.0, 0.0, PERSON, horizon=145.0), PERSON)
        motion.step(side + [person], m5.TTCManager(), [], WIDTH, HEIGHT)
        self.assertEqual(motion.horizon, m5.HORIZON_V0_PX)

    def approached(self, heading, lam=0.5):
        """Vehicles approached at lambda, at constant lateral offsets: each
        moves away from the heading column at du/dt = (u - heading) lambda."""
        ttc, tracks = m5.TTCManager(), []
        for i, u in enumerate((120.0, 240.0, 420.0, 520.0)):
            item = track(i + 1, (u - 30, 200, 60, 48))
            item.filter.x[0] = u / WIDTH
            item.filter.x[4] = (u - heading) * lam / WIDTH
            ttc.filters[item.id] = ready_filter(60, lam)
            ttc.status[item.id] = m5.SCALE_UPDATED
            tracks.append(item)
        return tracks, ttc

    def test_path_column_follows_the_focus_of_expansion(self):
        # 1121 road ~340, 1121 garage ~297: the mount points differently.
        for heading in (297.0, 340.0):
            motion = m5.EgoMotion()
            tracks, ttc = self.approached(heading)
            for _ in range(40):
                motion.step(tracks, ttc, [], WIDTH, HEIGHT)
            self.assertLess(abs(motion.path_u - heading), 2 * m5.PATH_STEP_PX + 1e-6)

    def test_path_column_waits_while_turning_or_not_closing(self):
        motion = m5.EgoMotion()
        motion.yaw_left = math.radians(m5.PATH_MAX_YAW_DPS + 1.0)
        tracks, ttc = self.approached(280.0)
        motion.step(tracks, ttc, [], WIDTH, HEIGHT)
        self.assertEqual(motion.path_u, m5.PATH_U0_PX)
        motion.yaw_left = 0.0
        tracks, ttc = self.approached(280.0, lam=m5.PATH_MIN_LAMBDA - 0.05)
        motion.step(tracks, ttc, [], WIDTH, HEIGHT)
        self.assertEqual(motion.path_u, m5.PATH_U0_PX)

    def test_yaw_rate_is_left_positive_without_bias(self):
        motion = m5.EgoMotion()
        motion.step([], None, [(0, (0.0, 0.0, (10.5, 0.0, 0.0), None)),
                               (20, (0.0, 0.0, (12.5, 0.0, 0.0), None))], WIDTH, HEIGHT)
        self.assertAlmostEqual(motion.yaw_left, math.radians(11.0))
        motion.step([], None, [], WIDTH, HEIGHT)  # No reads: keeps the last rate.
        self.assertAlmostEqual(motion.yaw_left, math.radians(11.0))

    def test_yaw_rate_is_averaged(self):
        # A frame of gyro noise moves the path little; a held turn gets
        # through in a few YAW_TAU_SECONDS.
        motion = m5.EgoMotion()

        def reads(t_ms, dps):
            return [(t_ms, (0.0, 0.0, (dps + m5.GYRO_YAW_BIAS_DPS, 0.0, 0.0), None))]

        motion.step([], None, reads(0, 0.0), WIDTH, HEIGHT)
        motion.step([], None, reads(125, 4.0), WIDTH, HEIGHT)
        self.assertAlmostEqual(math.degrees(motion.yaw_left), 4.0 * 0.125 / m5.YAW_TAU_SECONDS)
        for i in range(2, 2 + int(3 * m5.YAW_TAU_SECONDS / 0.125)):
            motion.step([], None, reads(125 * i, 10.0), WIDTH, HEIGHT)
        self.assertGreater(math.degrees(motion.yaw_left), 9.0)

    def test_yaw_rate_falls_back_faster_than_it_rises(self):
        # A turn's end straightens the path within a few frames (towards
        # zero, also across it); its onset still takes about YAW_TAU_SECONDS.
        def reads(t_ms, dps):
            return [(t_ms, (0.0, 0.0, (dps + m5.GYRO_YAW_BIAS_DPS, 0.0, 0.0), None))]

        for end in (0.0, -30.0):
            motion = m5.EgoMotion()
            motion.step([], None, reads(0, 30.0), WIDTH, HEIGHT)
            motion.step([], None, reads(125, end), WIDTH, HEIGHT)
            weight = 0.125 / m5.YAW_RELEASE_TAU_SECONDS
            self.assertAlmostEqual(math.degrees(motion.yaw_left), 30.0 + weight * (end - 30.0))
        motion = m5.EgoMotion()
        motion.step([], None, reads(0, 0.0), WIDTH, HEIGHT)
        motion.step([], None, reads(125, 30.0), WIDTH, HEIGHT)
        self.assertAlmostEqual(math.degrees(motion.yaw_left), 30.0 * 0.125 / m5.YAW_TAU_SECONDS)


class PathGeometryTests(unittest.TestCase):
    def geometry(self, box, class_id=CAR, yaw_left=0.0, scale=None):
        return m5.path_geometry(track(1, box, class_id), scale, ego(yaw_left), HEIGHT)

    def test_car_ahead_covers_the_path(self):
        gap, distance = self.geometry(object_box(10.0, 0.0))
        self.assertAlmostEqual(gap, -m5.CIPV_CLASS_WIDTH_M[CAR] / 2, places=4)
        self.assertAlmostEqual(distance, 10.0, places=4)

    def test_side_offset_in_metres_at_any_distance(self):
        for z in (6.0, 15.0, 30.0):
            gap, distance = self.geometry(object_box(z, -3.0))
            self.assertAlmostEqual(gap, 3.0 - m5.CIPV_CLASS_WIDTH_M[CAR] / 2, places=4)
            self.assertAlmostEqual(distance, z, places=4)

    def test_visible_side_does_not_pull_a_parked_car_in(self):
        # 1119 c6 f38-43: a car at the curb shows its side too, and its box
        # reaches 0.4 m nearer the path from a corner farther away; the near
        # side is the outer (rear) corner minus a typical width.
        x, y, w, h = beside(8.0, 1.5)
        side = m5.FOCAL_PX * 0.4 / 8.0
        gap, _ = self.geometry((x - side, y, w + side, h))
        self.assertGreater(gap, m5.path_limit(8.0))
        self.assertAlmostEqual(gap, 1.5 + m5.CIPV_CLASS_WIDTH_M[CAR]
                               - m5.CIPV_TYPICAL_WIDTH_M[CAR], places=3)

    def test_person_uses_the_ground_not_its_width(self):
        box = beside(8.0, 1.3, PERSON)
        box = (box[0], box[1] - 60, box[2], box[3] + 60)  # Tall, same bottom.
        gap, _ = self.geometry(box, PERSON)
        self.assertAlmostEqual(gap, 1.3, places=4)

    def test_bottom_cut_box_uses_the_class_width(self):
        x, y, w, h = beside(3.0, 0.2)
        cut = (x, y, w, HEIGHT - y)  # Bottom at the frame edge (hood).
        gap, distance = self.geometry(cut)
        self.assertAlmostEqual(distance, 3.0, places=4)
        self.assertAlmostEqual(gap, 0.2, places=4)

    def test_turning_left_bends_the_path_left(self):
        # Turning left at 24 deg/s, a stopped car with TTC 1 s ahead on the
        # path is at bend_bearing() = 24 * 0.6 * 0.7 = ~10 deg left of the
        # heading.
        yaw = math.radians(24.0)
        bearing = m5.bend_bearing(yaw, 1.0)
        self.assertAlmostEqual(math.degrees(bearing), 24.0 * m5.CIPV_TURN_SECONDS
                               * (1 - m5.CIPV_TURN_SECONDS / 2.0))
        z = 12.0
        box = object_box(z, -z * math.tan(bearing))
        scale = m5.ScaleTTCFilter(box[2])
        scale.lam = 1.0
        straight, _ = self.geometry(box)
        bent, _ = self.geometry(box, yaw_left=yaw, scale=scale)
        self.assertGreater(straight, 1.0)
        self.assertLess(bent, -0.7)

    def test_detection_box_not_the_prediction(self):
        # 1121 c5 f342-344: after a miss, the Kalman box of a far van slid
        # down and shrank to 8 px and read as 6 m away.
        item = track(1, beside(25.0, 1.7))
        item.filter.x[1] += 0.2  # The prediction slides 80 px down.
        item.filter.x[2] *= 0.1  # and shrinks.
        gap, distance = m5.path_geometry(item, None, ego(), HEIGHT)
        self.assertAlmostEqual(distance, 25.0, places=3)
        self.assertAlmostEqual(gap, 1.7, places=3)

    def test_a_box_bottom_jump_is_bounded_by_the_width(self):
        # 1121 c5 f341: the van's box bottom jumped 20 px; the ground row
        # alone put it at half its distance and inside the path.
        x, y, w, h = object_box(27.0, 2.6)
        gap, distance = self.geometry((x, y + 20, w, h))
        self.assertAlmostEqual(distance, 27.0, places=3)
        self.assertGreater(gap, m5.path_limit(27.0, m5.CIPV_EXIT_EXTRA_M))

    def test_a_box_of_only_the_top_is_bounded_by_the_widest_box(self):
        # 1121 c7 f195: a box around the top half of a car 2 m ahead ended
        # 10 px below the horizon, which the ground row read as 42 m.
        x, y, w, h = object_box(2.0, 0.0)
        top = (x, y, w, m5.HORIZON_V0_PX + 10 - y)
        _, distance = self.geometry(top)
        self.assertAlmostEqual(distance, m5.FOCAL_PX * m5.CIPV_CLASS_MAX_WIDTH_M[CAR] / w,
                               places=4)
        self.assertLess(distance, 7.0)
        # A car seen from the side (5 m long) keeps its ground-row distance.
        side = object_box(12.0, 4.0, width_m=5.0)
        _, distance = self.geometry(side)
        self.assertAlmostEqual(distance, 12.0, places=4)

    def test_bend_is_smooth_and_bounded(self):
        # The turn lasts CIPV_TURN_SECONDS, then the path goes straight on:
        # the bearing and its slope are continuous there (no corner in the
        # drawn edges) and approach yaw * CIPV_TURN_SECONDS far away.
        yaw, turn, step = math.radians(20.0), m5.CIPV_TURN_SECONDS, 1e-6
        self.assertAlmostEqual(m5.bend_bearing(yaw, turn), yaw * turn / 2)
        before = (m5.bend_bearing(yaw, turn) - m5.bend_bearing(yaw, turn - step)) / step
        after = (m5.bend_bearing(yaw, turn + step) - m5.bend_bearing(yaw, turn)) / step
        self.assertAlmostEqual(before, after, places=4)
        bearings = [m5.bend_bearing(yaw, t) for t in (0.3, 1.0, 2.0, 5.0, 100.0)]
        self.assertEqual(bearings, sorted(bearings))
        self.assertLess(bearings[-1], m5.bend_bearing(yaw, None))
        self.assertAlmostEqual(m5.bend_bearing(yaw, None), yaw * turn)

    def test_a_track_not_closing_in_bends_as_far_away(self):
        yaw = math.radians(10.0)
        box = object_box(20.0, 0.0)
        receding = m5.ScaleTTCFilter(box[2])
        receding.lam = -0.1
        far, _ = self.geometry(box, yaw_left=yaw, scale=receding)
        none, _ = self.geometry(box, yaw_left=yaw)
        self.assertAlmostEqual(far, none, places=9)

    def test_path_limit_is_the_half_width_close_by_and_widens_with_range(self):
        self.assertAlmostEqual(m5.path_limit(0.0), m5.CIPV_PATH_HALF_WIDTH_M)
        self.assertLess(m5.path_limit(5.0), m5.path_limit(15.0))
        self.assertAlmostEqual(m5.path_limit(80.0),
                               m5.CIPV_PATH_HALF_WIDTH_M + m5.CIPV_MARGIN_MAX_M)

    def test_warning_zone_is_the_middle_of_the_path(self):
        for range_m in (0.0, 5.0, 14.0, 40.0):
            self.assertAlmostEqual(m5.warn_limit(range_m),
                                   m5.CIPV_WARN_FRACTION * m5.path_limit(range_m))
        self.assertLess(m5.warn_limit(5.0), 0.6)


class CIPVSelectorTests(unittest.TestCase):
    def test_nearest_in_path_track_is_chosen(self):
        frames = Frames()
        far = track(1, object_box(20.0, 0.0))
        near = track(2, object_box(10.0, 0.3))
        side = track(3, object_box(6.0, 3.0))
        self.assertEqual(frames.step(far, near, side), 2)
        self.assertEqual(frames.cipv.in_path, {1, 2})
        self.assertEqual(frames.cipv.inside, {1, 2})
        self.assertEqual(frames.cipv.state, m5.CIPV_MEASURED)

    def test_car_parked_at_the_curb_is_not_chosen(self):
        # 1119 c6 f29: its side 1.12 m from the path centre; the ego passes.
        frames = Frames()
        parked = track(1, beside(9.0, m5.CIPV_PATH_HALF_WIDTH_M + 0.2))
        self.assertIsNone(frames.step(parked))
        self.assertEqual(frames.cipv.state, m5.CIPV_NONE)

    def test_car_at_the_path_edge_is_watched_but_not_inside(self):
        # 1121 c8 f399 #549: a parked car's side 0.91 m from the centre at
        # 5.6 m, in the path but not in the warning zone.
        frames = Frames()
        self.assertEqual(frames.step(track(1, beside(5.6, 0.91))), 1)
        self.assertIn(1, frames.cipv.in_path)
        self.assertNotIn(1, frames.cipv.inside)
        self.assertEqual(frames.step(track(1, beside(5.6, m5.warn_limit(5.6) - 0.05))), 1)
        self.assertIn(1, frames.cipv.inside)

    def test_warning_zone_comes_before_a_nearer_edge_track(self):
        # 1121 c4 f271: two scooters 2.5 m ahead; the one at the edge (#215)
        # was the CIPV instead of the one in front (#217).
        frames = Frames()
        edge = track(1, beside(6.0, 0.8))
        lead = track(2, object_box(12.0, 0.0))
        self.assertEqual(frames.step(edge, lead), 2)
        self.assertEqual(frames.step(edge, lead), 2)
        # Once the lead is gone the edge track becomes the CIPV.
        self.assertEqual(frames.step(edge), 1)

    def test_unconfirmed_and_edge_cut_tracks_are_not_chosen(self):
        frames = Frames()
        new = track(1, object_box(10.0, 0.0), confirmed=False)
        x, y, w, h = object_box(4.0, -0.5)
        cut = track(2, (2.0, y, w, h))  # Left edge 2 px from the frame.
        self.assertIsNone(frames.step(new, cut))

    def test_exit_margin_keeps_a_cipv_drifting_out_but_not_inside(self):
        frames = Frames()
        limit = m5.path_limit(10.0)
        frames.step(track(1, beside(10.0, limit - 0.05)))
        self.assertEqual(frames.cipv.id, 1)
        self.assertEqual(frames.step(track(1, beside(10.0, limit + 0.2))), 1)
        self.assertNotIn(1, frames.cipv.inside)
        self.assertIsNone(frames.step(track(1, beside(10.0, limit + m5.CIPV_EXIT_EXTRA_M + 0.1))))

    def test_challenger_must_stay_nearest(self):
        frames = Frames()
        lead = track(1, object_box(15.0, 0.0))
        frames.step(lead)
        other = track(2, object_box(12.0, 0.3))  # Nearer, but not by 30 %.
        steps = 0
        while frames.step(lead, other) == 1:
            steps += 1
        self.assertEqual(frames.cipv.id, 2)
        self.assertGreaterEqual(steps * DT, m5.CIPV_SWITCH_SECONDS)
        self.assertLess((steps - 1) * DT, m5.CIPV_SWITCH_SECONDS)

    def test_cut_in_switches_at_once(self):
        frames = Frames()
        lead = track(1, object_box(15.0, 0.0))
        frames.step(lead)
        self.assertEqual(frames.step(lead, track(2, object_box(8.0, -0.4))), 2)

    def test_a_track_without_a_detection_does_not_take_over(self):
        frames = Frames()
        lead = track(1, object_box(15.0, 0.0))
        frames.step(lead)
        near = track(2, object_box(8.0, -0.4))
        self.assertEqual(frames.step(lead, missed(near, 0.2)), 1)
        self.assertIn(2, frames.cipv.in_path)
        near.matched, near.missing_seconds = True, 0.0
        self.assertEqual(frames.step(lead, near), 2)

    def test_missed_cipv_is_held_then_dropped(self):
        frames = Frames()
        lead = track(1, object_box(12.0, 0.0))
        behind = track(2, object_box(25.0, 0.2))
        frames.step(lead, behind)
        held = 0
        while frames.step(missed(lead, 0.4), behind) == 1:
            self.assertEqual(frames.cipv.state, m5.CIPV_HELD)
            held += 1
        self.assertEqual(frames.cipv.id, 2)
        self.assertEqual(held, int(m5.CIPV_HOLD_SECONDS / DT + 1e-9))

    def test_new_track_at_the_cipv_takes_over_with_its_filter(self):
        frames = Frames()
        box = object_box(9.0, 0.0, MOTORCYCLE)
        old = track(1, box, MOTORCYCLE)
        scale = ready_filter(box[2], 0.3)
        frames.ttc.filters[1] = scale
        frames.step(old)
        # The scooter turns into a person box: a new track, other class group.
        new = track(7, box, PERSON, confirmed=False)
        frames.ttc.filters = {7: m5.ScaleTTCFilter(box[2])}
        frames.ttc.status = {7: m5.SCALE_STARTED}
        self.assertEqual(frames.step(new), 7)
        self.assertEqual(frames.cipv.state, m5.CIPV_HANDOVER)
        self.assertIs(frames.ttc.filters[7], scale)
        self.assertEqual(frames.ttc.status[7], m5.SCALE_UPDATED)
        self.assertTrue(scale.ready())
        self.assertEqual(frames.step(new), 7)  # Kept although unconfirmed.
        self.assertEqual(frames.cipv.state, m5.CIPV_MEASURED)

    def test_older_track_does_not_take_over(self):
        frames = Frames()
        box = object_box(9.0, 0.0)
        lead, neighbour = track(5, box), track(3, object_box(9.0, 0.6), confirmed=False)
        frames.step(lead, neighbour)
        self.assertEqual(frames.step(neighbour), 5)
        self.assertEqual(frames.cipv.state, m5.CIPV_HELD)

    def test_first_frame_or_reset_clears_the_cipv(self):
        frames = Frames()
        frames.step(track(1, object_box(10.0, 0.0)))
        frames.first = True
        self.assertIsNone(frames.step())
        self.assertEqual(frames.cipv.state, m5.CIPV_NONE)


if __name__ == "__main__":
    unittest.main()
