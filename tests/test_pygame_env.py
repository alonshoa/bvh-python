import unittest

from bvh import Bvh
from bvh.kinematics import PoseSample, compile_bvh
from bvh.viewer import (
    MAX_SPEED,
    MAX_CAMERA_SCALE,
    MIN_SPEED,
    MIN_CAMERA_SCALE,
    SPEED_STEP,
    CameraState,
    PlaybackState,
    Obstacle,
    adjust_speed,
    adjust_camera_zoom,
    advance_playback,
    build_course,
    clamp_camera_scale,
    clamp_speed,
    mark_collision,
    pose_collides,
    restart_playback,
    toggle_playback,
)


class TestPygameEnvironmentLogic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open('tests/test_mocapbank.bvh') as source:
            cls.mocapbank_clip = compile_bvh(Bvh(source.read()))
        with open('tests/test_freebvh.bvh') as source:
            cls.freebvh_clip = compile_bvh(Bvh(source.read()))

    def test_course_generation_matches_clip_axis(self):
        mocapbank_course = build_course(self.mocapbank_clip)
        freebvh_course = build_course(self.freebvh_clip)

        self.assertEqual(mocapbank_course.corridor_axis, self.mocapbank_clip.dominant_axis)
        self.assertEqual(freebvh_course.corridor_axis, self.freebvh_clip.dominant_axis)
        self.assertEqual(len(mocapbank_course.obstacles), 0)
        self.assertEqual(len(freebvh_course.obstacles), 0)

    def test_obstacles_stay_within_world_bounds(self):
        course = build_course(self.mocapbank_clip)

        for obstacle in course.obstacles:
            self.assertGreater(obstacle.max_x, obstacle.min_x)
            self.assertGreater(obstacle.max_z, obstacle.min_z)
            self.assertGreater(obstacle.height, 0.0)
            self.assertGreaterEqual(obstacle.min_x, course.world_bounds[0][0])
            self.assertLessEqual(obstacle.max_x, course.world_bounds[0][1])
            self.assertGreaterEqual(obstacle.min_z, course.world_bounds[1][0])
            self.assertLessEqual(obstacle.max_z, course.world_bounds[1][1])

    def test_root_capsule_collision_hit_and_miss(self):
        obstacle = Obstacle(min_x=-2.0, max_x=2.0, min_z=-2.0, max_z=2.0, height=10.0)
        course = build_course(self.mocapbank_clip)
        collision_course = course.__class__(
            world_bounds=course.world_bounds,
            corridor_axis=course.corridor_axis,
            corridor_bounds=course.corridor_bounds,
            root_radius=2.0,
            obstacles=(obstacle,),
        )

        hit_pose = PoseSample(
            joint_positions=((0.0, 0.0, 0.0),),
            bone_segments=(),
            end_site_points=(),
            root_world_position=(1.0, 0.0, 1.0),
        )
        miss_pose = PoseSample(
            joint_positions=((0.0, 0.0, 0.0),),
            bone_segments=(),
            end_site_points=(),
            root_world_position=(10.0, 0.0, 10.0),
        )

        self.assertTrue(pose_collides(collision_course, hit_pose))
        self.assertFalse(pose_collides(collision_course, miss_pose))
        self.assertFalse(pose_collides(course, hit_pose))

    def test_playback_end_state_without_loop(self):
        state = PlaybackState(frame_cursor=self.mocapbank_clip.frame_count - 1.2, playing=True, loop=False, speed=1.0)
        advanced = advance_playback(state, self.mocapbank_clip, self.mocapbank_clip.frame_time)

        self.assertFalse(advanced.playing)
        self.assertEqual(advanced.frame_cursor, float(self.mocapbank_clip.frame_count - 1))

    def test_playback_wraps_with_loop(self):
        state = PlaybackState(frame_cursor=self.freebvh_clip.frame_count - 0.25, playing=True, loop=True, speed=1.0)
        advanced = advance_playback(state, self.freebvh_clip, self.freebvh_clip.frame_time)

        self.assertTrue(advanced.playing)
        self.assertLess(advanced.frame_cursor, 1.5)

    def test_collision_pause_and_reset(self):
        state = PlaybackState(frame_cursor=12.0, playing=True, loop=True, speed=1.0, collided=False)
        collided = mark_collision(state)
        restarted = restart_playback(collided)

        self.assertTrue(collided.collided)
        self.assertFalse(collided.playing)
        self.assertEqual(restarted.frame_cursor, 0.0)
        self.assertTrue(restarted.playing)
        self.assertFalse(restarted.collided)

    def test_play_pause_toggle_respects_collision_lock(self):
        paused = toggle_playback(PlaybackState(playing=True))
        locked = toggle_playback(PlaybackState(playing=False, collided=True))

        self.assertFalse(paused.playing)
        self.assertFalse(locked.playing)
        self.assertTrue(locked.collided)

    def test_speed_clamping(self):
        fast = adjust_speed(PlaybackState(speed=MAX_SPEED), SPEED_STEP)
        slow = adjust_speed(PlaybackState(speed=MIN_SPEED), -SPEED_STEP)

        self.assertEqual(fast.speed, MAX_SPEED)
        self.assertEqual(slow.speed, MIN_SPEED)
        self.assertEqual(clamp_speed(100.0), MAX_SPEED)
        self.assertEqual(clamp_speed(0.0), MIN_SPEED)

    def test_camera_zoom_clamping(self):
        camera = CameraState(focus_x=0.0, focus_z=0.0, scale=5.0)

        zoomed_in = adjust_camera_zoom(camera, 100.0)
        self.assertEqual(zoomed_in.scale, MAX_CAMERA_SCALE)

        zoomed_out = adjust_camera_zoom(camera, -100.0)
        self.assertEqual(zoomed_out.scale, MIN_CAMERA_SCALE)
        self.assertEqual(clamp_camera_scale(100.0), MAX_CAMERA_SCALE)
        self.assertEqual(clamp_camera_scale(0.0), MIN_CAMERA_SCALE)


if __name__ == '__main__':
    unittest.main()


