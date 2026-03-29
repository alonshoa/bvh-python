import math
import unittest

from bvh import Bvh
from bvh.kinematics import compile_bvh, sample_pose


class TestKinematics(unittest.TestCase):

    def test_compile_joint_structure_mocapbank(self):
        with open('tests/test_mocapbank.bvh') as source:
            clip = compile_bvh(Bvh(source.read()))

        self.assertEqual(len(clip.joints), 19)
        self.assertEqual(clip.joints[0].name, 'Hips')
        self.assertEqual(clip.joints[1].parent_index, 0)
        self.assertEqual(clip.joints[4].name, 'LeftShoulder')
        self.assertEqual(clip.joints[4].end_site_offset, None)
        end_sites = [joint for joint in clip.joints if joint.end_site_offset is not None]
        self.assertEqual(len(end_sites), 5)

    def test_compile_joint_structure_freebvh(self):
        with open('tests/test_freebvh.bvh') as source:
            clip = compile_bvh(Bvh(source.read()))

        self.assertEqual(clip.joints[0].name, 'mixamorig:Hips')
        self.assertEqual(clip.joints[4].name, 'mixamorig:Neck')
        self.assertEqual(clip.joints[5].offset, (-0.0, 10.3218, 3.1424))
        self.assertGreater(clip.character_height, 50.0)

    def test_root_world_position_matches_frame_channels(self):
        with open('tests/test_mocapbank.bvh') as source:
            mocap = Bvh(source.read())
        clip = compile_bvh(mocap)

        pose = sample_pose(clip, 22, apply_root_motion=True)
        expected = (
            mocap.frame_joint_channel(22, 'Hips', 'Xposition'),
            mocap.frame_joint_channel(22, 'Hips', 'Yposition'),
            mocap.frame_joint_channel(22, 'Hips', 'Zposition'),
        )
        for actual, wanted in zip(pose.root_world_position, expected):
            self.assertAlmostEqual(actual, wanted, places=4)

    def test_root_stays_at_origin_without_root_motion(self):
        with open('tests/test_mocapbank.bvh') as source:
            clip = compile_bvh(Bvh(source.read()))

        pose = sample_pose(clip, 22, apply_root_motion=False)
        self.assertEqual(pose.root_world_position, (0.0, 0.0, 0.0))

    def test_bone_lengths_stay_constant(self):
        with open('tests/test_mocapbank.bvh') as source:
            clip = compile_bvh(Bvh(source.read()))

        baseline = sample_pose(clip, 0, apply_root_motion=True)
        comparison = sample_pose(clip, 120, apply_root_motion=True)

        for joint_index, joint in enumerate(clip.joints):
            if joint.parent_index == -1:
                continue
            base_length = _distance(
                baseline.joint_positions[joint_index],
                baseline.joint_positions[joint.parent_index],
            )
            other_length = _distance(
                comparison.joint_positions[joint_index],
                comparison.joint_positions[joint.parent_index],
            )
            self.assertAlmostEqual(base_length, other_length, places=4)

        self.assertEqual(len(baseline.end_site_points), len(comparison.end_site_points))
        for base_point, other_point, joint in zip(
            baseline.end_site_points,
            comparison.end_site_points,
            [item for item in clip.joints if item.end_site_offset is not None],
        ):
            base_length = _distance(base_point, baseline.joint_positions[clip.joints.index(joint)])
            other_length = _distance(other_point, comparison.joint_positions[clip.joints.index(joint)])
            self.assertAlmostEqual(base_length, other_length, places=4)

    def test_channel_order_sensitive_rotation_sampling(self):
        mocap = Bvh(
            '\n'.join(
                [
                    'HIERARCHY',
                    'ROOT Hips',
                    '{',
                    '  OFFSET 0 0 0',
                    '  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation',
                    '  JOINT Arm',
                    '  {',
                    '    OFFSET 0 10 0',
                    '    CHANNELS 3 Zrotation Xrotation Yrotation',
                    '    End Site',
                    '    {',
                    '      OFFSET 0 5 0',
                    '    }',
                    '  }',
                    '}',
                    'MOTION',
                    'Frames: 1',
                    'Frame Time: 0.0333333',
                    '0 0 0 0 0 0 90 90 0',
                    '',
                ]
            )
        )
        clip = compile_bvh(mocap)
        pose = sample_pose(clip, 0, apply_root_motion=True)

        self.assertEqual(pose.joint_positions[1], (0.0, 10.0, 0.0))
        self.assertAlmostEqual(pose.end_site_points[0][0], 0.0, places=4)
        self.assertAlmostEqual(pose.end_site_points[0][1], 10.0, places=4)
        self.assertAlmostEqual(pose.end_site_points[0][2], 5.0, places=4)

    def test_scene_root_bvh_uses_body_root_translation(self):
        with open('take1/take1/take1_noFingers_shallow11_scale_local.bvh') as source:
            clip = compile_bvh(Bvh(source.read()))

        pose = sample_pose(clip, 0, apply_root_motion=True)
        self.assertEqual(clip.joints[0].name, 'b_root')
        self.assertEqual(clip.joints[1].name, 'b_spine0')
        self.assertAlmostEqual(pose.root_world_position[0], 0.0, places=3)
        self.assertAlmostEqual(pose.root_world_position[1], 92.4, places=3)
        self.assertAlmostEqual(pose.root_world_position[2], 0.0, places=3)
        self.assertGreater(pose.joint_positions[6][1], pose.root_world_position[1] + 40.0)
        self.assertGreater(len(pose.bone_segments), 50)


def _distance(left, right):
    return math.sqrt(
        ((left[0] - right[0]) ** 2) +
        ((left[1] - right[1]) ** 2) +
        ((left[2] - right[2]) ** 2)
    )


if __name__ == '__main__':
    unittest.main()

