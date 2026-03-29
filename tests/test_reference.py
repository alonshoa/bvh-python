import json
import os
import tempfile
import unittest

import numpy as np

from bvh.reference import (
    DEFAULT_TAKE1_CONTROLLED_JOINTS,
    ManifestEntry,
    compile_reference_clip,
    load_manifest,
)


TEST_TAKE1_PATH = os.path.abspath('take1/take1/take1_noFingers_shallow11_scale_local.bvh')


class TestReferencePipeline(unittest.TestCase):

    def test_manifest_loading_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = os.path.join(temp_dir, 'manifest.json')
            with open(manifest_path, 'w') as target:
                json.dump(
                    [
                        {
                            'path': os.path.relpath(TEST_TAKE1_PATH, temp_dir),
                            'weight': 2.0,
                            'root_joint': 'b_root',
                            'controlled_joints': list(DEFAULT_TAKE1_CONTROLLED_JOINTS),
                        }
                    ],
                    target,
                )

            entries = load_manifest(manifest_path)

        self.assertEqual(len(entries), 1)
        self.assertTrue(os.path.isabs(entries[0].path))
        self.assertEqual(entries[0].weight, 2.0)
        self.assertEqual(entries[0].root_joint, 'b_root')

    def test_reference_clip_resampling_and_continuity(self):
        clip = compile_reference_clip(
            ManifestEntry(
                path=TEST_TAKE1_PATH,
                weight=1.0,
                root_joint='b_root',
                controlled_joints=DEFAULT_TAKE1_CONTROLLED_JOINTS,
            ),
            target_fps=30,
        )

        self.assertEqual(clip.frame_time, 1.0 / 30.0)
        self.assertGreater(clip.frame_count, 100)
        self.assertEqual(clip.local_rotation_quaternions.shape[0], clip.frame_count)
        self.assertEqual(clip.local_rotation_quaternions.shape[1], len(clip.joint_names))
        quaternion_norms = np.linalg.norm(clip.local_rotation_quaternions, axis=-1)
        self.assertTrue(np.allclose(quaternion_norms, 1.0, atol=1e-4))
        dots = np.sum(
            clip.local_rotation_quaternions[1:, clip.controlled_indices[0]] *
            clip.local_rotation_quaternions[:-1, clip.controlled_indices[0]],
            axis=-1,
        )
        self.assertTrue(np.all(dots > 0.0))

    def test_controlled_joint_validation_rejects_missing_names(self):
        with self.assertRaises(ValueError):
            compile_reference_clip(
                ManifestEntry(
                    path=TEST_TAKE1_PATH,
                    weight=1.0,
                    root_joint='b_root',
                    controlled_joints=('does_not_exist',),
                )
            )

    def test_controlled_joint_validation_rejects_helper_only_set(self):
        with self.assertRaises(ValueError):
            compile_reference_clip(
                ManifestEntry(
                    path=TEST_TAKE1_PATH,
                    weight=1.0,
                    root_joint='b_root',
                    controlled_joints=('b_head_null',),
                )
            )


if __name__ == '__main__':
    unittest.main()

