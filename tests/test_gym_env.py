import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np

from bvh.gym_env import BvhImitationEnv
from bvh.reference import DEFAULT_TAKE1_CONTROLLED_JOINTS


TEST_TAKE1_PATH = os.path.abspath('take1/take1/take1_noFingers_shallow11_scale_local.bvh')
TEST_TAKE1_PATH_2 = os.path.abspath('take1/take1/take1_noFingers_deep4_scale_local.bvh')


class TestBvhGymEnv(unittest.TestCase):

    def _make_manifest(self, temp_dir, clip_specs):
        manifest_path = os.path.join(temp_dir, 'manifest.json')
        with open(manifest_path, 'w') as target:
            json.dump(
                [
                    {
                        'path': path,
                        'weight': weight,
                        'root_joint': 'b_root',
                        'controlled_joints': list(DEFAULT_TAKE1_CONTROLLED_JOINTS),
                    }
                    for path, weight in clip_specs
                ],
                target,
            )
        return manifest_path

    def test_observation_and_action_shapes_are_stable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 1.0)])
            env = BvhImitationEnv(manifest_path, render_mode='rgb_array', episode_length=16)
            observation, info = env.reset(seed=7)

            self.assertEqual(observation.shape, env.observation_space.shape)
            self.assertEqual(env.action_space.shape[0], (len(DEFAULT_TAKE1_CONTROLLED_JOINTS) * 3) + 3)
            self.assertEqual(info['clip_name'], os.path.basename(TEST_TAKE1_PATH))
            env.close()

    def test_reset_samples_valid_windows_and_clip_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 6.0), (TEST_TAKE1_PATH_2, 1.0)])
            env = BvhImitationEnv(manifest_path, episode_length=8)
            counts = {os.path.basename(TEST_TAKE1_PATH): 0, os.path.basename(TEST_TAKE1_PATH_2): 0}
            for seed in range(40):
                _, info = env.reset(seed=seed)
                counts[info['clip_name']] += 1
                self.assertGreaterEqual(info['start_frame'], 0)
                self.assertLess(info['start_frame'], env.current_clip.frame_count)
            self.assertGreater(counts[os.path.basename(TEST_TAKE1_PATH)], counts[os.path.basename(TEST_TAKE1_PATH_2)])
            env.close()

    def test_step_advances_and_truncates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 1.0)])
            env = BvhImitationEnv(manifest_path, episode_length=2)
            env.reset(seed=3)
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info['frame_index'], env.start_frame + 1)

            _, _, terminated, truncated, _ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            env.close()

    def test_zero_action_tracks_reference_better_than_perturbed_action(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 1.0)])

            env_zero = BvhImitationEnv(manifest_path, episode_length=4)
            env_zero.reset(seed=11)
            _, reward_zero, terminated_zero, _, _ = env_zero.step(np.zeros(env_zero.action_space.shape, dtype=np.float32))

            env_bad = BvhImitationEnv(manifest_path, episode_length=4)
            env_bad.reset(seed=11)
            bad_action = np.ones(env_bad.action_space.shape, dtype=np.float32)
            _, reward_bad, terminated_bad, _, _ = env_bad.step(bad_action)

            self.assertGreater(reward_zero, 0.95)
            self.assertGreater(reward_zero, reward_bad)
            self.assertFalse(terminated_zero)
            env_zero.close()
            env_bad.close()

    def test_large_repeated_actions_eventually_terminate_on_divergence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 1.0)])
            env = BvhImitationEnv(manifest_path, episode_length=32)
            env.reset(seed=13)

            terminated = False
            for _ in range(8):
                _, _, terminated, truncated, _ = env.step(np.ones(env.action_space.shape, dtype=np.float32))
                if terminated or truncated:
                    break

            self.assertTrue(terminated or truncated)
            env.close()

    def test_rgb_array_render_returns_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 1.0)])
            env = BvhImitationEnv(manifest_path, render_mode='rgb_array', episode_length=4)
            env.reset(seed=5)
            frame = env.render()
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)
            env.close()

    @unittest.skipUnless(importlib.util.find_spec('stable_baselines3') and importlib.util.find_spec('gymnasium'), 'SB3/Gymnasium not installed')
    def test_sb3_smoke_run(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = self._make_manifest(temp_dir, [(TEST_TAKE1_PATH, 1.0)])
            vec_env = make_vec_env(lambda: BvhImitationEnv(manifest_path, episode_length=16), n_envs=1)
            model = PPO('MlpPolicy', vec_env, n_steps=16, batch_size=16, verbose=0)
            model.learn(total_timesteps=32)
            vec_env.close()


if __name__ == '__main__':
    unittest.main()


