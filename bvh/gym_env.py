from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .kinematics import PoseSample, sample_pose_from_local_pose
from .reference import (
    LOOKAHEAD_STEPS,
    BvhReferenceClip,
    axis_angle_to_quaternion,
    build_local_pose_for_frame,
    load_reference_clips,
    normalize_quaternions,
    quaternion_distance,
    quaternion_multiply,
    quaternion_to_rotation_6d,
)
from .render import CameraState, blit_rgb_array_to_surface, create_camera, render_pose_rgb_array

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class _CompatEnv:
        metadata = {}

        def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
            return None, {}

    class _CompatBox:
        def __init__(self, low, high, shape, dtype=np.float32):
            self.shape = tuple(shape)
            self.dtype = np.dtype(dtype)
            self.low = np.full(self.shape, low, dtype=self.dtype)
            self.high = np.full(self.shape, high, dtype=self.dtype)

        def sample(self):
            return np.random.uniform(self.low, self.high).astype(self.dtype)

        def contains(self, value) -> bool:
            array = np.asarray(value, dtype=self.dtype)
            return array.shape == self.shape

    class _CompatSpaces:
        Box = _CompatBox

    class _CompatGym:
        Env = _CompatEnv

    gym = _CompatGym()
    spaces = _CompatSpaces()


ROTATION_DELTA_SCALE = 0.35
ROOT_PLANAR_DELTA_SCALE = 2.5
ROOT_YAW_DELTA_SCALE = 0.45


@dataclass(frozen=True)
class RewardWeights:
    pose: float = 0.50
    root: float = 0.20
    velocity: float = 0.15
    smoothness: float = 0.10
    action: float = 0.05


class BvhImitationEnv(gym.Env):
    metadata = {'render_modes': [None, 'human', 'rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        manifest_path: str,
        render_mode: Optional[str] = None,
        episode_length: int = 240,
        target_fps: int = 30,
        reward_weights: RewardWeights = RewardWeights(),
        reference_overlay: bool = True,
    ) -> None:
        self.manifest_path = os.path.abspath(manifest_path)
        self.render_mode = render_mode
        self.episode_length = int(episode_length)
        self.target_fps = int(target_fps)
        self.reward_weights = reward_weights
        self.reference_overlay = reference_overlay

        self.reference_clips = load_reference_clips(self.manifest_path, target_fps=self.target_fps)
        self.clip = self.reference_clips[0]
        self.max_lookahead = max(LOOKAHEAD_STEPS)
        self.rng = np.random.default_rng()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.clip.action_size,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.clip.observation_size,),
            dtype=np.float32,
        )

        self.current_clip: BvhReferenceClip = self.clip
        self.current_frame = 0
        self.start_frame = 0
        self.steps_taken = 0
        self.previous_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.agent_controlled_quaternions = np.zeros((len(self.clip.controlled_indices), 4), dtype=np.float32)
        self.root_planar_offset = np.zeros(2, dtype=np.float32)
        self.root_yaw_offset = 0.0
        self.agent_root_velocity = np.zeros(2, dtype=np.float32)
        self.agent_pose: Optional[PoseSample] = None
        self.reference_pose: Optional[PoseSample] = None
        self.camera: Optional[CameraState] = None
        self._human_screen = None
        self._human_clock = None
        self._human_font = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_clip = self._sample_clip()
        self.start_frame = self._sample_start_frame(self.current_clip)
        self.current_frame = self.start_frame
        self.steps_taken = 0
        self.previous_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.root_planar_offset = np.zeros(2, dtype=np.float32)
        self.root_yaw_offset = 0.0
        self.agent_controlled_quaternions = np.array(
            self.current_clip.local_rotation_quaternions[self.current_frame, self.current_clip.controlled_indices],
            copy=True,
        )
        self.agent_root_velocity = np.array(self.current_clip.root_planar_velocities[self.current_frame], copy=True)
        self.agent_pose = self._build_agent_pose()
        self.reference_pose = sample_pose_from_local_pose(
            self.current_clip.skeleton,
            build_local_pose_for_frame(self.current_clip, self.current_frame),
        )
        self.camera = create_camera(self.current_clip.skeleton, self.agent_pose)

        observation = self._build_observation()
        info = self._build_info({})
        return observation, info

    def step(self, action):
        action_array = np.asarray(action, dtype=np.float32).reshape(self.action_space.shape)
        action_array = np.clip(action_array, self.action_space.low, self.action_space.high)

        next_frame = min(self.current_frame + 1, self.current_clip.frame_count - 1)
        reference_quaternions = self.current_clip.local_rotation_quaternions[next_frame, self.current_clip.controlled_indices]
        rotation_actions = action_array[: len(self.current_clip.controlled_indices) * 3].reshape(len(self.current_clip.controlled_indices), 3)
        delta_quaternions = np.asarray([_rotation_delta_to_quaternion(delta) for delta in rotation_actions], dtype=np.float32)
        self.agent_controlled_quaternions = normalize_quaternions(
            np.asarray(
                [quaternion_multiply(reference_quaternions[index], delta_quaternions[index]) for index in range(len(delta_quaternions))],
                dtype=np.float32,
            )
        )

        reference_root_planar = self.current_clip.root_positions[next_frame, (0, 2)]
        reference_root_velocity = self.current_clip.root_planar_velocities[next_frame]
        self.root_planar_offset = action_array[-3:-1] * ROOT_PLANAR_DELTA_SCALE
        self.root_yaw_offset = float(action_array[-1] * ROOT_YAW_DELTA_SCALE)

        previous_agent_root_planar = self._agent_root_planar(self.current_frame)
        self.current_frame = next_frame
        self.steps_taken += 1
        self.agent_pose = self._build_agent_pose()
        self.reference_pose = sample_pose_from_local_pose(
            self.current_clip.skeleton,
            build_local_pose_for_frame(self.current_clip, self.current_frame),
        )
        current_agent_root_planar = self._agent_root_planar(self.current_frame)
        self.agent_root_velocity = (current_agent_root_planar - previous_agent_root_planar) * float(self.target_fps)

        reward, reward_terms = self._compute_reward(action_array, reference_root_planar, reference_root_velocity)
        terminated = self._is_diverged(reward_terms)
        truncated = self.steps_taken >= self.episode_length or self.current_frame >= (self.current_clip.frame_count - 1)
        observation = self._build_observation()
        info = self._build_info(reward_terms)
        self.previous_action = action_array

        return observation, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.agent_pose is None:
            return None

        reference_pose = self.reference_pose if self.reference_overlay else None
        frame = render_pose_rgb_array(
            self.agent_pose,
            self.current_clip.skeleton,
            width=640,
            height=480,
            camera=self.camera,
            reference_pose=reference_pose,
        )
        if self.render_mode == 'rgb_array':
            return frame
        if self.render_mode == 'human':
            try:
                import pygame
            except ImportError as exc:
                raise RuntimeError('pygame is required for human rendering') from exc
            if self._human_screen is None:
                pygame.init()
                self._human_screen = pygame.display.set_mode((frame.shape[1], frame.shape[0]))
                self._human_clock = pygame.time.Clock()
                pygame.display.set_caption('BVH Gym')
            blit_rgb_array_to_surface(self._human_screen, frame)
            pygame.display.flip()
            self._human_clock.tick(self.target_fps)
        return None

    def close(self):
        if self._human_screen is not None:
            try:
                import pygame
            except ImportError:
                return
            pygame.quit()
            self._human_screen = None
            self._human_clock = None

    def _sample_clip(self) -> BvhReferenceClip:
        weights = np.asarray([clip.weights for clip in self.reference_clips], dtype=np.float32)
        probabilities = weights / np.sum(weights)
        clip_index = int(self.rng.choice(len(self.reference_clips), p=probabilities))
        return self.reference_clips[clip_index]

    def _sample_start_frame(self, clip: BvhReferenceClip) -> int:
        max_start = clip.frame_count - self.episode_length - self.max_lookahead - 1
        if max_start <= 0:
            return 0
        return int(self.rng.integers(0, max_start + 1))

    def _build_agent_pose(self) -> PoseSample:
        local_pose = build_local_pose_for_frame(
            self.current_clip,
            self.current_frame,
            controlled_quaternions=self.agent_controlled_quaternions,
            root_planar_offset=self.root_planar_offset,
            root_yaw_offset=self.root_yaw_offset,
        )
        return sample_pose_from_local_pose(self.current_clip.skeleton, local_pose)

    def _agent_root_planar(self, frame_index: int) -> np.ndarray:
        return np.asarray(
            (
                self.current_clip.root_positions[frame_index, 0] + self.root_planar_offset[0],
                self.current_clip.root_positions[frame_index, 2] + self.root_planar_offset[1],
            ),
            dtype=np.float32,
        )

    def _build_observation(self) -> np.ndarray:
        clip = self.current_clip
        frame_index = self.current_frame
        current_root_reference = clip.root_positions[frame_index]
        current_root_yaw_reference = clip.root_yaws[frame_index]
        current_rot_6d = quaternion_to_rotation_6d(self.agent_controlled_quaternions).reshape(-1)
        current_root_features = np.asarray(
            (
                self.root_planar_offset[0],
                self.root_planar_offset[1],
                _wrap_angle(self.root_yaw_offset),
                self.agent_root_velocity[0],
                self.agent_root_velocity[1],
            ),
            dtype=np.float32,
        )

        future_features = []
        for lookahead in LOOKAHEAD_STEPS:
            future_index = min(frame_index + lookahead, clip.frame_count - 1)
            future_rot_6d = clip.local_rotation_6d[future_index, clip.controlled_indices].reshape(-1)
            future_root_planar = clip.root_positions[future_index][[0, 2]] - current_root_reference[[0, 2]]
            future_root_yaw = _wrap_angle(float(clip.root_yaws[future_index] - current_root_yaw_reference))
            future_features.append(future_rot_6d.astype(np.float32))
            future_features.append(np.asarray((future_root_planar[0], future_root_planar[1], future_root_yaw), dtype=np.float32))

        observation = np.concatenate(
            [current_rot_6d.astype(np.float32), current_root_features, self.previous_action.astype(np.float32)] + future_features
        )
        return observation.astype(np.float32)

    def _compute_reward(self, action: np.ndarray, reference_root_planar: np.ndarray, reference_root_velocity: np.ndarray):
        clip = self.current_clip
        reference_controlled = clip.local_rotation_quaternions[self.current_frame, clip.controlled_indices]
        pose_error = float(
            np.mean(
                [
                    quaternion_distance(self.agent_controlled_quaternions[index], reference_controlled[index])
                    for index in range(len(clip.controlled_indices))
                ]
            )
        )
        pose_reward = math.exp(-2.0 * pose_error)

        root_planar_error = float(np.linalg.norm(self._agent_root_planar(self.current_frame) - reference_root_planar)) / max(clip.skeleton.character_height, 1.0)
        root_yaw_error = abs(self.root_yaw_offset)
        root_reward = math.exp(-(2.5 * root_planar_error) - root_yaw_error)

        velocity_error = float(np.linalg.norm(self.agent_root_velocity - reference_root_velocity)) / max(clip.skeleton.character_height, 1.0)
        velocity_reward = math.exp(-2.0 * velocity_error)

        smoothness_reward = math.exp(-0.5 * float(np.mean((action - self.previous_action) ** 2)))
        action_reward = math.exp(-0.5 * float(np.mean(action ** 2)))

        total_reward = (
            (self.reward_weights.pose * pose_reward) +
            (self.reward_weights.root * root_reward) +
            (self.reward_weights.velocity * velocity_reward) +
            (self.reward_weights.smoothness * smoothness_reward) +
            (self.reward_weights.action * action_reward)
        )
        terms = {
            'pose_reward': pose_reward,
            'root_reward': root_reward,
            'velocity_reward': velocity_reward,
            'smoothness_reward': smoothness_reward,
            'action_reward': action_reward,
            'pose_error': pose_error,
            'root_planar_error': root_planar_error,
            'root_yaw_error': root_yaw_error,
            'velocity_error': velocity_error,
        }
        return total_reward, terms

    def _is_diverged(self, reward_terms: dict) -> bool:
        clip = self.current_clip
        if reward_terms['pose_error'] > 0.55:
            return True
        if reward_terms['root_planar_error'] > 0.18:
            return True
        if reward_terms['root_yaw_error'] > 0.40:
            return True
        if np.linalg.norm(self.agent_root_velocity) > clip.skeleton.character_height * 2.0:
            return True
        return False

    def _build_info(self, reward_terms: dict) -> dict:
        info = {
            'clip_name': self.current_clip.name,
            'frame_index': self.current_frame,
            'start_frame': self.start_frame,
            'steps_taken': self.steps_taken,
        }
        info.update(reward_terms)
        return info


def load_env_config(manifest_path: str) -> dict:
    with open(manifest_path) as source:
        payload = json.load(source)
    if isinstance(payload, dict):
        return payload
    return {'clips': payload}


def _rotation_delta_to_quaternion(delta_vector: Sequence[float]) -> np.ndarray:
    vector = np.asarray(delta_vector, dtype=np.float32) * ROTATION_DELTA_SCALE
    angle = float(np.linalg.norm(vector))
    if angle < 1e-8:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    axis = vector / angle
    return axis_angle_to_quaternion(axis, angle)


def _wrap_angle(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))



