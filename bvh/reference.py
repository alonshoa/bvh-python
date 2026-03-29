from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .parser import Bvh
from .kinematics import LocalPose, SkeletonClip, compile_bvh, sample_local_pose, sample_pose

LOOKAHEAD_STEPS = (1, 3, 6, 12)
TARGET_FPS = 30
DEFAULT_TAKE1_CONTROLLED_JOINTS = (
    'b_spine0',
    'b_spine1',
    'b_spine2',
    'b_spine3',
    'b_neck0',
    'b_head',
    'b_r_shoulder',
    'b_r_arm',
    'b_r_forearm',
    'b_l_shoulder',
    'b_l_arm',
    'b_l_forearm',
    'b_r_upleg',
    'b_r_leg',
    'b_r_foot',
    'b_l_upleg',
    'b_l_leg',
    'b_l_foot',
)
HELPER_KEYWORDS = (
    'eye',
    'jaw',
    'tongue',
    'thumb',
    'index',
    'middle',
    'ring',
    'pinky',
    'teeth',
    'null',
    'scap',
    'delt',
    'navel',
)


@dataclass(frozen=True)
class ManifestEntry:
    path: str
    weight: float
    root_joint: str
    controlled_joints: Tuple[str, ...]


@dataclass(frozen=True)
class BvhReferenceClip:
    name: str
    source_path: str
    skeleton: SkeletonClip
    target_fps: int
    frame_time: float
    root_joint: str
    root_index: int
    controlled_joints: Tuple[str, ...]
    controlled_indices: Tuple[int, ...]
    joint_names: Tuple[str, ...]
    local_translations: np.ndarray
    local_rotation_quaternions: np.ndarray
    local_rotation_6d: np.ndarray
    root_positions: np.ndarray
    root_yaws: np.ndarray
    root_planar_velocities: np.ndarray
    weights: float

    @property
    def frame_count(self) -> int:
        return int(self.local_rotation_quaternions.shape[0])

    @property
    def action_size(self) -> int:
        return (len(self.controlled_indices) * 3) + 3

    @property
    def observation_size(self) -> int:
        current_pose = len(self.controlled_indices) * 6
        current_root = 5
        previous_action = self.action_size
        future_targets = len(LOOKAHEAD_STEPS) * ((len(self.controlled_indices) * 6) + 3)
        return current_pose + current_root + previous_action + future_targets


def default_take1_manifest_entry(path: str, weight: float = 1.0) -> ManifestEntry:
    return ManifestEntry(
        path=path,
        weight=weight,
        root_joint='b_root',
        controlled_joints=DEFAULT_TAKE1_CONTROLLED_JOINTS,
    )


def load_manifest(path: str) -> Tuple[ManifestEntry, ...]:
    with open(path, encoding='utf-8-sig') as source:
        payload = json.load(source)

    if isinstance(payload, dict):
        entries = payload.get('clips')
    else:
        entries = payload

    if not isinstance(entries, list) or not entries:
        raise ValueError('manifest must contain a non-empty clip list')

    manifest_dir = os.path.dirname(os.path.abspath(path))
    parsed_entries = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError('manifest entries must be objects')
        if 'path' not in item or 'root_joint' not in item or 'controlled_joints' not in item:
            raise ValueError('manifest entries require path, root_joint, and controlled_joints')

        clip_path = item['path']
        if not os.path.isabs(clip_path):
            clip_path = os.path.abspath(os.path.join(manifest_dir, clip_path))

        controlled = tuple(item['controlled_joints'])
        parsed_entries.append(
            ManifestEntry(
                path=clip_path,
                weight=float(item.get('weight', 1.0)),
                root_joint=str(item['root_joint']),
                controlled_joints=controlled,
            )
        )

    return tuple(parsed_entries)


def load_reference_clips(manifest_path: str, target_fps: int = TARGET_FPS) -> Tuple[BvhReferenceClip, ...]:
    entries = load_manifest(manifest_path)
    clips = tuple(compile_reference_clip(entry, target_fps=target_fps) for entry in entries)
    validate_reference_clips(clips)
    return clips


def validate_reference_clips(clips: Sequence[BvhReferenceClip]) -> None:
    if not clips:
        raise ValueError('at least one reference clip is required')

    baseline_joint_names = clips[0].joint_names
    baseline_root = clips[0].root_joint
    baseline_controlled = clips[0].controlled_joints
    for clip in clips[1:]:
        if clip.joint_names != baseline_joint_names:
            raise ValueError('all clips in a manifest must use the same skeleton schema')
        if clip.root_joint != baseline_root:
            raise ValueError('all clips in a manifest must use the same root_joint')
        if clip.controlled_joints != baseline_controlled:
            raise ValueError('all clips in a manifest must use the same controlled_joints')


def compile_reference_clip(entry: ManifestEntry, target_fps: int = TARGET_FPS) -> BvhReferenceClip:
    with open(entry.path) as source:
        skeleton = compile_bvh(Bvh(source.read()))

    joint_names = tuple(joint.name for joint in skeleton.joints)
    if entry.root_joint not in joint_names:
        raise ValueError('root_joint {} not found in {}'.format(entry.root_joint, entry.path))

    root_index = joint_names.index(entry.root_joint)
    controlled_indices = _validate_controlled_joints(joint_names, entry.controlled_joints)

    source_local_translations = []
    source_local_quaternions = []
    source_root_positions = []
    source_root_yaws = []
    for frame_index in range(skeleton.frame_count):
        local_pose = sample_local_pose(skeleton, frame_index, apply_root_motion=True)
        pose = sample_pose(skeleton, frame_index, apply_root_motion=True)
        source_local_translations.append(np.asarray(local_pose.joint_translations, dtype=np.float32))
        source_local_quaternions.append(
            np.asarray([mat3_to_quaternion(rotation) for rotation in local_pose.joint_rotations], dtype=np.float32)
        )
        source_root_positions.append(np.asarray(pose.joint_positions[root_index], dtype=np.float32))
        source_root_yaws.append(rotation_matrix_to_yaw(pose.joint_rotations[root_index]))

    source_local_translations_np = np.asarray(source_local_translations, dtype=np.float32)
    source_local_quaternions_np = _stabilize_quaternion_signs(
        normalize_quaternions(np.asarray(source_local_quaternions, dtype=np.float32))
    )
    source_root_positions_np = np.asarray(source_root_positions, dtype=np.float32)
    source_root_yaws_np = np.unwrap(np.asarray(source_root_yaws, dtype=np.float32))

    source_times = np.arange(skeleton.frame_count, dtype=np.float32) * np.float32(skeleton.frame_time)
    if skeleton.frame_count == 1:
        target_times = np.asarray([0.0], dtype=np.float32)
    else:
        duration = float(source_times[-1])
        target_count = max(2, int(round(duration * target_fps)) + 1)
        target_times = np.linspace(0.0, duration, target_count, dtype=np.float32)

    local_translations = _resample_vectors(source_times, source_local_translations_np, target_times)
    local_rotation_quaternions = _resample_quaternions(source_times, source_local_quaternions_np, target_times)
    root_positions = _resample_vectors(source_times, source_root_positions_np, target_times)
    root_yaws = np.interp(target_times, source_times, source_root_yaws_np).astype(np.float32)
    root_planar_velocities = _compute_planar_velocities(root_positions, target_fps)
    local_rotation_6d = quaternion_to_rotation_6d(local_rotation_quaternions)

    return BvhReferenceClip(
        name=os.path.basename(entry.path),
        source_path=entry.path,
        skeleton=skeleton,
        target_fps=int(target_fps),
        frame_time=1.0 / float(target_fps),
        root_joint=entry.root_joint,
        root_index=root_index,
        controlled_joints=tuple(entry.controlled_joints),
        controlled_indices=tuple(controlled_indices),
        joint_names=joint_names,
        local_translations=local_translations.astype(np.float32),
        local_rotation_quaternions=local_rotation_quaternions.astype(np.float32),
        local_rotation_6d=local_rotation_6d.astype(np.float32),
        root_positions=root_positions.astype(np.float32),
        root_yaws=root_yaws.astype(np.float32),
        root_planar_velocities=root_planar_velocities.astype(np.float32),
        weights=float(entry.weight),
    )


def build_local_pose_for_frame(
    clip: BvhReferenceClip,
    frame_index: int,
    controlled_quaternions: np.ndarray | None = None,
    root_planar_offset: np.ndarray | None = None,
    root_yaw_offset: float = 0.0,
) -> LocalPose:
    frame_index = int(np.clip(frame_index, 0, clip.frame_count - 1))
    local_translations = np.array(clip.local_translations[frame_index], copy=True)
    local_quaternions = np.array(clip.local_rotation_quaternions[frame_index], copy=True)

    if controlled_quaternions is not None:
        local_quaternions[list(clip.controlled_indices)] = normalize_quaternions(np.asarray(controlled_quaternions, dtype=np.float32))
    if root_planar_offset is not None:
        local_translations[clip.root_index, 0] = clip.root_positions[frame_index, 0] + float(root_planar_offset[0])
        local_translations[clip.root_index, 2] = clip.root_positions[frame_index, 2] + float(root_planar_offset[1])
    else:
        local_translations[clip.root_index, 0] = clip.root_positions[frame_index, 0]
        local_translations[clip.root_index, 2] = clip.root_positions[frame_index, 2]
    local_translations[clip.root_index, 1] = clip.root_positions[frame_index, 1]

    yaw_delta_quat = axis_angle_to_quaternion((0.0, 1.0, 0.0), root_yaw_offset)
    local_quaternions[clip.root_index] = quaternion_multiply(local_quaternions[clip.root_index], yaw_delta_quat)

    return LocalPose(
        joint_translations=tuple(tuple(float(value) for value in vector) for vector in local_translations),
        joint_rotations=tuple(quaternion_to_matrix(quaternion) for quaternion in local_quaternions),
    )


def rotation_matrix_to_yaw(matrix: Sequence[Sequence[float]]) -> float:
    forward = np.asarray((matrix[0][2], matrix[1][2], matrix[2][2]), dtype=np.float32)
    return float(math.atan2(float(forward[0]), float(forward[2])))


def axis_angle_to_quaternion(axis: Sequence[float], angle: float) -> np.ndarray:
    axis_array = np.asarray(axis, dtype=np.float32)
    axis_norm = np.linalg.norm(axis_array)
    if axis_norm < 1e-8:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    axis_array = axis_array / axis_norm
    half_angle = angle * 0.5
    sine = math.sin(half_angle)
    return np.asarray((math.cos(half_angle), axis_array[0] * sine, axis_array[1] * sine, axis_array[2] * sine), dtype=np.float32)


def quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return normalize_quaternions(
        np.asarray(
            (
                (lw * rw) - (lx * rx) - (ly * ry) - (lz * rz),
                (lw * rx) + (lx * rw) + (ly * rz) - (lz * ry),
                (lw * ry) - (lx * rz) + (ly * rw) + (lz * rx),
                (lw * rz) + (lx * ry) - (ly * rx) + (lz * rw),
            ),
            dtype=np.float32,
        )
    )


def quaternion_conjugate(quaternion: Sequence[float]) -> np.ndarray:
    w, x, y, z = quaternion
    return np.asarray((w, -x, -y, -z), dtype=np.float32)


def quaternion_distance(left: Sequence[float], right: Sequence[float]) -> float:
    delta = quaternion_multiply(quaternion_conjugate(left), right)
    delta = normalize_quaternions(delta)
    angle = 2.0 * math.atan2(float(np.linalg.norm(delta[1:])), float(abs(delta[0])))
    return abs(angle)


def normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    array = np.asarray(quaternions, dtype=np.float32)
    if array.ndim == 1:
        norm = float(np.linalg.norm(array))
        if norm < 1e-8:
            return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
        return array / norm

    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return array / norms


def mat3_to_quaternion(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray(
            (
                0.25 * scale,
                (matrix[2][1] - matrix[1][2]) / scale,
                (matrix[0][2] - matrix[2][0]) / scale,
                (matrix[1][0] - matrix[0][1]) / scale,
            ),
            dtype=np.float32,
        )
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        quaternion = np.asarray(
            (
                (matrix[2][1] - matrix[1][2]) / scale,
                0.25 * scale,
                (matrix[0][1] + matrix[1][0]) / scale,
                (matrix[0][2] + matrix[2][0]) / scale,
            ),
            dtype=np.float32,
        )
    elif matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        quaternion = np.asarray(
            (
                (matrix[0][2] - matrix[2][0]) / scale,
                (matrix[0][1] + matrix[1][0]) / scale,
                0.25 * scale,
                (matrix[1][2] + matrix[2][1]) / scale,
            ),
            dtype=np.float32,
        )
    else:
        scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        quaternion = np.asarray(
            (
                (matrix[1][0] - matrix[0][1]) / scale,
                (matrix[0][2] + matrix[2][0]) / scale,
                (matrix[1][2] + matrix[2][1]) / scale,
                0.25 * scale,
            ),
            dtype=np.float32,
        )
    return normalize_quaternions(quaternion)


def quaternion_to_matrix(quaternion: Sequence[float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    w, x, y, z = normalize_quaternions(np.asarray(quaternion, dtype=np.float32))
    return (
        (
            float(1.0 - (2.0 * ((y * y) + (z * z)))),
            float(2.0 * ((x * y) - (z * w))),
            float(2.0 * ((x * z) + (y * w))),
        ),
        (
            float(2.0 * ((x * y) + (z * w))),
            float(1.0 - (2.0 * ((x * x) + (z * z)))),
            float(2.0 * ((y * z) - (x * w))),
        ),
        (
            float(2.0 * ((x * z) - (y * w))),
            float(2.0 * ((y * z) + (x * w))),
            float(1.0 - (2.0 * ((x * x) + (y * y)))),
        ),
    )


def quaternion_to_rotation_6d(quaternions: np.ndarray) -> np.ndarray:
    matrices = np.asarray([quaternion_to_matrix(quaternion) for quaternion in np.asarray(quaternions).reshape(-1, 4)], dtype=np.float32)
    first_two_columns = matrices[:, :, :2].reshape(-1, 6)
    return first_two_columns.reshape(quaternions.shape[:-1] + (6,))


def _validate_controlled_joints(joint_names: Sequence[str], controlled_joints: Sequence[str]) -> Tuple[int, ...]:
    if not controlled_joints:
        raise ValueError('controlled_joints must be non-empty')
    missing = [joint_name for joint_name in controlled_joints if joint_name not in joint_names]
    if missing:
        raise ValueError('controlled_joints missing from skeleton: {}'.format(', '.join(missing)))
    if all(_is_helper_joint(joint_name) for joint_name in controlled_joints):
        raise ValueError('controlled_joints must include non-helper joints')
    return tuple(joint_names.index(joint_name) for joint_name in controlled_joints)


def _is_helper_joint(joint_name: str) -> bool:
    lowered = joint_name.lower()
    return any(keyword in lowered for keyword in HELPER_KEYWORDS)


def _compute_planar_velocities(root_positions: np.ndarray, target_fps: int) -> np.ndarray:
    planar = np.asarray(root_positions[:, (0, 2)], dtype=np.float32)
    velocities = np.zeros_like(planar)
    if len(planar) > 1:
        velocities[1:] = (planar[1:] - planar[:-1]) * float(target_fps)
        velocities[0] = velocities[1]
    return velocities


def _resample_vectors(source_times: np.ndarray, values: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    flat_values = values.reshape(values.shape[0], -1)
    flat_result = np.zeros((target_times.shape[0], flat_values.shape[1]), dtype=np.float32)
    for column_index in range(flat_values.shape[1]):
        flat_result[:, column_index] = np.interp(target_times, source_times, flat_values[:, column_index])
    return flat_result.reshape((target_times.shape[0],) + values.shape[1:])


def _resample_quaternions(source_times: np.ndarray, quaternions: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    joint_count = quaternions.shape[1]
    result = np.zeros((target_times.shape[0], joint_count, 4), dtype=np.float32)
    for target_index, target_time in enumerate(target_times):
        right_index = int(np.searchsorted(source_times, target_time, side='left'))
        if right_index <= 0:
            result[target_index] = quaternions[0]
            continue
        if right_index >= len(source_times):
            result[target_index] = quaternions[-1]
            continue

        left_index = right_index - 1
        left_time = float(source_times[left_index])
        right_time = float(source_times[right_index])
        if right_time <= left_time:
            alpha = 0.0
        else:
            alpha = (float(target_time) - left_time) / (right_time - left_time)
        result[target_index] = np.asarray(
            [
                quaternion_slerp(quaternions[left_index, joint_index], quaternions[right_index, joint_index], alpha)
                for joint_index in range(joint_count)
            ],
            dtype=np.float32,
        )
    return normalize_quaternions(result)


def quaternion_slerp(left: Sequence[float], right: Sequence[float], alpha: float) -> np.ndarray:
    left_q = normalize_quaternions(np.asarray(left, dtype=np.float32))
    right_q = normalize_quaternions(np.asarray(right, dtype=np.float32))
    dot = float(np.dot(left_q, right_q))
    if dot < 0.0:
        right_q = -right_q
        dot = -dot
    if dot > 0.9995:
        return normalize_quaternions(left_q + (alpha * (right_q - left_q)))
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    scale_left = math.cos(theta) - (dot * sin_theta / sin_theta_0)
    scale_right = sin_theta / sin_theta_0
    return normalize_quaternions((scale_left * left_q) + (scale_right * right_q))


def _stabilize_quaternion_signs(quaternions: np.ndarray) -> np.ndarray:
    stabilized = np.array(quaternions, copy=True)
    for frame_index in range(1, stabilized.shape[0]):
        dots = np.sum(stabilized[frame_index - 1] * stabilized[frame_index], axis=-1)
        flip_mask = dots < 0.0
        stabilized[frame_index, flip_mask] *= -1.0
    return stabilized



