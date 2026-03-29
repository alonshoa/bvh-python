from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .parser import Bvh, BvhNode

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
Segment3 = Tuple[Vec3, Vec3]


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent_index: int
    offset: Vec3
    channels: Tuple[str, ...]
    channel_offset: int
    end_site_offset: Optional[Vec3] = None


@dataclass(frozen=True)
class SkeletonClip:
    joints: Tuple[JointSpec, ...]
    frames: Tuple[Tuple[float, ...], ...]
    frame_time: float
    motion_bounds: Tuple[Tuple[float, float], Tuple[float, float]]
    character_height: float
    root_positions: Tuple[Vec3, ...]

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def dominant_axis(self) -> str:
        x_span = self.motion_bounds[0][1] - self.motion_bounds[0][0]
        z_span = self.motion_bounds[1][1] - self.motion_bounds[1][0]
        return 'x' if x_span >= z_span else 'z'


@dataclass(frozen=True)
class PoseSample:
    joint_positions: Tuple[Vec3, ...]
    bone_segments: Tuple[Segment3, ...]
    end_site_points: Tuple[Vec3, ...]
    root_world_position: Vec3
    joint_rotations: Tuple[Mat3, ...] = ()


@dataclass(frozen=True)
class LocalPose:
    joint_translations: Tuple[Vec3, ...]
    joint_rotations: Tuple[Mat3, ...]


IDENTITY_MATRIX: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def compile_bvh(mocap: Bvh) -> SkeletonClip:
    root = _select_skeleton_root(mocap, next(mocap.root.filter('ROOT')))
    joints = []
    channel_offset = mocap.get_joint_channels_index(root.name)

    def visit(node: BvhNode, parent_index: int) -> None:
        nonlocal channel_offset
        channels = _read_channels(node)
        joint = JointSpec(
            name=node.name,
            parent_index=parent_index,
            offset=_read_offset(node),
            channels=channels,
            channel_offset=channel_offset,
            end_site_offset=_read_end_site_offset(node),
        )
        joint_index = len(joints)
        joints.append(joint)
        channel_offset += len(channels)
        for child in node.filter('JOINT'):
            visit(child, joint_index)

    visit(root, -1)

    frames = tuple(tuple(float(value) for value in frame) for frame in mocap.frames)
    root_positions = tuple(_joint_local_translation(joints[0], frame, apply_root_motion=True) for frame in frames)
    motion_bounds = _compute_motion_bounds(root_positions)
    character_height = _compute_character_height(tuple(joints))

    return SkeletonClip(
        joints=tuple(joints),
        frames=frames,
        frame_time=mocap.frame_time,
        motion_bounds=motion_bounds,
        character_height=character_height,
        root_positions=root_positions,
    )


def sample_pose(clip: SkeletonClip, frame_index: int, apply_root_motion: bool = True) -> PoseSample:
    if not clip.frames:
        raise IndexError('cannot sample pose from an empty clip')
    if frame_index < 0 or frame_index >= clip.frame_count:
        raise IndexError('frame index out of range')

    frame = clip.frames[frame_index]
    local_translations = []
    local_rotations = []

    for joint in clip.joints:
        local_translations.append(_joint_local_translation(joint, frame, apply_root_motion))
        local_rotations.append(_joint_local_rotation(joint, frame))

    return sample_pose_from_local_pose(
        clip,
        LocalPose(
            joint_translations=tuple(local_translations),
            joint_rotations=tuple(local_rotations),
        ),
    )


def sample_local_pose(clip: SkeletonClip, frame_index: int, apply_root_motion: bool = True) -> LocalPose:
    if not clip.frames:
        raise IndexError('cannot sample pose from an empty clip')
    if frame_index < 0 or frame_index >= clip.frame_count:
        raise IndexError('frame index out of range')

    frame = clip.frames[frame_index]
    local_translations = []
    local_rotations = []
    for joint in clip.joints:
        local_translations.append(_joint_local_translation(joint, frame, apply_root_motion))
        local_rotations.append(_joint_local_rotation(joint, frame))

    return LocalPose(
        joint_translations=tuple(local_translations),
        joint_rotations=tuple(local_rotations),
    )


def sample_pose_from_local_pose(clip: SkeletonClip, local_pose: LocalPose) -> PoseSample:
    joint_positions = []
    joint_rotations = []
    bone_segments = []
    end_site_points = []

    if len(local_pose.joint_translations) != len(clip.joints):
        raise ValueError('joint translation count does not match clip joints')
    if len(local_pose.joint_rotations) != len(clip.joints):
        raise ValueError('joint rotation count does not match clip joints')

    for joint_index, joint in enumerate(clip.joints):
        local_translation = local_pose.joint_translations[joint_index]
        local_rotation = local_pose.joint_rotations[joint_index]

        if joint.parent_index == -1:
            world_position = local_translation
            world_rotation = local_rotation
        else:
            parent_position = joint_positions[joint.parent_index]
            parent_rotation = joint_rotations[joint.parent_index]
            world_position = _vec_add(parent_position, _mat_vec_mul(parent_rotation, local_translation))
            world_rotation = _mat_mul(parent_rotation, local_rotation)
            bone_segments.append((parent_position, world_position))

        joint_positions.append(world_position)
        joint_rotations.append(world_rotation)

        if joint.end_site_offset is not None:
            end_site = _vec_add(world_position, _mat_vec_mul(world_rotation, joint.end_site_offset))
            end_site_points.append(end_site)
            bone_segments.append((world_position, end_site))

    root_world_position = joint_positions[0] if joint_positions else (0.0, 0.0, 0.0)
    return PoseSample(
        joint_positions=tuple(joint_positions),
        bone_segments=tuple(bone_segments),
        end_site_points=tuple(end_site_points),
        root_world_position=root_world_position,
        joint_rotations=tuple(joint_rotations),
    )


def _read_offset(node: BvhNode) -> Vec3:
    values = node['OFFSET']
    return (float(values[0]), float(values[1]), float(values[2]))


def _read_channels(node: BvhNode) -> Tuple[str, ...]:
    try:
        values = node['CHANNELS']
    except IndexError:
        return ()
    return tuple(values[1:])


def _read_end_site_offset(node: BvhNode) -> Optional[Vec3]:
    for child in node.children:
        if child.value[:2] == ['End', 'Site']:
            values = child['OFFSET']
            return (float(values[0]), float(values[1]), float(values[2]))
    return None


def _select_skeleton_root(mocap: Bvh, root: BvhNode) -> BvhNode:
    children = list(root.filter('JOINT'))
    if len(children) != 1:
        return root

    child = children[0]
    if not _has_position_channels(_read_channels(root)):
        return root
    if not _has_position_channels(_read_channels(child)):
        return root

    if 'world' in root.name.lower():
        return child

    if _is_static_translation(mocap, root.name) and not _is_static_translation(mocap, child.name):
        return child

    return root


def _has_position_channels(channels: Sequence[str]) -> bool:
    return any(channel.endswith('position') for channel in channels)


def _is_static_translation(mocap: Bvh, joint_name: str, tolerance: float = 1e-3) -> bool:
    if mocap.nframes <= 1:
        return True

    sample_indices = sorted(set((0, mocap.nframes // 2, mocap.nframes - 1)))
    samples = [
        mocap.frame_joint_channels(sample_index, joint_name, ['Xposition', 'Yposition', 'Zposition'], 0.0)
        for sample_index in sample_indices
    ]
    baseline = samples[0]
    for sample in samples[1:]:
        for current, expected in zip(sample, baseline):
            if abs(current - expected) > tolerance:
                return False
    return True


def _joint_local_translation(joint: JointSpec, frame: Sequence[float], apply_root_motion: bool) -> Vec3:
    x_offset, y_offset, z_offset = joint.offset
    x_value = x_offset
    y_value = y_offset
    z_value = z_offset

    for index, channel in enumerate(joint.channels):
        value = frame[joint.channel_offset + index]
        if channel == 'Xposition':
            x_value = value
        elif channel == 'Yposition':
            y_value = value
        elif channel == 'Zposition':
            z_value = value

    if joint.parent_index == -1 and not apply_root_motion:
        x_value = 0.0
        y_value = 0.0
        z_value = 0.0

    return (x_value, y_value, z_value)


def _joint_local_rotation(joint: JointSpec, frame: Sequence[float]) -> Mat3:
    rotation = IDENTITY_MATRIX
    for index, channel in enumerate(joint.channels):
        value = frame[joint.channel_offset + index]
        if channel == 'Xrotation':
            rotation = _mat_mul(rotation, _rotation_x(math.radians(value)))
        elif channel == 'Yrotation':
            rotation = _mat_mul(rotation, _rotation_y(math.radians(value)))
        elif channel == 'Zrotation':
            rotation = _mat_mul(rotation, _rotation_z(math.radians(value)))
    return rotation


def _compute_motion_bounds(root_positions: Sequence[Vec3]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if not root_positions:
        return ((0.0, 0.0), (0.0, 0.0))
    xs = [position[0] for position in root_positions]
    zs = [position[2] for position in root_positions]
    return ((min(xs), max(xs)), (min(zs), max(zs)))


def _compute_character_height(joints: Tuple[JointSpec, ...]) -> float:
    if not joints:
        return 1.0

    positions = []
    ys = []
    for joint in joints:
        if joint.parent_index == -1:
            position = joint.offset
        else:
            position = _vec_add(positions[joint.parent_index], joint.offset)
        positions.append(position)
        ys.append(position[1])
        if joint.end_site_offset is not None:
            end_site = _vec_add(position, joint.end_site_offset)
            ys.append(end_site[1])

    return max(1.0, max(ys) - min(ys))


def _vec_add(left: Vec3, right: Vec3) -> Vec3:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2])


def _mat_mul(left: Mat3, right: Mat3) -> Mat3:
    return (
        (
            left[0][0] * right[0][0] + left[0][1] * right[1][0] + left[0][2] * right[2][0],
            left[0][0] * right[0][1] + left[0][1] * right[1][1] + left[0][2] * right[2][1],
            left[0][0] * right[0][2] + left[0][1] * right[1][2] + left[0][2] * right[2][2],
        ),
        (
            left[1][0] * right[0][0] + left[1][1] * right[1][0] + left[1][2] * right[2][0],
            left[1][0] * right[0][1] + left[1][1] * right[1][1] + left[1][2] * right[2][1],
            left[1][0] * right[0][2] + left[1][1] * right[1][2] + left[1][2] * right[2][2],
        ),
        (
            left[2][0] * right[0][0] + left[2][1] * right[1][0] + left[2][2] * right[2][0],
            left[2][0] * right[0][1] + left[2][1] * right[1][1] + left[2][2] * right[2][1],
            left[2][0] * right[0][2] + left[2][1] * right[1][2] + left[2][2] * right[2][2],
        ),
    )


def _mat_vec_mul(matrix: Mat3, vector: Vec3) -> Vec3:
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    )


def _rotation_x(angle: float) -> Mat3:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return (
        (1.0, 0.0, 0.0),
        (0.0, cosine, -sine),
        (0.0, sine, cosine),
    )


def _rotation_y(angle: float) -> Mat3:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return (
        (cosine, 0.0, sine),
        (0.0, 1.0, 0.0),
        (-sine, 0.0, cosine),
    )


def _rotation_z(angle: float) -> Mat3:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return (
        (cosine, -sine, 0.0),
        (sine, cosine, 0.0),
        (0.0, 0.0, 1.0),
    )

