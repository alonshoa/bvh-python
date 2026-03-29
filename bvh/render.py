from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .kinematics import PoseSample, SkeletonClip

Vec3 = Tuple[float, float, float]

BACKGROUND_COLOR = np.asarray((15, 18, 24), dtype=np.uint8)
SKELETON_COLOR = np.asarray((118, 238, 255), dtype=np.uint8)
REFERENCE_COLOR = np.asarray((88, 108, 136), dtype=np.uint8)
JOINT_COLOR = np.asarray((235, 246, 255), dtype=np.uint8)


@dataclass
class CameraState:
    focus_x: float
    focus_z: float
    scale: float


def create_camera(clip: SkeletonClip, pose: PoseSample) -> CameraState:
    scale = max(3.0, min(9.0, 420.0 / max(clip.character_height, 1.0)))
    return CameraState(focus_x=pose.root_world_position[0], focus_z=pose.root_world_position[2], scale=scale)


def update_follow_camera(camera: CameraState, pose: PoseSample, clip: SkeletonClip, dt_seconds: float) -> CameraState:
    lead_distance = clip.character_height * 0.35
    target_x = pose.root_world_position[0]
    target_z = pose.root_world_position[2]
    if clip.root_positions:
        start = clip.root_positions[0]
        end = clip.root_positions[-1]
        if clip.dominant_axis == 'x':
            direction = 1.0 if end[0] >= start[0] else -1.0
            target_x += lead_distance * direction
        else:
            direction = 1.0 if end[2] >= start[2] else -1.0
            target_z += lead_distance * direction
    alpha = min(1.0, dt_seconds * 6.0)
    camera.focus_x += (target_x - camera.focus_x) * alpha
    camera.focus_z += (target_z - camera.focus_z) * alpha
    return camera


def project_point(point: Vec3, camera: CameraState, surface_size: Sequence[int]) -> Tuple[int, int]:
    width, height = surface_size
    rel_x = point[0] - camera.focus_x
    rel_y = point[1]
    rel_z = point[2] - camera.focus_z
    screen_x = (width * 0.5) + ((rel_x - rel_z) * camera.scale)
    screen_y = (height * 0.73) + ((rel_x + rel_z) * camera.scale * 0.33) - (rel_y * camera.scale)
    return (int(screen_x), int(screen_y))


def render_pose_rgb_array(
    pose: PoseSample,
    clip: SkeletonClip,
    width: int = 640,
    height: int = 480,
    camera: Optional[CameraState] = None,
    reference_pose: Optional[PoseSample] = None,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_COLOR
    camera_state = camera or create_camera(clip, pose)

    if reference_pose is not None:
        _draw_pose(frame, camera_state, reference_pose, REFERENCE_COLOR, JOINT_COLOR // 2)
    _draw_pose(frame, camera_state, pose, SKELETON_COLOR, JOINT_COLOR)
    return frame


def blit_rgb_array_to_surface(surface, frame: np.ndarray) -> None:
    import pygame

    pygame.surfarray.blit_array(surface, np.transpose(frame, (1, 0, 2)))


def _draw_pose(frame: np.ndarray, camera: CameraState, pose: PoseSample, bone_color: np.ndarray, joint_color: np.ndarray) -> None:
    frame_size = (frame.shape[1], frame.shape[0])
    for start, end in pose.bone_segments:
        _draw_line(
            frame,
            project_point(start, camera, frame_size),
            project_point(end, camera, frame_size),
            bone_color,
        )

    for point in pose.joint_positions:
        _draw_circle(frame, project_point(point, camera, frame_size), 2, joint_color)


def _draw_line(frame: np.ndarray, start: Tuple[int, int], end: Tuple[int, int], color: np.ndarray) -> None:
    x0, y0 = start
    x1, y1 = end
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    while True:
        if 0 <= x0 < frame.shape[1] and 0 <= y0 < frame.shape[0]:
            frame[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        twice_err = 2 * err
        if twice_err >= dy:
            err += dy
            x0 += sx
        if twice_err <= dx:
            err += dx
            y0 += sy


def _draw_circle(frame: np.ndarray, center: Tuple[int, int], radius: int, color: np.ndarray) -> None:
    cx, cy = center
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if (dx * dx) + (dy * dy) > (radius * radius):
                continue
            x = cx + dx
            y = cy + dy
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                frame[y, x] = color

