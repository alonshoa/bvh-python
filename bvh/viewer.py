from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

from . import Bvh
from .kinematics import PoseSample, SkeletonClip, compile_bvh, sample_pose

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]

WINDOW_SIZE = (1280, 720)
BACKGROUND_COLOR = (15, 18, 24)
GRID_COLOR = (44, 53, 68)
CORRIDOR_COLOR = (68, 94, 121)
OBSTACLE_FILL = (158, 103, 73)
OBSTACLE_EDGE = (234, 192, 160)
SKELETON_COLOR = (118, 238, 255)
COLLISION_COLOR = (255, 118, 118)
JOINT_COLOR = (235, 246, 255)
HUD_COLOR = (231, 236, 241)
MIN_SPEED = 0.25
MAX_SPEED = 2.5
SPEED_STEP = 0.25
MIN_CAMERA_SCALE = 1.5
MAX_CAMERA_SCALE = 16.0
ZOOM_STEP = 0.75


@dataclass(frozen=True)
class Obstacle:
    min_x: float
    max_x: float
    min_z: float
    max_z: float
    height: float


@dataclass(frozen=True)
class CourseSpec:
    world_bounds: Tuple[Tuple[float, float], Tuple[float, float]]
    corridor_axis: str
    corridor_bounds: Tuple[Tuple[float, float], Tuple[float, float]]
    root_radius: float
    obstacles: Tuple[Obstacle, ...]


@dataclass(frozen=True)
class PlaybackState:
    frame_cursor: float = 0.0
    playing: bool = True
    loop: bool = True
    speed: float = 1.0
    collided: bool = False

    def frame_index(self, frame_count: int) -> int:
        if frame_count <= 0:
            return 0
        return min(int(self.frame_cursor), frame_count - 1)


@dataclass
class CameraState:
    focus_x: float
    focus_z: float
    scale: float


def load_clip(path: str) -> SkeletonClip:
    with open(path) as source:
        mocap = Bvh(source.read())
    return compile_bvh(mocap)


def build_course(clip: SkeletonClip) -> CourseSpec:
    x_bounds, z_bounds = clip.motion_bounds
    margin = max(clip.character_height * 0.75, 25.0)
    world_bounds = (
        (x_bounds[0] - margin, x_bounds[1] + margin),
        (z_bounds[0] - margin, z_bounds[1] + margin),
    )

    root_radius = max(clip.character_height * 0.1, 4.0)
    corridor_half_width = max(clip.character_height * 0.35, root_radius * 2.0)
    dominant_axis = clip.dominant_axis

    if dominant_axis == 'x':
        cross_values = [position[2] for position in clip.root_positions] or [0.0]
        corridor_center = sum(cross_values) / len(cross_values)
        corridor_bounds = (
            (x_bounds[0] - root_radius, x_bounds[1] + root_radius),
            (corridor_center - corridor_half_width, corridor_center + corridor_half_width),
        )
    else:
        cross_values = [position[0] for position in clip.root_positions] or [0.0]
        corridor_center = sum(cross_values) / len(cross_values)
        corridor_bounds = (
            (corridor_center - corridor_half_width, corridor_center + corridor_half_width),
            (z_bounds[0] - root_radius, z_bounds[1] + root_radius),
        )

    return CourseSpec(
        world_bounds=world_bounds,
        corridor_axis=dominant_axis,
        corridor_bounds=corridor_bounds,
        root_radius=root_radius,
        obstacles=(),
    )


def circle_intersects_obstacle(root_position: Vec3, radius: float, obstacle: Obstacle) -> bool:
    x_value = min(max(root_position[0], obstacle.min_x), obstacle.max_x)
    z_value = min(max(root_position[2], obstacle.min_z), obstacle.max_z)
    dx = root_position[0] - x_value
    dz = root_position[2] - z_value
    return (dx * dx) + (dz * dz) <= (radius * radius)


def pose_collides(course: CourseSpec, pose: PoseSample) -> bool:
    return any(circle_intersects_obstacle(pose.root_world_position, course.root_radius, obstacle) for obstacle in course.obstacles)


def clamp_speed(speed: float) -> float:
    return max(MIN_SPEED, min(MAX_SPEED, speed))


def advance_playback(state: PlaybackState, clip: SkeletonClip, dt_seconds: float) -> PlaybackState:
    if not state.playing or state.collided or clip.frame_count <= 1:
        return state

    frame_delta = (dt_seconds * state.speed) / clip.frame_time
    frame_cursor = state.frame_cursor + frame_delta
    last_frame = clip.frame_count - 1

    if frame_cursor > last_frame:
        if state.loop:
            frame_cursor = math.fmod(frame_cursor, clip.frame_count)
        else:
            frame_cursor = float(last_frame)
            return replace(state, frame_cursor=frame_cursor, playing=False)

    return replace(state, frame_cursor=frame_cursor)


def toggle_playback(state: PlaybackState) -> PlaybackState:
    if state.collided:
        return state
    return replace(state, playing=not state.playing)


def adjust_speed(state: PlaybackState, delta: float) -> PlaybackState:
    return replace(state, speed=clamp_speed(state.speed + delta))


def set_loop(state: PlaybackState, value: bool) -> PlaybackState:
    return replace(state, loop=value)


def restart_playback(state: PlaybackState) -> PlaybackState:
    return PlaybackState(frame_cursor=0.0, playing=True, loop=state.loop, speed=state.speed, collided=False)


def mark_collision(state: PlaybackState) -> PlaybackState:
    return replace(state, collided=True, playing=False)


def create_camera(clip: SkeletonClip, pose: PoseSample) -> CameraState:
    scale = max(3.0, min(9.0, 420.0 / max(clip.character_height, 1.0)))
    return CameraState(focus_x=pose.root_world_position[0], focus_z=pose.root_world_position[2], scale=scale)


def clamp_camera_scale(scale: float) -> float:
    return max(MIN_CAMERA_SCALE, min(MAX_CAMERA_SCALE, scale))


def adjust_camera_zoom(camera: CameraState, delta: float) -> CameraState:
    camera.scale = clamp_camera_scale(camera.scale + delta)
    return camera


def reset_camera(camera: CameraState, pose: PoseSample) -> CameraState:
    camera.focus_x = pose.root_world_position[0]
    camera.focus_z = pose.root_world_position[2]
    return camera


def update_camera(camera: CameraState, pose: PoseSample, clip: SkeletonClip, dt_seconds: float) -> CameraState:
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


def run_viewer(path: str, *, loop: bool = True, speed: float = 1.0) -> None:
    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError('pygame is required to run the viewer. Install it with "pip install pygame".') from exc

    clip = load_clip(path)
    if clip.frame_count == 0:
        raise ValueError('BVH file does not contain motion frames')

    course = build_course(clip)
    state = PlaybackState(loop=loop, speed=clamp_speed(speed))
    pose = sample_pose(clip, 0, apply_root_motion=True)
    camera = create_camera(clip, pose)

    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption('BVH Player')
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 28)

    running = True
    while running:
        dt_seconds = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    state = toggle_playback(state)
                elif event.key == pygame.K_r:
                    state = restart_playback(state)
                elif event.key == pygame.K_l:
                    state = set_loop(state, not state.loop)
                elif event.key == pygame.K_LEFTBRACKET:
                    state = adjust_speed(state, -SPEED_STEP)
                elif event.key == pygame.K_RIGHTBRACKET:
                    state = adjust_speed(state, SPEED_STEP)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    camera = adjust_camera_zoom(camera, -ZOOM_STEP)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    camera = adjust_camera_zoom(camera, ZOOM_STEP)
                elif event.key == pygame.K_c:
                    camera = reset_camera(camera, pose)

        state = advance_playback(state, clip, dt_seconds)
        pose = sample_pose(clip, state.frame_index(clip.frame_count), apply_root_motion=True)
        camera = update_camera(camera, pose, clip, dt_seconds)

        screen.fill(BACKGROUND_COLOR)
        _draw_pose(screen, camera, pose, state.collided)
        _draw_hud(screen, font, path, state, clip, camera)
        pygame.display.flip()

    pygame.quit()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Play a BVH file in a pygame environment.')
    parser.add_argument('path', help='Path to a BVH file.')
    parser.add_argument('--no-loop', action='store_true', help='Disable looping at the end of the clip.')
    parser.add_argument('--speed', type=float, default=1.0, help='Initial playback speed.')
    args = parser.parse_args(argv)
    run_viewer(args.path, loop=not args.no_loop, speed=args.speed)
    return 0


def _draw_pose(screen, camera: CameraState, pose: PoseSample, collided: bool) -> None:
    import pygame

    skeleton_color = COLLISION_COLOR if collided else SKELETON_COLOR
    for start, end in pose.bone_segments:
        pygame.draw.line(
            screen,
            skeleton_color,
            project_point(start, camera, screen.get_size()),
            project_point(end, camera, screen.get_size()),
            3,
        )

    for point in pose.joint_positions:
        pygame.draw.circle(screen, JOINT_COLOR, project_point(point, camera, screen.get_size()), 4)


def _draw_hud(screen, font, path: str, state: PlaybackState, clip: SkeletonClip, camera: CameraState) -> None:
    lines = (
        os.path.basename(path),
        'Frame: {}/{}'.format(state.frame_index(clip.frame_count), clip.frame_count - 1),
        'Speed: {:.2f}x'.format(state.speed),
        'Zoom: {:.2f}x'.format(camera.scale),
        'Loop: {}'.format('on' if state.loop else 'off'),
        'State: {}'.format('collision' if state.collided else ('playing' if state.playing else 'paused')),
        'Controls: Space play/pause  R restart  [ ] speed  -/+ zoom  L loop  C camera  Esc quit',
    )
    y_value = 18
    for line in lines:
        surface = font.render(line, True, HUD_COLOR)
        screen.blit(surface, (18, y_value))
        y_value += 24


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))


