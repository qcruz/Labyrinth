"""
Environment v1 — 2D Racetrack with waypoint-based tracks

Tracks are defined by a centerline of waypoints with per-segment width.
This allows progressively harder circuits:
  Level 1: Simple oval
  Level 2: S-curves with varying width
  Level 3: Technical circuit with hairpins and a chicane
  Level 4: Narrow winding mountain road

Actions (combined throttle + steering):
  0: accelerate + steer left
  1: accelerate + straight
  2: accelerate + steer right
  3: coast
  4: brake

Observations: 12 raycasts + speed + heading + dist_to_center + checkpoint_progress
"""

import math
import torch
import numpy as np
from .base import Environment


def _lerp(a: tuple, b: tuple, t: float) -> tuple:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _dist(a: tuple, b: tuple) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _subdivide_centerline(waypoints: list[tuple], points_per_segment: int = 20) -> list[tuple]:
    """Catmull-Rom spline interpolation through waypoints for smooth curves."""
    result = []
    n = len(waypoints)
    for i in range(n):
        p0 = waypoints[(i - 1) % n]
        p1 = waypoints[i]
        p2 = waypoints[(i + 1) % n]
        p3 = waypoints[(i + 2) % n]
        for j in range(points_per_segment):
            t = j / points_per_segment
            t2 = t * t
            t3 = t2 * t
            # Catmull-Rom coefficients
            x = 0.5 * ((2 * p1[0]) +
                        (-p0[0] + p2[0]) * t +
                        (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                        (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) +
                        (-p0[1] + p2[1]) * t +
                        (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                        (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            # Interpolate width too (stored as 3rd element)
            w0, w1, w2, w3 = p0[2], p1[2], p2[2], p3[2]
            w = 0.5 * ((2 * w1) +
                        (-w0 + w2) * t +
                        (2 * w0 - 5 * w1 + 4 * w2 - w3) * t2 +
                        (-w0 + 3 * w1 - 3 * w2 + w3) * t3)
            result.append((x, y, max(w, 15)))  # minimum width 15
    return result


# Track definitions: list of (x, y, half_width) waypoints
# All tracks fit within 800x600 viewport

TRACKS = {
    1: {
        "name": "Oval",
        "waypoints": [
            (600, 300, 50), (550, 150, 50), (400, 100, 50), (250, 150, 50),
            (200, 300, 50), (250, 450, 50), (400, 500, 50), (550, 450, 50),
        ],
    },
    2: {
        "name": "S-Curves",
        "waypoints": [
            (650, 300, 45), (600, 180, 40), (480, 120, 35), (350, 150, 40),
            (250, 220, 45), (200, 300, 40), (250, 380, 35), (350, 420, 30),
            (450, 460, 35), (550, 480, 40), (600, 420, 45),
        ],
    },
    3: {
        "name": "Technical Circuit",
        "waypoints": [
            # Long straight
            (650, 450, 40), (650, 300, 40), (650, 180, 40),
            # Tight hairpin right
            (620, 120, 30), (550, 90, 28), (480, 110, 28),
            # Short straight into chicane
            (430, 160, 32), (380, 200, 28), (350, 160, 28), (300, 130, 30),
            # Sweeping left
            (220, 120, 35), (160, 180, 35), (140, 280, 38),
            # Wide turn
            (160, 380, 40), (220, 440, 42),
            # Back straight
            (350, 480, 45), (500, 490, 45),
            # Final corner
            (600, 480, 38), (650, 470, 38),
        ],
    },
    4: {
        "name": "Mountain Road",
        "waypoints": [
            (680, 500, 28), (700, 400, 25), (680, 300, 22), (620, 220, 20),
            (540, 180, 22), (460, 200, 20), (420, 260, 18), (440, 340, 20),
            (400, 400, 22), (320, 380, 20), (260, 320, 18), (220, 240, 20),
            (180, 180, 22), (140, 140, 25), (120, 220, 22), (160, 320, 20),
            (140, 420, 22), (180, 500, 25), (300, 530, 28), (450, 540, 30),
            (580, 530, 28),
        ],
    },
}


class RacetrackEnv(Environment):
    """2D racetrack with waypoint-defined tracks of increasing difficulty."""

    NUM_RAYS = 12
    OBS_SIZE = NUM_RAYS + 4  # rays + speed + heading + dist_to_center + checkpoint_progress
    NUM_ACTIONS = 5

    # Car physics
    MAX_SPEED = 5.0
    ACCEL = 0.15
    BRAKE = 0.3
    TURN_RATE = 0.08
    FRICTION = 0.98

    def __init__(self, level: int = 1):
        self.level = level
        track_def = TRACKS[level]
        self.track_name = track_def["name"]
        raw_waypoints = track_def["waypoints"]

        # Build smooth centerline via Catmull-Rom spline
        self.centerline = _subdivide_centerline(raw_waypoints, points_per_segment=20)
        self.num_points = len(self.centerline)

        # Precompute normals for each centerline point
        self.normals = []
        for i in range(self.num_points):
            p_next = self.centerline[(i + 1) % self.num_points]
            p_prev = self.centerline[(i - 1) % self.num_points]
            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            length = math.sqrt(dx * dx + dy * dy) + 1e-8
            # Normal is perpendicular to tangent
            self.normals.append((-dy / length, dx / length))

        # Checkpoints every N centerline points
        self.num_checkpoints = min(20, self.num_points // 4)
        self.checkpoint_indices = [
            int(i * self.num_points / self.num_checkpoints)
            for i in range(self.num_checkpoints)
        ]

        # Car state
        self.car_x = 0.0
        self.car_y = 0.0
        self.car_heading = 0.0
        self.car_speed = 0.0
        self.next_checkpoint = 0
        self.nearest_idx = 0
        self.steps = 0
        self.max_steps = 1500

    def reset(self) -> torch.Tensor:
        # Start at first centerline point, heading toward second
        p0 = self.centerline[0]
        p1 = self.centerline[1]
        self.car_x = p0[0]
        self.car_y = p0[1]
        self.car_heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        self.car_speed = 0.0
        self.next_checkpoint = 1  # skip checkpoint 0 since we start there
        self.nearest_idx = 0
        self.steps = 0
        return self._get_obs()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps += 1

        # Apply combined action
        if action == 0:  # accelerate + steer left
            self.car_speed = min(self.car_speed + self.ACCEL, self.MAX_SPEED)
            self.car_heading += self.TURN_RATE
        elif action == 1:  # accelerate + straight
            self.car_speed = min(self.car_speed + self.ACCEL, self.MAX_SPEED)
        elif action == 2:  # accelerate + steer right
            self.car_speed = min(self.car_speed + self.ACCEL, self.MAX_SPEED)
            self.car_heading -= self.TURN_RATE
        elif action == 3:  # coast
            pass
        elif action == 4:  # brake
            self.car_speed = max(self.car_speed - self.BRAKE, 0.0)

        self.car_speed *= self.FRICTION

        self.car_x += math.cos(self.car_heading) * self.car_speed
        self.car_y += math.sin(self.car_heading) * self.car_speed

        # Find nearest centerline point (search around last known position)
        self.nearest_idx = self._find_nearest()
        cp = self.centerline[self.nearest_idx]
        dist_to_center = _dist((self.car_x, self.car_y), (cp[0], cp[1]))
        half_width = cp[2]
        crashed = dist_to_center > half_width

        # Reward shaping
        reward = 0.0

        # Tangential speed reward — project velocity onto track direction
        tangent = self._get_tangent(self.nearest_idx)
        heading_alignment = math.cos(self.car_heading - tangent)
        tangential_speed = self.car_speed * heading_alignment
        reward += 0.1 * tangential_speed

        # Penalize standing still
        if self.car_speed < 0.1:
            reward -= 0.05

        # Center bonus — small reward for staying near center of track
        center_ratio = dist_to_center / half_width  # 0 = center, 1 = edge
        reward += 0.02 * (1.0 - center_ratio)

        # Checkpoint bonus
        if self.next_checkpoint < self.num_checkpoints:
            ckpt_idx = self.checkpoint_indices[self.next_checkpoint]
            ckpt_pt = self.centerline[ckpt_idx]
            dist_to_ckpt = _dist((self.car_x, self.car_y), (ckpt_pt[0], ckpt_pt[1]))
            if dist_to_ckpt < half_width * 1.5:
                reward += 5.0
                self.next_checkpoint += 1
                # Wrap around for continuous laps
                if self.next_checkpoint >= self.num_checkpoints:
                    self.next_checkpoint = 0

        if crashed:
            reward = -5.0

        done = crashed or self.steps >= self.max_steps

        info = {
            "crashed": crashed,
            "checkpoints": self.next_checkpoint,
            "speed": self.car_speed,
            "steps": self.steps,
            "level": self.level,
            "track": self.track_name,
        }

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _find_nearest(self) -> int:
        """Find nearest centerline point, searching around last known position."""
        best_idx = self.nearest_idx
        best_dist = _dist((self.car_x, self.car_y),
                          (self.centerline[best_idx][0], self.centerline[best_idx][1]))
        # Search +/- 30 points around current position
        for offset in range(-30, 31):
            idx = (self.nearest_idx + offset) % self.num_points
            cp = self.centerline[idx]
            d = _dist((self.car_x, self.car_y), (cp[0], cp[1]))
            if d < best_dist:
                best_dist = d
                best_idx = idx
        return best_idx

    def _get_tangent(self, idx: int) -> float:
        """Get track direction angle at centerline index."""
        p_next = self.centerline[(idx + 1) % self.num_points]
        p_prev = self.centerline[(idx - 1) % self.num_points]
        return math.atan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])

    def _get_obs(self) -> torch.Tensor:
        """Observation: raycasts + car state."""
        rays = []
        max_ray = 200.0
        for i in range(self.NUM_RAYS):
            angle = self.car_heading + (2 * math.pi * i / self.NUM_RAYS)
            dist = self._raycast(angle, max_ray)
            rays.append(dist / max_ray)  # normalize to [0, 1]

        cp = self.centerline[self.nearest_idx]
        dist_to_center = _dist((self.car_x, self.car_y), (cp[0], cp[1]))
        half_width = cp[2]

        obs = rays + [
            self.car_speed / self.MAX_SPEED,
            (self.car_heading % (2 * math.pi)) / (2 * math.pi),
            (dist_to_center / half_width) * 2.0 - 1.0,  # -1 to 1, 0 = center
            self.next_checkpoint / self.num_checkpoints,
        ]
        return torch.tensor(obs, dtype=torch.float32)

    def _raycast(self, angle: float, max_dist: float) -> float:
        """Cast a ray, return distance to track edge."""
        step_size = 3.0
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x, y = self.car_x, self.car_y
        steps = int(max_dist / step_size)
        for step in range(1, steps + 1):
            x += cos_a * step_size
            y += sin_a * step_size
            if not self._is_on_track(x, y):
                return step * step_size
        return max_dist

    def _is_on_track(self, x: float, y: float) -> bool:
        """Check if a point is within the track boundaries."""
        # Find nearest centerline point to (x, y) — search around car's nearest
        best_dist = float("inf")
        best_width = 50
        for offset in range(-20, 21):
            idx = (self.nearest_idx + offset) % self.num_points
            cp = self.centerline[idx]
            d = (x - cp[0]) ** 2 + (y - cp[1]) ** 2
            if d < best_dist:
                best_dist = d
                best_width = cp[2]
        return math.sqrt(best_dist) <= best_width

    def render(self, screen=None) -> None:
        """Render using pygame."""
        if screen is None:
            return
        import pygame

        screen.fill((30, 30, 30))

        # Draw track surface — filled polygon of outer edges
        left_edge = []
        right_edge = []
        for i in range(self.num_points):
            cp = self.centerline[i]
            nx, ny = self.normals[i]
            hw = cp[2]
            left_edge.append((int(cp[0] + nx * hw), int(cp[1] + ny * hw)))
            right_edge.append((int(cp[0] - nx * hw), int(cp[1] - ny * hw)))

        # Draw track as filled polygon
        track_poly = left_edge + list(reversed(right_edge))
        if len(track_poly) > 2:
            pygame.draw.polygon(screen, (55, 55, 55), track_poly)

        # Draw track edges
        for i in range(self.num_points):
            j = (i + 1) % self.num_points
            pygame.draw.line(screen, (90, 90, 90), left_edge[i], left_edge[j], 2)
            pygame.draw.line(screen, (90, 90, 90), right_edge[i], right_edge[j], 2)

        # Draw centerline (dotted)
        for i in range(0, self.num_points, 4):
            cp = self.centerline[i]
            pygame.draw.circle(screen, (45, 45, 45), (int(cp[0]), int(cp[1])), 1)

        # Draw checkpoints
        for ci, ckpt_i in enumerate(self.checkpoint_indices):
            cp = self.centerline[ckpt_i]
            nx, ny = self.normals[ckpt_i]
            hw = cp[2]
            x1, y1 = int(cp[0] + nx * hw), int(cp[1] + ny * hw)
            x2, y2 = int(cp[0] - nx * hw), int(cp[1] - ny * hw)
            color = (0, 255, 0) if ci == self.next_checkpoint else (40, 40, 40)
            pygame.draw.line(screen, color, (x1, y1), (x2, y2), 1)

        # Draw car
        car_size = 8
        car_points = []
        for da in [0, 2.4, -2.4]:
            px = self.car_x + math.cos(self.car_heading + da) * car_size
            py = self.car_y + math.sin(self.car_heading + da) * car_size
            car_points.append((int(px), int(py)))
        pygame.draw.polygon(screen, (255, 80, 80), car_points)

        # Draw rays
        for i in range(self.NUM_RAYS):
            angle = self.car_heading + (2 * math.pi * i / self.NUM_RAYS)
            dist = self._raycast(angle, 200.0)
            ex = self.car_x + math.cos(angle) * dist
            ey = self.car_y + math.sin(angle) * dist
            pygame.draw.line(
                screen, (255, 255, 0),
                (int(self.car_x), int(self.car_y)),
                (int(ex), int(ey)), 1
            )

        # Track name
        font = pygame.font.SysFont("monospace", 14)
        label = font.render(f"Track: {self.track_name} (Level {self.level})", True, (120, 120, 120))
        screen.blit(label, (screen.get_width() - label.get_width() - 10, screen.get_height() - 25))
