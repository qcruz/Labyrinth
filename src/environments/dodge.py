"""
Dodge — 2D obstacle avoidance

The agent controls a character at the bottom of the screen.
Obstacles fall from the top at varying speeds and angles.
Difficulty increases over time (more obstacles, faster speeds).

Actions:
  0: move left
  1: stay
  2: move right
  3: move left fast
  4: move right fast

Observations (16 dims):
  - Agent x position (normalized)
  - Agent speed
  - 7 nearest obstacle relative positions (dx, dy) = 14 dims
"""

import math
import torch
import random
from .base import Environment


class DodgeEnv(Environment):
    """2D obstacle avoidance game."""

    OBS_SIZE = 16
    NUM_ACTIONS = 5

    ARENA_W = 600
    ARENA_H = 500
    AGENT_Y = 450
    AGENT_SIZE = 12
    OBS_RADIUS = 10

    def __init__(self, difficulty: int = 1):
        self.difficulty = difficulty
        self.agent_x = self.ARENA_W / 2
        self.agent_vx = 0.0
        self.obstacles: list[list[float]] = []  # [x, y, vx, vy]
        self.steps = 0
        self.max_steps = 2000
        self.spawn_rate = 0.02 + 0.01 * difficulty
        self.max_speed = 2.0 + 0.5 * difficulty
        self.score = 0

    def reset(self) -> torch.Tensor:
        self.agent_x = self.ARENA_W / 2
        self.agent_vx = 0.0
        self.obstacles = []
        self.steps = 0
        self.score = 0
        return self._get_obs()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps += 1

        # Apply action
        accel = 0.0
        if action == 0:
            accel = -1.5
        elif action == 2:
            accel = 1.5
        elif action == 3:
            accel = -3.0
        elif action == 4:
            accel = 3.0

        self.agent_vx = self.agent_vx * 0.85 + accel
        self.agent_x += self.agent_vx
        self.agent_x = max(self.AGENT_SIZE, min(self.ARENA_W - self.AGENT_SIZE, self.agent_x))

        # Spawn obstacles
        ramp = min(self.steps / 500, 2.0)  # difficulty ramps over time
        if random.random() < self.spawn_rate * (1 + ramp):
            x = random.uniform(20, self.ARENA_W - 20)
            vy = random.uniform(1.5, self.max_speed * (1 + ramp * 0.3))
            vx = random.uniform(-1, 1) * self.difficulty
            self.obstacles.append([x, -self.OBS_RADIUS, vx, vy])

        # Move obstacles
        hit = False
        surviving = []
        for obs in self.obstacles:
            obs[0] += obs[2]
            obs[1] += obs[3]
            # Collision check
            dx = obs[0] - self.agent_x
            dy = obs[1] - self.AGENT_Y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < self.AGENT_SIZE + self.OBS_RADIUS:
                hit = True
            # Keep if still on screen
            if obs[1] < self.ARENA_H + self.OBS_RADIUS:
                surviving.append(obs)
            else:
                self.score += 1  # dodged one

        self.obstacles = surviving

        # Rewards
        reward = 0.1  # survival reward
        if hit:
            reward = -5.0

        # Bonus for dodging near misses
        for obs in self.obstacles:
            dx = obs[0] - self.agent_x
            dy = obs[1] - self.AGENT_Y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 40 and obs[1] > self.AGENT_Y:  # close pass below
                reward += 0.5

        done = hit or self.steps >= self.max_steps

        info = {
            "hit": hit,
            "score": self.score,
            "obstacles": len(self.obstacles),
            "speed": abs(self.agent_vx),
            "steps": self.steps,
        }

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        """16-dim observation: agent state + nearest obstacles."""
        obs = [
            self.agent_x / self.ARENA_W,
            self.agent_vx / 10.0,
        ]

        # 7 nearest obstacles (dx, dy each) = 14 dims
        dists = []
        for o in self.obstacles:
            dx = (o[0] - self.agent_x) / self.ARENA_W
            dy = (o[1] - self.AGENT_Y) / self.ARENA_H
            d = math.sqrt(dx * dx + dy * dy)
            dists.append((d, dx, dy))
        dists.sort()

        for i in range(7):
            if i < len(dists):
                obs.extend([dists[i][1], dists[i][2]])
            else:
                obs.extend([0.0, -1.0])  # no obstacle = far above

        return torch.tensor(obs, dtype=torch.float32)

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        screen.fill((20, 20, 30))

        # Obstacles
        for o in self.obstacles:
            pygame.draw.circle(screen, (200, 60, 60), (int(o[0]), int(o[1])), self.OBS_RADIUS)

        # Agent
        pygame.draw.circle(screen, (80, 200, 255), (int(self.agent_x), self.AGENT_Y), self.AGENT_SIZE)

        # Direction indicator
        ix = self.agent_x + self.agent_vx * 3
        pygame.draw.line(screen, (120, 220, 255),
                         (int(self.agent_x), self.AGENT_Y),
                         (int(ix), self.AGENT_Y), 2)
