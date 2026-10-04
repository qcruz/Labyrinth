"""
Navigation — Partially observable grid world

The agent navigates a grid with walls to reach a goal. Only a 3x3
area around the agent is visible. Walls are randomly placed, and
the goal is guaranteed reachable via flood fill.

Actions:
  0: up
  1: down
  2: left
  3: right
  4: stay

Observations (16 dims):
  - 3x3 vision grid flattened (9 dims: 0=empty, 0.5=wall, 1.0=goal)
  - Agent x normalized (1 dim)
  - Agent y normalized (1 dim)
  - Steps remaining normalized (1 dim)
  - Manhattan distance to goal normalized (1 dim)
  - Visited ratio (1 dim)
  - Padding zeros (2 dims)
"""

import random
from collections import deque
import torch
from .base import Environment


class NavigationEnv(Environment):
    """Partially observable grid world navigation."""

    OBS_SIZE = 16
    NUM_ACTIONS = 5

    DIFFICULTY_GRID = {1: 6, 2: 10, 3: 15}

    def __init__(self, difficulty: int = 1):
        self.difficulty = max(1, min(3, difficulty))
        self.grid_size = self.DIFFICULTY_GRID[self.difficulty]
        self.max_steps = self.grid_size * self.grid_size * 2

        self.grid: list[list[int]] = []  # 0=empty, 1=wall, 2=goal
        self.agent_x = 0
        self.agent_y = 0
        self.goal_x = 0
        self.goal_y = 0
        self.steps = 0
        self.visited: set[tuple[int, int]] = set()
        self.done = False

    def reset(self) -> torch.Tensor:
        self._generate_grid()
        self.steps = 0
        self.visited = {(self.agent_x, self.agent_y)}
        self.done = False
        return self._get_obs()

    def _generate_grid(self) -> None:
        """Generate a random grid with walls and a reachable goal."""
        gs = self.grid_size
        wall_frac = random.uniform(0.20, 0.30)

        while True:
            self.grid = [[0] * gs for _ in range(gs)]

            # Place walls
            for r in range(gs):
                for c in range(gs):
                    if random.random() < wall_frac:
                        self.grid[r][c] = 1

            # Pick start (top-left quadrant) and goal (bottom-right quadrant)
            self.agent_x = random.randint(0, gs // 3)
            self.agent_y = random.randint(0, gs // 3)
            self.goal_x = random.randint(gs * 2 // 3, gs - 1)
            self.goal_y = random.randint(gs * 2 // 3, gs - 1)

            # Ensure start and goal are empty
            self.grid[self.agent_y][self.agent_x] = 0
            self.grid[self.goal_y][self.goal_x] = 2

            # Flood fill to check reachability
            if self._is_reachable():
                break

    def _is_reachable(self) -> bool:
        """BFS flood fill from agent to goal."""
        gs = self.grid_size
        visited = set()
        queue = deque([(self.agent_x, self.agent_y)])
        visited.add((self.agent_x, self.agent_y))

        while queue:
            x, y = queue.popleft()
            if x == self.goal_x and y == self.goal_y:
                return True
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < gs and 0 <= ny < gs and (nx, ny) not in visited:
                    if self.grid[ny][nx] != 1:
                        visited.add((nx, ny))
                        queue.append((nx, ny))
        return False

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        if self.done:
            return self._get_obs(), 0.0, True, self._info()

        self.steps += 1
        reward = -0.1  # step penalty

        # Movement
        dx, dy = 0, 0
        if action == 0:
            dy = -1  # up
        elif action == 1:
            dy = 1   # down
        elif action == 2:
            dx = -1  # left
        elif action == 3:
            dx = 1   # right
        # action 4 = stay

        nx, ny = self.agent_x + dx, self.agent_y + dy

        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
            if self.grid[ny][nx] == 1:
                # Wall collision
                reward = -1.0
            else:
                self.agent_x, self.agent_y = nx, ny
        else:
            # Out of bounds treated as wall
            reward = -1.0

        self.visited.add((self.agent_x, self.agent_y))

        # Check goal
        if self.agent_x == self.goal_x and self.agent_y == self.goal_y:
            reward = 10.0
            self.done = True

        # Check max steps
        if self.steps >= self.max_steps:
            self.done = True

        return self._get_obs(), reward, self.done, self._info()

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        obs = [0.0] * 16
        gs = self.grid_size

        # 3x3 vision grid (dims 0-8)
        idx = 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                gx, gy = self.agent_x + dx, self.agent_y + dy
                if 0 <= gx < gs and 0 <= gy < gs:
                    cell = self.grid[gy][gx]
                    if cell == 1:
                        obs[idx] = 0.5  # wall
                    elif cell == 2:
                        obs[idx] = 1.0  # goal
                    else:
                        obs[idx] = 0.0  # empty
                else:
                    obs[idx] = 0.5  # out of bounds = wall
                idx += 1

        # Agent position normalized (dims 9-10)
        obs[9] = self.agent_x / max(gs - 1, 1)
        obs[10] = self.agent_y / max(gs - 1, 1)

        # Steps remaining normalized (dim 11)
        obs[11] = max(0.0, (self.max_steps - self.steps) / self.max_steps)

        # Manhattan distance to goal normalized (dim 12)
        manhattan = abs(self.agent_x - self.goal_x) + abs(self.agent_y - self.goal_y)
        max_manhattan = 2 * (gs - 1)
        obs[12] = manhattan / max(max_manhattan, 1)

        # Visited ratio (dim 13)
        total_empty = sum(1 for r in range(gs) for c in range(gs) if self.grid[r][c] != 1)
        obs[13] = len(self.visited) / max(total_empty, 1)

        # Dims 14-15: padding zeros

        return torch.tensor(obs, dtype=torch.float32)

    def _info(self) -> dict:
        manhattan = abs(self.agent_x - self.goal_x) + abs(self.agent_y - self.goal_y)
        return {
            "agent_pos": (self.agent_x, self.agent_y),
            "goal_pos": (self.goal_x, self.goal_y),
            "manhattan": manhattan,
            "steps": self.steps,
            "visited_cells": len(self.visited),
            "reached_goal": self.agent_x == self.goal_x and self.agent_y == self.goal_y,
        }

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        W, H = screen.get_size()
        screen.fill((15, 15, 25))

        gs = self.grid_size
        margin = 40
        cell_size = min((W - 2 * margin) // gs, (H - 80 - margin) // gs)
        ox = (W - gs * cell_size) // 2
        oy = 50

        # Draw grid
        for r in range(gs):
            for c in range(gs):
                x = ox + c * cell_size
                y = oy + r * cell_size
                rect = pygame.Rect(x, y, cell_size, cell_size)

                # Determine visibility (3x3 around agent)
                vis = abs(c - self.agent_x) <= 1 and abs(r - self.agent_y) <= 1

                cell = self.grid[r][c]
                if cell == 1:
                    color = (100, 70, 50) if vis else (40, 30, 25)
                elif cell == 2:
                    color = (50, 220, 100) if vis else (20, 80, 40)
                else:
                    if (c, r) in self.visited:
                        color = (50, 50, 70) if vis else (25, 25, 35)
                    else:
                        color = (70, 70, 90) if vis else (25, 25, 35)

                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, (30, 30, 40), rect, 1)

                # Goal marker (diamond)
                if cell == 2:
                    cx, cy = x + cell_size // 2, y + cell_size // 2
                    s = cell_size // 3
                    diamond = [(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)]
                    g_color = (80, 255, 140) if vis else (30, 100, 50)
                    pygame.draw.polygon(screen, g_color, diamond)

        # Agent circle
        ax = ox + self.agent_x * cell_size + cell_size // 2
        ay = oy + self.agent_y * cell_size + cell_size // 2
        radius = max(cell_size // 3, 4)
        pygame.draw.circle(screen, (80, 180, 255), (ax, ay), radius)
        pygame.draw.circle(screen, (150, 220, 255), (ax, ay), radius, 2)

        # Stats at bottom
        font = pygame.font.SysFont("monospace", 15)
        manhattan = abs(self.agent_x - self.goal_x) + abs(self.agent_y - self.goal_y)
        stats = font.render(
            f"Steps: {self.steps}/{self.max_steps}  Dist: {manhattan}  Visited: {len(self.visited)}",
            True, (160, 160, 180)
        )
        screen.blit(stats, (20, H - 30))
