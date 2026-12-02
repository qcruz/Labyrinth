"""
Maze Solving — Spatial navigation with memory.

The agent navigates a procedurally generated grid maze from start to goal.
The maze state is tokenized for the WM — the agent sees its position,
visible walls, and breadcrumb trail.

Teaches spatial reasoning, path planning, dead-end avoidance,
and using memory (visited cells) to avoid cycles.

Actions: 0=north, 1=east, 2=south, 3=west, 4=backtrack (return to last fork)
"""

import random
import torch
from .base import Environment


class MazeSolveEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, size: int = 5, max_steps: int = 50, rounds: int = 10):
        self.size = size
        self.max_steps_per_maze = max_steps
        self.max_rounds = rounds

        self.round = 0
        self.step_count = 0
        self.correct_count = 0
        self.total_count = 0

        self.maze: list[list[int]] = []  # 0=open, 1=wall
        self.pos = (0, 0)
        self.goal = (0, 0)
        self.visited: set = set()
        self.path: list[tuple] = []

        self.context_tokens: list[str] = []
        self.options: list[str] = []

    def _generate_maze(self):
        """Generate a simple maze using recursive backtracking."""
        s = self.size
        # Start with all walls
        self.maze = [[1] * (s * 2 + 1) for _ in range(s * 2 + 1)]

        # Carve passages
        cells = set()
        stack = [(0, 0)]
        cells.add((0, 0))
        self.maze[1][1] = 0  # start cell

        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]

        while stack:
            cx, cy = stack[-1]
            neighbors = []
            for dx, dy in directions:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < s and 0 <= ny < s and (nx, ny) not in cells:
                    neighbors.append((nx, ny, dx, dy))

            if neighbors:
                nx, ny, dx, dy = random.choice(neighbors)
                # Remove wall between current and neighbor
                wx = 1 + cx * 2 + dx
                wy = 1 + cy * 2 + dy
                self.maze[wx][wy] = 0
                self.maze[1 + nx * 2][1 + ny * 2] = 0
                cells.add((nx, ny))
                stack.append((nx, ny))
            else:
                stack.pop()

        self.pos = (0, 0)
        self.goal = (s - 1, s - 1)
        self.visited = {self.pos}
        self.path = [self.pos]
        self.step_count = 0

    def _cell_to_maze(self, cx, cy):
        """Convert cell coords to maze grid coords."""
        return (1 + cx * 2, 1 + cy * 2)

    def _can_move(self, cx, cy, dx, dy):
        """Check if movement from (cx,cy) in direction (dx,dy) is valid."""
        # Wall position between cells
        wx = 1 + cx * 2 + dx
        wy = 1 + cy * 2 + dy
        nx, ny = cx + dx, cy + dy
        if not (0 <= nx < self.size and 0 <= ny < self.size):
            return False
        if wx < 0 or wx >= len(self.maze) or wy < 0 or wy >= len(self.maze[0]):
            return False
        return self.maze[wx][wy] == 0

    def _setup_turn(self):
        cx, cy = self.pos
        gx, gy = self.goal

        # Position and distance
        self.context_tokens = [
            "maze",
            f"pos_{cx}_{cy}",
            f"goal_{gx}_{gy}",
            f"dist_{abs(cx - gx) + abs(cy - gy)}",
            f"visited_{len(self.visited)}",
        ]

        # Visible walls/openings
        dirs = [("north", -1, 0), ("east", 0, 1),
                ("south", 1, 0), ("west", 0, -1)]
        for name, dx, dy in dirs:
            if self._can_move(cx, cy, dx, dy):
                nx, ny = cx + dx, cy + dy
                if (nx, ny) in self.visited:
                    self.context_tokens.append(f"{name}_visited")
                else:
                    self.context_tokens.append(f"{name}_open")
            else:
                self.context_tokens.append(f"{name}_wall")

        self.options = ["north", "east", "south", "west", "backtrack"]

    def _new_round(self):
        self._generate_maze()
        self._setup_turn()

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_round()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        cx, cy = self.pos
        reward = -0.05  # small step penalty to encourage efficiency

        dirs = {"north": (-1, 0), "east": (0, 1),
                "south": (1, 0), "west": (0, -1)}
        chosen = self.options[action] if action < len(self.options) else "north"

        if chosen == "backtrack":
            if len(self.path) > 1:
                self.path.pop()
                self.pos = self.path[-1]
                reward = -0.1  # backtrack penalty
            else:
                reward = -0.2  # can't backtrack further

        elif chosen in dirs:
            dx, dy = dirs[chosen]
            if self._can_move(cx, cy, dx, dy):
                nx, ny = cx + dx, cy + dy
                self.pos = (nx, ny)
                if (nx, ny) not in self.visited:
                    self.visited.add((nx, ny))
                    reward = 0.2  # exploring new cell
                else:
                    reward = -0.1  # revisiting
                self.path.append(self.pos)
            else:
                reward = -1.0  # walked into wall

        # Check if reached goal
        if self.pos == self.goal:
            efficiency = max(0, self.max_steps_per_maze - self.step_count) / self.max_steps_per_maze
            reward = 1.0 + 2.0 * efficiency
            self.correct_count += 1
            self.total_count += 1
            self.round += 1
            if self.round < self.max_rounds:
                self._new_round()

        elif self.step_count >= self.max_steps_per_maze:
            reward = -1.0
            self.total_count += 1
            self.round += 1
            if self.round < self.max_rounds:
                self._new_round()
        else:
            self._setup_turn()

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": self.pos == self.goal,
            "accuracy": accuracy,
            "steps_used": self.step_count,
            "cells_visited": len(self.visited),
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
