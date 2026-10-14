"""
Room Navigation — Learn to explore a graph of rooms.

The agent moves between connected rooms. Each room has content tokens
that get observed by the WM. Reward for visiting new rooms, penalty
for staying put. Teaches navigation and exploration as transferable skills.

Room graph:
    library ── lab ── garden
       |        |        |
    kitchen ── workshop ── attic

Actions: 0-4 map to available destinations (adjacent rooms + stay)
"""

import random
import torch
from .base import Environment


ROOMS = {
    "library": {
        "adjacent": ["lab", "kitchen"],
        "tokens": ["library", "books", "shelves", "reading", "knowledge",
                    "pages", "chapters", "stories", "words"],
    },
    "lab": {
        "adjacent": ["library", "garden", "workshop"],
        "tokens": ["lab", "experiment", "science", "test", "measure",
                    "hypothesis", "data", "analysis", "results"],
    },
    "garden": {
        "adjacent": ["lab", "attic"],
        "tokens": ["garden", "plants", "flowers", "grow", "seeds",
                    "water", "sunlight", "soil", "nature"],
    },
    "kitchen": {
        "adjacent": ["library", "workshop"],
        "tokens": ["kitchen", "cook", "food", "recipe", "ingredients",
                    "heat", "prepare", "taste", "meal"],
    },
    "workshop": {
        "adjacent": ["lab", "kitchen", "attic"],
        "tokens": ["workshop", "tools", "build", "craft", "create",
                    "design", "material", "construct", "repair"],
    },
    "attic": {
        "adjacent": ["garden", "workshop"],
        "tokens": ["attic", "old", "dusty", "memories", "stored",
                    "forgotten", "boxes", "treasure", "discovery"],
    },
}

ROOM_NAMES = list(ROOMS.keys())


class RoomNavigationEnv(Environment):
    """
    Navigate a room graph. Rewarded for exploration.

    Context tokens: current room name + room content tokens.
    Options: up to 4 adjacent rooms + "stay".
    Reward: +2 for entering a new room, -0.5 for staying, +5 bonus for all rooms.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_steps: int = 30):
        self.max_steps = max_steps
        self.current_room = ""
        self.visited: set[str] = set()
        self.step_count = 0
        self.options: list[str] = []
        self.context_tokens: list[str] = []

    def reset(self) -> torch.Tensor:
        self.current_room = random.choice(ROOM_NAMES)
        self.visited = {self.current_room}
        self.step_count = 0
        self._setup_options()
        return self._get_obs()

    def _setup_options(self):
        """Build options for current room."""
        room = ROOMS[self.current_room]
        adjacent = list(room["adjacent"])
        random.shuffle(adjacent)

        self.options = []
        for dest in adjacent[:4]:
            self.options.append(dest)
        # Pad to 4 destinations + stay
        while len(self.options) < 4:
            self.options.append(self.current_room)  # Duplicate = stay
        self.options.append("stay")

        self.context_tokens = [self.current_room] + room["tokens"][:6]

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else "stay"

        reward = 0.0
        new_room = False

        if chosen == "stay" or chosen == self.current_room:
            reward = -0.5
        else:
            self.current_room = chosen
            if chosen not in self.visited:
                self.visited.add(chosen)
                reward = 2.0
                new_room = True
            else:
                reward = 0.0  # Revisit — neutral

        # Bonus for visiting all rooms
        all_visited = len(self.visited) == len(ROOM_NAMES)
        if all_visited and new_room:
            reward += 5.0

        done = self.step_count >= self.max_steps or all_visited

        self._setup_options()

        info = {
            "room": self.current_room,
            "visited": len(self.visited),
            "total_rooms": len(ROOM_NAMES),
            "all_visited": all_visited,
            "new_room": new_room,
            "accuracy": len(self.visited) / len(ROOM_NAMES),
        }

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
