"""
Room Navigation — Learn to explore a graph of rooms via control tokens.

The agent moves between connected rooms. Each room has content tokens
that get observed by the WM. Reward for visiting new rooms, penalty
for staying put. Teaches navigation and exploration as transferable skills.

Room graph:
    library -- lab -- garden
       |        |        |
    kitchen -- workshop -- attic

Actions: Control tokens only. Content selection via optionState:
  Adjacent rooms + stay (up to 5 options).
"""

import random
import torch
from .control_env import ControlEnv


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


class RoomNavigationEnv(ControlEnv):
    """
    Navigate a room graph via control tokens.

    Context tokens: current room name + room content tokens.
    Options via optionState: up to 4 adjacent rooms + "stay".
    Reward: +2 for entering a new room, -0.5 for staying, +5 bonus for all rooms.
    """

    def __init__(self, max_moves: int = 30, max_steps_per_move: int = 4):
        super().__init__(max_steps=max_moves * max_steps_per_move)
        self.max_moves = max_moves

        self.current_room = ""
        self.visited: set[str] = set()
        self.move_count = 0

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

    def _new_question(self):
        room = ROOMS[self.current_room]
        self.context_tokens = [self.current_room] + room["tokens"][:6] + ["?"]
        self.working_buffer = [self.current_room] + room["tokens"][:6]

        adjacent = list(room["adjacent"])
        random.shuffle(adjacent)

        self._answer_options = []
        for dest in adjacent[:4]:
            self._answer_options.append(dest)
        while len(self._answer_options) < 4:
            self._answer_options.append(self.current_room)
        self._answer_options.append("stay")

        # Correct = first unvisited adjacent room, else stay
        self._answer_correct_idx = len(self._answer_options) - 1  # default: stay
        for i, opt in enumerate(self._answer_options):
            if opt != "stay" and opt != self.current_room and opt not in self.visited:
                self._answer_correct_idx = i
                break

    def _on_reset(self):
        self.current_room = random.choice(ROOM_NAMES)
        self.visited = {self.current_room}
        self.move_count = 0
        self._new_question()

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.move_count += 1
        reward = 0.0
        new_room = False

        if option == "stay" or option == self.current_room:
            reward = -0.5
        else:
            self.current_room = option
            if option not in self.visited:
                self.visited.add(option)
                reward = 2.0
                new_room = True
            else:
                reward = 0.0

        all_visited = len(self.visited) == len(ROOM_NAMES)
        if all_visited and new_room:
            reward += 5.0

        info["room"] = self.current_room
        info["visited"] = len(self.visited)
        info["total_rooms"] = len(ROOM_NAMES)
        info["new_room"] = new_room

        if self.move_count >= self.max_moves or all_visited:
            self.submitted = True
        else:
            self._new_question()

        return reward

    def _on_done(self, info):
        info["accuracy"] = len(self.visited) / len(ROOM_NAMES)
        info["all_visited"] = len(self.visited) == len(ROOM_NAMES)
        info["score"] = len(self.visited)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
