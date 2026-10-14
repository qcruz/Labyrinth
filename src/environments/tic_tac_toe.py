"""
Tic-Tac-Toe — Spatial reasoning and multi-step planning.

The agent plays X against a simple opponent. Board state is tokenized
for the WM (e.g., "x_center", "o_top_left", "empty_mid_right").

Teaches spatial awareness, blocking, and win-condition recognition
through the WM's co-occurrence patterns.

Actions: 0-4 map to the 5 best available cells (sorted by strategic value).
The agent must read the board state tokens to pick winning/blocking moves.
"""

import random
import torch
from .base import Environment


CELL_NAMES = [
    "top_left", "top_mid", "top_right",
    "mid_left", "center", "mid_right",
    "bot_left", "bot_mid", "bot_right",
]

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6),             # diagonals
]

# Strategic value of cells (center > corners > edges)
CELL_PRIORITY = [3, 2, 3, 2, 4, 2, 3, 2, 3]


class TicTacToeEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, opponent: str = "mixed"):
        self.opponent_type = opponent
        self.board: list[str] = []  # "x", "o", or ""
        self.step_count = 0
        self.max_steps = 9  # max moves in a game
        self.games_played = 0
        self.games_won = 0
        self.games_lost = 0
        self.games_drawn = 0
        self.total_games = 0
        self.max_games = 20  # games per episode

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self._available_cells: list[int] = []

        self._opponents = ["random", "blocker", "center_first"]
        self._opp_idx = 0

    def _board_to_tokens(self) -> list[str]:
        """Convert board to WM-readable tokens."""
        tokens = ["tictactoe"]
        for i, cell in enumerate(self.board):
            if cell == "x":
                tokens.append(f"x_{CELL_NAMES[i]}")
            elif cell == "o":
                tokens.append(f"o_{CELL_NAMES[i]}")
        return tokens

    def _get_available(self) -> list[int]:
        """Return available cells sorted by strategic value."""
        available = [i for i in range(9) if self.board[i] == ""]
        available.sort(key=lambda i: CELL_PRIORITY[i], reverse=True)
        return available

    def _check_winner(self) -> str:
        """Return 'x', 'o', 'draw', or '' (ongoing)."""
        for a, b, c in WIN_LINES:
            if self.board[a] == self.board[b] == self.board[c] != "":
                return self.board[a]
        if "" not in self.board:
            return "draw"
        return ""

    def _opponent_move(self):
        """Opponent plays O."""
        available = [i for i in range(9) if self.board[i] == ""]
        if not available:
            return

        opp = self._opponents[self._opp_idx % len(self._opponents)] \
            if self.opponent_type == "mixed" else self.opponent_type

        if opp == "blocker":
            # Try to win first, then block, then random
            for a, b, c in WIN_LINES:
                cells = [self.board[a], self.board[b], self.board[c]]
                indices = [a, b, c]
                # Can O win?
                if cells.count("o") == 2 and cells.count("") == 1:
                    empty_idx = indices[cells.index("")]
                    self.board[empty_idx] = "o"
                    return
            for a, b, c in WIN_LINES:
                cells = [self.board[a], self.board[b], self.board[c]]
                indices = [a, b, c]
                # Must block X?
                if cells.count("x") == 2 and cells.count("") == 1:
                    empty_idx = indices[cells.index("")]
                    self.board[empty_idx] = "o"
                    return
            self.board[random.choice(available)] = "o"

        elif opp == "center_first":
            if 4 in available:
                self.board[4] = "o"
            else:
                self.board[random.choice(available)] = "o"

        else:  # random
            self.board[random.choice(available)] = "o"

    def _new_game(self):
        """Start a new game within the episode."""
        self.board = [""] * 9
        self.step_count = 0
        if self.opponent_type == "mixed":
            self._opp_idx += 1
        self._setup_turn()

    def _setup_turn(self):
        self.context_tokens = self._board_to_tokens()
        available = self._get_available()
        self._available_cells = available[:5]  # top 5 by priority

        # Pad if fewer than 5 available
        self.options = [CELL_NAMES[i] for i in self._available_cells]
        while len(self.options) < 5:
            self.options.append("pass")
            self._available_cells.append(-1)

    def reset(self) -> torch.Tensor:
        self.games_played = 0
        self.games_won = 0
        self.games_lost = 0
        self.games_drawn = 0
        self.total_games = 0
        self._new_game()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        reward = 0.0

        # Agent plays X
        cell = self._available_cells[action] if action < len(self._available_cells) else -1
        if cell >= 0 and self.board[cell] == "":
            self.board[cell] = "x"

        # Check if X won
        winner = self._check_winner()
        if winner == "x":
            reward = 3.0
            self.games_won += 1
            self.total_games += 1
            self._new_game()
        elif winner == "draw":
            reward = 0.5
            self.games_drawn += 1
            self.total_games += 1
            self._new_game()
        elif winner == "":
            # Opponent's turn
            self._opponent_move()
            winner = self._check_winner()
            if winner == "o":
                reward = -2.0
                self.games_lost += 1
                self.total_games += 1
                self._new_game()
            elif winner == "draw":
                reward = 0.5
                self.games_drawn += 1
                self.total_games += 1
                self._new_game()
            else:
                self._setup_turn()

        done = self.total_games >= self.max_games
        accuracy = self.games_won / max(self.total_games, 1)

        info = {
            "correct": winner == "x",
            "accuracy": accuracy,
            "wins": self.games_won,
            "losses": self.games_lost,
            "draws": self.games_drawn,
            "games": self.total_games,
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
