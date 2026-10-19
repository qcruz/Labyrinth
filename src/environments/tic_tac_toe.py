"""
Tic-Tac-Toe — Spatial reasoning and multi-step planning via control tokens.

The agent plays X against a simple opponent. Board state is tokenized
for the WM (e.g., "x_center", "o_top_left", "empty_mid_right").

Teaches spatial awareness, blocking, and win-condition recognition
through the WM's co-occurrence patterns.

Actions: Control tokens only. Content selection via optionState:
  Top 5 available cells (sorted by strategic value).
"""

import random
import torch
from .control_env import ControlEnv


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

CELL_PRIORITY = [3, 2, 3, 2, 4, 2, 3, 2, 3]


class TicTacToeEnv(ControlEnv):

    def __init__(self, opponent: str = "mixed", max_games: int = 20,
                 max_steps_per_move: int = 4):
        # Upper bound: 9 moves per game * max_games * steps_per_move
        super().__init__(max_steps=9 * max_games * max_steps_per_move)
        self.opponent_type = opponent
        self.max_games = max_games

        self.board: list[str] = []
        self.games_won = 0
        self.games_lost = 0
        self.games_drawn = 0
        self.total_games = 0

        self._opponents = ["random", "blocker", "center_first"]
        self._opp_idx = 0

        self._answer_options: list[str] = []
        self._available_cells: list[int] = []
        self._answer_correct_idx: int = 0

    def _board_to_tokens(self) -> list[str]:
        tokens = ["tictactoe"]
        for i, cell in enumerate(self.board):
            if cell == "x":
                tokens.append(f"x_{CELL_NAMES[i]}")
            elif cell == "o":
                tokens.append(f"o_{CELL_NAMES[i]}")
        return tokens

    def _get_available(self) -> list[int]:
        available = [i for i in range(9) if self.board[i] == ""]
        available.sort(key=lambda i: CELL_PRIORITY[i], reverse=True)
        return available

    def _check_winner(self) -> str:
        for a, b, c in WIN_LINES:
            if self.board[a] == self.board[b] == self.board[c] != "":
                return self.board[a]
        if "" not in self.board:
            return "draw"
        return ""

    def _find_best_cell(self) -> int:
        """Find the best cell for X to play (for correct_idx)."""
        available = self._available_cells
        if not available:
            return 0

        # Can we win?
        for cell_idx in available:
            if cell_idx < 0:
                continue
            self.board[cell_idx] = "x"
            if self._check_winner() == "x":
                self.board[cell_idx] = ""
                return available.index(cell_idx)
            self.board[cell_idx] = ""

        # Must we block?
        for cell_idx in available:
            if cell_idx < 0:
                continue
            self.board[cell_idx] = "o"
            if self._check_winner() == "o":
                self.board[cell_idx] = ""
                return available.index(cell_idx)
            self.board[cell_idx] = ""

        return 0  # highest priority cell

    def _opponent_move(self):
        available = [i for i in range(9) if self.board[i] == ""]
        if not available:
            return

        opp = self._opponents[self._opp_idx % len(self._opponents)] \
            if self.opponent_type == "mixed" else self.opponent_type

        if opp == "blocker":
            for a, b, c in WIN_LINES:
                cells = [self.board[a], self.board[b], self.board[c]]
                indices = [a, b, c]
                if cells.count("o") == 2 and cells.count("") == 1:
                    self.board[indices[cells.index("")]] = "o"
                    return
            for a, b, c in WIN_LINES:
                cells = [self.board[a], self.board[b], self.board[c]]
                indices = [a, b, c]
                if cells.count("x") == 2 and cells.count("") == 1:
                    self.board[indices[cells.index("")]] = "o"
                    return
            self.board[random.choice(available)] = "o"
        elif opp == "center_first":
            if 4 in available:
                self.board[4] = "o"
            else:
                self.board[random.choice(available)] = "o"
        else:
            self.board[random.choice(available)] = "o"

    def _new_game(self):
        self.board = [""] * 9
        if self.opponent_type == "mixed":
            self._opp_idx += 1
        self._new_question()

    def _new_question(self):
        self.context_tokens = self._board_to_tokens() + ["?"]
        self.working_buffer = self._board_to_tokens()

        available = self._get_available()
        self._available_cells = available[:5]

        self._answer_options = [CELL_NAMES[i] for i in self._available_cells]
        while len(self._answer_options) < 5:
            self._answer_options.append("pass")
            self._available_cells.append(-1)

        self._answer_correct_idx = self._find_best_cell()

    def _on_reset(self):
        self.games_won = 0
        self.games_lost = 0
        self.games_drawn = 0
        self.total_games = 0
        self._new_game()

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        cell = self._available_cells[idx] if idx < len(self._available_cells) else -1
        reward = 0.0

        if cell >= 0 and self.board[cell] == "":
            self.board[cell] = "x"

        winner = self._check_winner()
        if winner == "x":
            reward = 3.0
            self.games_won += 1
            self.total_games += 1
            if self.total_games < self.max_games:
                self._new_game()
            else:
                self.submitted = True
        elif winner == "draw":
            reward = 0.5
            self.games_drawn += 1
            self.total_games += 1
            if self.total_games < self.max_games:
                self._new_game()
            else:
                self.submitted = True
        elif winner == "":
            self._opponent_move()
            winner = self._check_winner()
            if winner == "o":
                reward = -2.0
                self.games_lost += 1
                self.total_games += 1
                if self.total_games < self.max_games:
                    self._new_game()
                else:
                    self.submitted = True
            elif winner == "draw":
                reward = 0.5
                self.games_drawn += 1
                self.total_games += 1
                if self.total_games < self.max_games:
                    self._new_game()
                else:
                    self.submitted = True
            else:
                self._new_question()

        info["winner"] = winner
        info["games"] = self.total_games
        return reward

    def _on_done(self, info):
        accuracy = self.games_won / max(self.total_games, 1)
        info["accuracy"] = accuracy
        info["wins"] = self.games_won
        info["losses"] = self.games_lost
        info["draws"] = self.games_drawn
        info["score"] = self.games_won

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
