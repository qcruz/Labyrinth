"""
Rock-Paper-Scissors — Probabilistic strategy game.

The agent plays RPS against opponents with exploitable patterns.
Teaches mixed strategy reasoning, opponent modeling, and pattern detection.

Opponents:
  - "biased": 60% rock, 20% paper, 20% scissors
  - "cycler": cycles R→P→S→R...
  - "copier": copies agent's last move
  - "counter": plays what would beat agent's last move
  - "random": uniform random

The agent sees the opponent's recent history as WM tokens and must
learn to detect and exploit patterns.

Actions: 0=rock, 1=paper, 2=scissors, 3=stay (repeat last), 4=switch (random new)
"""

import random
import torch
from .base import Environment


MOVES = ["rock", "paper", "scissors"]
BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
LOSES_TO = {"rock": "paper", "paper": "scissors", "scissors": "rock"}


class RockPaperScissorsEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, opponent: str = "mixed", rounds: int = 50):
        self.opponent_type = opponent
        self.max_rounds = rounds
        self.round = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.total = 0

        self.agent_history: list[str] = []
        self.opp_history: list[str] = []
        self.agent_last: str = "rock"
        self.opp_last: str = "rock"

        self.context_tokens: list[str] = []
        self.options: list[str] = []

        # For mixed mode, rotate opponents
        self._opponents = ["biased", "cycler", "copier", "counter", "random"]
        self._opp_idx = 0
        self._current_opponent = "biased"

    def _get_opponent_move(self) -> str:
        opp = self._current_opponent

        if opp == "biased":
            r = random.random()
            if r < 0.6:
                return "rock"
            elif r < 0.8:
                return "paper"
            else:
                return "scissors"

        elif opp == "cycler":
            cycle_pos = self.round % 3
            return MOVES[cycle_pos]

        elif opp == "copier":
            return self.agent_last if self.agent_history else random.choice(MOVES)

        elif opp == "counter":
            if self.agent_history:
                return LOSES_TO[self.agent_last]
            return random.choice(MOVES)

        else:  # random
            return random.choice(MOVES)

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.total = 0
        self.agent_history = []
        self.opp_history = []
        self.agent_last = "rock"
        self.opp_last = "rock"

        if self.opponent_type == "mixed":
            self._current_opponent = self._opponents[
                self._opp_idx % len(self._opponents)]
            self._opp_idx += 1

        self._setup_round()
        return torch.zeros(self.OBS_SIZE)

    def _setup_round(self):
        # Context: game type + opponent's recent moves
        recent_opp = self.opp_history[-5:] if self.opp_history else ["none"]
        self.context_tokens = ["rps", "opponent"] + recent_opp

        # Options: the three moves + stay + switch
        self.options = ["rock", "paper", "scissors", "stay", "switch"]

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total += 1

        # Resolve agent's move
        if action < 3:
            agent_move = MOVES[action]
        elif action == 3:  # stay
            agent_move = self.agent_last
        else:  # switch — pick a move different from last
            choices = [m for m in MOVES if m != self.agent_last]
            agent_move = random.choice(choices)

        opp_move = self._get_opponent_move()

        # Evaluate
        if agent_move == opp_move:
            reward = 0.0
            self.draws += 1
            result = "draw"
        elif BEATS[agent_move] == opp_move:
            reward = 1.0
            self.wins += 1
            result = "win"
        else:
            reward = -1.0
            self.losses += 1
            result = "loss"

        self.agent_last = agent_move
        self.opp_last = opp_move
        self.agent_history.append(agent_move)
        self.opp_history.append(opp_move)

        done = self.round >= self.max_rounds
        accuracy = self.wins / max(self.total, 1)

        info = {
            "correct": result == "win",
            "accuracy": accuracy,
            "result": result,
            "agent_move": agent_move,
            "opp_move": opp_move,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "opponent": self._current_opponent,
        }

        if not done:
            self._setup_round()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
