"""
Card War — Value comparison and risk assessment.

A simple card game: each round, the agent and opponent draw cards.
The agent sees its own card and must decide whether to play it or
take a strategic action based on relative value assessment.

Card values are tokenized so the WM can learn ordinal relationships
(e.g., "king" > "queen" > "jack" through co-occurrence patterns).

Actions:
  0=play     — play your card against opponent (standard war)
  1=fold     — forfeit this round (small penalty, avoid big loss)
  2=double   — double the stakes (2x reward/penalty)
  3=peek     — see opponent's card first, then play next turn (costs 0.3)
  4=swap     — trade your card for a random new one (costs 0.2)
"""

import random
import torch
from .base import Environment


CARD_VALUES = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "jack": 11, "queen": 12, "king": 13, "ace": 14,
}

CARD_NAMES = list(CARD_VALUES.keys())


class CardWarEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, rounds: int = 30):
        self.max_rounds = rounds
        self.round = 0
        self.wins = 0
        self.losses = 0
        self.total = 0
        self.score = 0.0

        self.agent_card: str = ""
        self.opp_card: str = ""
        self.peeked: bool = False
        self.doubled: bool = False

        # Win/loss history for pattern context
        self.result_history: list[str] = []

        self.context_tokens: list[str] = []
        self.options: list[str] = []

    def _draw_card(self) -> str:
        return random.choice(CARD_NAMES)

    def _new_round(self):
        self.agent_card = self._draw_card()
        self.opp_card = self._draw_card()
        self.peeked = False
        self.doubled = False
        self._setup_turn()

    def _setup_turn(self):
        # Agent always sees their card
        tokens = ["war", "your_card", self.agent_card]

        # Card strength hint (high/mid/low)
        val = CARD_VALUES[self.agent_card]
        if val >= 11:
            tokens.append("high")
        elif val >= 7:
            tokens.append("mid")
        else:
            tokens.append("low")

        # If peeked, show opponent's card
        if self.peeked:
            tokens.extend(["opponent_card", self.opp_card])

        # Recent results
        if self.result_history:
            tokens.extend(self.result_history[-4:])

        self.context_tokens = tokens
        self.options = ["play", "fold", "double", "peek", "swap"]

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.wins = 0
        self.losses = 0
        self.total = 0
        self.score = 0.0
        self.result_history = []
        self._new_round()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action]
        reward = 0.0
        round_over = False

        agent_val = CARD_VALUES.get(self.agent_card, 0)
        opp_val = CARD_VALUES.get(self.opp_card, 0)

        if chosen == "play":
            multiplier = 2.0 if self.doubled else 1.0
            if agent_val > opp_val:
                reward = 1.5 * multiplier
                self.wins += 1
                self.result_history.append("won")
            elif agent_val < opp_val:
                reward = -1.0 * multiplier
                self.losses += 1
                self.result_history.append("lost")
            else:
                reward = 0.0
                self.result_history.append("tied")
            round_over = True

        elif chosen == "fold":
            reward = -0.3
            self.result_history.append("folded")
            round_over = True

        elif chosen == "double":
            if not self.doubled:
                self.doubled = True
                reward = 0.0  # no immediate cost, but stakes doubled
            else:
                reward = -0.1  # already doubled
            self._setup_turn()

        elif chosen == "peek":
            if not self.peeked:
                self.peeked = True
                reward = -0.3  # cost to peek
            else:
                reward = -0.1  # already peeked
            self._setup_turn()

        elif chosen == "swap":
            self.agent_card = self._draw_card()
            reward = -0.2  # swap cost
            self._setup_turn()

        if round_over:
            self.total += 1
            self.round += 1
            self.score += reward
            if self.round < self.max_rounds:
                self._new_round()

        done = self.round >= self.max_rounds
        accuracy = self.wins / max(self.total, 1)

        info = {
            "correct": reward > 0,
            "accuracy": accuracy,
            "wins": self.wins,
            "losses": self.losses,
            "score": self.score,
            "agent_card": self.agent_card,
            "opp_card": self.opp_card,
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
