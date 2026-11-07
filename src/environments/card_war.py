"""
Card War — Value comparison and risk assessment via control tokens.

A simple card game: each round, the agent and opponent draw cards.
The agent sees its own card and must decide whether to play it or
take a strategic action based on relative value assessment.

Card values are tokenized so the WM can learn ordinal relationships
(e.g., "king" > "queen" > "jack" through co-occurrence patterns).

Actions: Control tokens only. Content selection via optionState:
  play, fold, double, peek, swap
"""

import random
import torch
from .control_env import ControlEnv


CARD_VALUES = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "jack": 11, "queen": 12, "king": 13, "ace": 14,
}

CARD_NAMES = list(CARD_VALUES.keys())


class CardWarEnv(ControlEnv):

    def __init__(self, rounds: int = 30, max_steps_per_round: int = 4):
        super().__init__(max_steps=rounds * max_steps_per_round)
        self.max_rounds = rounds

        self.round_num = 0
        self.wins = 0
        self.losses = 0
        self.total = 0
        self.score = 0.0

        self.agent_card: str = ""
        self.opp_card: str = ""
        self.peeked: bool = False
        self.doubled: bool = False
        self.result_history: list[str] = []

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

    def _draw_card(self) -> str:
        return random.choice(CARD_NAMES)

    def _new_round(self):
        self.agent_card = self._draw_card()
        self.opp_card = self._draw_card()
        self.peeked = False
        self.doubled = False
        self._new_question()

    def _new_question(self):
        tokens = ["war", "your_card", self.agent_card]

        val = CARD_VALUES[self.agent_card]
        if val >= 11:
            tokens.append("high")
        elif val >= 7:
            tokens.append("mid")
        else:
            tokens.append("low")

        if self.peeked:
            tokens.extend(["opponent_card", self.opp_card])

        if self.result_history:
            tokens.extend(self.result_history[-4:])

        self.context_tokens = tokens + ["?"]
        self.working_buffer = list(tokens)

        self._answer_options = ["play", "fold", "double", "peek", "swap"]

        # Correct action: play if strong, fold if weak
        agent_val = CARD_VALUES.get(self.agent_card, 0)
        if self.peeked:
            opp_val = CARD_VALUES.get(self.opp_card, 0)
            if agent_val > opp_val:
                self._answer_correct_idx = 2 if not self.doubled else 0  # double or play
            else:
                self._answer_correct_idx = 1  # fold
        else:
            if agent_val >= 11:
                self._answer_correct_idx = 0  # play high cards
            elif agent_val <= 5:
                self._answer_correct_idx = 1  # fold low cards
            else:
                self._answer_correct_idx = 3  # peek mid cards

    def _on_reset(self):
        self.round_num = 0
        self.wins = 0
        self.losses = 0
        self.total = 0
        self.score = 0.0
        self.result_history = []
        self._new_round()

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        agent_val = CARD_VALUES.get(self.agent_card, 0)
        opp_val = CARD_VALUES.get(self.opp_card, 0)
        round_over = False
        reward = 0.0

        if option == "play":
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

        elif option == "fold":
            reward = -0.3
            self.result_history.append("folded")
            round_over = True

        elif option == "double":
            if not self.doubled:
                self.doubled = True
                reward = 0.0
            else:
                reward = -0.1
            self._new_question()

        elif option == "peek":
            if not self.peeked:
                self.peeked = True
                reward = -0.3
            else:
                reward = -0.1
            self._new_question()

        elif option == "swap":
            self.agent_card = self._draw_card()
            reward = -0.2
            self._new_question()

        else:
            # Unknown/empty option (e.g. bare submit) — treat as fold
            reward = -0.3
            self.result_history.append("folded")
            round_over = True

        info["agent_card"] = self.agent_card
        info["opp_card"] = self.opp_card

        if round_over:
            self.total += 1
            self.score += reward
            self.round_num += 1
            if self.round_num < self.max_rounds:
                self._new_round()
            else:
                self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.wins / max(self.total, 1)
        info["accuracy"] = accuracy
        info["wins"] = self.wins
        info["losses"] = self.losses
        info["score"] = self.score

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
