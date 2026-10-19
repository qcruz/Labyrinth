"""
Rock-Paper-Scissors — Probabilistic strategy game via control tokens.

The agent plays RPS against opponents with exploitable patterns.
Teaches mixed strategy reasoning, opponent modeling, and pattern detection.

Opponents:
  - "biased": 60% rock, 20% paper, 20% scissors
  - "cycler": cycles R→P→S→R...
  - "copier": copies agent's last move
  - "counter": plays what would beat agent's last move
  - "random": uniform random

Actions: Control tokens only. Content selection via optionState:
  rock, paper, scissors, stay (repeat last), switch (random new)
"""

import random
import torch
from .control_env import ControlEnv


MOVES = ["rock", "paper", "scissors"]
BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
LOSES_TO = {"rock": "paper", "paper": "scissors", "scissors": "rock"}


class RockPaperScissorsEnv(ControlEnv):

    def __init__(self, opponent: str = "mixed", rounds: int = 50,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=rounds * max_steps_per_round)
        self.opponent_type = opponent
        self.max_rounds = rounds

        self.round_num = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.total = 0

        self.agent_history: list[str] = []
        self.opp_history: list[str] = []
        self.agent_last: str = "rock"
        self.opp_last: str = "rock"

        self._opponents = ["biased", "cycler", "copier", "counter", "random"]
        self._opp_idx = 0
        self._current_opponent = "biased"

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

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
            cycle_pos = self.round_num % 3
            return MOVES[cycle_pos]
        elif opp == "copier":
            return self.agent_last if self.agent_history else random.choice(MOVES)
        elif opp == "counter":
            if self.agent_history:
                return LOSES_TO[self.agent_last]
            return random.choice(MOVES)
        else:
            return random.choice(MOVES)

    def _compute_correct_idx(self) -> int:
        """Pre-compute what the optimal move would be."""
        opp = self._current_opponent
        if opp == "biased":
            # Opponent mostly plays rock → paper beats rock
            return 1  # paper
        elif opp == "cycler":
            next_opp = MOVES[self.round_num % 3]
            winning = LOSES_TO[next_opp]
            return self._answer_options.index(winning)
        elif opp == "copier":
            if self.agent_history:
                # Opponent copies our last → play what beats our last
                next_opp = self.agent_last
                winning = LOSES_TO[next_opp]
                return self._answer_options.index(winning)
            return 0  # default rock
        elif opp == "counter":
            if self.agent_history:
                # Opponent plays what beats our last → play what beats THAT
                opp_next = LOSES_TO[self.agent_last]
                winning = LOSES_TO[opp_next]
                return self._answer_options.index(winning)
            return 0
        return random.randint(0, 2)  # random opponent → random choice

    def _new_question(self):
        recent_opp = self.opp_history[-5:] if self.opp_history else ["none"]
        self.context_tokens = ["rps", "opponent"] + recent_opp + ["?"]
        self.working_buffer = ["rps", "opponent"] + recent_opp

        self._answer_options = ["rock", "paper", "scissors", "stay", "switch"]
        self._answer_correct_idx = self._compute_correct_idx()

    def _on_reset(self):
        self.round_num = 0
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
        else:
            self._current_opponent = self.opponent_type

        self._new_question()

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.round_num += 1
        self.total += 1

        # Resolve agent's move
        if option in MOVES:
            agent_move = option
        elif option == "stay":
            agent_move = self.agent_last
        else:  # switch
            choices = [m for m in MOVES if m != self.agent_last]
            agent_move = random.choice(choices)

        opp_move = self._get_opponent_move()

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

        info["result"] = result
        info["agent_move"] = agent_move
        info["opp_move"] = opp_move
        info["opponent"] = self._current_opponent

        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.wins / max(self.total, 1)
        info["accuracy"] = accuracy
        info["wins"] = self.wins
        info["losses"] = self.losses
        info["draws"] = self.draws
        info["score"] = self.wins

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
