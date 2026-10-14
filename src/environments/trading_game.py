"""
Trading Game — Buy/sell/hold decisions under uncertainty.

A simple stock-like market with price movements. The agent observes
recent price history and decides whether to buy, sell, hold, or
take risk-management actions.

Teaches value assessment, trend detection, risk management,
and delayed reward optimization.

The price follows patterns (trending, mean-reverting, volatile)
that the agent can learn to detect and exploit.

Actions: 0=buy, 1=sell, 2=hold, 3=buy_big (2x position), 4=sell_all
"""

import random
import math
import torch
from .base import Environment


class TradingGameEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_steps: int = 50, rounds: int = 10):
        self.max_steps_per_round = max_steps
        self.max_rounds = rounds

        self.round = 0
        self.step_count = 0
        self.profitable_rounds = 0
        self.total_rounds = 0

        self.price = 100.0
        self.position = 0  # units held
        self.cash = 1000.0
        self.initial_value = 1000.0
        self.price_history: list[float] = []

        self._regime = "trending"
        self._trend_dir = 1
        self._regimes = ["trending", "mean_revert", "volatile", "steady"]
        self._regime_idx = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []

    def _price_token(self, p: float) -> str:
        """Convert price to a WM-friendly token."""
        if p >= 120:
            return "price_very_high"
        elif p >= 110:
            return "price_high"
        elif p >= 100:
            return "price_mid"
        elif p >= 90:
            return "price_low"
        else:
            return "price_very_low"

    def _trend_token(self) -> str:
        """Compute recent trend direction."""
        if len(self.price_history) < 3:
            return "trend_flat"
        recent = self.price_history[-3:]
        diff = recent[-1] - recent[0]
        if diff > 3:
            return "trend_up"
        elif diff < -3:
            return "trend_down"
        return "trend_flat"

    def _next_price(self):
        """Generate next price based on current regime."""
        if self._regime == "trending":
            change = self._trend_dir * random.uniform(0.5, 2.0)
            if random.random() < 0.1:
                self._trend_dir *= -1
        elif self._regime == "mean_revert":
            pull = (100.0 - self.price) * 0.1
            change = pull + random.uniform(-1.0, 1.0)
        elif self._regime == "volatile":
            change = random.uniform(-5.0, 5.0)
        else:  # steady
            change = random.uniform(-0.5, 0.5)

        self.price = max(50.0, min(150.0, self.price + change))
        self.price_history.append(self.price)

    def _new_round(self):
        self.price = 100.0 + random.uniform(-10, 10)
        self.position = 0
        self.cash = 1000.0
        self.initial_value = 1000.0
        self.price_history = [self.price]
        self.step_count = 0

        self._regime = self._regimes[self._regime_idx % len(self._regimes)]
        self._regime_idx += 1
        self._trend_dir = random.choice([-1, 1])

        self._setup_turn()

    def _portfolio_value(self) -> float:
        return self.cash + self.position * self.price

    def _setup_turn(self):
        pv = self._portfolio_value()
        profit_pct = (pv - self.initial_value) / self.initial_value * 100

        self.context_tokens = [
            "trading",
            self._price_token(self.price),
            self._trend_token(),
            f"position_{self.position}" if self.position > 0 else "no_position",
        ]

        if profit_pct > 5:
            self.context_tokens.append("profit_up")
        elif profit_pct < -5:
            self.context_tokens.append("profit_down")
        else:
            self.context_tokens.append("profit_flat")

        # Recent prices as tokens
        for p in self.price_history[-3:]:
            self.context_tokens.append(self._price_token(p))

        self.options = ["buy", "sell", "hold", "buy_big", "sell_all"]

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.profitable_rounds = 0
        self.total_rounds = 0
        self._new_round()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else "hold"
        reward = 0.0

        if chosen == "buy" and self.cash >= self.price:
            self.position += 1
            self.cash -= self.price
        elif chosen == "buy_big" and self.cash >= self.price * 2:
            self.position += 2
            self.cash -= self.price * 2
        elif chosen == "sell" and self.position > 0:
            self.position -= 1
            self.cash += self.price
        elif chosen == "sell_all" and self.position > 0:
            self.cash += self.position * self.price
            self.position = 0
        # hold = do nothing

        # Advance price
        self._next_price()

        # Per-step reward based on portfolio change
        pv = self._portfolio_value()
        reward = (pv - self.initial_value) / self.initial_value * 0.1

        round_over = self.step_count >= self.max_steps_per_round

        if round_over:
            # Final liquidation
            final_value = self.cash + self.position * self.price
            profit = final_value - self.initial_value
            if profit > 0:
                reward = 2.0 + profit / self.initial_value
                self.profitable_rounds += 1
            else:
                reward = -1.0 + profit / self.initial_value

            self.total_rounds += 1
            self.round += 1
            if self.round < self.max_rounds:
                self._new_round()
        else:
            self._setup_turn()

        done = self.round >= self.max_rounds
        accuracy = self.profitable_rounds / max(self.total_rounds, 1)

        info = {
            "correct": reward > 0,
            "accuracy": accuracy,
            "portfolio_value": self._portfolio_value(),
            "profit_pct": (self._portfolio_value() - self.initial_value) / self.initial_value * 100,
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
