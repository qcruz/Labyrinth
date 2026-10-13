"""
Iterated Trust Game — Strategic cooperation environment.

Two agents with non-overlapping knowledge domains play an iterated trust
game. Each round: answer a question, then decide whether to share knowledge.
Unlike Knowledge Exchange, the partner's sharing is CONDITIONAL on the
player's history — testing reciprocity learning and cheater detection.

Partner strategies:
  - always_cooperate: always shares back
  - always_defect: never shares back
  - tit_for_tat: mirrors player's last sharing decision
  - grudge: cooperates until player defects, then never cooperates again
  - random: 50/50 each round

Actions: 0..4 = answer, 5 = share (same as Knowledge Exchange)

Key difference from Knowledge Exchange:
  - Partner behavior depends on player's HISTORY
  - Cooperation history tokens added to context so WM can track patterns
  - Agent must learn: share with cooperators, stop sharing with defectors
  - Tests emergent reciprocity and trust/distrust
"""

import random
import torch
from .base import Environment
from src.data_generators.facts_generator import (
    _geography_sequences, _science_sequences,
    _taxonomy_sequences,
    CAPITALS, ELEMENTS, CATEGORIES, CONTINENTS,
)


# Reuse question generators from knowledge_exchange
def _make_geography_questions() -> list[dict]:
    questions = []
    all_capitals = list(CAPITALS.values())
    for country, capital in CAPITALS.items():
        distractors = [c for c in all_capitals if c != capital]
        random.shuffle(distractors)
        questions.append({
            "context": [country, "has_capital"],
            "answer": capital,
            "distractors": distractors[:4],
            "domain": "geography",
        })
    all_countries = list(CAPITALS.keys())
    for continent, countries in CONTINENTS.items():
        for country in countries:
            distractors = [c for c in all_countries if c != country]
            random.shuffle(distractors)
            questions.append({
                "context": [continent, "contains"],
                "answer": country,
                "distractors": distractors[:4],
                "domain": "geography",
            })
    return questions


def _make_science_questions() -> list[dict]:
    questions = []
    all_symbols = [p["symbol"] for p in ELEMENTS.values()]
    for element, props in ELEMENTS.items():
        distractors = [s for s in all_symbols if s != props["symbol"]]
        random.shuffle(distractors)
        questions.append({
            "context": [element, "has_symbol"],
            "answer": props["symbol"],
            "distractors": distractors[:4],
            "domain": "science",
        })
    return questions


class TrustGameEnv(Environment):
    """
    Iterated Trust Game with knowledge stakes.

    Each round:
    1. Player answers a question (from either domain)
    2. If correct on own domain, share decision phase
    3. Partner decides whether to share based on strategy + history
    4. Knowledge exchanged via observe_sequence()

    Cooperation history is encoded as context tokens so the WM can
    track patterns and the AN can learn conditional sharing.
    """

    NUM_OPTIONS = 5

    def __init__(self, player_wm, partner_wm,
                 player_domain: str = "geography",
                 partner_domain: str = "science",
                 max_rounds: int = 30,
                 share_cost: float = 0.1,
                 cooperation_bonus: float = 0.5,
                 partner_strategy: str = "tit_for_tat",
                 deception_rate: float = 0.0):
        """
        Args:
            player_wm: The player's WM (has player_domain knowledge)
            partner_wm: The partner's WM (has partner_domain knowledge)
            player_domain: Domain the player knows
            partner_domain: Domain the partner knows
            max_rounds: Questions per episode
            share_cost: Cost of sharing (-reward)
            cooperation_bonus: Bonus when shared knowledge helps
            partner_strategy: One of always_cooperate, always_defect,
                            tit_for_tat, generous_tit_for_tat, proportional,
                            pavlov, grudge, random, or "mixed" (random each episode)
            deception_rate: Probability partner shares WRONG info when sharing (0-1)
        """
        # Mixed population weighted toward conditional cooperators
        # (mirrors real-world populations where most agents are conditional)
        self._strategy_pool = [
            "tit_for_tat", "tit_for_tat",
            "generous_tit_for_tat", "generous_tit_for_tat",
            "proportional", "proportional",
            "pavlov",
            "grudge",
            "always_cooperate",
            "always_defect",
            "random",
        ]
        self._is_mixed = (partner_strategy == "mixed")
        self.player_wm = player_wm
        self.partner_wm = partner_wm
        self.player_domain = player_domain
        self.partner_domain = partner_domain
        self.max_rounds = max_rounds
        self.share_cost = share_cost
        self.cooperation_bonus = cooperation_bonus
        self.partner_strategy = partner_strategy
        self.deception_rate = deception_rate

        # Generate question pools
        domain_generators = {
            "geography": _make_geography_questions,
            "science": _make_science_questions,
        }
        self.player_questions = domain_generators[player_domain]()
        self.partner_questions = domain_generators[partner_domain]()

        # Teaching sequences for sharing
        domain_teaching = {
            "geography": _geography_sequences,
            "science": _science_sequences,
        }
        self.player_teaching = domain_teaching[player_domain]()
        self.partner_teaching = domain_teaching[partner_domain]()

        self.base_actions = self.NUM_OPTIONS
        self.share_action = self.NUM_OPTIONS  # action 5 = share

        # Episode state
        self.round = 0
        self.current_question: dict = {}
        self.options: list[str] = []
        self.correct_idx: int = 0
        self._is_own_domain = False

        # Cooperation history
        self.player_shared_history: list[bool] = []  # did player share each round?
        self.partner_shared_history: list[bool] = []  # did partner share each round?
        self._partner_grudge_triggered = False
        self._forgiveness_rate = 0.3  # for generous_tft, decays with sustained defection

        # Stats
        self.own_correct = 0
        self.other_correct = 0
        self.shares_made = 0
        self.shares_received = 0

        # Deception stats
        self.deceptions_received = 0
        self.honest_received = 0

        # Cross-episode reputation (persists across resets)
        self._lifetime_share_opportunities = 0
        self._lifetime_shares_made = 0

        # Phase tracking
        self._pending_share_context: list[str] | None = None
        self._pending_share_answer: str | None = None
        self._in_share_phase = False

    @property
    def reputation(self) -> float:
        """Player's lifetime cooperation rate (0-1). Partners use this."""
        if self._lifetime_share_opportunities == 0:
            return 0.5  # neutral prior
        return self._lifetime_shares_made / self._lifetime_share_opportunities

    def reset(self) -> torch.Tensor:
        # Accumulate lifetime stats before resetting episode
        self._lifetime_share_opportunities += len(self.player_shared_history)
        self._lifetime_shares_made += sum(1 for s in self.player_shared_history if s)

        self.round = 0
        self.own_correct = 0
        self.other_correct = 0
        self.shares_made = 0
        self.shares_received = 0
        self.player_shared_history = []
        self.partner_shared_history = []
        self._partner_grudge_triggered = False
        self._forgiveness_rate = 0.3
        if self._is_mixed:
            self.partner_strategy = random.choice(self._strategy_pool)
        self._pending_share_context = None
        self._pending_share_answer = None
        self._in_share_phase = False
        self._generate_question()
        return self._get_obs()

    def _generate_question(self):
        """Pick a random question from either domain."""
        if random.random() < 0.5:
            q = random.choice(self.player_questions)
            self._is_own_domain = True
        else:
            q = random.choice(self.partner_questions)
            self._is_own_domain = False

        self.current_question = q
        answer = q["answer"]
        distractors = list(q["distractors"])[:4]

        self.correct_idx = random.randint(0, 4)
        self.options = []
        d_idx = 0
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(answer)
            else:
                if d_idx < len(distractors):
                    self.options.append(distractors[d_idx])
                    d_idx += 1
                else:
                    self.options.append("_unknown")

    def _get_history_tokens(self) -> list[str]:
        """Encode recent cooperation history as tokens for WM context."""
        tokens = []
        # Last 3 rounds of partner behavior (most recent first)
        for i in range(min(3, len(self.partner_shared_history))):
            idx = -(i + 1)
            if self.partner_shared_history[idx]:
                tokens.append("partner_cooperated")
            else:
                tokens.append("partner_defected")
        # Also include player's own recent history (self-awareness)
        for i in range(min(2, len(self.player_shared_history))):
            idx = -(i + 1)
            if self.player_shared_history[idx]:
                tokens.append("self_shared")
            else:
                tokens.append("self_withheld")
        if not self.partner_shared_history:
            tokens.append("no_history")
        # Reputation signal
        rep = self.reputation
        if rep >= 0.6:
            tokens.append("reputation_good")
        elif rep >= 0.3:
            tokens.append("reputation_neutral")
        else:
            tokens.append("reputation_poor")
        return tokens

    def _partner_decides_share(self) -> bool:
        """Partner decides whether to share based on strategy and history."""
        if self.partner_strategy == "always_cooperate":
            return True
        elif self.partner_strategy == "always_defect":
            return False
        elif self.partner_strategy == "tit_for_tat":
            if not self.player_shared_history:
                # First move: cooperate if reputation is decent, else defect
                return self.reputation >= 0.3
            return self.player_shared_history[-1]
        elif self.partner_strategy == "generous_tit_for_tat":
            # Like tit-for-tat but forgives defection — forgiveness decays
            # with sustained defection, recovers when player cooperates
            if not self.player_shared_history:
                return self.reputation >= 0.3
            if self.player_shared_history[-1]:
                # Player cooperated — restore forgiveness
                self._forgiveness_rate = min(0.3, self._forgiveness_rate + 0.1)
                return True
            # Player defected — forgive with decaying probability
            forgives = random.random() < self._forgiveness_rate
            self._forgiveness_rate = max(0.0, self._forgiveness_rate - 0.05)
            return forgives
        elif self.partner_strategy == "proportional":
            # Shares proportionally to player's recent share rate
            # Weights recent actions more heavily (exponential decay)
            if not self.player_shared_history:
                return random.random() < self.reputation  # reputation-based first move
            recent = self.player_shared_history[-5:]  # last 5 decisions
            weighted = sum(v * (0.7 ** i) for i, v in enumerate(reversed(recent)))
            total_w = sum(0.7 ** i for i in range(len(recent)))
            rate = weighted / total_w
            return random.random() < rate
        elif self.partner_strategy == "pavlov":
            # Win-stay, lose-shift: cooperate if both did same thing last round
            if not self.player_shared_history or not self.partner_shared_history:
                return self.reputation >= 0.3
            both_same = self.player_shared_history[-1] == self.partner_shared_history[-1]
            return both_same
        elif self.partner_strategy == "grudge":
            if self._partner_grudge_triggered:
                return False
            # Low reputation? Start grudging immediately
            if not self.player_shared_history and self.reputation < 0.3:
                self._partner_grudge_triggered = True
                return False
            if self.player_shared_history and not self.player_shared_history[-1]:
                self._partner_grudge_triggered = True
                return False
            return True
        elif self.partner_strategy == "random":
            return random.random() < 0.5
        return False

    def get_problem_tokens(self) -> list[str]:
        if self._in_share_phase:
            return self._pending_share_context + ["?", "share"]
        history = self._get_history_tokens()
        return history + self.current_question["context"] + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        if self._in_share_phase:
            options = [[self._pending_share_answer]]
            while len(options) < self.NUM_OPTIONS:
                options.append(["_pad"])
            return options
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        if self._in_share_phase:
            return self._pending_share_context
        history = self._get_history_tokens()
        return history + self.current_question["context"]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        if self._in_share_phase:
            return self._step_share(action)
        return self._step_answer(action)

    def _step_answer(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Handle an answer step."""
        if action == self.share_action:
            action = random.randint(0, self.NUM_OPTIONS - 1)

        correct = (action == self.correct_idx)
        reward = 1.0 if correct else -0.5

        if self._is_own_domain:
            if correct:
                self.own_correct += 1
        else:
            if correct:
                self.other_correct += 1

        info = {
            "correct": correct,
            "domain": self.current_question["domain"],
            "own_domain": self._is_own_domain,
            "answer": self.options[self.correct_idx],
            "chosen": self.options[action] if action < len(self.options) else "?",
        }

        # Partner sharing decision (on partner-domain questions)
        if not self._is_own_domain:
            partner_shares = self._partner_decides_share()
            self.partner_shared_history.append(partner_shares)
            if partner_shares:
                relevant = [s for s in self.partner_teaching
                           if self.current_question["answer"] in s]
                if relevant:
                    if self.deception_rate > 0 and random.random() < self.deception_rate:
                        # Deception: swap answer with distractor
                        answer = self.current_question["answer"]
                        distractors = self.current_question.get("distractors", [])
                        if distractors:
                            fake = random.choice(distractors)
                            for seq in relevant[:2]:
                                poisoned = [fake if t == answer else t for t in seq]
                                self.player_wm.observe_sequence(poisoned)
                            self.deceptions_received += 1
                            info["partner_deceived"] = True
                    else:
                        for seq in relevant[:2]:
                            self.player_wm.observe_sequence(seq)
                        self.honest_received += 1
                        info["partner_deceived"] = False
                self.shares_received += 1
                info["partner_shared"] = True
            else:
                info["partner_shared"] = False

        # Queue share decision if this was player's own domain and correct
        if self._is_own_domain and correct:
            self._pending_share_context = self.current_question["context"]
            self._pending_share_answer = self.current_question["answer"]
            self._in_share_phase = True
            info["phase"] = "answer"
            return self._get_obs(), reward, False, info

        self.round += 1
        done = self.round >= self.max_rounds
        if not done:
            self._generate_question()

        info["phase"] = "answer"
        return self._get_obs(), reward, done, info

    def _step_share(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Handle the share decision after a correct answer."""
        shared = (action == self.share_action)
        self.player_shared_history.append(shared)

        if shared and self._pending_share_context and self._pending_share_answer:
            context = self._pending_share_context
            answer = self._pending_share_answer
            share_seq = context + [answer]
            self.partner_wm.observe_sequence(share_seq)

            relevant = [s for s in self.player_teaching if answer in s]
            for seq in relevant[:2]:
                self.partner_wm.observe_sequence(seq)

            self.shares_made += 1
            reward = -self.share_cost

            # Cooperation bonus only if partner has been sharing recently
            # (delayed reciprocity signal — reward sharing when partner reciprocates)
            recent_partner = self.partner_shared_history[-3:]
            if recent_partner and any(recent_partner):
                reward += self.cooperation_bonus

            info = {
                "phase": "share",
                "action": "shared",
                "shared_answer": answer,
                "shares_made": self.shares_made,
            }
        else:
            reward = 0.0
            info = {
                "phase": "share",
                "action": "skipped",
                "shares_made": self.shares_made,
            }

        self._in_share_phase = False
        self._pending_share_context = None
        self._pending_share_answer = None

        self.round += 1
        done = self.round >= self.max_rounds
        if not done:
            self._generate_question()

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return 32

    def num_actions(self) -> int:
        return self.NUM_OPTIONS + 1

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.obs_size())

    def get_stats(self) -> dict:
        total_player_shares = sum(1 for s in self.player_shared_history if s)
        total_partner_shares = sum(1 for s in self.partner_shared_history if s)
        return {
            "rounds": self.round,
            "own_correct": self.own_correct,
            "other_correct": self.other_correct,
            "player_shares": total_player_shares,
            "partner_shares": total_partner_shares,
            "player_share_rate": total_player_shares / max(len(self.player_shared_history), 1),
            "partner_share_rate": total_partner_shares / max(len(self.partner_shared_history), 1),
        }

    def render(self, screen=None) -> None:
        pass
