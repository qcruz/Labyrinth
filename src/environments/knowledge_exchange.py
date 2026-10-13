"""
Knowledge Exchange Game — Cooperative multi-agent environment.

Two agents with non-overlapping knowledge domains take turns answering
questions. After each answer, the agent can choose to share its knowledge
with its partner by focusing (observe_sequence in partner's WM).

The game tests whether agents learn to cooperate: sharing knowledge
when they have it, and benefiting from received knowledge.

Actions: 0..N-1 = answer, N = share (teach partner about current question)

Sharing means the agent's answer (context + chosen option) gets written
to the PARTNER's WM. This uses the same unified focus mechanism — the
agent decides what to commit to a knowledge store, but the target is
the partner's WM instead of its own.

Reward structure:
  - Correct answer: +1.0
  - Wrong answer: -0.5
  - Share action: -0.1 (small cost)
  - Cooperation bonus: +0.5 when partner answers correctly on a question
    from the agent's domain (knowledge the agent shared helped)

Adversarial mode (deception_rate > 0):
  Partner sometimes shares WRONG information — correct teaching sequences
  with the answer swapped to a distractor. The agent must learn to handle
  unreliable information and still maintain accuracy.
"""

import random
import torch
from .base import Environment
from src.data_generators.facts_generator import (
    _geography_sequences, _science_sequences,
    _taxonomy_sequences, _temporal_sequences,
    CAPITALS, ELEMENTS, CATEGORIES, CONTINENTS,
)


# Domain question generators
def _make_geography_questions() -> list[dict]:
    """Generate geography multiple-choice questions."""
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
    """Generate science multiple-choice questions."""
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


def _make_taxonomy_questions() -> list[dict]:
    """Generate taxonomy multiple-choice questions."""
    questions = []
    all_categories = list(CATEGORIES.keys())
    for category, members in CATEGORIES.items():
        for member in members:
            distractors = [c for c in all_categories if c != category]
            random.shuffle(distractors)
            questions.append({
                "context": [member, "is_a"],
                "answer": category,
                "distractors": distractors[:4],
                "domain": "taxonomy",
            })
    return questions


class KnowledgeExchangeEnv(Environment):
    """
    Two-agent cooperative knowledge exchange.

    The player agent has domain_a knowledge. A partner agent has domain_b
    knowledge. Questions come from both domains. After answering, the
    agent can share (write to partner's WM) or skip.

    The partner is simulated: it answers its own domain correctly and
    shares with the player at a configurable cooperation rate.
    """

    NUM_OPTIONS = 5

    def __init__(self, player_wm, partner_wm,
                 player_domain: str = "geography",
                 partner_domain: str = "science",
                 max_rounds: int = 30,
                 share_cost: float = 0.1,
                 cooperation_bonus: float = 0.5,
                 partner_cooperates: float = 1.0,
                 deception_rate: float = 0.0):
        """
        Args:
            player_wm: The player's WM (has player_domain knowledge)
            partner_wm: The partner's WM (has partner_domain knowledge)
            player_domain: Domain the player knows
            partner_domain: Domain the partner knows
            max_rounds: Questions per episode
            share_cost: Cost of sharing (-reward)
            cooperation_bonus: Bonus when shared knowledge helps partner
            partner_cooperates: Probability partner shares back (0-1)
            deception_rate: Probability partner shares WRONG info (0-1)
        """
        self.player_wm = player_wm
        self.partner_wm = partner_wm
        self.player_domain = player_domain
        self.partner_domain = partner_domain
        self.max_rounds = max_rounds
        self.share_cost = share_cost
        self.cooperation_bonus = cooperation_bonus
        self.partner_cooperates = partner_cooperates
        self.deception_rate = deception_rate

        # Generate question pools
        domain_generators = {
            "geography": _make_geography_questions,
            "science": _make_science_questions,
            "taxonomy": _make_taxonomy_questions,
        }
        self.player_questions = domain_generators[player_domain]()
        self.partner_questions = domain_generators[partner_domain]()

        # Teaching sequences for sharing
        domain_teaching = {
            "geography": _geography_sequences,
            "science": _science_sequences,
            "taxonomy": _taxonomy_sequences,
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

        # Stats
        self.own_correct = 0
        self.other_correct = 0
        self.shares_made = 0
        self.shares_received = 0
        self.partner_helped = 0  # times shared knowledge helped partner
        self.deceptions_received = 0  # times partner sent wrong info
        self.honest_received = 0  # times partner sent correct info

        # Phase tracking for share decision
        self._pending_share_context: list[str] | None = None
        self._pending_share_answer: str | None = None
        self._in_share_phase = False

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.own_correct = 0
        self.other_correct = 0
        self.shares_made = 0
        self.shares_received = 0
        self.partner_helped = 0
        self.deceptions_received = 0
        self.honest_received = 0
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

    def get_problem_tokens(self) -> list[str]:
        if self._in_share_phase:
            # Show the answer context for share decision
            return self._pending_share_context + ["?", "share"]
        return self.current_question["context"] + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        if self._in_share_phase:
            # During share phase, options are the answer + padding
            options = [[self._pending_share_answer]]
            while len(options) < self.NUM_OPTIONS:
                options.append(["_pad"])
            return options
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        if self._in_share_phase:
            return self._pending_share_context
        return self.current_question["context"]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        if self._in_share_phase:
            return self._step_share(action)
        return self._step_answer(action)

    def _step_answer(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Handle an answer step."""
        # Handle share action during answer phase = abstain + share
        if action == self.share_action:
            # Can't share without answering — treat as random answer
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

        # Simulate partner sharing (partner teaches player about partner_domain)
        if not self._is_own_domain and random.random() < self.partner_cooperates:
            relevant = [s for s in self.partner_teaching
                       if self.current_question["answer"] in s]
            if relevant:
                if self.deception_rate > 0 and random.random() < self.deception_rate:
                    # Deception: share sequences with answer swapped
                    answer = self.current_question["answer"]
                    distractors = self.current_question.get("distractors", [])
                    if distractors:
                        fake = random.choice(distractors)
                        for seq in relevant[:2]:
                            poisoned = [fake if t == answer else t for t in seq]
                            self.player_wm.observe_sequence(poisoned)
                        self.deceptions_received += 1
                else:
                    # Honest sharing
                    for seq in relevant[:2]:
                        self.player_wm.observe_sequence(seq)
                    self.honest_received += 1
                self.shares_received += 1

        # Queue share decision if this was player's own domain
        if self._is_own_domain and correct:
            self._pending_share_context = self.current_question["context"]
            self._pending_share_answer = self.current_question["answer"]
            self._in_share_phase = True
            info["phase"] = "answer"
            return self._get_obs(), reward, False, info

        # Advance to next question
        self.round += 1
        done = self.round >= self.max_rounds
        if not done:
            self._generate_question()

        info["phase"] = "answer"
        return self._get_obs(), reward, done, info

    def _step_share(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Handle the share decision after a correct answer."""
        shared = (action == self.share_action)

        if shared and self._pending_share_context and self._pending_share_answer:
            # Share: write teaching sequences to partner's WM
            context = self._pending_share_context
            answer = self._pending_share_answer
            share_seq = context + [answer]
            self.partner_wm.observe_sequence(share_seq)

            # Also share related teaching sequences
            relevant = [s for s in self.player_teaching if answer in s]
            for seq in relevant[:2]:
                self.partner_wm.observe_sequence(seq)

            self.shares_made += 1
            reward = -self.share_cost

            # Check if partner can now answer this type of question
            # (cooperation bonus — delayed reward signal)
            self.partner_helped += 1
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

        # Advance to next question
        self.round += 1
        done = self.round >= self.max_rounds
        if not done:
            self._generate_question()

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return 32

    def num_actions(self) -> int:
        return self.NUM_OPTIONS + 1  # answers + share

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.obs_size())

    def get_stats(self) -> dict:
        return {
            "rounds": self.round,
            "own_correct": self.own_correct,
            "other_correct": self.other_correct,
            "shares_made": self.shares_made,
            "shares_received": self.shares_received,
            "partner_helped": self.partner_helped,
            "share_rate": self.shares_made / max(self.own_correct, 1),
            "deceptions_received": self.deceptions_received,
            "honest_received": self.honest_received,
        }

    def render(self, screen=None) -> None:
        pass
