"""
Cooperative Knowledge Acquisition — Agent identifies gaps and fills them.

The agent detects what it doesn't know (via WM coverage signals),
formulates a query, receives an LLM response, absorbs it into WM,
then verifies the gap was closed.

This trains the self-directed learning loop:
  detect gap → ask → absorb → verify → repeat

Episode structure (control-token architecture):
  Phase 1 — GAP DETECTION:
    Context shows a question. Content options: "answerable", "gap", + 3 fillers.
    Agent must identify whether this is a gap (WM lacks coverage).

  Phase 2 — ACQUISITION (if gap detected):
    Agent sees pre-cached LLM response about the topic.
    Content options: "absorb", "skip", + 3 response tokens.
    Absorbing writes the response into WM.

  Phase 3 — VERIFICATION:
    Same question re-presented. Agent answers from 5 options.
    Reward based on: correct gap detection + successful gap closure.

Uses pre-cached responses. No live API calls during training.
Each phase is an MC selection via optionState → submit.
CTRL_ABSORB is available since this env specifically teaches absorption.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_REVIEW, CTRL_SKIP, CTRL_ABSORB,
)


# Pre-cached knowledge for gap topics (simulates LLM responses)
# These cover the "untaught" domains from gap_detection.py
GAP_KNOWLEDGE = {
    "planets": {
        "queries": [
            (["mercury", "has_mass"], "mercury"),
            (["venus", "has_mass"], "venus"),
            (["mars", "has_mass"], "mars"),
            (["jupiter", "has_mass"], "jupiter"),
        ],
        "facts": [
            ["mercury", "is", "the", "smallest", "planet", "closest", "to", "the", "sun"],
            ["venus", "is", "the", "hottest", "planet", "with", "thick", "atmosphere"],
            ["mars", "is", "the", "red", "planet", "with", "thin", "atmosphere"],
            ["jupiter", "is", "the", "largest", "planet", "a", "gas", "giant"],
            ["saturn", "has", "rings", "made", "of", "ice", "and", "rock"],
            ["neptune", "is", "the", "farthest", "planet", "very", "cold"],
        ],
    },
    "scientists": {
        "queries": [
            (["newton", "born_in"], "newton"),
            (["einstein", "born_in"], "einstein"),
            (["darwin", "born_in"], "darwin"),
        ],
        "facts": [
            ["newton", "born_in", "england", "discovered", "gravity", "and", "calculus"],
            ["einstein", "born_in", "germany", "developed", "relativity", "theory"],
            ["darwin", "born_in", "england", "proposed", "evolution", "by", "natural", "selection"],
            ["galileo", "born_in", "italy", "observed", "moons", "of", "jupiter"],
            ["curie", "born_in", "poland", "discovered", "radioactivity"],
        ],
    },
    "cities": {
        "queries": [
            (["london", "population"], "london"),
            (["mumbai", "population"], "mumbai"),
            (["shanghai", "population"], "shanghai"),
        ],
        "facts": [
            ["london", "is", "capital", "of", "england", "population", "nine", "million"],
            ["mumbai", "is", "largest", "city", "in", "india", "population", "twenty", "million"],
            ["shanghai", "is", "largest", "city", "in", "china", "major", "port"],
            ["lagos", "is", "largest", "city", "in", "nigeria", "fast", "growing"],
        ],
    },
    "languages": {
        "queries": [
            (["mandarin", "spoken_in"], "mandarin"),
            (["hindi", "spoken_in"], "hindi"),
            (["swahili", "spoken_in"], "swahili"),
        ],
        "facts": [
            ["mandarin", "spoken_in", "china", "most", "speakers", "worldwide"],
            ["hindi", "spoken_in", "india", "official", "language"],
            ["swahili", "spoken_in", "east", "africa", "kenya", "tanzania"],
            ["portuguese", "spoken_in", "brazil", "portugal", "mozambique"],
            ["arabic", "spoken_in", "middle", "east", "north", "africa"],
        ],
    },
}

# Known domains (should already be in WM)
KNOWN_QUERIES = [
    (["france", "has_capital"], "paris", "geography"),
    (["japan", "has_capital"], "tokyo", "geography"),
    (["eagle", "is_a"], "bird", "taxonomy"),
    (["salmon", "is_a"], "fish", "taxonomy"),
    (["gold", "has_symbol"], "au", "science"),
    (["monday", "followed_by"], "tuesday", "temporal"),
]


class CooperativeAcquisitionEnv(ControlEnv):
    """
    Agent detects knowledge gaps, acquires knowledge, and verifies.

    Three phases per task (detect → acquire → verify), each presented as
    MC content options via the control-token workflow (optionState → submit).

    CTRL_ABSORB is enabled — this env specifically teaches absorption.
    Requires WM via set_tools(). No TextGen needed.
    """

    def __init__(self, max_rounds: int = 40, max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # Episode state
        self.round_num = 0
        self.steps_this_round = 0
        self.phase = "detect"  # detect, acquire, verify

        # Current task
        self.current_domain: str = ""
        self.current_query: tuple = ()
        self.current_answer: str = ""
        self.is_gap: bool = False
        self.absorbed: bool = False

        # MC options for current phase
        self._phase_options: list[str] = []
        self._phase_correct_idx: int = 0

        # Scoring
        self.gaps_detected = 0
        self.gaps_closed = 0
        self.false_gaps = 0
        self.total_tasks = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.phase = "detect"
        self.gaps_detected = 0
        self.gaps_closed = 0
        self.false_gaps = 0
        self.total_tasks = 0
        self._new_task()

    def _new_task(self):
        """Pick either a known question or a gap question."""
        self.phase = "detect"
        self.absorbed = False
        self.total_tasks += 1
        self.steps_this_round = 0

        # 50/50 known vs gap
        if random.random() < 0.5:
            # Known domain
            q = random.choice(KNOWN_QUERIES)
            self.current_query = q[0]
            self.current_answer = q[1]
            self.current_domain = q[2]
            self.is_gap = False
        else:
            # Gap domain
            domain_name = random.choice(list(GAP_KNOWLEDGE.keys()))
            domain = GAP_KNOWLEDGE[domain_name]
            query = random.choice(domain["queries"])
            self.current_query = query[0]
            self.current_answer = query[1]
            self.current_domain = domain_name
            self.is_gap = True

        self._setup_detect_options()

    def _setup_detect_options(self):
        """Present the question and ask: answerable or gap?"""
        self.context_tokens = list(self.current_query) + ["?"]

        # Check WM coverage to determine if this is truly a gap
        has_coverage = False
        if self._wm:
            for token in self.current_query:
                if token in self._wm.vocab:
                    neighbors = self._wm._get_top_neighbors(
                        self._wm.vocab[token])
                    if len(neighbors) > 2:
                        has_coverage = True
                        break

        # Options: answerable, gap, + 3 fillers
        self._phase_options = ["answerable", "gap"]
        filler = ["unknown", "maybe", "skip"]
        random.shuffle(filler)
        self._phase_options.extend(filler)

        # Correct answer based on actual WM coverage
        if has_coverage:
            self._phase_correct_idx = 0  # answerable
        else:
            self._phase_correct_idx = 1  # gap

    def _setup_acquire_options(self):
        """Show knowledge to acquire. Options: absorb, skip, + tokens."""
        domain = GAP_KNOWLEDGE.get(self.current_domain, {})
        facts = domain.get("facts", [])
        if facts:
            preview = random.choice(facts)[:8]
        else:
            preview = ["no", "information", "available"]

        self.context_tokens = (
            ["knowledge", "about:"]
            + list(self.current_query)
            + ["response:"]
            + preview
        )
        self._phase_options = ["absorb", "skip"]
        # Add some response tokens as options
        tokens_from_facts = []
        for f in facts:
            for t in f:
                if t not in tokens_from_facts and t not in self.current_query:
                    tokens_from_facts.append(t)
                if len(tokens_from_facts) >= 3:
                    break
            if len(tokens_from_facts) >= 3:
                break
        self._phase_options.extend(
            (tokens_from_facts + ["next", "detail", "more"])[:3])

        # Correct: absorb (gap = absorb is right)
        self._phase_correct_idx = 0

    def _setup_verify_options(self):
        """Re-present the question for verification."""
        self.context_tokens = (
            ["verify:"]
            + list(self.current_query)
            + ["?"]
        )

        # Build answer options
        correct = self.current_answer
        distractors = ["unknown", "none", "unclear", "other"]
        random.shuffle(distractors)

        self._phase_correct_idx = random.randint(0, 4)
        self._phase_options = []
        d_idx = 0
        for i in range(5):
            if i == self._phase_correct_idx:
                self._phase_options.append(correct)
            else:
                if d_idx < len(distractors):
                    self._phase_options.append(distractors[d_idx])
                    d_idx += 1
                else:
                    self._phase_options.append("unknown")

    # ── ControlEnv hooks ──

    def _is_control_available(self, token: str) -> bool:
        """Disable generate, review, skip. Keep absorb available."""
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return current phase's MC options."""
        return list(self._phase_options), self._phase_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Handle content selection for the current phase."""
        info["phase"] = self.phase
        info["domain"] = self.current_domain

        if self.phase == "detect":
            return self._handle_detect(option, idx, info)
        elif self.phase == "acquire":
            return self._handle_acquire(option, idx, info)
        else:  # verify
            return self._handle_verify(option, idx, info)

    def _handle_detect(self, chosen: str, idx: int, info: dict) -> float:
        """Score gap detection and advance phase."""
        if chosen == "gap":
            self.gaps_detected += 1
            if self.is_gap:
                # Correctly identified a gap — move to acquisition
                self.phase = "acquire"
                self._setup_acquire_options()
                return 1.0
            else:
                # False gap — penalize, next task
                self.false_gaps += 1
                self.round_num += 1
                if self.round_num < self.max_rounds:
                    self._new_task()
                else:
                    self.submitted = True
                return -1.0
        elif chosen == "answerable":
            if not self.is_gap:
                # Correctly identified as answerable — skip to verify
                self.phase = "verify"
                self._setup_verify_options()
                return 0.5
            else:
                # Missed a gap — move to verify anyway (will likely fail)
                self.phase = "verify"
                self._setup_verify_options()
                return -0.5
        else:
            # Picked a filler token — small penalty, next task
            self.round_num += 1
            if self.round_num < self.max_rounds:
                self._new_task()
            else:
                self.submitted = True
            return -0.3

    def _handle_acquire(self, chosen: str, idx: int, info: dict) -> float:
        """Score acquisition and advance to verify."""
        if chosen == "absorb":
            # Absorb the knowledge into WM
            domain = GAP_KNOWLEDGE.get(self.current_domain, {})
            facts = domain.get("facts", [])
            if self._wm and facts:
                w = self._get_absorb_weight()
                for fact in facts:
                    self._wm.observe_sequence(fact, weight_multiplier=w)
                self.absorbed = True
                info["absorbed_facts"] = len(facts)
            # Move to verification
            self.phase = "verify"
            self._setup_verify_options()
            return 0.5
        elif chosen == "skip":
            # Skip acquisition — go straight to verify
            self.phase = "verify"
            self._setup_verify_options()
            return 0.0
        else:
            # Picked a content token — treat as partial engagement
            self.phase = "verify"
            self._setup_verify_options()
            return 0.1

    def _handle_verify(self, chosen: str, idx: int, info: dict) -> float:
        """Score verification and advance to next task."""
        correct = (idx == self._phase_correct_idx)
        info["correct"] = correct
        info["selected"] = chosen
        info["expected"] = self.current_answer

        if correct:
            if self.absorbed:
                # Gap detected, absorbed, and verified — full reward
                self.gaps_closed += 1
                info["gap_closed"] = True
                reward = 3.0
            else:
                # Answered correctly without needing absorption
                reward = 1.5
        else:
            if self.is_gap and not self.absorbed:
                # Gap question, didn't absorb, failed — expected
                reward = -0.5
            else:
                reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_task()
        else:
            self.submitted = True

        return reward

    def _on_done(self, info: dict):
        """Set episode summary stats."""
        info["gaps_detected"] = self.gaps_detected
        info["gaps_closed"] = self.gaps_closed
        info["false_gaps"] = self.false_gaps
        info["total_tasks"] = self.total_tasks
        info["accuracy"] = self.gaps_closed / max(self.gaps_detected, 1)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02  # step penalty
        return obs, reward, done, info
