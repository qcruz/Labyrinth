"""
Text Review — AN learns the review/regenerate cycle using control tokens.

The AN controls the full generate-review-iterate loop:
  1. Topic presented as context
  2. `retrieve` — pull WM context into working buffer
  3. `generate` — call TextGen, fills output buffer
  4. `review` — assess output quality (confidence signal)
  5. If low quality: `generate` again (with enriched buffer)
  6. `submit` — accept output, scored for quality, advance to next topic

The AN learns WHEN generation is good enough vs when to try again.
The review→regenerate loop emerges from training, not from scripted phases.

Multiple rounds per episode — each submit scores and starts a new topic.
Max reviews per topic to prevent infinite cycling (handled by ControlEnv
cooldown + step limit).
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)


TOPICS = [
    {"context": ["write", "about", "photosynthesis"],
     "seed": ["plants", "use"]},
    {"context": ["write", "about", "gravity"],
     "seed": ["gravity", "is"]},
    {"context": ["write", "about", "the", "ocean"],
     "seed": ["the", "ocean"]},
    {"context": ["write", "about", "atoms"],
     "seed": ["atoms", "are"]},
    {"context": ["write", "about", "the", "brain"],
     "seed": ["the", "brain"]},
    {"context": ["write", "about", "evolution"],
     "seed": ["evolution", "is"]},
    {"context": ["write", "about", "weather"],
     "seed": ["weather", "patterns"]},
    {"context": ["write", "about", "electricity"],
     "seed": ["electricity", "flows"]},
    {"context": ["write", "about", "forests"],
     "seed": ["forests", "are"]},
    {"context": ["write", "about", "stars"],
     "seed": ["stars", "form"]},
]


class TextReviewEnv(ControlEnv):
    """
    AN learns the review/regenerate cycle via control tokens.

    Requires WM and TextGen via set_tools().
    Multiple rounds — each submit scores output and starts a new topic.
    """

    def __init__(self, max_rounds: int = 10, max_steps_per_round: int = 10):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self.current_topic: dict = {}
        self.round_num = 0
        self.steps_this_round = 0
        self.n_generates_this_round = 0
        self.last_quality = 0.0

        # Scoring
        self.total_score = 0.0
        self.topics_completed = 0
        self.total_generates = 0
        self.total_reviews = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.n_generates_this_round = 0
        self.last_quality = 0.0
        self.total_score = 0.0
        self.topics_completed = 0
        self.total_generates = 0
        self.total_reviews = 0
        self._new_topic()

    def _new_topic(self):
        self.current_topic = random.choice(TOPICS)
        self.working_buffer = list(self.current_topic["seed"])
        self.output_buffer = []
        self.steps_this_round = 0
        self.n_generates_this_round = 0
        self.last_quality = 0.0
        self.context_tokens = self.current_topic["context"] + ["prompt:"] + self.working_buffer

    def _is_control_available(self, token: str) -> bool:
        if token == CTRL_OPTION_STATE:
            return False
        if token == CTRL_SKIP:
            return False
        if token == CTRL_SUBMIT:
            return len(self.output_buffer) > 0
        if token == CTRL_REVIEW:
            return len(self.output_buffer) > 0
        if token == CTRL_GENERATE:
            return self._textgen is not None and hasattr(self._textgen, 'generate')
        return super()._is_control_available(token)

    def _get_correct_idx(self) -> int:
        """Guide: retrieve -> generate -> review -> submit (or re-generate)."""
        for i, opt in enumerate(self.options):
            # Build context first
            if len(self.working_buffer) <= 2 and opt == CTRL_RETRIEVE:
                return i
            # Generate if no output yet
            if not self.output_buffer and opt == CTRL_GENERATE:
                return i
            # Review after generating
            if self.output_buffer and self.n_generates_this_round > 0 and opt == CTRL_REVIEW:
                if self.last_quality == 0.0:  # haven't reviewed yet
                    return i
            # Submit if quality is good
            if self.output_buffer and self.last_quality > 0.4 and opt == CTRL_SUBMIT:
                return i
            # Re-generate if quality is low
            if self.output_buffer and self.last_quality <= 0.4 and opt == CTRL_GENERATE:
                return i
        return 0

    def _do_retrieve(self, info: dict) -> float:
        """Retrieve WM neighbors to enrich prompt context."""
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:] if self.working_buffer else self.context_tokens[-3:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=15)
            for token, score in pivots:
                if token not in exclude and len(token) > 1 and not token.startswith("<"):
                    new_tokens.append(token)
                    exclude.add(token)
                if len(new_tokens) >= 4:
                    break
        except Exception:
            pass

        if len(new_tokens) < 3:
            for seed in seed_tokens:
                sid = self._wm.vocab.get(seed)
                if sid is None:
                    continue
                for nb_id in list(self._wm._neighbors.get(sid, set()))[:6]:
                    nb = self._wm.reverse_vocab.get(nb_id)
                    if nb and nb not in exclude and len(nb) > 1 and not nb.startswith("<"):
                        new_tokens.append(nb)
                        exclude.add(nb)
                    if len(new_tokens) >= 4:
                        break
                if len(new_tokens) >= 4:
                    break

        self.working_buffer.extend(new_tokens)
        self.context_tokens = (
            self.current_topic["context"] + ["prompt:"] + self.working_buffer[-6:]
        )
        info["retrieved"] = new_tokens
        return -0.1

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with working buffer."""
        if not self._textgen or not self._textgen._trained:
            return -0.1

        try:
            prompt = self.working_buffer[-8:]
            gen = self._textgen.generate(
                prompt, max_tokens=12,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            self.output_buffer = list(new_tokens)
            self.n_generates_this_round += 1
            self.total_generates += 1

            # Update context to show output
            self.context_tokens = (
                self.current_topic["context"]
                + ["output:"] + self.output_buffer[:8]
            )
            info["generated"] = new_tokens
            return 0.1
        except Exception:
            return -0.1

    def _do_review(self, info: dict) -> float:
        """Score output quality — informational signal for re-generate decision."""
        self.total_reviews += 1
        quality = self._score_output()
        self.last_quality = quality

        # Show quality signal in context
        qual_label = "good" if quality > 0.5 else "fair" if quality > 0.3 else "poor"
        self.context_tokens = (
            self.current_topic["context"]
            + ["output:"] + self.output_buffer[:6]
            + ["quality:", qual_label]
        )

        info["review_quality"] = round(quality, 3)
        info["quality_label"] = qual_label
        return 0.0  # informational only

    def _on_submit(self, info: dict) -> float:
        """Score and accept output, advance to next topic."""
        quality = self._score_output()
        reward = quality * 4.0 - 1.0

        info["output"] = " ".join(self.output_buffer)
        info["quality"] = round(quality, 3)
        info["generates_this_round"] = self.n_generates_this_round

        self.total_score += max(reward, 0)
        self.topics_completed += 1
        self.round_num += 1

        if self.round_num < self.max_rounds:
            self._new_topic()
            self.submitted = False  # allow continued play

        return reward

    def _score_output(self) -> float:
        """Score generated output quality."""
        tokens = self.output_buffer
        if not tokens:
            return 0.0

        # WM coverage
        wm_coverage = 0.0
        if self._wm:
            known = sum(1 for t in tokens if t in self._wm.vocab)
            wm_coverage = known / len(tokens)

        # Diversity
        diversity = len(set(tokens)) / len(tokens)

        # Bigram coherence
        bigram_score = 0.0
        if self._wm and len(tokens) >= 2:
            hits = 0
            all_tokens = self.working_buffer[-3:] + tokens
            for i in range(len(all_tokens) - 1):
                id1 = self._wm.vocab.get(all_tokens[i])
                id2 = self._wm.vocab.get(all_tokens[i + 1])
                if id1 is not None and id2 is not None:
                    if self._wm._get_raw_edge_weight(id1, id2) > 0:
                        hits += 1
            bigram_score = hits / max(len(all_tokens) - 1, 1)

        return 0.4 * wm_coverage + 0.3 * diversity + 0.3 * bigram_score

    def _on_done(self, info):
        info["topics_completed"] = self.topics_completed
        info["total_generates"] = self.total_generates
        info["total_reviews"] = self.total_reviews
        info["avg_score"] = self.total_score / max(self.topics_completed, 1)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
