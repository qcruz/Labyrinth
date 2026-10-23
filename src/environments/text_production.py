"""
Text Production — AN learns retrieval policies for quality text generation.

The AN controls the generation pipeline using universal control tokens:
  1. Topic presented as context tokens
  2. `retrieve` — pull WM neighbors into working buffer (build prompt context)
  3. `generate` — call TextGen with working buffer as prompt
  4. `review` — assess output quality via confidence
  5. `generate` again if unsatisfied
  6. `submit` — output scored for quality (WM coverage, diversity, coherence)

The AN learns which retrieval strategies produce the best TextGen output —
effectively learning to "prompt engineer" its own internal tool through
control tokens rather than direct token selection.

Multiple rounds per episode — each submit scores and starts a new topic.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)


TOPICS = [
    {"context": ["write", "about", "the", "sun", "and", "light"],
     "seed": ["the", "sun"]},
    {"context": ["write", "about", "water", "and", "oceans"],
     "seed": ["water", "flows"]},
    {"context": ["write", "about", "plants", "and", "growth"],
     "seed": ["plants", "need"]},
    {"context": ["write", "about", "the", "human", "brain"],
     "seed": ["the", "brain"]},
    {"context": ["write", "about", "gravity", "and", "physics"],
     "seed": ["gravity", "is"]},
    {"context": ["write", "about", "history", "and", "civilization"],
     "seed": ["ancient", "civilizations"]},
    {"context": ["write", "about", "atoms", "and", "molecules"],
     "seed": ["atoms", "are"]},
    {"context": ["write", "about", "weather", "and", "climate"],
     "seed": ["the", "weather"]},
    {"context": ["write", "about", "animals", "and", "ecosystems"],
     "seed": ["animals", "live"]},
    {"context": ["write", "about", "energy", "and", "electricity"],
     "seed": ["energy", "is"]},
    {"context": ["write", "about", "the", "earth", "and", "geology"],
     "seed": ["the", "earth"]},
    {"context": ["write", "about", "music", "and", "sound"],
     "seed": ["sound", "travels"]},
    {"context": ["write", "about", "food", "and", "nutrition"],
     "seed": ["food", "provides"]},
    {"context": ["write", "about", "space", "and", "stars"],
     "seed": ["stars", "are"]},
    {"context": ["write", "about", "language", "and", "communication"],
     "seed": ["language", "is"]},
]


class TextProductionEnv(ControlEnv):
    """
    AN learns retrieval policies for quality text generation.

    Requires WM and TextGen via set_tools().
    Multiple rounds per episode — each submit scores and starts a new topic.
    """

    def __init__(self, max_rounds: int = 20, max_steps_per_round: int = 8):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self.current_topic: dict = {}
        self.round_num = 0
        self.steps_this_round = 0
        self.total_score = 0.0
        self.generations = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.total_score = 0.0
        self.generations = 0
        self._new_topic()

    def _new_topic(self):
        self.current_topic = random.choice(TOPICS)
        self.working_buffer = list(self.current_topic["seed"])
        self.output_buffer = []
        self.steps_this_round = 0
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
        for i, opt in enumerate(self.options):
            if not self.output_buffer and opt == CTRL_RETRIEVE:
                return i
            if self.working_buffer and not self.output_buffer and opt == CTRL_GENERATE:
                return i
            if self.output_buffer and opt == CTRL_SUBMIT:
                return i
        return 0

    def _do_retrieve(self, info: dict) -> float:
        """Retrieve WM neighbors to enrich the prompt buffer."""
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:] if self.working_buffer else self.context_tokens[-3:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        # Pivot candidates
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

        # Neighbor fallback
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
        # Update context to show current buffer state
        self.context_tokens = (
            self.current_topic["context"] + ["prompt:"] + self.working_buffer[-6:]
        )
        info["retrieved"] = new_tokens
        return -0.1

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with working buffer as prompt."""
        if not self._textgen or not self._textgen._trained:
            return -0.1

        try:
            gen = self._textgen.generate(
                self.working_buffer[-8:], max_tokens=12,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(self.working_buffer[-8:]):]
            self.output_buffer = list(new_tokens)
            info["generated"] = new_tokens
            return 0.1
        except Exception:
            return -0.1

    def _on_submit(self, info: dict) -> float:
        """Score generated output for quality."""
        new_tokens = self.output_buffer
        info["output"] = " ".join(new_tokens)

        if not new_tokens:
            return -0.5

        # WM coverage
        wm_coverage = 0.0
        if self._wm:
            known = sum(1 for t in new_tokens if t in self._wm.vocab)
            wm_coverage = known / len(new_tokens)

        # Diversity
        diversity = len(set(new_tokens)) / len(new_tokens)

        # Bigram coherence
        bigram_score = 0.0
        if self._wm and len(new_tokens) >= 2:
            hits = 0
            all_tokens = self.working_buffer[-3:] + new_tokens
            for i in range(len(all_tokens) - 1):
                id1 = self._wm.vocab.get(all_tokens[i])
                id2 = self._wm.vocab.get(all_tokens[i + 1])
                if id1 is not None and id2 is not None:
                    if self._wm._get_raw_edge_weight(id1, id2) > 0:
                        hits += 1
            bigram_score = hits / max(len(all_tokens) - 1, 1)

        quality = 0.4 * wm_coverage + 0.3 * diversity + 0.3 * bigram_score
        reward = quality * 4.0 - 1.0

        info["wm_coverage"] = round(wm_coverage, 3)
        info["diversity"] = round(diversity, 3)
        info["bigram_coherence"] = round(bigram_score, 3)
        info["quality"] = round(quality, 3)

        self.total_score += reward
        self.generations += 1
        self.round_num += 1

        if self.round_num < self.max_rounds:
            self._new_topic()
            self.submitted = False  # allow continued play

        return reward

    def _on_done(self, info):
        info["avg_score"] = self.total_score / max(self.generations, 1)
        info["total_generations"] = self.generations
        info["rounds_completed"] = self.round_num

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02  # step penalty
        return obs, reward, done, info
