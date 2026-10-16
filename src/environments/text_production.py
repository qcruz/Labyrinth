"""
Text Production — AN learns to use TextGen as an internal tool.

The AN builds prompts by selecting tokens, then TextGen generates a
continuation. Reward is based on the quality of the combined output
(prompt + generation), measured by fast heuristics:
  - WM coverage: fraction of generated tokens that exist in WM
  - Diversity: unique tokens / total (penalizes repetition)
  - Coherence: bigram hits against WM edges (structural plausibility)

Episode structure:
  1. Topic presented as context tokens
  2. AN selects prompt tokens (PROMPT_LEN rounds)
  3. TextGen generates continuation
  4. Quality scored, reward given
  5. Repeat with new topic

The AN learns which prompt tokens lead to better TextGen output —
effectively learning to "prompt engineer" its own internal tool.
"""

import random
import torch
from .base import Environment


# Topic prompts — short context that frames what to write about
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

# Prompt-building phase length
PROMPT_LEN = 3


class TextProductionEnv(Environment):
    """
    Text production environment using TextGen as an internal tool.

    Requires a WM and TextGen tool to be set before use.
    The AN selects prompt tokens, TextGen generates, and the output
    is scored for quality.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_rounds: int = 20):
        self.max_rounds = max_rounds
        self._wm = None
        self._textgen = None

        # Episode state
        self.round = 0
        self.prompt_step = 0
        self.prompt_buffer: list[str] = []
        self.current_topic: dict = {}
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Scoring
        self.total_score = 0.0
        self.generations = 0

    def set_tools(self, wm, textgen):
        """Set the WM and TextGen tool references."""
        self._wm = wm
        self._textgen = textgen

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.prompt_step = 0
        self.prompt_buffer = []
        self.total_score = 0.0
        self.generations = 0
        self._new_topic()
        return self._get_obs()

    def _new_topic(self):
        """Pick a new topic and set up prompt-building phase."""
        self.current_topic = random.choice(TOPICS)
        self.prompt_buffer = list(self.current_topic["seed"])
        self.prompt_step = 0
        self._setup_prompt_options()

    def _setup_prompt_options(self):
        """Generate 5 candidate tokens for the AN to pick from."""
        self.context_tokens = (
            self.current_topic["context"]
            + ["prompt:"]
            + self.prompt_buffer
        )

        candidates = []

        # TextGen suggestions based on current prompt
        if (self._textgen and hasattr(self._textgen, 'generate')
                and self._textgen._trained):
            try:
                gen = self._textgen.generate(
                    self.prompt_buffer, max_tokens=8,
                    temperature=1.0, top_k=30)
                new_tokens = gen[len(self.prompt_buffer):]
                for t in new_tokens:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                            and t not in self.prompt_buffer[-3:]):
                        candidates.append(t)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # WM pivot supplements
        if self._wm and len(candidates) < 8:
            try:
                pivots = self._wm.find_pivot_candidates(
                    self.prompt_buffer[-3:], k=15)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in self.prompt_buffer[-3:]
                            and len(token) > 1):
                        candidates.append(token)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # Fallback common tokens
        if len(candidates) < 5:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                        "for", "it", "with", "on", "was", "are", "be",
                        "from", "has", "which", "can", "an"]
            for t in fallback:
                if t not in candidates and t not in self.prompt_buffer[-3:]:
                    candidates.append(t)
                if len(candidates) >= 8:
                    break

        # Pick 5: shuffle to avoid positional bias
        random.shuffle(candidates)
        self.options = candidates[:5]

        # Score options — best token gets correct_idx for BCE training
        # "Best" = token that appears in WM edges connected to prompt tokens
        best_idx = 0
        best_score = -1
        for i, opt in enumerate(self.options):
            score = self._token_quality(opt)
            if score > best_score:
                best_score = score
                best_idx = i
        self.correct_idx = best_idx

    def _token_quality(self, token: str) -> float:
        """Score a candidate token by WM connectivity to prompt buffer."""
        if not self._wm:
            return 0.0
        score = 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        # Check edges to recent prompt tokens
        for pt in self.prompt_buffer[-5:]:
            pid = self._wm.vocab.get(pt)
            if pid is not None:
                score += self._wm._get_raw_edge_weight(pid, tid)
        return score

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)

        # Prompt-building phase: add chosen token
        self.prompt_buffer.append(chosen)
        self.prompt_step += 1

        info = {"correct": correct, "phase": "prompt"}

        if self.prompt_step < PROMPT_LEN:
            # Still building prompt — small reward for good token choice
            reward = 0.5 if correct else -0.2
            self._setup_prompt_options()
        else:
            # Prompt complete — generate and score
            reward, gen_info = self._generate_and_score()
            info.update(gen_info)
            info["phase"] = "generate"
            self.generations += 1
            self.total_score += reward
            # Start new topic
            self._new_topic()

        done = self.round >= self.max_rounds
        if done:
            info["avg_score"] = (self.total_score / max(self.generations, 1))
            info["total_generations"] = self.generations

        return self._get_obs(), reward, done, info

    def _generate_and_score(self) -> tuple[float, dict]:
        """Generate text from prompt and score the output."""
        if not self._textgen or not self._textgen._trained:
            return 0.0, {"generated": "", "score_detail": "no textgen"}

        gen_tokens = self._textgen.generate(
            self.prompt_buffer, max_tokens=12,
            temperature=0.8, top_k=30, repetition_penalty=1.3)

        # Only score the generated part (after prompt)
        new_tokens = gen_tokens[len(self.prompt_buffer):]
        if not new_tokens:
            return -0.5, {"generated": "", "score_detail": "empty generation"}

        text = " ".join(gen_tokens)

        # Score 1: WM coverage — fraction of tokens that exist in WM
        wm_coverage = 0.0
        if self._wm:
            known = sum(1 for t in new_tokens if t in self._wm.vocab)
            wm_coverage = known / len(new_tokens)

        # Score 2: Diversity — unique / total (penalizes repetition)
        diversity = len(set(new_tokens)) / len(new_tokens)

        # Score 3: Bigram coherence — check if consecutive token pairs
        # have WM edges (structural plausibility)
        bigram_score = 0.0
        if self._wm and len(new_tokens) >= 2:
            hits = 0
            total_bigrams = len(new_tokens) - 1
            all_tokens = self.prompt_buffer + new_tokens
            for i in range(len(self.prompt_buffer) - 1,
                           len(all_tokens) - 1):
                t1 = all_tokens[i]
                t2 = all_tokens[i + 1]
                id1 = self._wm.vocab.get(t1)
                id2 = self._wm.vocab.get(t2)
                if id1 is not None and id2 is not None:
                    w = self._wm._get_raw_edge_weight(id1, id2)
                    if w > 0:
                        hits += 1
            bigram_score = hits / max(total_bigrams, 1)

        # Combined score: weighted sum → reward
        quality = (0.4 * wm_coverage + 0.3 * diversity + 0.3 * bigram_score)
        # Scale to [-1, 3] range
        reward = quality * 4.0 - 1.0

        return reward, {
            "generated": text,
            "wm_coverage": round(wm_coverage, 3),
            "diversity": round(diversity, 3),
            "bigram_coherence": round(bigram_score, 3),
            "quality": round(quality, 3),
        }

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
