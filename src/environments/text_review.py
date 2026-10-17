"""
Text Review — AN learns to evaluate and refine TextGen output.

The AN generates text via TextGen, then reviews the output using its
confidence head. It decides: accept (push to target) or regenerate
(select new prompt tokens and try again).

This trains the review/edit cycle:
  1. Generate text from a topic prompt
  2. Review the output — see generated tokens as context
  3. Decide: accept, regenerate, or refine (add a token and regenerate)
  4. Reward based on quality of the ACCEPTED output

The AN learns when its generation is good enough vs when to try again.
Confidence gating becomes part of the generation pipeline.

Episode structure:
  Phase 1 — GENERATE: AN selects 3 prompt tokens, TextGen generates
  Phase 2 — REVIEW: AN sees the generated text and decides:
    - accept: push output, score it, move to next topic
    - regenerate: clear and redo prompt selection
    - refine_X: add a specific token and regenerate
  Max 2 review rounds per topic to avoid infinite loops.
"""

import random
import torch
from .base import Environment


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

PROMPT_LEN = 3
MAX_REVIEWS = 2


class TextReviewEnv(Environment):
    """
    AN learns to evaluate TextGen output and decide accept/regenerate.

    Requires WM and TextGen via set_tools().
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_rounds: int = 30):
        self.max_rounds = max_rounds
        self._wm = None
        self._textgen = None
        self._an = None  # optional: for confidence signal

        # Episode state
        self.round = 0
        self.phase = "prompt"  # "prompt" or "review"
        self.prompt_step = 0
        self.review_count = 0
        self.prompt_buffer: list[str] = []
        self.current_topic: dict = {}
        self.last_generation: list[str] = []
        self.last_quality: float = 0.0
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Scoring
        self.total_score = 0.0
        self.accepts = 0
        self.regenerates = 0
        self.topics_completed = 0

    def set_tools(self, wm, textgen, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.total_score = 0.0
        self.accepts = 0
        self.regenerates = 0
        self.topics_completed = 0
        self._new_topic()
        return self._get_obs()

    def _new_topic(self):
        self.current_topic = random.choice(TOPICS)
        self.prompt_buffer = list(self.current_topic["seed"])
        self.prompt_step = 0
        self.review_count = 0
        self.last_generation = []
        self.last_quality = 0.0
        self.phase = "prompt"
        self._setup_prompt_options()

    def _setup_prompt_options(self):
        self.context_tokens = (
            self.current_topic["context"]
            + ["prompt:"]
            + self.prompt_buffer
        )
        candidates = self._get_candidates()
        random.shuffle(candidates)
        self.options = candidates[:5]

        # Best = highest WM connectivity
        best_idx, best_score = 0, -1
        for i, opt in enumerate(self.options):
            s = self._token_quality(opt)
            if s > best_score:
                best_score = s
                best_idx = i
        self.correct_idx = best_idx

    def _setup_review_options(self):
        """Show generated text and offer accept/regenerate/refine."""
        gen_preview = self.last_generation[:12]
        # Include confidence signal as a context token when AN is available
        conf_tokens = []
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            conf = self._an.last_confidence
            if conf is not None:
                # Quantize confidence to discrete token: conf_low/med/high
                c = conf.item() if hasattr(conf, 'item') else float(conf)
                if c < 0.4:
                    conf_tokens = ["confidence:", "low"]
                elif c < 0.7:
                    conf_tokens = ["confidence:", "medium"]
                else:
                    conf_tokens = ["confidence:", "high"]
        self.context_tokens = (
            self.current_topic["context"]
            + conf_tokens
            + ["output:"]
            + gen_preview
        )

        # Review options: accept, regenerate, + 3 refine tokens
        refine_candidates = self._get_candidates()[:3]
        self.options = ["accept", "regenerate"] + refine_candidates

        # "Correct" depends on quality: accept if good, regenerate if bad
        if self.last_quality > 0.4:
            self.correct_idx = 0  # accept
        else:
            self.correct_idx = 1  # regenerate

    def _get_candidates(self) -> list[str]:
        candidates = []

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

        if len(candidates) < 5:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                        "for", "it", "with", "on", "was", "are", "be"]
            for t in fallback:
                if t not in candidates and t not in self.prompt_buffer[-3:]:
                    candidates.append(t)
                if len(candidates) >= 8:
                    break

        return candidates

    def _token_quality(self, token: str) -> float:
        if not self._wm:
            return 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        score = 0.0
        for pt in self.prompt_buffer[-5:]:
            pid = self._wm.vocab.get(pt)
            if pid is not None:
                score += self._wm._get_raw_edge_weight(pid, tid)
        return score

    def _score_generation(self, gen_tokens: list[str]) -> float:
        """Score generated text quality."""
        new_tokens = gen_tokens[len(self.prompt_buffer):]
        if not new_tokens:
            return 0.0

        wm_coverage = 0.0
        if self._wm:
            known = sum(1 for t in new_tokens if t in self._wm.vocab)
            wm_coverage = known / len(new_tokens)

        diversity = len(set(new_tokens)) / len(new_tokens)

        bigram_score = 0.0
        if self._wm and len(new_tokens) >= 2:
            hits = 0
            all_tokens = self.prompt_buffer + new_tokens
            for i in range(len(self.prompt_buffer) - 1, len(all_tokens) - 1):
                t1, t2 = all_tokens[i], all_tokens[i + 1]
                id1 = self._wm.vocab.get(t1)
                id2 = self._wm.vocab.get(t2)
                if id1 is not None and id2 is not None:
                    if self._wm._get_raw_edge_weight(id1, id2) > 0:
                        hits += 1
            bigram_score = hits / max(len(new_tokens) - 1, 1)

        return 0.4 * wm_coverage + 0.3 * diversity + 0.3 * bigram_score

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "phase": self.phase}

        if self.phase == "prompt":
            reward = self._handle_prompt(chosen, correct)
        else:
            reward = self._handle_review(chosen, correct, info)

        done = self.round >= self.max_rounds
        if done:
            info["accepts"] = self.accepts
            info["regenerates"] = self.regenerates
            info["topics_completed"] = self.topics_completed
            info["avg_score"] = self.total_score / max(self.topics_completed, 1)

        return self._get_obs(), reward, done, info

    def _handle_prompt(self, chosen: str, correct: bool) -> float:
        self.prompt_buffer.append(chosen)
        self.prompt_step += 1

        if self.prompt_step < PROMPT_LEN:
            reward = 0.3 if correct else -0.1
            self._setup_prompt_options()
            return reward

        # Generate and move to review
        if self._textgen and self._textgen._trained:
            gen = self._textgen.generate(
                self.prompt_buffer, max_tokens=12,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            self.last_generation = gen
            self.last_quality = self._score_generation(gen)
        else:
            self.last_generation = self.prompt_buffer + ["[no", "textgen]"]
            self.last_quality = 0.0

        self.phase = "review"
        self._setup_review_options()
        return 0.3 if correct else -0.1

    def _handle_review(self, chosen: str, correct: bool, info: dict) -> float:
        if chosen == "accept":
            self.accepts += 1
            self.topics_completed += 1
            # Reward proportional to quality of accepted output
            reward = self.last_quality * 4.0 - 1.0
            # Bonus for correct accept/reject decision
            if correct:
                reward += 0.5
            else:
                reward -= 0.5  # Accepted bad output
            self.total_score += max(reward, 0)
            info["accepted_quality"] = round(self.last_quality, 3)
            info["generated"] = " ".join(self.last_generation)
            self._new_topic()
            return reward

        elif chosen == "regenerate":
            self.regenerates += 1
            self.review_count += 1
            if self.review_count >= MAX_REVIEWS:
                # Force accept after max reviews
                self.topics_completed += 1
                reward = self.last_quality * 3.0 - 1.0
                self.total_score += max(reward, 0)
                info["forced_accept"] = True
                self._new_topic()
                return reward
            else:
                # Reset prompt for another attempt
                reward = 0.2 if correct else -0.3
                self.prompt_buffer = list(self.current_topic["seed"])
                self.prompt_step = 0
                self.phase = "prompt"
                self._setup_prompt_options()
                return reward

        else:
            # Refine: add the chosen token to prompt and regenerate
            self.review_count += 1
            self.prompt_buffer.append(chosen)
            if self._textgen and self._textgen._trained:
                gen = self._textgen.generate(
                    self.prompt_buffer, max_tokens=12,
                    temperature=0.8, top_k=30, repetition_penalty=1.3)
                self.last_generation = gen
                new_quality = self._score_generation(gen)
                # Reward if refinement improved quality
                improvement = new_quality - self.last_quality
                self.last_quality = new_quality
                reward = improvement * 3.0
            else:
                reward = 0.0

            if self.review_count >= MAX_REVIEWS:
                self.topics_completed += 1
                self.total_score += max(self.last_quality * 3.0 - 1.0, 0)
                self._new_topic()
            else:
                self._setup_review_options()
            return reward

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
