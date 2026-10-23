"""
Text Fidelity — AN learns retrieval policies for faithful text generation.

The AN controls the full pipeline using universal control tokens:
  1. See target text in context buffer
  2. `retrieve` — pull WM neighbors into working buffer (build context/style)
  3. `retrieve` again — multi-hop to enrich context
  4. `generate` — call TextGen with working buffer as prompt
  5. `review` — check confidence on output quality
  6. `generate` again if needed (re-generate with richer buffer)
  7. `submit` — output buffer scored against ground truth

The AN's job is learning the RETRIEVAL POLICY — which WM context to
assemble so TextGen produces text matching the target style and content.
No content tokens in the option space. Pure control workflow.

Data conditions:
  - WM-known: article absorbed into WM -> tests retrieval
  - WM-unknown: article never seen -> tests generalization
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

STOPWORDS = frozenset({
    "the", "a", "an", "is", "in", "on", "of", "to", "and", "or", "it",
    "he", "she", "we", "by", "at", "as", "be", "do", "if", "so", "no",
    "up", "my", ".", "was", "are", "has", "had", "for", "with", "that",
    "this", "from", "not", "but", "its", "can", "all", "been", "have",
    "were", "than", "also", "into", "such", "which", "when", "more",
    "most", "some", "other", "may", "used", "one", "two", "first",
})

STEP_PENALTY = -0.02
FORCED_SUBMIT_REWARD = -0.3


class TextFidelityEnv(ControlEnv):
    """
    AN-controlled text continuation via retrieval policy.

    The AN assembles WM context through retrieve, calls TextGen via
    generate, reviews output, and submits. All options are control
    tokens — content is produced by TextGen, not selected by the AN.

    Requires WM and TextGen via set_tools().
    """

    def __init__(self, articles_known: list[list[str]] = None,
                 articles_unknown: list[list[str]] = None,
                 context_len: int = 10, predict_len: int = 5,
                 max_steps: int = 30):
        super().__init__(max_steps=max_steps)
        self.articles_known = articles_known or []
        self.articles_unknown = articles_unknown or []
        self.all_articles = self.articles_known + self.articles_unknown
        self.context_len = context_len
        self.predict_len = predict_len

        # Episode state
        self.ground_truth: list[str] = []
        self.is_known: bool = False
        self.n_retrieves: int = 0
        self.n_generates: int = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.ground_truth = []
        self.is_known = False
        self.n_retrieves = 0
        self.n_generates = 0

        if not self.all_articles:
            self.context_tokens = ["no", "data"]
            self.ground_truth = ["available"]
            return

        # Pick article and condition
        if self.articles_known and self.articles_unknown:
            if random.random() < 0.5 and self.articles_known:
                article = random.choice(self.articles_known)
                self.is_known = True
            else:
                article = random.choice(self.articles_unknown)
                self.is_known = False
        elif self.articles_known:
            article = random.choice(self.articles_known)
            self.is_known = True
        else:
            article = random.choice(self.articles_unknown)
            self.is_known = False

        # Extract context + ground truth window
        min_len = self.context_len + self.predict_len
        if len(article) < min_len:
            self.context_tokens = article[:self.context_len]
            self.ground_truth = article[self.context_len:]
        else:
            max_start = len(article) - min_len
            start = random.randint(0, max_start)
            self.context_tokens = article[start:start + self.context_len]
            self.ground_truth = article[start + self.context_len:
                                        start + self.context_len + self.predict_len]

    def _is_control_available(self, token: str) -> bool:
        if token == CTRL_OPTION_STATE:
            return False
        if token == CTRL_SKIP:
            return False
        if token == CTRL_SUBMIT:
            # Need output to submit
            return len(self.output_buffer) > 0
        if token == CTRL_REVIEW:
            # Need output to review
            return len(self.output_buffer) > 0
        if token == CTRL_ABSORB:
            # Can absorb target context into WM
            return super()._is_control_available(token)
        if token == CTRL_GENERATE:
            # Need TextGen available
            return self._textgen is not None and hasattr(self._textgen, 'generate')
        return True

    def _get_correct_idx(self) -> int:
        """Guide training: retrieve first, then generate, then submit."""
        for i, opt in enumerate(self.options):
            # If no retrieves yet, retrieve first
            if self.n_retrieves == 0 and opt == CTRL_RETRIEVE:
                return i
            # If retrieved but not generated, generate
            if self.n_retrieves > 0 and self.n_generates == 0 and opt == CTRL_GENERATE:
                return i
            # If have output, submit
            if self.output_buffer and opt == CTRL_SUBMIT:
                return i
        return 0

    def _get_absorbable_content(self) -> list[str]:
        return list(self.context_tokens)

    # ── Control handlers ──

    def _do_retrieve(self, info: dict) -> float:
        """Retrieve WM neighbors of context tokens into working buffer."""
        if not self._wm:
            return 0.0

        # Seed from context; after first retrieve, mix in gathered tokens
        seed_tokens = self.context_tokens[-5:]
        if self.working_buffer:
            seed_tokens = self.working_buffer[-3:] + seed_tokens[-2:]

        from .control_env import ALL_CONTROL_TOKENS
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        # Try pivot candidates first (works well with large WM)
        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=15)
            for token, score in pivots:
                if token not in exclude and len(token) > 1 and not token.startswith("<"):
                    new_tokens.append(token)
                    exclude.add(token)
                if len(new_tokens) >= 5:
                    break
        except Exception:
            pass

        # Fallback: direct neighbor traversal (reliable even with small WM)
        if len(new_tokens) < 3:
            for seed in seed_tokens:
                seed_id = self._wm.vocab.get(seed)
                if seed_id is None:
                    continue
                neighbors = self._wm._neighbors.get(seed_id, set())
                for nb_id in list(neighbors)[:8]:
                    nb_token = self._wm.reverse_vocab.get(nb_id)
                    if (nb_token and nb_token not in exclude
                            and len(nb_token) > 1 and not nb_token.startswith("<")):
                        new_tokens.append(nb_token)
                        exclude.add(nb_token)
                    if len(new_tokens) >= 5:
                        break
                if len(new_tokens) >= 5:
                    break

        self.working_buffer.extend(new_tokens)
        self.n_retrieves += 1
        info["retrieved"] = new_tokens
        info["n_retrieves"] = self.n_retrieves
        info["buffer_size"] = len(self.working_buffer)
        return -0.1

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with working buffer + context as prompt."""
        if not self._textgen or not self._textgen._trained:
            return -0.1

        # Build prompt from context + working buffer
        prompt = list(self.context_tokens[-5:])
        if self.working_buffer:
            prompt = self.working_buffer[-5:] + prompt[-2:]

        try:
            gen = self._textgen.generate(
                prompt, max_tokens=self.predict_len + len(prompt) + 3,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            # Trim to predict_len
            new_tokens = new_tokens[:self.predict_len]
            self.output_buffer = list(new_tokens)
            self.n_generates += 1
            info["generated"] = new_tokens
            info["n_generates"] = self.n_generates
            info["output_len"] = len(self.output_buffer)
            return 0.1
        except Exception:
            return -0.1

    def _on_submit(self, info: dict) -> float:
        """Score output against ground truth."""
        predicted = self.output_buffer
        truth = self.ground_truth

        info["output"] = " ".join(predicted)
        info["ground_truth"] = " ".join(truth)
        info["is_known"] = self.is_known
        info["n_retrieves"] = self.n_retrieves
        info["n_generates"] = self.n_generates

        if not predicted:
            info["exact_match"] = 0.0
            info["content_match"] = 0.0
            info["token_overlap"] = 0.0
            return 0.0

        # Exact token match
        n_compare = min(len(predicted), len(truth))
        exact = sum(1 for i in range(n_compare)
                    if predicted[i] == truth[i])
        exact_rate = exact / max(n_compare, 1)

        # Content word match (skip stopwords)
        content_exact, content_total = 0, 0
        for i in range(n_compare):
            if truth[i] not in STOPWORDS:
                content_total += 1
                if predicted[i] == truth[i]:
                    content_exact += 1
        content_rate = content_exact / max(content_total, 1)

        # Token overlap (unordered)
        truth_set = set(truth[:n_compare])
        pred_set = set(predicted[:n_compare])
        overlap = len(truth_set & pred_set) / max(len(truth_set), 1)

        info["exact_match"] = exact_rate
        info["content_match"] = content_rate
        info["token_overlap"] = overlap
        info["exact_count"] = exact
        info["n_compared"] = n_compare

        # Reward: weighted combination
        reward = exact_rate * 0.6 + content_rate * 0.3 + overlap * 0.1

        # Length penalty
        len_ratio = len(predicted) / max(len(truth), 1)
        if len_ratio < 0.5:
            reward = 0.0
        elif len_ratio < 0.8:
            reward *= len_ratio

        return reward

    def _on_absorb(self, content, weight, info):
        info["is_known"] = self.is_known
        return 0.3 if self.is_known else 0.1

    def _on_done(self, info):
        info["is_known"] = self.is_known
        info["n_retrieves"] = self.n_retrieves
        info["n_generates"] = self.n_generates
        info["buffer_size"] = len(self.working_buffer)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        # Add per-step cost to incentivize efficiency
        if not done:
            reward += STEP_PENALTY
        return obs, reward, done, info
