"""
Text Fidelity — AN-controlled text prediction with full workflow autonomy.

The AN controls every step of the prediction pipeline:
  1. Observe context → decide how to prepare (feed_input, absorb)
  2. Select a target response length (target_3/5/8/10)
  3. Invoke TextGen to get content candidates (<generate>)
  4. Pick content tokens to build prediction buffer
  5. Optionally re-check own output (<feed_self>)
  6. Submit when ready (<submit>)

No content tokens appear until the AN explicitly calls <generate>.
No auto-submit on buffer length — only <submit> or target-length policy.
Hard max_steps safety net exists but with reduced reward.
All reward comes from submit quality only — zero for control actions.
Buffer length visible in context tokens for WM signal.

This is a contained test for developing generalizable control token
capabilities. The target-length mechanism applies to any future task
where the AN must decide output size before responding.

Data conditions:
  - WM-known: article absorbed into WM → tests retrieval
  - WM-unknown: article never seen → tests generalization
"""

import random
import re

import torch
from .base import Environment


# ── Control tokens ──
CTRL_SUBMIT = "<submit>"
CTRL_ABSORB = "<absorb>"
CTRL_FEED_INPUT = "<feed_input>"
CTRL_FEED_SELF = "<feed_self>"
CTRL_GENERATE = "<generate>"
CTRL_TARGET_3 = "<target_3>"
CTRL_TARGET_5 = "<target_5>"
CTRL_TARGET_8 = "<target_8>"
CTRL_TARGET_10 = "<target_10>"

ALL_CONTROL_TOKENS = [
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_FEED_INPUT, CTRL_FEED_SELF,
    CTRL_GENERATE, CTRL_TARGET_3, CTRL_TARGET_5, CTRL_TARGET_8, CTRL_TARGET_10,
]

TARGET_MAP = {
    CTRL_TARGET_3: 3,
    CTRL_TARGET_5: 5,
    CTRL_TARGET_8: 8,
    CTRL_TARGET_10: 10,
}

MAX_STEPS = 30  # hard safety net
MIN_TOKENS_TO_SUBMIT = 1
STEP_PENALTY = -0.02  # cost per step — incentivizes efficient workflow
FORCED_SUBMIT_REWARD = -0.3  # negative reward for hitting safety net

STOPWORDS = frozenset({
    "the", "a", "an", "is", "in", "on", "of", "to", "and", "or", "it",
    "he", "she", "we", "by", "at", "as", "be", "do", "if", "so", "no",
    "up", "my", ".", "was", "are", "has", "had", "for", "with", "that",
    "this", "from", "not", "but", "its", "can", "all", "been", "have",
    "were", "than", "also", "into", "such", "which", "when", "more",
    "most", "some", "other", "may", "used", "one", "two", "first",
})


class TextFidelityEnv(Environment):
    """
    AN-controlled text continuation with full workflow autonomy.

    The AN decides: when to read context, when to invoke TextGen,
    what target length to set, which tokens to write, and when to submit.
    Content tokens only appear after <generate> is called.

    Requires WM and TextGen via set_tools().
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 12  # approximate, varies per step

    def __init__(self, articles_known: list[list[str]] = None,
                 articles_unknown: list[list[str]] = None,
                 context_len: int = 10, predict_len: int = 5,
                 max_steps: int = MAX_STEPS,
                 max_content_options: int = 8,
                 show_targets: bool = True,
                 show_absorb: bool = True,
                 auto_generate: bool = False):
        self.articles_known = articles_known or []
        self.articles_unknown = articles_unknown or []
        self.all_articles = self.articles_known + self.articles_unknown
        self.context_len = context_len
        self.predict_len = predict_len
        self.max_steps = max_steps
        self.max_content_options = max_content_options
        self.show_targets = show_targets
        self.show_absorb = show_absorb
        self.auto_generate = auto_generate  # auto-populate content each step

        self._wm = None
        self._textgen = None

        # Episode state
        self.context_tokens: list[str] = []
        self.ground_truth: list[str] = []
        self.output_buffer: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.step_count: int = 0

        # AN-controlled state
        self.absorbed: bool = False
        self.generated: bool = False     # has AN called <generate> this cycle?
        self.target_len: int = 0         # 0 = no target set yet
        self.is_known: bool = False
        self._content_candidates: list[str] = []  # populated by <generate>

        # Tracking
        self.episode_actions: list[str] = []

    def set_tools(self, wm, textgen, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an
        if self._wm:
            for ct in ALL_CONTROL_TOKENS:
                if ct not in self._wm.vocab:
                    self._wm.observe_sequence([ct])

    def _get_absorb_weight(self) -> float:
        """Use AN confidence as absorption weight when available."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            return max(0.1, self._an.last_confidence.item())
        return 1.0

    def reset(self) -> torch.Tensor:
        self.output_buffer = []
        self.step_count = 0
        self.absorbed = False
        self.generated = False
        self.target_len = 0
        self._content_candidates = []
        self.episode_actions = []

        if not self.all_articles:
            self.context_tokens = ["no", "data"]
            self.ground_truth = ["available"]
            self._refresh_options()
            return self._get_obs()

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

        self._refresh_options()
        return self._get_obs()

    def _refresh_options(self):
        """Build variable-width options based on current AN state."""
        options = []

        # ── Auto-generate mode: always populate content candidates ──
        if self.auto_generate and not self._content_candidates:
            self._populate_candidates()
            self.generated = True

        # ── Content tokens: only available after <generate> ──
        if self.generated and self._content_candidates:
            exclude = set(self.output_buffer[-3:]) | set(ALL_CONTROL_TOKENS)
            for t in self._content_candidates:
                if t not in exclude:
                    options.append(t)
                if len(options) >= self.max_content_options:
                    break
            # Pad with fallback if needed
            if len(options) < 4:
                fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                            "for", "it", "with", "on", "was", "are", "be"]
                for t in fallback:
                    if t not in options and t not in exclude:
                        options.append(t)
                    if len(options) >= 6:
                        break

        # ── Control tokens (context-dependent availability) ──

        # <generate> — invoke TextGen to get content candidates
        # Not shown in auto_generate mode; cooldown prevents spam in manual mode
        if not self.auto_generate and not self.generated:
            options.append(CTRL_GENERATE)

        # <submit> — only after at least 1 content token written
        if len(self.output_buffer) >= MIN_TOKENS_TO_SUBMIT:
            options.append(CTRL_SUBMIT)

        # <absorb> — deeper WM encoding, once per episode
        if self.show_absorb and not self.absorbed:
            options.append(CTRL_ABSORB)

        # <feed_input> — re-observe context through WM
        options.append(CTRL_FEED_INPUT)

        # <feed_self> — re-observe own output, needs buffer content
        if len(self.output_buffer) >= 2:
            options.append(CTRL_FEED_SELF)

        # <target_N> — set auto-submit policy, available until one is chosen
        if self.show_targets and self.target_len == 0:
            for tgt in [CTRL_TARGET_3, CTRL_TARGET_5, CTRL_TARGET_8, CTRL_TARGET_10]:
                options.append(tgt)

        self.options = options

        # ── Correct index: ground truth token if present, else best control ──
        best_idx, best_score = 0, -1.0
        next_gt_idx = len(self.output_buffer)
        next_gt_token = (self.ground_truth[next_gt_idx]
                         if next_gt_idx < len(self.ground_truth) else None)

        for i, opt in enumerate(self.options):
            if opt == next_gt_token:
                best_idx = i
                best_score = 999.0
                break
            if opt in ALL_CONTROL_TOKENS:
                # Prefer submit when buffer matches predict_len
                if (opt == CTRL_SUBMIT
                        and len(self.output_buffer) >= self.predict_len):
                    score = 0.8
                elif opt == CTRL_GENERATE and not self.generated:
                    score = 0.6  # should generate before writing
                else:
                    score = 0.0
            else:
                score = self._token_relevance(opt)
            if score > best_score:
                best_score = score
                best_idx = i
        self.correct_idx = best_idx

    def _populate_candidates(self):
        """Call TextGen + WM to populate content candidates."""
        candidates = []
        recent = (self.output_buffer[-3:]
                  if self.output_buffer
                  else self.context_tokens[-3:])
        exclude = set(self.output_buffer[-3:]) | set(ALL_CONTROL_TOKENS)

        # TextGen candidates
        if self._textgen and hasattr(self._textgen, 'generate') and self._textgen._trained:
            try:
                prompt = list(self.context_tokens[-5:])
                if self.output_buffer:
                    prompt = self.output_buffer[-5:]
                gen = self._textgen.generate(
                    prompt, max_tokens=12, temperature=0.8, top_k=30)
                new = gen[len(prompt):]
                for t in new:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                            and t not in exclude):
                        candidates.append(t)
                    if len(candidates) >= 10:
                        break
            except Exception:
                pass

        # WM pivot candidates
        wm_context = self._build_wm_context()
        if self._wm and len(candidates) < 10:
            try:
                pivots = self._wm.find_pivot_candidates(wm_context[-5:], k=20)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in exclude and len(token) > 1
                            and token not in ALL_CONTROL_TOKENS):
                        candidates.append(token)
                    if len(candidates) >= 10:
                        break
            except Exception:
                pass

        self._content_candidates = candidates

    def _build_wm_context(self) -> list[str]:
        """Build context tokens including buffer length indicator."""
        parts = self.context_tokens[-6:]
        parts.append("→")
        if self.output_buffer:
            parts.append(f"buf:{len(self.output_buffer)}")
            parts.extend(self.output_buffer[-4:])
        else:
            parts.append("buf:0")
        if self.target_len > 0:
            parts.append(f"tgt:{self.target_len}")
        return parts

    def _token_relevance(self, token: str) -> float:
        if not self._wm:
            return 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        score = 0.0
        for ct in self.context_tokens[-8:]:
            cid = self._wm.vocab.get(ct)
            if cid is not None:
                score += self._wm._get_raw_edge_weight(cid, tid)
        return score

    def get_problem_tokens(self) -> list[str]:
        return self._build_wm_context()

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self._build_wm_context()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "step": self.step_count,
                "chosen": chosen, "num_options": len(self.options),
                "is_known": self.is_known, "target_len": self.target_len,
                "buffer_len": len(self.output_buffer),
                "generated": self.generated}

        self.step_count += 1
        self.episode_actions.append(chosen)
        reward = STEP_PENALTY  # per-step cost incentivizes efficiency
        done = False

        # ── Control token handlers ──

        if chosen == CTRL_GENERATE:
            self._populate_candidates()
            self.generated = True
            info["action"] = "generate"
            info["n_candidates"] = len(self._content_candidates)
            self._refresh_options()

        elif chosen == CTRL_SUBMIT:
            reward = self._do_submit(info)
            done = True

        elif chosen == CTRL_ABSORB:
            if self._wm and self.context_tokens:
                w = self._get_absorb_weight()
                self._wm.observe_sequence(self.context_tokens,
                                          weight_multiplier=w)
            self.absorbed = True
            info["action"] = "absorb"
            self._refresh_options()

        elif chosen == CTRL_FEED_INPUT:
            if self._wm:
                self._wm.observe_tokens(self.context_tokens, read_only=True)
            info["action"] = "feed_input"
            self._refresh_options()

        elif chosen == CTRL_FEED_SELF:
            if self._wm and self.output_buffer:
                self._wm.observe_tokens(self.output_buffer, read_only=True)
            info["action"] = "feed_self"
            self._refresh_options()

        elif chosen in TARGET_MAP:
            self.target_len = TARGET_MAP[chosen]
            info["action"] = "set_target"
            info["target_set"] = self.target_len
            self._refresh_options()

        else:
            # ── Content token ──
            self.output_buffer.append(chosen)
            info["action"] = "write"
            reward = 0.0  # writing is productive — no step penalty

            gt_idx = len(self.output_buffer) - 1
            token_match = (gt_idx < len(self.ground_truth)
                          and chosen == self.ground_truth[gt_idx])
            info["token_match"] = token_match
            if token_match:
                reward = 0.05  # immediate reward for correct token

            # Check target-length auto-submit policy
            if self.target_len > 0 and len(self.output_buffer) >= self.target_len:
                reward = self._do_submit(info)
                info["action"] = "target_submit"
                done = True
            else:
                if self.auto_generate:
                    # Auto mode: re-populate candidates for next step
                    self._content_candidates = []
                    self._refresh_options()
                else:
                    # Manual mode: candidates persist — AN can write multiple
                    # tokens from one generate call. Exclusion of recent tokens
                    # naturally thins the candidate list. AN re-generates when
                    # candidates run out or wants fresh options.
                    self._refresh_options()

        # ── Hard safety net ──
        if not done and self.step_count >= self.max_steps:
            self._do_submit(info)  # populate info metrics
            info["action"] = "forced_submit"
            reward = FORCED_SUBMIT_REWARD  # negative — must learn to submit
            done = True

        if done:
            info["episode_actions"] = list(self.episode_actions)
            info["context_len"] = len(self.context_tokens)
            info["predict_len"] = self.predict_len

        return self._get_obs(), reward, done, info

    def _do_submit(self, info: dict) -> float:
        """Score prediction buffer against ground truth."""
        predicted = self.output_buffer
        truth = self.ground_truth

        info["output"] = " ".join(predicted)
        info["ground_truth"] = " ".join(truth)
        info["action"] = info.get("action", "submit")
        info["buffer_len"] = len(predicted)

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

        # Content word match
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

        # Length penalty: too short or too long relative to ground truth
        len_ratio = len(predicted) / max(len(truth), 1)
        if len_ratio < 0.5:
            reward = 0.0  # hard cutoff: submitting <50% of expected = no reward
        elif len_ratio < 0.8:
            reward *= len_ratio  # linear scaling: write more = get more
        elif len_ratio > 1.5:
            reward *= 1.0 / len_ratio  # diminishing for over-predicting

        return reward

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
