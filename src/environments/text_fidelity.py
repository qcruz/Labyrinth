"""
Text Fidelity — AN learns the generate-and-submit workflow.

Difficulty levels:
  D1: Any successful generate call = round complete. Teaches that generate works.
  D2: Generate → submit. Scored by token overlap with ground truth.
  D3: Retrieve → generate → submit (must retrieve first).
  D4: Llama comparison — same prompt to model and Llama, reward = word overlap.
  D5: Stricter Llama match — higher overlap threshold, longer responses.
  D6-D8: NL prompting + longer context/prediction windows + stricter scoring.
  D9-D10: Longest predictions + strictest positional match requirements.

Multi-round: each episode has max_rounds questions. Each round is a fresh
context/prompt. The AN uses control tokens to retrieve, generate, and submit.

Requires WM and TextGen via set_tools(). D4+ requires live ollama.
"""

import json
import random
import urllib.request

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

LLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3.1"

STEP_PENALTY = -0.02


def _call_llama(prompt: str, max_tokens: int = 60) -> str:
    """Call local ollama. Returns empty string on failure."""
    try:
        data = json.dumps({
            "model": LLAMA_MODEL, "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.7},
        }).encode()
        req = urllib.request.Request(
            LLAMA_URL, data=data,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read())["response"].strip()
    except Exception:
        return ""


class TextFidelityEnv(ControlEnv):
    """
    AN-controlled text generation via retrieval + TextGen pipeline.

    Multi-round: each round presents a fresh prompt. The AN retrieves
    context, generates text, and submits. Scoring depends on difficulty.
    """

    def __init__(self, difficulty: int = 1,
                 articles_known: list[list[str]] = None,
                 articles_unknown: list[list[str]] = None,
                 context_len: int = 10, predict_len: int = 5,
                 max_rounds: int = 20, max_steps: int = 120):
        super().__init__(max_steps=max_steps, max_steps_per_round=6)
        self.difficulty = difficulty
        self._nl_mode = difficulty >= 6

        # Scale context and prediction length with difficulty
        if difficulty >= 9:
            context_len = max(context_len, 20)
            predict_len = max(predict_len, 12)
        elif difficulty >= 6:
            context_len = max(context_len, 15)
            predict_len = max(predict_len, 8)

        self.articles_known = articles_known or []
        self.articles_unknown = articles_unknown or []
        self.all_articles = self.articles_known + self.articles_unknown
        self.context_len = context_len
        self.predict_len = predict_len
        self.max_rounds = max_rounds

        # Episode state
        self.ground_truth: list[str] = []
        self.is_known: bool = False
        self.n_retrieves: int = 0
        self.n_generates: int = 0
        self.round_num: int = 0
        self.correct_count: int = 0
        self.total_count: int = 0
        self._llama_response: str = ""
        self._llama_available: bool | None = None

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _check_llama(self) -> bool:
        if self._llama_available is not None:
            return self._llama_available
        try:
            req = urllib.request.Request(
                "http://localhost:11434/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=3):
                self._llama_available = True
        except Exception:
            self._llama_available = False
        return self._llama_available

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        self.ground_truth = []
        self.is_known = False
        self.n_retrieves = 0
        self.n_generates = 0
        self._llama_response = ""

        if not self.all_articles:
            self.context_tokens = ["no", "data"]
            self.ground_truth = ["available"]
            return

        # Pick article and condition
        if self.articles_known and self.articles_unknown:
            if random.random() < 0.5:
                article = random.choice(self.articles_known)
                self.is_known = True
            else:
                article = random.choice(self.articles_unknown)
        elif self.articles_known:
            article = random.choice(self.articles_known)
            self.is_known = True
        else:
            article = random.choice(self.articles_unknown)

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

        # D4-D5: get Llama response for comparison
        if 4 <= self.difficulty <= 5 and self._check_llama():
            prompt = " ".join(self.context_tokens)
            self._llama_response = _call_llama(
                f"Continue this text with {self.predict_len} words: {prompt}",
                max_tokens=self.predict_len * 3)

        # D6+: NL wrapping on context
        if self._nl_mode:
            self.context_tokens = (["continue", "this", "text"] +
                                   list(self.context_tokens))

    def _get_content_options(self) -> tuple[list[str], int]:
        """Not used — this env uses generate→submit, not MC selection."""
        return [], 0

    def _get_correct_idx(self) -> int:
        """Guide training toward the workflow needed at current difficulty.

        D1: generate only (round completes on generate).
        D2: generate → submit.
        D3+: retrieve → generate → submit.
        """
        for i, opt in enumerate(self.options):
            if self.difficulty >= 3 and self.n_retrieves == 0 and opt == CTRL_RETRIEVE:
                return i
            if self.n_generates == 0 and opt == CTRL_GENERATE:
                return i
            # D2+: submit after generating
            if self.difficulty >= 2 and self.output_buffer and opt == CTRL_SUBMIT:
                return i
        return 0

    def _get_absorbable_content(self) -> list[str]:
        return list(self.context_tokens)

    # ── Control handlers ──

    def _do_retrieve(self, info: dict) -> float:
        """Retrieve WM neighbors of context tokens into working buffer."""
        if not self._wm:
            return 0.0

        seed_tokens = self.context_tokens[-5:]
        if self.working_buffer:
            seed_tokens = self.working_buffer[-3:] + seed_tokens[-2:]

        from .control_env import ALL_CONTROL_TOKENS
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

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
        return 0.0

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with working buffer + context as prompt.

        D1: generate itself is the goal — any successful generation
        completes the round with full reward. Teaches that generate
        does something useful on this env.
        D2+: generate fills output_buffer for later submit scoring.
        """
        if not self._textgen or not self._textgen._trained:
            return -0.1

        prompt = list(self.context_tokens[-5:])
        if self.working_buffer:
            prompt = self.working_buffer[-5:] + prompt[-2:]

        try:
            gen = self._textgen.generate(
                prompt, max_tokens=self.predict_len + len(prompt) + 3,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            new_tokens = new_tokens[:self.predict_len]
            self.output_buffer = list(new_tokens)
            self.n_generates += 1
            info["generated"] = new_tokens
            info["n_generates"] = self.n_generates
        except Exception:
            return -0.1

        # D1: generate = round complete. Any output = success.
        if self.difficulty <= 1 and self.output_buffer:
            info["correct"] = True
            info["content_selected"] = " ".join(self.output_buffer)
            self.correct_count += 1
            self.total_count += 1
            self.round_num += 1
            # Reset round counters (normally done in _do_submit)
            self._steps_this_round = 0
            self._controls_before_submit = 0
            self._per_control_cost = {}
            if self.round_num < self.max_rounds:
                self._new_question()
                info["new_question"] = True
            else:
                self.submitted = True
            return 1.0

        return 0.1

    def _do_submit(self, info: dict) -> float:
        """Submit generated text for scoring.

        TextFidelity doesn't use optionState/MC selection. Submit scores
        the output_buffer filled by generate. No bare-submit penalty —
        empty output is penalized by _score_response instead.
        """
        predicted = self.output_buffer
        truth = self.ground_truth

        info["output"] = " ".join(predicted)
        info["ground_truth"] = " ".join(truth)
        info["is_known"] = self.is_known
        if predicted:
            info["content_selected"] = " ".join(predicted)

        reward = self._score_response(predicted, truth, info)

        self.total_count += 1
        if info.get("correct"):
            self.correct_count += 1

        self.round_num += 1
        # Reset round counters
        self._steps_this_round = 0
        self._controls_before_submit = 0
        self._per_control_cost = {}
        if self.round_num < self.max_rounds:
            self._new_question()
            info["new_question"] = True
        else:
            self.submitted = True

        return reward

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Score the submitted text. Called by base ControlEnv on submit."""
        predicted = self.output_buffer
        truth = self.ground_truth

        info["output"] = " ".join(predicted)
        info["ground_truth"] = " ".join(truth)
        info["is_known"] = self.is_known

        reward = self._score_response(predicted, truth, info)

        self.total_count += 1
        if info.get("correct"):
            self.correct_count += 1

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _score_response(self, predicted: list[str], truth: list[str],
                        info: dict) -> float:
        """Score based on difficulty level."""
        # D1: any non-empty submit = success
        if self.difficulty <= 1:
            if predicted:
                info["correct"] = True
                return 1.0
            info["correct"] = False
            return -0.5

        # D2: generate→submit workflow. Non-empty output = correct (workflow learned).
        # Text quality gives bonus but isn't required.
        if self.difficulty == 2:
            if not predicted:
                info["correct"] = False
                info["token_overlap"] = 0.0
                return -0.5

            # Workflow correct — generated and submitted
            info["correct"] = True

            # Text quality bonus
            n_compare = min(len(predicted), len(truth))
            truth_set = set(truth[:n_compare]) - STOPWORDS
            pred_set = set(predicted[:n_compare]) - STOPWORDS
            overlap = len(truth_set & pred_set) / max(len(truth_set), 1)
            info["token_overlap"] = overlap

            return 0.5 + overlap * 0.5  # 0.5 base + up to 0.5 bonus

        # D3-D5: text continuation scoring — quality matters
        if self.difficulty <= 5:
            if not predicted:
                info["correct"] = False
                info["token_overlap"] = 0.0
                return -0.5

            n_compare = min(len(predicted), len(truth))
            # Exact positional match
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
            truth_set = set(truth[:n_compare]) - STOPWORDS
            pred_set = set(predicted[:n_compare]) - STOPWORDS
            overlap = len(truth_set & pred_set) / max(len(truth_set), 1)

            info["exact_match"] = exact_rate
            info["content_match"] = content_rate
            info["token_overlap"] = overlap

            reward = exact_rate * 0.6 + content_rate * 0.3 + overlap * 0.1
            info["correct"] = reward > 0.15
            return reward * 2.0 - 0.5  # scale to [-0.5, 1.5]

        # D4-D5: Llama comparison — word overlap
        if self.difficulty <= 5:
            if not predicted:
                info["correct"] = False
                return -0.5

            pred_words = set(w.lower() for w in predicted if w not in STOPWORDS)
            if self._llama_response:
                llama_words = set(
                    w.lower().strip(".,!?;:")
                    for w in self._llama_response.split()
                    if w.lower().strip(".,!?;:") not in STOPWORDS)
            else:
                llama_words = set(w.lower() for w in truth if w not in STOPWORDS)

            if not llama_words:
                info["correct"] = bool(predicted)
                return 0.5 if predicted else -0.5

            overlap = len(pred_words & llama_words)
            overlap_rate = overlap / max(len(llama_words), 1)
            info["llama_overlap"] = overlap_rate
            info["llama_words_matched"] = overlap
            if self.difficulty == 4:
                info["correct"] = overlap >= 1
                return overlap_rate * 2.0 - 0.3
            else:
                info["correct"] = overlap >= 3
                return overlap_rate * 2.5 - 0.5

        # D6-D10: Strict text continuation — positional + content match
        if not predicted:
            info["correct"] = False
            info["token_overlap"] = 0.0
            return -0.5

        n_compare = min(len(predicted), len(truth))
        # Exact positional match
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
        truth_set = set(truth[:n_compare]) - STOPWORDS
        pred_set = set(predicted[:n_compare]) - STOPWORDS
        overlap = len(truth_set & pred_set) / max(len(truth_set), 1)

        info["exact_match"] = exact_rate
        info["content_match"] = content_rate
        info["token_overlap"] = overlap

        # Stricter thresholds for higher difficulties
        if self.difficulty >= 9:
            # D9-D10: need significant exact match
            reward = exact_rate * 0.7 + content_rate * 0.2 + overlap * 0.1
            info["correct"] = exact_rate > 0.25
            return reward * 3.0 - 1.0  # scale to [-1.0, 2.0]
        else:
            # D6-D8: moderate strictness
            reward = exact_rate * 0.5 + content_rate * 0.3 + overlap * 0.2
            info["correct"] = reward > 0.2
            return reward * 2.5 - 0.5  # scale to [-0.5, 2.0]

    def _on_absorb(self, content, weight, info):
        info["is_known"] = self.is_known
        return 0.3 if self.is_known else 0.1

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["is_known"] = self.is_known

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += STEP_PENALTY
        return obs, reward, done, info
