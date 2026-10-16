"""
Math Generation — AN produces math answers token-by-token via TextGen.

Uses the TextFidelity pattern: AN calls <generate> to get candidate tokens,
writes answer tokens to buffer, submits when ready. Scored on exact match
against the correct numerical answer.

Covers: arithmetic, two-step, solve-for-x, percentages, fractions,
quadratics, systems of equations, expression simplification.

Episode structure:
  1. Math problem presented as context tokens
  2. AN calls <generate> to get candidate answer tokens
  3. AN writes tokens to build answer (e.g., "x", "=", "4")
  4. AN calls <submit> — scored on exact match of answer value

Requires WM and TextGen via set_tools().
"""

import random
import torch
from .base import Environment


CTRL_SUBMIT = "<submit>"
CTRL_GENERATE = "<generate>"

STEP_PENALTY = -0.02
FORCED_SUBMIT_REWARD = -0.3
MAX_STEPS = 15


def _generate_problems(rng) -> list[tuple[list[str], list[str]]]:
    """Generate (context_tokens, answer_tokens) pairs."""
    problems = []

    # Basic arithmetic
    for _ in range(40):
        a = rng.randint(0, 50)
        b = rng.randint(0, 50)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        else:
            b = rng.randint(0, 12)
            r = a * b
        problems.append(
            ([str(a), op, str(b), "=", "?"], [str(r)])
        )

    # Two-step
    for _ in range(30):
        a = rng.randint(1, 20)
        b = rng.randint(1, 15)
        c = rng.randint(1, 10)
        op1 = rng.choice(["+", "-", "*"])
        op2 = rng.choice(["+", "-"])
        if op1 == "+":
            mid = a + b
        elif op1 == "-":
            mid = a - b
        else:
            mid = a * b
        r = mid + c if op2 == "+" else mid - c
        problems.append(
            ([str(a), op1, str(b), op2, str(c), "=", "?"], [str(r)])
        )

    # Solve for x (addition/subtraction)
    for _ in range(30):
        x = rng.randint(1, 30)
        b = rng.randint(1, 20)
        op = rng.choice(["+", "-"])
        r = x + b if op == "+" else x - b
        problems.append(
            (["x", op, str(b), "=", str(r), "solve", "x"], ["x", "=", str(x)])
        )

    # Solve for x (multiplication)
    for _ in range(20):
        x = rng.randint(1, 15)
        b = rng.randint(2, 10)
        r = x * b
        problems.append(
            ([str(b), "*", "x", "=", str(r), "solve", "x"], ["x", "=", str(x)])
        )

    # Percentages
    for _ in range(20):
        whole = rng.choice([10, 20, 25, 40, 50, 80, 100, 200])
        pct = rng.choice([10, 20, 25, 50, 75])
        answer = whole * pct // 100
        problems.append(
            ([str(pct), "percent", "of", str(whole), "=", "?"], [str(answer)])
        )

    # Fractions
    for _ in range(20):
        num = rng.randint(1, 5)
        den = rng.choice([2, 3, 4, 5])
        whole = den * rng.randint(2, 10)
        answer = whole * num // den
        problems.append(
            ([str(num), "/", str(den), "of", str(whole), "=", "?"], [str(answer)])
        )

    # Systems of equations
    for _ in range(20):
        x = rng.randint(1, 15)
        y = rng.randint(1, 15)
        s = x + y
        d = x - y
        problems.append(
            (["x", "+", "y", "=", str(s), "x", "-", "y", "=", str(d), "solve"],
             ["x", "=", str(x), "y", "=", str(y)])
        )

    # Expression simplification: ax + bx = ?x
    for _ in range(20):
        a = rng.randint(1, 10)
        b = rng.randint(1, 10)
        r = a + b
        problems.append(
            ([str(a), "x", "+", str(b), "x", "=", "?"], [str(r), "x"])
        )

    return problems


class MathGenEnv(Environment):
    """
    Math answer generation — AN builds answers token-by-token.

    Uses TextFidelity-style workflow: generate → write → submit.
    Scored on exact match of answer tokens.

    Requires WM and TextGen via set_tools().
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 10  # approximate, varies per step

    def __init__(self, max_steps: int = MAX_STEPS,
                 max_content_options: int = 8,
                 auto_generate: bool = False):
        self.max_steps = max_steps
        self.max_content_options = max_content_options
        self.auto_generate = auto_generate

        self._wm = None
        self._textgen = None

        # Episode state
        self.context_tokens: list[str] = []
        self.answer_tokens: list[str] = []
        self.output_buffer: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.step_count: int = 0
        self.generated: bool = False
        self._content_candidates: list[str] = []
        self._problems: list[tuple[list[str], list[str]]] = []

    def set_tools(self, wm, textgen):
        self._wm = wm
        self._textgen = textgen
        if self._wm:
            for ct in [CTRL_SUBMIT, CTRL_GENERATE]:
                if ct not in self._wm.vocab:
                    self._wm.observe_sequence([ct])

    def reset(self) -> torch.Tensor:
        self.output_buffer = []
        self.step_count = 0
        self.generated = False
        self._content_candidates = []

        if not self._problems:
            self._problems = _generate_problems(random.Random())

        ctx, answer = random.choice(self._problems)
        self.context_tokens = list(ctx)
        self.answer_tokens = list(answer)

        self._refresh_options()
        return torch.zeros(self.OBS_SIZE)

    def _refresh_options(self):
        options = []

        # Auto-generate: always populate candidates
        if self.auto_generate and not self._content_candidates:
            self._populate_candidates()
            self.generated = True

        # Content tokens after generate
        if self.generated and self._content_candidates:
            exclude = set(self.output_buffer[-3:]) | {CTRL_SUBMIT, CTRL_GENERATE}
            for t in self._content_candidates:
                if t not in exclude:
                    options.append(t)
                if len(options) >= self.max_content_options:
                    break

            # Ensure numeric tokens are available
            if not any(t.lstrip("-").isdigit() for t in options):
                for t in self._content_candidates:
                    if t.lstrip("-").isdigit() and t not in options:
                        options.append(t)
                        break

        # Generate control (with cooldown)
        if not self.auto_generate and not self.generated:
            options.append(CTRL_GENERATE)

        # Submit after at least 1 token
        if len(self.output_buffer) >= 1:
            options.append(CTRL_SUBMIT)

        # Math-specific tokens always available as fallback
        math_tokens = ["=", "x", "y", "+", "-", "*", "/"]
        for t in math_tokens:
            if t not in options and len(options) < self.max_content_options + 4:
                options.append(t)

        self.options = options

        # Correct index: next answer token if present
        best_idx, best_score = 0, -1.0
        next_idx = len(self.output_buffer)
        next_answer = (self.answer_tokens[next_idx]
                       if next_idx < len(self.answer_tokens) else None)

        for i, opt in enumerate(self.options):
            if opt == next_answer:
                best_idx = i
                best_score = 999.0
                break
            if opt == CTRL_SUBMIT and len(self.output_buffer) >= len(self.answer_tokens):
                score = 0.8
            elif opt == CTRL_GENERATE and not self.generated:
                score = 0.6
            elif opt.lstrip("-").isdigit():
                score = 0.1  # prefer numbers over symbols
            else:
                score = 0.0
            if score > best_score:
                best_score = score
                best_idx = i

        self.correct_idx = best_idx

    def _populate_candidates(self):
        """Get candidate tokens from TextGen + WM + math constants."""
        candidates = []
        exclude = set(self.output_buffer[-3:]) | {CTRL_SUBMIT, CTRL_GENERATE}

        # TextGen candidates
        if self._textgen and hasattr(self._textgen, 'generate') and self._textgen._trained:
            try:
                prompt = list(self.context_tokens[-5:])
                if self.output_buffer:
                    prompt = list(self.context_tokens[-3:]) + self.output_buffer[-3:]
                gen = self._textgen.generate(
                    prompt, max_tokens=10, temperature=0.8, top_k=30)
                new = gen[len(prompt):]
                for t in new:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>")
                            and t not in exclude):
                        candidates.append(t)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # WM pivot candidates
        if self._wm and len(candidates) < 8:
            try:
                pivots = self._wm.find_pivot_candidates(self.context_tokens[-5:], k=15)
                for token, _ in pivots:
                    if (token not in candidates and len(token) > 0
                            and token not in exclude
                            and token not in {CTRL_SUBMIT, CTRL_GENERATE}):
                        candidates.append(token)
                    if len(candidates) >= 10:
                        break
            except Exception:
                pass

        # Always include answer-relevant numbers
        for tok in self.answer_tokens:
            if tok not in candidates and tok not in exclude:
                candidates.insert(0, tok)

        # Common numeric tokens as fallback
        for n in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                  "12", "15", "20", "25", "50", "100"]:
            if n not in candidates and len(candidates) < 12:
                candidates.append(n)

        self._content_candidates = candidates

    def get_problem_tokens(self) -> list[str]:
        parts = list(self.context_tokens)
        if self.output_buffer:
            parts.append("→")
            parts.extend(self.output_buffer[-4:])
        return parts

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.get_problem_tokens()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "step": self.step_count,
                "chosen": chosen, "num_options": len(self.options),
                "buffer_len": len(self.output_buffer),
                "generated": self.generated}

        self.step_count += 1
        reward = STEP_PENALTY
        done = False

        if chosen == CTRL_GENERATE:
            self._populate_candidates()
            self.generated = True
            info["action"] = "generate"
            self._refresh_options()

        elif chosen == CTRL_SUBMIT:
            reward = self._score_answer(info)
            done = True

        else:
            # Content token
            self.output_buffer.append(chosen)
            info["action"] = "write"
            reward = 0.0  # writing is productive

            if self.auto_generate:
                self._content_candidates = []
                self._refresh_options()
            else:
                self._refresh_options()

        # Safety net
        if not done and self.step_count >= self.max_steps:
            self._score_answer(info)
            info["action"] = "forced_submit"
            reward = FORCED_SUBMIT_REWARD
            done = True

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def _score_answer(self, info: dict) -> float:
        """Score the output buffer against the correct answer."""
        predicted = self.output_buffer
        truth = self.answer_tokens

        info["output"] = " ".join(predicted)
        info["answer"] = " ".join(truth)

        if not predicted:
            info["exact_match"] = 0.0
            info["value_match"] = False
            return 0.0

        # Exact token-by-token match
        n = min(len(predicted), len(truth))
        exact = sum(1 for i in range(n) if predicted[i] == truth[i])
        exact_rate = exact / max(len(truth), 1)

        # Value match: extract numeric value from output and compare
        value_match = self._check_value_match(predicted, truth)

        info["exact_match"] = exact_rate
        info["value_match"] = value_match
        info["exact_count"] = exact

        # Reward: exact match is primary, value match is bonus
        if value_match and exact_rate >= 0.5:
            reward = 1.0  # perfect — got the right answer
        elif value_match:
            reward = 0.7  # right number but format off
        elif exact_rate > 0:
            reward = exact_rate * 0.5  # partial credit
        else:
            reward = 0.0

        # Length penalty for very short/long answers
        len_ratio = len(predicted) / max(len(truth), 1)
        if len_ratio < 0.3:
            reward = 0.0
        elif len_ratio > 2.0:
            reward *= 0.5

        return reward

    def _check_value_match(self, predicted: list[str], truth: list[str]) -> bool:
        """Check if the numeric answer value matches."""
        def extract_numbers(tokens):
            nums = []
            for t in tokens:
                try:
                    nums.append(int(t))
                except ValueError:
                    try:
                        nums.append(float(t))
                    except ValueError:
                        pass
            return nums

        pred_nums = extract_numbers(predicted)
        truth_nums = extract_numbers(truth)

        if not truth_nums:
            return False

        # Check if all truth numbers appear in predicted
        for tn in truth_nums:
            if tn not in pred_nums:
                return False
        return True

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
