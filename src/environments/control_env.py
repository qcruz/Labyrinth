"""
ControlEnv — Base class for environments using the control token architecture.

In control-token environments, the AN's option space contains ONLY control
tokens (generalized workflow primitives). Content exists in the context buffer
and is acted upon by control tokens. This separation ensures the AN learns
transferable workflow skills.

Control tokens live in WM vocabulary like any other token, so the AN sees
their 12-channel compact state signal. But because they only compete with
other control tokens (not content), the AN can learn what each does through
reward signal without being drowned by high-connectivity content tokens.

Subclasses implement:
  - _on_reset(): set up initial context/state
  - _on_control(token, info): handle each control token action, return reward
  - _get_context_tokens(): current context for WM triangulation
  - _get_content_display(): content tokens shown in context (read-only)

The base class manages:
  - Control token availability (gating)
  - Step counting and limits
  - No-response penalties
  - Cooldown for repeated tokens
  - Buffer management
  - Confidence-weighted absorption
"""

import torch
from .base import Environment


# ── Universal Control Tokens ──
# These are registered in WM vocabulary by set_tools()

CTRL_RETRIEVE = "retrieve"       # Pull WM neighbors into working buffer
CTRL_GENERATE = "generate"       # Call TextGen with buffer as prompt
CTRL_REVIEW = "review"           # Assess output quality via confidence
CTRL_SUBMIT = "submit"           # Commit output to environment
CTRL_ABSORB = "absorb"           # Take context into WM (confidence-weighted)
CTRL_SKIP = "skip"               # Pass without acting
CTRL_OPTION_STATE = "optionState"  # Present content options for selection

ALL_CONTROL_TOKENS = [
    CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
]

# Default step limit before forced end
DEFAULT_MAX_STEPS = 30

# Minimum steps before submit is available (prevent instant submit)
MIN_STEPS_TO_SUBMIT = 1


class ControlEnv(Environment):
    """
    Base class for control-token environments.

    The AN picks from control tokens only. Content is in the context.
    Subclasses define what each control action does for their domain.
    """

    OBS_SIZE = 32

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS,
                 enabled_controls: list[str] | None = None):
        """
        Args:
            max_steps: Maximum steps per episode.
            enabled_controls: Which control tokens are available.
                None = all. List = only those listed.
                Use for scaffold reduction (introduce one at a time).
        """
        self.max_steps = max_steps
        self._enabled_controls = set(enabled_controls) if enabled_controls is not None else None
        self._wm = None
        self._textgen = None
        self._an = None

        # State
        self.step_count = 0
        self.submitted = False
        self.working_buffer: list[str] = []   # Built by retrieve/generate
        self.output_buffer: list[str] = []    # Built by generate, sent by submit
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Option state: content selection mode
        self._in_option_state: bool = False
        self._content_options: list[str] = []
        self._content_correct_idx: int = 0

        # Retrieve-gates-content: WM signal on content options is only
        # available after the AN explicitly retrieves
        self._has_retrieved: bool = False

        # Cooldowns: prevent spamming same control token
        self._last_control: str = ""
        self._consecutive_same: int = 0
        self._max_consecutive: int = 3  # penalize after 3 same in a row

    def set_tools(self, wm, textgen=None, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an
        # Register control tokens in WM vocabulary and mark for zero signal
        if self._wm:
            for ct in ALL_CONTROL_TOKENS:
                if ct not in self._wm.vocab:
                    self._wm.observe_sequence([ct])
            self._wm.register_control_tokens(ALL_CONTROL_TOKENS)

    def _get_absorb_weight(self) -> float:
        """AN confidence as absorption weight."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            return max(0.1, self._an.last_confidence.item())
        return 1.0

    def _get_confidence(self) -> float:
        """Current AN confidence value."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            return self._an.last_confidence.item()
        return 0.5

    # ── Control token availability ──

    def _available_controls(self) -> list[str]:
        """Return list of currently available control tokens."""
        available = []

        for ct in ALL_CONTROL_TOKENS:
            # Phase gating: only show enabled controls
            if self._enabled_controls is not None and ct not in self._enabled_controls:
                continue

            # Context-dependent gating
            if ct == CTRL_SUBMIT and self.step_count < MIN_STEPS_TO_SUBMIT:
                continue
            if ct == CTRL_GENERATE and (not self._textgen or not hasattr(self._textgen, 'generate')):
                continue
            if ct == CTRL_REVIEW and not self.output_buffer:
                continue

            # Subclass can override gating
            if not self._is_control_available(ct):
                continue

            available.append(ct)

        return available

    def _is_control_available(self, token: str) -> bool:
        """Override in subclasses for additional gating logic."""
        return True

    # ── Core loop ──

    def reset(self) -> torch.Tensor:
        self.step_count = 0
        self.submitted = False
        self.working_buffer = []
        self.output_buffer = []
        self._in_option_state = False
        self._content_options = []
        self._content_correct_idx = 0
        self._has_retrieved = False
        self._last_control = ""
        self._consecutive_same = 0
        self._on_reset()
        self._refresh_options()
        return torch.zeros(self.OBS_SIZE)

    def _refresh_options(self):
        """Build option set from available control tokens (or content in option state)."""
        if self._in_option_state:
            # Content selection mode: show content options
            self.options = list(self._content_options)
            self.correct_idx = self._content_correct_idx
            return

        self.options = self._available_controls()
        if not self.options:
            # Fallback: always have skip and submit
            self.options = [CTRL_SKIP, CTRL_SUBMIT]

        # Let subclass set correct_idx
        self.correct_idx = self._get_correct_idx()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)

        # ── Content selection mode ──
        if self._in_option_state:
            info = {"correct": correct, "content_selected": chosen,
                    "step": self.step_count, "confidence": self._get_confidence()}
            reward = self._on_content_selected(action, chosen, info)
            self._in_option_state = False
            self._has_retrieved = False  # reset for next round

            # Check done
            done = False
            if self.submitted:
                done = True
            elif self.step_count >= self.max_steps:
                reward += -1.0
                info["timeout"] = True
                done = True

            if done:
                self._on_done(info)
            if not done:
                self._refresh_options()

            return torch.zeros(self.OBS_SIZE), reward, done, info

        # ── Control token mode ──
        info = {"correct": correct, "control": chosen,
                "step": self.step_count, "confidence": self._get_confidence()}

        # Cooldown tracking
        if chosen == self._last_control:
            self._consecutive_same += 1
        else:
            self._consecutive_same = 0
        self._last_control = chosen

        # Cooldown penalty
        cooldown_penalty = 0.0
        if self._consecutive_same >= self._max_consecutive:
            cooldown_penalty = -0.3
            info["cooldown_penalty"] = True

        # ── Handle universal controls ──
        reward = 0.0

        if chosen == CTRL_RETRIEVE:
            self._has_retrieved = True
            reward = self._do_retrieve(info)

        elif chosen == CTRL_GENERATE:
            reward = self._do_generate(info)

        elif chosen == CTRL_REVIEW:
            reward = self._do_review(info)

        elif chosen == CTRL_SUBMIT:
            reward = self._do_submit(info)
            self.submitted = True

        elif chosen == CTRL_ABSORB:
            reward = self._do_absorb(info)

        elif chosen == CTRL_SKIP:
            reward = self._do_skip(info)

        elif chosen == CTRL_OPTION_STATE:
            reward = self._do_option_state(info)

        else:
            # Subclass-defined control token
            reward = self._on_control(chosen, info)

        reward += cooldown_penalty

        # Check done conditions
        done = False
        if self.submitted:
            done = True
        elif self.step_count >= self.max_steps:
            # No-response penalty: didn't submit before time ran out
            reward += -1.0
            info["timeout"] = True
            done = True

        if done:
            self._on_done(info)

        if not done:
            self._refresh_options()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    # ── Default control implementations ──

    def _do_retrieve(self, info: dict) -> float:
        """Pull WM neighbors into working buffer.

        Always returns -0.1 — retrieve has a small cost. The AN should
        learn to use it strategically (before content selection) rather
        than spamming it. Combined with the step penalty, this creates
        clear incentive to move toward optionState.
        """
        if not self._wm:
            return -0.1

        seed_tokens = self.context_tokens[-5:] if self.context_tokens else []
        if not seed_tokens:
            return -0.1

        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=10)
            new_tokens = []
            for token, score in pivots:
                if (token not in self.working_buffer
                        and token not in ALL_CONTROL_TOKENS
                        and len(token) > 1):
                    new_tokens.append(token)
                if len(new_tokens) >= 5:
                    break
            self.working_buffer.extend(new_tokens)
            info["retrieved"] = new_tokens
            return -0.1
        except Exception:
            return -0.1

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with working buffer as prompt."""
        if not self._textgen or not self._textgen._trained:
            return -0.1

        prompt = self.working_buffer if self.working_buffer else self.context_tokens[-5:]
        if not prompt:
            return -0.1

        try:
            gen = self._textgen.generate(
                prompt, max_tokens=15, temperature=0.8,
                top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            self.output_buffer = list(new_tokens)
            info["generated"] = new_tokens
            return 0.1  # small positive for producing output
        except Exception:
            return -0.1

    def _do_review(self, info: dict) -> float:
        """Assess output quality. Returns confidence as signal."""
        conf = self._get_confidence()
        info["review_confidence"] = conf
        # Neutral reward — the value is in the information, not the action
        return 0.0

    def _do_submit(self, info: dict) -> float:
        """Submit output. Subclass should override for domain-specific grading."""
        info["output"] = list(self.output_buffer)
        return self._on_submit(info)

    def _do_absorb(self, info: dict) -> float:
        """Absorb context content into WM, weighted by confidence.

        Reward scales with novelty: absorbing unfamiliar tokens (low/zero
        WM connectivity) gives higher reward than absorbing well-known tokens.
        This teaches the AN to seek novel content.
        """
        if not self._wm:
            return 0.0

        content = self._get_absorbable_content()
        if not content:
            return 0.0

        # Measure novelty BEFORE absorption
        novelty = self._measure_novelty(content)
        info["novelty"] = novelty

        w = self._get_absorb_weight()
        self._wm.observe_sequence(content, weight_multiplier=w)
        info["absorbed"] = content
        info["absorb_weight"] = w
        return self._on_absorb(content, w, info)

    def _measure_novelty(self, tokens: list[str]) -> float:
        """Measure how novel a token sequence is to the WM.

        Returns 0.0 (fully familiar) to 1.0 (completely novel).
        Based on fraction of tokens absent or weakly connected in WM.
        """
        if not self._wm or not tokens:
            return 0.5

        novel_count = 0
        content_count = 0
        for t in tokens:
            if len(t) <= 1 or not t.isalpha():
                continue
            content_count += 1
            tid = self._wm.vocab.get(t)
            if tid is None:
                novel_count += 1  # not in WM at all
            else:
                # Low connectivity = partially novel
                n_neighbors = len(self._wm._neighbors.get(tid, set()))
                if n_neighbors < 5:
                    novel_count += 0.5

        if content_count == 0:
            return 0.5
        return min(1.0, novel_count / content_count)

    def _do_skip(self, info: dict) -> float:
        """Skip current content."""
        return self._on_skip(info)

    def _do_option_state(self, info: dict) -> float:
        """Enter content selection mode. Next step shows content options."""
        content_opts, correct_idx = self._get_content_options()
        if not content_opts:
            info["option_state_empty"] = True
            return -0.1
        self._in_option_state = True
        self._content_options = content_opts
        self._content_correct_idx = correct_idx
        info["entering_option_state"] = True
        info["num_content_options"] = len(content_opts)
        return 0.2  # small positive — incentivize entering content selection

    # ── Subclass hooks ──

    def _on_reset(self):
        """Called during reset. Set up initial context, content, etc."""
        pass

    def _on_control(self, token: str, info: dict) -> float:
        """Handle a subclass-defined control token. Return reward."""
        return 0.0

    def _on_submit(self, info: dict) -> float:
        """Grade the submitted output. Return reward."""
        return 0.0

    def _on_absorb(self, content: list[str], weight: float, info: dict) -> float:
        """Called after absorption. Reward scales with novelty.

        Novel content (not in WM) = up to +2.0.
        Familiar content (well-connected in WM) = +0.1.
        This teaches the AN to prefer absorbing new information.
        """
        novelty = info.get("novelty", 0.5)
        return 0.1 + novelty * 1.9  # range: 0.1 (familiar) to 2.0 (fully novel)

    def _on_skip(self, info: dict) -> float:
        """Called on skip. Return reward."""
        return 0.0

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return (options_list, correct_idx) for content selection.
        Override in subclasses that use optionState."""
        return [], 0

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Handle content option selection. Return reward.
        Override in subclasses that use optionState."""
        return 0.0

    def _on_done(self, info: dict):
        """Called when episode ends. Add summary stats to info."""
        pass

    def _get_correct_idx(self) -> int:
        """Return index of the correct control action.

        Default policy: retrieve first, then optionState.
        Override in subclass for different workflows.
        """
        # If retrieve is available and hasn't been called yet, prefer it
        if not self._has_retrieved:
            for i, opt in enumerate(self.options):
                if opt == CTRL_RETRIEVE:
                    return i
        # Otherwise, prefer optionState
        for i, opt in enumerate(self.options):
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_absorbable_content(self) -> list[str]:
        """Return tokens that would be absorbed. Override for custom content."""
        return list(self.context_tokens)

    # ── Interface ──

    def get_problem_tokens(self) -> list[str]:
        # Control-only steps: return empty so WM observe_tokens is a no-op,
        # keeping embedding state clean for the control decision
        if not self._in_option_state:
            return []
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def should_zero_context(self) -> bool:
        """Whether the WM context tensor should be zeroed for this step.

        True when all options are control tokens — the AN's decision should
        be purely reward-driven, not biased by WM embedding state.
        Also true for content selection without prior retrieve.
        """
        if not self._in_option_state:
            return True  # control-only step
        if not self._has_retrieved:
            return True  # content without retrieve
        return False

    def get_context_tokens(self) -> list[str]:
        if self.should_zero_context():
            return []
        return self.context_tokens

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return len(self.options)

    def render(self, screen=None) -> None:
        pass
