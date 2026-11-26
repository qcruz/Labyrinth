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

CTRL_RETRIEVE = "«retrieve»"       # Pull WM neighbors into working buffer
CTRL_GENERATE = "«generate»"       # Call TextGen with buffer as prompt
CTRL_REVIEW = "«review»"           # Assess output quality via confidence
CTRL_SUBMIT = "«submit»"           # Commit output to environment
CTRL_ABSORB = "«absorb»"           # Take context into WM (confidence-weighted)
CTRL_SKIP = "«skip»"               # Pass without acting
CTRL_OPTION_STATE = "«optionState»"  # Present content options for selection

# Phase 2: AN-directed retrieval — locally-scoped WM queries
CTRL_QUERY_DIRECT = "«query_direct»"      # Pick token → WM returns top-K neighbors + weights
CTRL_QUERY_COMPARE = "«query_compare»"    # Pick two tokens → WM returns 6-channel comparison
CTRL_QUERY_SEQUENCE = "«query_sequence»"  # Pick token → WM returns positional co-occurrence hits

# Phase 3: Sub-expression operations
CTRL_DECOMPOSE = "«decompose»"    # Split context into chunks, resolve selected chunk via pivots
CTRL_REPHRASE = "«rephrase»"      # Pick 2+ tokens from context, pivot-search their combination

# Phase 4: AN-driven evaluation
CTRL_EVALUATE = "«evaluate»"      # AN forward pass on answer tokens, remove lowest-scored

# Phase 5: Activation manipulation
CTRL_FOCUS = "«focus»"            # Narrow activation to top-K strongest nodes
CTRL_SUPPRESS = "«suppress»"      # Remove answer option tokens from activation
CTRL_BOOST = "«boost»"            # Spread activation one hop outward from current
CTRL_DAMPEN = "«dampen»"          # Reduce all activation weights by decay factor
CTRL_PRUNE = "«prune»"            # Decay weak edges around activated nodes
CTRL_SCATTER = "«scatter»"        # Lightly activate random WM nodes

# Display names for logging (strip delimiters)
CTRL_DISPLAY_NAMES = {t: t.strip("«»") for t in [
    CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT,
    CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE, CTRL_QUERY_SEQUENCE,
    CTRL_DECOMPOSE, CTRL_REPHRASE, CTRL_EVALUATE,
    CTRL_FOCUS, CTRL_SUPPRESS, CTRL_BOOST, CTRL_DAMPEN, CTRL_PRUNE, CTRL_SCATTER,
]}

ALL_CONTROL_TOKENS = [
    CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE, CTRL_QUERY_SEQUENCE,
    CTRL_DECOMPOSE, CTRL_REPHRASE, CTRL_EVALUATE,
    CTRL_FOCUS, CTRL_SUPPRESS, CTRL_BOOST, CTRL_DAMPEN, CTRL_PRUNE, CTRL_SCATTER,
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
                 enabled_controls: list[str] | None = None,
                 max_steps_per_round: int = 6):
        """
        Args:
            max_steps: Maximum steps per episode.
            enabled_controls: Which control tokens are available.
                None = all. List = only those listed.
                Use for scaffold reduction (introduce one at a time).
            max_steps_per_round: Max steps before forced submit within a round.
        """
        self.max_steps = max_steps
        self.max_steps_per_round = max_steps_per_round
        self._enabled_controls = set(enabled_controls) if enabled_controls is not None else None
        self._timeout_penalty = -1.0  # configurable for experiments
        self._max_consecutive_same = 0  # 0 = no limit; >0 = max repeats of same non-workflow control
        self._enrichment_count = 0  # escalating cost counter, resets per round
        self._controls_before_submit = 0  # how many controls used this round before submit
        self._steps_this_round = 0  # enforced per-round step cap
        self._per_control_cost = {}  # per-token escalating cost with cooldown
        self._wm = None
        self._textgen = None
        self._an = None
        self._scoring_an = None  # Separate transformer for content scoring (set externally)

        # State
        self.step_count = 0
        self.submitted = False
        self.working_buffer: list[str] = []   # Built by retrieve/generate
        self.output_buffer: list[str] = []    # Built by generate, sent by submit
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Pending content from optionState — submit uses these
        self._pending_content: list[str] = []
        self._pending_correct_idx: int = -1
        self._pending_confidences: list[float] = []
        self._pre_option_context: list[str] = []  # DEPRECATED — kept for compat, will remove
        self._pending_selection: dict | None = None  # legacy compat
        self._pending_answers: dict | None = None   # answer tokens injected by optionState
        self._last_submit_data: dict | None = None  # cached for channel weight training

        # Retrieve query mode: targeted WM retrieval
        self._in_retrieve_query: bool = False
        self._retrieve_options: list[str] = []
        self._retrieve_correct_idx: int = 0

        # Decompose query mode: AN picks a context chunk to resolve
        self._in_decompose_query: bool = False
        self._decompose_chunks: list[list[str]] = []
        self._decompose_options: list[str] = []  # display labels for chunks

        # Rephrase query mode: AN picks tokens to combine
        self._in_rephrase_query: bool = False
        self._rephrase_step: int = 0  # 0=pick first, 1=pick second
        self._rephrase_selected: list[str] = []  # tokens picked so far
        self._rephrase_options: list[str] = []

        # Phase 2 query modes (now single-step channel computers, no sub-modes)

        # Retrieve-gates-content: WM signal on content options is only
        # available after the AN explicitly retrieves
        self._has_retrieved: bool = False

        # Query tracking: queries are reward-neutral (value comes from accuracy).
        # Additional queries earn no intrinsic — their value comes from
        # improved accuracy on the subsequent optionState answer.
        self._queried_this_round: bool = False


    # Identity sequences give each control token a unique WM neighborhood.
    # The AN sees different 12-channel signals per control token, enabling
    # it to learn workflow orchestration (when to retrieve vs optionState etc.)
    # through reward signal alone — no zeroing, no special-case logic.
    _CONTROL_IDENTITY_SEQS = [
        [CTRL_RETRIEVE, "search", "find", "lookup", "query", "fetch"],
        [CTRL_RETRIEVE, "neighbors", "context", "pull", "gather"],
        [CTRL_OPTION_STATE, "choose", "pick", "select", "decide", "option"],
        [CTRL_OPTION_STATE, "answer", "content", "choice", "respond"],
        [CTRL_GENERATE, "write", "compose", "create", "produce", "output"],
        [CTRL_GENERATE, "text", "words", "sentence", "draft"],
        [CTRL_REVIEW, "check", "assess", "quality", "confidence"],
        [CTRL_REVIEW, "inspect", "verify", "proofread"],
        [CTRL_SUBMIT, "commit", "send", "finalize", "done", "complete"],
        [CTRL_SUBMIT, "deliver", "finish", "accept"],
        [CTRL_ABSORB, "learn", "memorize", "store", "remember", "retain"],
        [CTRL_ABSORB, "integrate", "knowledge", "encode"],
        [CTRL_SKIP, "pass", "ignore", "next", "decline", "abstain"],
        [CTRL_SKIP, "bypass", "omit", "continue"],
        [CTRL_QUERY_DIRECT, "neighbors", "lookup", "direct", "adjacent", "nearby"],
        [CTRL_QUERY_DIRECT, "explore", "expand", "inspect", "probe"],
        [CTRL_QUERY_COMPARE, "compare", "match", "similarity", "relate", "versus"],
        [CTRL_QUERY_COMPARE, "difference", "contrast", "overlap", "shared"],
        [CTRL_QUERY_SEQUENCE, "sequence", "pattern", "position", "order", "cooccur"],
        [CTRL_QUERY_SEQUENCE, "chain", "progression", "series", "follow"],
        [CTRL_FOCUS, "narrow", "concentrate", "sharpen", "prune", "top"],
        [CTRL_FOCUS, "filter", "strongest", "relevant", "core"],
        [CTRL_SUPPRESS, "remove", "exclude", "deactivate", "strip", "clean"],
        [CTRL_SUPPRESS, "silence", "mask", "hide", "option"],
        [CTRL_BOOST, "spread", "expand", "amplify", "radiate", "hop"],
        [CTRL_BOOST, "grow", "widen", "propagate", "reach"],
        [CTRL_DAMPEN, "reduce", "decay", "soften", "quiet", "fade"],
        [CTRL_DAMPEN, "lower", "shrink", "diminish", "cool"],
        [CTRL_PRUNE, "trim", "weak", "edges", "clean", "cut"],
        [CTRL_PRUNE, "forget", "noise", "thin", "lighten"],
        [CTRL_SCATTER, "random", "explore", "sample", "scatter", "seed"],
        [CTRL_SCATTER, "wander", "diffuse", "stochastic", "noise"],
    ]

    def set_tools(self, wm, textgen=None, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an
        if self._wm:
            # Register control tokens (for ctrl_id channel injection, no zeroing)
            self._wm.register_control_tokens(ALL_CONTROL_TOKENS)
            # Give each control token a unique WM neighborhood via identity seqs.
            # «delimited» names won't collide with corpus English words, so
            # their WM graph connections reflect actual control usage patterns.
            for seq in self._CONTROL_IDENTITY_SEQS * 5:
                self._wm.observe_sequence(seq)

    def _get_scoring_state(self, opt_tokens, context_tokens=None):
        """Get WM state for scoring using activation-based band fingerprint."""
        return self._wm.get_compact_state_activated(opt_tokens)

    def _get_absorb_weight(self) -> float:
        """AN confidence as absorption weight."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            val = c.item() if c.dim() == 0 else c.mean().item()
            return max(0.1, val)
        return 1.0

    def _get_confidence(self) -> float:
        """Current AN confidence value (mean across options)."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            if c.dim() == 0:
                return c.item()
            return c.mean().item()
        return 0.5

    def _get_per_option_confidence(self) -> list[float]:
        """Per-option confidence values from last AN forward pass."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            if c.dim() == 0:
                return [c.item()]
            return c.tolist()
        return []

    def _compute_context_weights(self, confidence: float,
                                  context: list[str] | None = None,
                                  ) -> dict[str, float]:
        """Position-based context weighting modulated by AN confidence.

        Early (original) context tokens get higher weight than late (enriched)
        tokens. The AN's confidence modulates the steepness:
          - Low confidence → steep falloff (trust original tokens more)
          - High confidence → flat curve (trust enriched context)

        Returns {token: weight} dict. Weights normalized so they average 1.0,
        preserving total signal magnitude.
        """
        import math
        ctx = context if context is not None else self.context_tokens
        if not ctx:
            return {}

        k = 3.0  # steepness scaling constant
        steepness = k * (1.0 - confidence)
        n = len(ctx)

        # Compute raw weights: exp(-i * steepness / n)
        raw = []
        for i in range(n):
            raw.append(math.exp(-i * steepness / max(n, 1)))

        # Normalize so mean weight = 1.0 (preserves total signal magnitude)
        mean_w = sum(raw) / n if n > 0 else 1.0
        if mean_w < 1e-8:
            mean_w = 1e-8

        weights = {}
        for i, token in enumerate(ctx):
            w = raw[i] / mean_w
            # For duplicate tokens, keep the higher weight (earlier position)
            if token not in weights or w > weights[token]:
                weights[token] = w

        return weights

    # ── Control token availability ──

    def _available_controls(self) -> list[str]:
        """Return list of currently available control tokens."""
        available = []

        for ct in ALL_CONTROL_TOKENS:
            # Phase gating: only show enabled controls
            if self._enabled_controls is not None and ct not in self._enabled_controls:
                continue

            # Context-dependent gating — only gate on hard requirements
            if ct == CTRL_GENERATE and (not self._textgen or not hasattr(self._textgen, 'generate')):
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
        self._pending_content = []
        self._pending_correct_idx = -1
        self._pending_confidences = []
        self._pending_selection = None
        self._pending_answers = None
        self._in_retrieve_query = False
        self._retrieve_options = []
        self._retrieve_correct_idx = 0
        self._in_decompose_query = False
        self._decompose_chunks = []
        self._decompose_options = []
        self._decompose_count = 0
        self._in_rephrase_query = False
        self._rephrase_step = 0
        self._rephrase_selected = []
        self._rephrase_options = []
        self._has_retrieved = False
        self._queried_this_round = False
        self._last_control = None
        self._consecutive_count = 0
        self._enrichment_count = 0
        self._absorb_count = 0  # total absorbs this episode
        self._controls_before_submit = 0
        self._steps_this_round = 0
        self._per_control_cost = {}
        self._on_reset()
        self._setup_generate_round()  # D6+: pre-load buffers if applicable
        self._refresh_options()
        return torch.zeros(self.OBS_SIZE)

    def _refresh_options(self):
        """Build option set from available control tokens (or query sub-modes)."""
        if self._in_retrieve_query:
            self.options = list(self._retrieve_options)
            self.correct_idx = self._retrieve_correct_idx
            return

        self.options = self._available_controls()
        if not self.options:
            self.options = [CTRL_SKIP, CTRL_SUBMIT]

        self.correct_idx = self._get_correct_idx()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)

        # ── Retrieve query mode: AN picks which token to query ──
        if self._in_retrieve_query:
            info = {"correct": correct, "retrieve_query": chosen,
                    "query": True, "step": self.step_count,
                    "confidence": self._get_confidence()}
            reward = self._execute_targeted_retrieve(chosen, info)
            self._in_retrieve_query = False
            self._has_retrieved = True

            done = False
            if self.step_count >= self.max_steps:
                reward += self._timeout_penalty
                info["timeout"] = True
                done = True
            if done:
                self._on_done(info)
            if not done:
                self._refresh_options()

            return torch.zeros(self.OBS_SIZE), reward, done, info

        # ── Control token mode ──
        # Add chosen control to context so AN sees its own action history
        self.context_tokens.append(chosen)

        info = {"correct": correct, "control": chosen,
                "step": self.step_count, "confidence": self._get_confidence()}

        # Track consecutive same-control usage
        _FREE_CONTROLS_CONSEC = {CTRL_OPTION_STATE, CTRL_SUBMIT, CTRL_SKIP}
        if chosen == self._last_control and chosen not in _FREE_CONTROLS_CONSEC:
            self._consecutive_count += 1
        else:
            self._consecutive_count = 1
        self._last_control = chosen

        # Consecutive cooldown: force submit if same non-workflow control repeated too many times
        if (self._max_consecutive_same > 0
                and self._consecutive_count > self._max_consecutive_same
                and chosen not in _FREE_CONTROLS_CONSEC):
            info["cooldown_forced"] = True
            # Redirect to optionState to break the loop
            chosen = CTRL_OPTION_STATE
            info["control"] = chosen

        # Per-round step cap: force submit if too many steps without submitting
        self._steps_this_round += 1
        if (self.max_steps_per_round > 0
                and self._steps_this_round >= self.max_steps_per_round
                and chosen != CTRL_SUBMIT):
            info["round_cap_forced"] = True
            chosen = CTRL_SUBMIT
            info["control"] = chosen

        # ── Handle universal controls ──
        reward = 0.0

        # Track controls used before submit (for bare-submit penalty)
        if chosen != CTRL_SUBMIT:
            self._controls_before_submit += 1

        if chosen == CTRL_RETRIEVE:
            self._has_retrieved = True
            reward = self._do_retrieve(info)

        elif chosen == CTRL_GENERATE:
            reward = self._do_generate(info)

        elif chosen == CTRL_REVIEW:
            reward = self._do_review(info)

        elif chosen == CTRL_SUBMIT:
            reward = self._do_submit(info)
            # _do_submit sets self.submitted when appropriate

        elif chosen == CTRL_ABSORB:
            reward = self._do_absorb(info)

        elif chosen == CTRL_SKIP:
            reward = self._do_skip(info)

        elif chosen == CTRL_OPTION_STATE:
            reward = self._do_option_state(info)

        elif chosen == CTRL_QUERY_DIRECT:
            reward = self._do_query_direct(info)

        elif chosen == CTRL_QUERY_COMPARE:
            reward = self._do_query_compare(info)

        elif chosen == CTRL_QUERY_SEQUENCE:
            reward = self._do_query_sequence(info)

        elif chosen == CTRL_DECOMPOSE:
            reward = self._do_decompose(info)

        elif chosen == CTRL_REPHRASE:
            reward = self._do_rephrase(info)

        elif chosen == CTRL_EVALUATE:
            reward = self._do_evaluate(info)

        elif chosen == CTRL_FOCUS:
            reward = self._do_focus(info)

        elif chosen == CTRL_SUPPRESS:
            reward = self._do_suppress(info)

        elif chosen == CTRL_BOOST:
            reward = self._do_boost(info)

        elif chosen == CTRL_DAMPEN:
            reward = self._do_dampen(info)

        elif chosen == CTRL_PRUNE:
            reward = self._do_prune(info)

        elif chosen == CTRL_SCATTER:
            reward = self._do_scatter(info)

        else:
            # Subclass-defined control token
            reward = self._on_control(chosen, info)


        # Strong penalty for consecutive absorb — absorb once, then act on it
        if chosen == CTRL_ABSORB and self._consecutive_count > 1:
            reward -= 0.5

        # Per-step escalating cost: steps 1-2 are cheap, then ramps sharply.
        # Encourages optionState→submit or optionState→review→submit,
        # but punishes long chains of 4+ controls before submitting.
        # step1=-0.05, step2=-0.05, step3=-0.15, step4=-0.30, step5=-0.50
        _FREE_CONTROLS = {CTRL_SUBMIT, CTRL_SKIP}
        if chosen not in _FREE_CONTROLS:
            s = self._steps_this_round
            if s <= 2:
                cost = 0.05
            else:
                cost = 0.05 + 0.15 * (s - 2)
            reward -= cost

        # Check done conditions
        done = False
        if self.submitted:
            done = True
        elif self.step_count >= self.max_steps:
            # No-response penalty: didn't submit before time ran out
            reward += self._timeout_penalty
            info["timeout"] = True
            done = True

        if done:
            self._on_done(info)

        if not done:
            self._refresh_options()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    # ── Default control implementations ──

    def _do_retrieve(self, info: dict) -> float:
        """Enter retrieve query mode — next step the AN picks which token to query.

        Returns small positive reward for initiating retrieval (the cost
        comes from the extra step). The actual WM lookup happens when the
        AN picks the query token in _execute_targeted_retrieve().
        """
        query_opts, correct_idx = self._get_retrieve_query_options()
        if not query_opts:
            info["retrieve_empty"] = True
            return -0.1

        self._in_retrieve_query = True
        self._retrieve_options = query_opts
        self._retrieve_correct_idx = correct_idx
        info["entering_retrieve_query"] = True
        info["num_query_options"] = len(query_opts)
        return 0.0  # neutral — the value is in what you query

    def _get_retrieve_query_options(self) -> tuple[list[str], int]:
        """Build query token options from context. AN picks what to retrieve about.

        Returns up to 5 unique content tokens from context. Correct idx
        defaults to the first entity token (heuristic: longest token).
        Subclasses can override for domain-specific query options.
        """
        # Collect unique content tokens from context
        seen = set()
        candidates = []
        for t in self.context_tokens:
            if t and t not in seen and t not in ALL_CONTROL_TOKENS:
                candidates.append(t)
                seen.add(t)

        if not candidates:
            return [], 0

        # Take up to 5
        query_opts = candidates[:5]

        # Heuristic correct: longest token is likely the entity
        best_idx = 0
        best_len = 0
        for i, t in enumerate(query_opts):
            if len(t) > best_len:
                best_len = len(t)
                best_idx = i

        return query_opts, best_idx

    def _execute_targeted_retrieve(self, query_token: str, info: dict) -> float:
        """Execute WM retrieval focused on a specific query token.

        Primary: context-aware pivot search (pattern completion).
        Fallback: single-token neighbors if pivots insufficient.
        """
        if not self._wm:
            return -0.1

        info["query_token"] = query_token
        new_tokens = []
        exclude = (set(self.working_buffer) | set(self.context_tokens)
                   | set(ALL_CONTROL_TOKENS))

        # Primary: pivot candidates using full context tokens
        # Pivots answer "what completes this pattern?" — precise and targeted
        ctx_seeds = [t for t in self.context_tokens
                     if t and t not in ALL_CONTROL_TOKENS]
        if ctx_seeds:
            try:
                pivots = self._wm.find_pivot_candidates(ctx_seeds, k=10)
                for token, score in pivots:
                    if token not in exclude:
                        new_tokens.append(token)
                        exclude.add(token)
                    if len(new_tokens) >= 5:
                        break
            except Exception:
                pass

        # Fallback: direct neighbors of the query token
        if len(new_tokens) < 3:
            qid = self._wm.vocab.get(query_token)
            if qid is not None:
                for nb_id in list(self._wm._neighbors.get(qid, set()))[:10]:
                    nb = self._wm.reverse_vocab.get(nb_id)
                    if nb and nb not in exclude:
                        new_tokens.append(nb)
                        exclude.add(nb)
                    if len(new_tokens) >= 5:
                        break

        self.working_buffer.extend(new_tokens)
        if new_tokens:
            self.context_tokens = (
                self.context_tokens
                + ["context:"] + new_tokens
            )
        info["retrieved"] = new_tokens

        # Activation transform: activate top-N strongest unactivated neighbors
        # Sample context to cap at 20 activated nodes for neighbor search
        _RETRIEVE_MAX_NEW = 10
        _RETRIEVE_CTX_SAMPLE = 20
        if self._wm and self._wm._ctx_activation:
            import random as _rng
            wm = self._wm
            act_items = list(wm._ctx_activation.items())
            if len(act_items) > _RETRIEVE_CTX_SAMPLE:
                act_items = sorted(act_items, key=lambda x: x[1], reverse=True)[:_RETRIEVE_CTX_SAMPLE]
            candidates = {}  # nb_id -> best spread_val
            for nid, act_val in act_items:
                for nb_id in wm._neighbors.get(nid, set()):
                    if nb_id not in wm._ctx_activation:
                        ew = wm._get_raw_edge_weight(nid, nb_id)
                        spread_val = act_val * min(ew, 1.0) * 0.5
                        if spread_val > candidates.get(nb_id, 0):
                            candidates[nb_id] = spread_val
            # Keep only top-N by activation strength
            if len(candidates) > _RETRIEVE_MAX_NEW:
                top = sorted(candidates.items(), key=lambda x: -x[1])[:_RETRIEVE_MAX_NEW]
                candidates = dict(top)
            for nb_id, val in candidates.items():
                wm._ctx_activation[nb_id] = val
            if candidates:
                wm._ctx_emb_dirty = True
            info["retrieve_activated"] = len(candidates)

        return -0.1  # small cost for the retrieval step

    # ── Decompose: split context into chunks, resolve selected chunk ──

    def _do_decompose(self, info: dict) -> float:
        """Combinatorial decompose: try all pairs and triples from context tokens.

        Single-step fire-and-forget. Generates all unique 2- and 3-token
        combinations from context, pivot-searches each, injects results.
        This is the core attention mechanism — recombining tokens to surface
        related knowledge regardless of their position in the context buffer.
        """
        import random as _rng
        from itertools import combinations

        if not self._wm:
            return -0.1

        content = [t for t in self.context_tokens if t and t not in ALL_CONTROL_TOKENS]

        if len(content) < 2:
            info["decompose_empty"] = True
            return -0.1

        # Generate all unique pairs and triples
        combos = []
        combos.extend(combinations(content, 2))
        if len(content) >= 3:
            combos.extend(combinations(content, 3))

        # Stackable cap: sample 15 combos per call (stackable: multiple calls explore more)
        if len(combos) > 15:
            combos = _rng.sample(combos, 15)

        exclude = set(self.context_tokens) | set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []
        all_pivots = []

        # Cap at 5 new tokens per call (stackable)
        _MAX_NEW = 5
        for combo in combos:
            try:
                pivots = self._wm.find_pivot_candidates(list(combo), k=5)
            except Exception:
                continue
            for token, score in pivots:
                all_pivots.append((token, score, list(combo)))
                if token not in exclude:
                    new_tokens.append(token)
                    exclude.add(token)
            if len(new_tokens) >= _MAX_NEW:
                break

        if new_tokens:
            self.context_tokens = self.context_tokens + new_tokens
            self.working_buffer.extend(new_tokens)

        info["decompose_results"] = new_tokens
        info["decompose_combos_searched"] = len(combos)
        info["decompose_pivots"] = [(t, f"{s:.3f}", c) for t, s, c in all_pivots[:10]]

        # Activation transform: activate pivot-found nodes in _ctx_activation
        if self._wm and all_pivots:
            wm = self._wm
            activated_count = 0
            for token, score, _combo in all_pivots:
                tid = wm.vocab.get(token)
                if tid is not None and tid not in wm._ctx_activation:
                    # Activation proportional to pivot score (0-1 range)
                    wm._ctx_activation[tid] = min(score, 1.0) * 0.7
                    activated_count += 1
            if activated_count:
                wm._ctx_emb_dirty = True
            info["decompose_activated"] = activated_count

        self._decompose_count = getattr(self, '_decompose_count', 0) + 1
        # No immediate reward — value comes from improved accuracy on submit
        return 0.0

    # ── Rephrase: combine 2+ context tokens, pivot-search combination ──

    def _do_rephrase(self, info: dict) -> float:
        """Sample pair combinations from context, pivot-search each.

        Single-step: no query mode. AN decides WHEN to rephrase,
        the system handles WHICH combinations to try.
        """
        import random as _rng
        from itertools import combinations

        if not self._wm:
            return -0.1

        content = [t for t in self.context_tokens if t and t not in ALL_CONTROL_TOKENS]

        if len(content) < 2:
            info["rephrase_empty"] = True
            return -0.1

        # Generate all unique pairs
        all_pairs = list(combinations(content, 2))

        # Soft cap: sample up to 15 pairs if too many
        if len(all_pairs) > 15:
            all_pairs = _rng.sample(all_pairs, 15)

        exclude = set(self.context_tokens) | set(self.working_buffer)
        new_tokens = []
        all_pivots = []

        for pair in all_pairs:
            try:
                pivots = self._wm.find_pivot_candidates(list(pair), k=3)
            except Exception:
                continue
            for token, score in pivots:
                all_pivots.append((token, score, list(pair)))
                if token not in exclude:
                    new_tokens.append(token)
                    exclude.add(token)
            if len(new_tokens) >= 5:
                break

        if new_tokens:
            self.context_tokens = self.context_tokens + new_tokens
            self.working_buffer.extend(new_tokens)

        info["rephrase_results"] = new_tokens
        info["rephrase_pairs_searched"] = len(all_pairs)
        info["rephrase_pivots"] = [(t, f"{s:.3f}", c) for t, s, c in all_pivots[:10]]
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
            return 0.0  # no immediate reward — value comes from accuracy
        except Exception:
            return -0.1

    def _do_review(self, info: dict) -> float:
        """Review context quality: always remove at least the weakest token.

        Scores each content token by connection strength to its neighbors.
        Removes tokens below the threshold, and always removes at least
        the lowest-scoring token regardless. This makes review genuinely
        destructive when overused — repeated review strips context to
        nothing, preventing accurate submission.
        """
        if not self._wm:
            info["review_confidence"] = self._get_confidence()
            return 0.0

        wm = self._wm
        ctx = self.context_tokens

        # Boundaries that break sequential context
        _boundaries = set(ALL_CONTROL_TOKENS) | {
            "options:", "equiv:", "recency:", "?", "??", "???"}

        def _connection_strength(tok_a: str, tok_b: str) -> float:
            if tok_a not in wm.vocab or tok_b not in wm.vocab:
                return 0.0
            id_a, id_b = wm.vocab[tok_a], wm.vocab[tok_b]
            edge_w = wm._get_raw_edge_weight(id_a, id_b)
            seqs_a = wm._token_sequences.get(id_a, set())
            seqs_b = wm._token_sequences.get(id_b, set())
            if seqs_a and seqs_b:
                shared = len(seqs_a & seqs_b)
                seq_ratio = shared / max(min(len(seqs_a), len(seqs_b)), 1)
            else:
                seq_ratio = 0.0
            return 0.5 * min(edge_w, 2.0) + 0.5 * seq_ratio

        # Find content tokens (non-boundary, in WM vocab)
        # Stackable cap: process max 10 tokens per call
        content_tokens = []
        for i in range(len(ctx)):
            if ctx[i] and ctx[i] not in _boundaries and ctx[i] in wm.vocab:
                content_tokens.append((i, ctx[i]))
                if len(content_tokens) >= 10:
                    break

        if not content_tokens:
            info["review_filtered"] = 0
            info["review_confidence"] = self._get_confidence()
            info["review_removed"] = []
            return 0.0

        # Score each token by max connection to left/right neighbor
        token_scores = {}
        for ci in range(len(content_tokens)):
            idx, tok = content_tokens[ci]
            left_s = 0.0
            if ci > 0:
                left_s = _connection_strength(content_tokens[ci - 1][1], tok)
            right_s = 0.0
            if ci < len(content_tokens) - 1:
                right_s = _connection_strength(tok, content_tokens[ci + 1][1])
            token_scores[idx] = max(left_s, right_s)

        # Threshold-based removal (same as before)
        all_strengths = list(token_scores.values())
        avg_strength = sum(all_strengths) / len(all_strengths) if all_strengths else 0.0

        import math as _math
        conf = self._get_confidence()
        steepness = 2.0 * (1.0 - conf)
        n_ctx = len(ctx)

        remove_candidates = set()
        for idx, score in token_scores.items():
            pos_factor = _math.exp(-idx * steepness / max(n_ctx, 1))
            local_threshold = avg_strength * (1.0 + pos_factor)
            if score < local_threshold:
                remove_candidates.add(idx)

        # Always remove at least 1: if threshold found none, take the lowest
        if not remove_candidates:
            worst_idx = min(token_scores, key=token_scores.get)
            remove_candidates.add(worst_idx)

        # Stackable cap: max 2 removals per call (multiple calls strip more)
        MAX_REMOVE_PER_CALL = 2
        if len(remove_candidates) > MAX_REMOVE_PER_CALL:
            ranked = sorted(remove_candidates, key=lambda i: token_scores[i])
            remove_indices = set(ranked[:MAX_REMOVE_PER_CALL])
        else:
            remove_indices = remove_candidates

        removed_tokens = [ctx[i] for i in sorted(remove_indices)]
        self.context_tokens = [t for i, t in enumerate(ctx)
                               if i not in remove_indices]

        info["review_filtered"] = len(remove_indices)
        info["review_confidence"] = conf
        info["review_candidates"] = len(remove_candidates)
        info["review_removed"] = removed_tokens

        # Activation transform: suppress bottom 10% of weakly activated nodes
        if self._wm and self._wm._ctx_activation:
            activations = self._wm._ctx_activation
            if len(activations) > 1:
                sorted_acts = sorted(activations.items(), key=lambda x: x[1])
                n_suppress = max(1, len(sorted_acts) // 10)  # bottom 10%
                suppressed = 0
                for nid, _val in sorted_acts[:n_suppress]:
                    del activations[nid]
                    suppressed += 1
                if suppressed:
                    self._wm._ctx_emb_dirty = True
                info["review_suppressed"] = suppressed

        return 0.0

    def _do_evaluate(self, info: dict) -> float:
        """Evaluate: AN forward pass on answer tokens, remove lowest-scored.

        Inverse of review — review removes weakest context token by WM signal,
        evaluate removes weakest answer token by AN learned interpretation.
        Narrows the answer field so submit picks from higher-quality candidates.
        Removes one answer token per call.
        """
        if not self._pending_answers or not self._an or not self._wm:
            info["evaluate_empty"] = True
            return -0.1

        candidates = self._pending_answers["candidates"]
        if len(candidates) <= 1:
            info["evaluate_too_few"] = True
            return -0.1

        # Run scoring AN forward pass: answer tokens as options, full live context
        opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
        ctx_t, opt_t = self._get_scoring_state(
            opt_tokens, context_tokens=self.context_tokens)

        scorer = self._scoring_an or self._an
        with torch.no_grad():
            logits, value = scorer((ctx_t, opt_t))

        # Remove the lowest-scored answer token
        worst_idx = logits.argmin().item()
        removed_token = candidates[worst_idx]

        # Update candidates list
        old_correct_idx = self._pending_answers["correct_idx"]
        new_candidates = [c for i, c in enumerate(candidates) if i != worst_idx]

        # Recalculate correct_idx after removal
        if worst_idx == old_correct_idx:
            # Removed the correct answer — correct_idx becomes invalid
            new_correct_idx = -1
        elif worst_idx < old_correct_idx:
            new_correct_idx = old_correct_idx - 1
        else:
            new_correct_idx = old_correct_idx

        self._pending_answers["candidates"] = new_candidates
        self._pending_answers["correct_idx"] = new_correct_idx

        # Remove from context_tokens
        # Find and remove first occurrence of the removed token in context
        # (only from the answer portion, not question tokens)
        new_ctx = []
        removed = False
        for t in self.context_tokens:
            if t == removed_token and not removed:
                removed = True
                continue
            new_ctx.append(t)
        self.context_tokens = new_ctx

        info["evaluate_removed"] = removed_token
        info["evaluate_remaining"] = len(new_candidates)
        info["evaluate_logits"] = logits.tolist()

        # Activation transform: suppress activation of removed answer token(s)
        if self._wm and self._wm._ctx_activation:
            wm = self._wm
            suppressed = 0
            for word in removed_token.split():
                tid = wm.vocab.get(word)
                if tid is not None and tid in wm._ctx_activation:
                    del wm._ctx_activation[tid]
                    suppressed += 1
            if suppressed:
                wm._ctx_emb_dirty = True
            info["evaluate_suppressed"] = suppressed

        return 0.0

    # Base reward for attempting content selection (even if wrong).
    # Must offset the wrong-answer penalty (-1.0) so that at random
    # accuracy (20% on 5-choice), expected submit reward is positive:
    #   0.2 * (1.0 + 2.0) + 0.8 * (1.0 - 1.0) = +0.6
    # This ensures the AN discovers optionState→submit before needing
    # to optimize accuracy. Correct answers still get a large bonus.
    ATTEMPT_REWARD = 0.0

    def _do_submit(self, info: dict) -> float:
        """Submit: WM-scored answer selection using AN scoring head.

        Computes WM signals for each answer option, normalizes channels,
        then scores them using the AN's scoring_head MLP (trained via CE
        loss with separate optimizer). Falls back to equal-sum if unavailable.
        """
        if self._pending_answers and self._wm:
            ans = self._pending_answers
            candidates = ans["candidates"]
            correct_idx = ans["correct_idx"]
            correct_answer = ans["correct_answer"]

            # Pass full context (question + options) to the WM. The WM
            # handles self-exclusion internally: graph channels use
            # per-option filtered context, positional channels (sliding
            # window) use full context. This lets the sliding window find
            # chains among option tokens — critical for ordinal questions
            # where the question itself has no sequence-member tokens.
            opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
            scoring_ctx = list(self.context_tokens)
            ctx_t, opt_t = self._get_scoring_state(
                opt_tokens, context_tokens=scoring_ctx)

            # Select using scoring AN transformer forward pass on content options.
            # Separate transformer trained via CE loss — self-attention compares
            # options against each other and context for content discrimination.
            scorer = self._scoring_an or self._an
            if opt_t is not None and opt_t.numel() > 0:
                with torch.no_grad():
                    logits, _ = scorer.forward((ctx_t.unsqueeze(0), opt_t.unsqueeze(0)))
                    wm_signal = logits.squeeze(0)
                selected_idx = wm_signal.argmax().item()
            else:
                selected_idx = 0
                wm_signal = None

            # Store submit context for channel weight training
            if opt_t is not None:
                self._last_submit_data = {
                    "ctx_t": ctx_t.detach(),
                    "opt_t": opt_t.detach(),
                    "correct_idx": correct_idx,
                }

            selected_option = candidates[selected_idx]
            correct = (selected_idx == correct_idx)

            info["correct"] = correct
            info["content_selected"] = selected_option
            info["content_options"] = candidates
            info["wm_signal"] = wm_signal.tolist() if wm_signal is not None else []
            if hasattr(self, '_last_submit_data') and self._last_submit_data:
                info["submit_data"] = self._last_submit_data
                self._last_submit_data = None

            base_reward = self._on_content_selected(
                selected_idx, selected_option, info)

            conf = self._get_confidence()
            if correct:
                reward = self.ATTEMPT_REWARD + base_reward * (0.7 + 0.6 * conf)
            else:
                reward = self.ATTEMPT_REWARD + base_reward * (0.5 + conf)

            # Control-count scaling: more controls used amplifies outcome.
            # Right answer after enrichment = bigger reward (effort paid off).
            # Wrong answer after enrichment = bigger penalty (wasted effort).
            n_controls = self._controls_before_submit
            if n_controls > 0:
                scale = 1.0 + 0.1 * n_controls
                # Scale the outcome portion (not ATTEMPT_REWARD)
                outcome = reward - self.ATTEMPT_REWARD
                reward = self.ATTEMPT_REWARD + outcome * scale
            info["controls_before_submit"] = n_controls

            # Reset for next round
            self._pending_answers = None
            self._pending_selection = None
            self._pending_content = []
            self._pending_correct_idx = -1
            self._pending_confidences = []
            self._has_retrieved = False
            self._queried_this_round = False
            self._enrichment_count = 0
            self._controls_before_submit = 0
            self._steps_this_round = 0
            self._per_control_cost = {}
            info["new_question"] = True
            self._setup_generate_round()  # D6+: pre-load buffers for next round

            return reward

        # No pending answers — submitted without optionState.
        # D6+ generate mode: grade output_buffer against correct answer.
        if self._is_generate_mode():
            reward = self._grade_generate_submit(info)
            # Reset round counters
            self._pending_answers = None
            self._pending_selection = None
            self._pending_content = []
            self._pending_correct_idx = -1
            self._pending_confidences = []
            self._has_retrieved = False
            self._queried_this_round = False
            self._enrichment_count = 0
            self._controls_before_submit = 0
            self._steps_this_round = 0
            self._per_control_cost = {}
            info["new_question"] = True
            self._setup_generate_round()  # D6+: pre-load buffers for next round
            return reward

        # No pending answers — submitted without optionState.
        # Let the subclass decide correctness and reward.
        if hasattr(self, '_on_content_selected'):
            info["empty_submit"] = True
            bare = (self._controls_before_submit == 0)
            info["bare_submit"] = bare
            base_reward = self._on_content_selected(-1, "", info)
            correct = info.get("correct", False)
            # Ensure every submit counts as an attempt for accuracy tracking
            if info.get("content_selected") is None:
                info["content_selected"] = "submit"

            # Apply same reward formula as optionState path
            conf = self._get_confidence()
            if correct:
                reward = self.ATTEMPT_REWARD + base_reward * (0.7 + 0.6 * conf)
            else:
                reward = self.ATTEMPT_REWARD + base_reward * (0.5 + conf)

            n_controls = self._controls_before_submit
            if n_controls > 0:
                scale = 1.0 + 0.1 * n_controls
                outcome = reward - self.ATTEMPT_REWARD
                reward = self.ATTEMPT_REWARD + outcome * scale

            # Reset round counters
            self._steps_this_round = 0
            self._controls_before_submit = 0
            self._per_control_cost = {}
            info["new_question"] = True
            return reward

        # Fallback: standard submit for non-content envs
        self.submitted = True
        info["output"] = list(self.output_buffer)
        return self._on_submit(info)

    def _get_num_submit(self) -> int:
        """How many options to submit. Override in subclasses for multi-select."""
        return 1

    _MAX_ABSORB_PER_EPISODE = 3

    def _do_absorb(self, info: dict) -> float:
        """Absorb context content into WM, weighted by confidence.

        Escalating cost per absorb call. Capped at _MAX_ABSORB_PER_EPISODE —
        after that, absorb is a no-op (selected but does nothing).
        """
        self._absorb_count += 1

        # Past cap: no-op, no cost (AN learns it's wasted)
        if self._absorb_count > self._MAX_ABSORB_PER_EPISODE:
            info["absorb_capped"] = True
            return 0.0

        # Escalating cost: -0.05 * call number (1st=-0.05, 2nd=-0.10, ...)
        escalating_cost = -0.05 * self._absorb_count

        if not self._wm:
            return escalating_cost

        content = self._get_absorbable_content()
        if not content:
            return escalating_cost

        # Stackable cap: sample 15 tokens per absorb call
        import random as _rng
        if len(content) > 15:
            content = _rng.sample(content, 15)

        # Measure novelty BEFORE absorption
        novelty = self._measure_novelty(content)
        info["novelty"] = novelty

        w = self._get_absorb_weight()
        self._wm.observe_sequence(content, weight_multiplier=w, edge_sample_rate=0.25)
        info["absorbed"] = content
        info["absorb_weight"] = w

        # Activation transform: activate absorbed tokens + strengthen edges
        # for currently activated nodes weighted by confidence
        wm = self._wm
        # Pass absorbed content through activate_context
        wm.activate_context(content)
        info["absorb_activated"] = len(content)

        # Strengthen edges between currently activated nodes, weighted by confidence
        if wm._ctx_activation:
            activated_ids = list(wm._ctx_activation.keys())
            strengthened = 0
            for i in range(len(activated_ids)):
                for j in range(i + 1, min(i + 10, len(activated_ids))):
                    a, b = activated_ids[i], activated_ids[j]
                    if b in wm._neighbors.get(a, set()):
                        # Boost edge weight directly — edges are [weight, dist, count, recency]
                        boost = w * 0.1  # small boost proportional to confidence
                        edge_ab = wm._edges.get((a, b))
                        if edge_ab:
                            edge_ab[0] += boost
                            strengthened += 1
                        edge_ba = wm._edges.get((b, a))
                        if edge_ba:
                            edge_ba[0] += boost
                            strengthened += 1
            info["absorb_strengthened"] = strengthened
            wm._ctx_emb_dirty = True

        return self._on_absorb(content, w, info) + escalating_cost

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
        """Inject answer options into context. No AN forward pass.

        optionState loads env-provided answer options and appends them
        directly to context_tokens. The AN then uses workflow controls
        (decompose, review, retrieve) to refine the context before
        submitting. Submit reads the highest-activated answer token
        from the WM signal to determine the selection.

        At D9+: optionState is disabled (no MC options). The AN must
        generate answers autonomously. Returns small penalty to teach
        the AN not to call optionState at high difficulties.
        """
        # D9+: no MC options — AN must generate, not select
        d = getattr(self, 'difficulty', 1)
        if d >= 9:
            info["option_state_blocked"] = True
            info["generate_mode"] = True
            return -0.2  # teach AN to skip optionState at D9+

        content_opts, correct_idx = self._get_content_options()
        if not content_opts:
            info["option_state_empty"] = True
            return -0.1

        # Trim options based on difficulty: D1=2, D2=3, D3=4, D4=5, D5+=all
        content_opts, correct_idx, old_to_new = self._trim_options_for_difficulty(
            content_opts, correct_idx)

        # NOTE: Do NOT mutate env-level index attributes (_answer_correct_idx,
        # _answerable_indices, _unknown_idx) here. The trimmed correct_idx lives
        # in _pending_answers only. Mutating env state corrupts subsequent
        # _get_content_options() calls if optionState is called twice in one round.

        correct_answer = content_opts[correct_idx]
        candidates = list(content_opts)

        # If already loaded, remove previous candidates to avoid stacking
        if self._pending_answers:
            old_candidates = self._pending_answers.get("candidates", [])
            if old_candidates:
                old_set = set(old_candidates)
                # Remove old candidates from end of context (they were appended)
                trimmed = list(self.context_tokens)
                for c in reversed(old_candidates):
                    if trimmed and trimmed[-1] == c:
                        trimmed.pop()
                self.context_tokens = trimmed

        # Inject raw answer tokens into context
        self.context_tokens = self.context_tokens + candidates

        # Store answer metadata for submit
        self._pending_answers = {
            "candidates": candidates,
            "correct_idx": correct_idx,
            "correct_answer": correct_answer,
        }

        info["option_state_loaded"] = True
        info["num_candidates"] = len(candidates)
        info["candidates"] = candidates
        info["correct_answer"] = correct_answer
        return 0.0

    # ── Phase 2: AN-directed query implementations ──

    def _do_query_direct(self, info: dict) -> float:
        """Compute graph-based per-option channels on demand.

        Fills: ch3 (edge_affinity), ch5 (neighbor_overlap),
               ch10 (absolute_affinity), ch11 (option_familiarity).
        Also enriches context with top-scoring options.
        """
        if not self._wm:
            return -0.1

        content_opts, _ = self._get_content_options()
        if not content_opts:
            info["query_direct_empty"] = True
            return -0.1

        ctx = self.context_tokens or []
        opt_toks = [[t] for t in content_opts]

        ch3 = self._wm.compute_edge_affinity(ctx, opt_toks)
        ch5 = self._wm.compute_neighbor_overlap(ctx, opt_toks)
        ch10 = self._wm.compute_absolute_affinity(ctx, opt_toks)
        ch11 = self._wm.compute_option_familiarity(opt_toks)
        self._wm.set_channel_override(3, ch3)
        self._wm.set_channel_override(5, ch5)
        self._wm.set_channel_override(10, ch10)
        self._wm.set_channel_override(11, ch11)

        # Enrich context with top options by combined graph signal
        scores = [(ch3[i] + ch5[i] + ch10[i], opt)
                  for i, opt in enumerate(content_opts)]
        scores.sort(reverse=True)
        self.context_tokens = self.context_tokens + ["graph:"] + [
            opt for _, opt in scores[:3]]

        info["query_direct_computed"] = True
        info["query_direct_channels"] = [3, 5, 10, 11]

        # First query this round gets intrinsic reward
        self._queried_this_round = True
        return 0.0  # queries are free — value comes from accuracy improvement

    def _do_query_compare(self, info: dict) -> float:
        """Compare combinatorial pairs of context tokens for equivalence.

        Tests pairs (and triples) of content tokens in context against
        each other using WM signals: shared sequences, edge weight, and
        neighbor overlap. Pairs scoring above threshold are appended to
        context as confirmed equivalences for downstream use by decompose,
        rephrase, and optionState.
        """
        import random as _rng
        from itertools import combinations

        if not self._wm:
            return -0.1

        # Filter to substantive content tokens — skip operators, punctuation,
        # and structural tokens that co-occur with everything
        _structural = {"?", "??", "???", "_", "__", "=", "+", "-", "*", "/",
                       ":", ",", ".", "!", "(", ")", "options:", "equiv:",
                       "recency:", "TRUE", "FALSE"}
        content = [t for t in self.context_tokens
                   if t and t not in ALL_CONTROL_TOKENS
                   and t not in _structural and len(t) >= 1]
        if len(content) < 2:
            info["query_compare_empty"] = True
            return -0.1

        wm = self._wm
        combos = list(combinations(content, 2))
        if len(content) >= 3:
            combos.extend(combinations(content, 3))
        # Stackable cap: 10 pairs per call
        if len(combos) > 10:
            combos = _rng.sample(combos, 10)

        threshold = 0.5
        equiv_pairs = []
        exclude = set(self.context_tokens)

        for combo in combos:
            tokens = list(combo)
            # All tokens must be in WM vocab
            if not all(t in wm.vocab for t in tokens):
                continue

            ids = [wm.vocab[t] for t in tokens]

            # Score 1: Shared sequences (do these tokens co-occur?)
            seq_sets = [wm._token_sequences.get(tid, set()) for tid in ids]
            shared = seq_sets[0]
            for s in seq_sets[1:]:
                shared = shared & s
            seq_score = min(len(shared) / max(len(seq_sets[0]), 1), 1.0)

            # Score 2: Edge weight (direct connection strength)
            edge_total = 0.0
            edge_count = 0
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    edge_total += wm._get_raw_edge_weight(ids[i], ids[j])
                    edge_count += 1
            edge_score = min(edge_total / max(edge_count, 1), 1.0)

            # Score 3: Neighbor overlap (structural similarity)
            nb_sets = [wm._neighbors.get(tid, set()) for tid in ids]
            if all(nb_sets):
                shared_nb = nb_sets[0]
                for s in nb_sets[1:]:
                    shared_nb = shared_nb & s
                union_nb = nb_sets[0]
                for s in nb_sets[1:]:
                    union_nb = union_nb | s
                nb_score = len(shared_nb) / max(len(union_nb), 1)
            else:
                nb_score = 0.0

            # Combined score (weighted average)
            score = 0.4 * seq_score + 0.3 * edge_score + 0.3 * nb_score

            if score >= threshold:
                equiv_pairs.append((score, tokens))
                if len(equiv_pairs) >= 10:
                    break

        # Add confirmed equivalences to context as structured annotations.
        # The equivalence relationship is new information even if the
        # individual tokens are already in context. Format: "equiv: A B"
        # groups tell downstream tokens (decompose, rephrase) which tokens
        # are connected.
        added_annotations = []
        if equiv_pairs:
            equiv_pairs.sort(reverse=True)
            seen_pairs = set()
            for score, tokens in equiv_pairs:
                pair_key = tuple(sorted(tokens))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                added_annotations.append(tokens)
                if len(added_annotations) >= 5:
                    break

        if added_annotations:
            addition = ["equiv:"]
            for tokens in added_annotations:
                addition.extend(tokens)
            self.context_tokens = self.context_tokens + addition

        info["query_compare_computed"] = True
        info["query_compare_pairs_tested"] = len(combos)
        info["query_compare_equiv_found"] = len(equiv_pairs)
        info["query_compare_annotations"] = added_annotations

        self._queried_this_round = True
        return 0.0

    def _do_query_sequence(self, info: dict) -> float:
        """Compute sequence/relevance-based per-option channels on demand.

        Fills: ch0 (blended), ch1 (outside), ch2 (match_count),
               ch4 (unpositioned), ch9 (coverage), ch12 (seq_cooccurrence).
        Also enriches context with top-scoring options.
        """
        if not self._wm:
            return -0.1

        content_opts, _ = self._get_content_options()
        if not content_opts:
            info["query_sequence_empty"] = True
            return -0.1

        ctx = self.context_tokens or []
        opt_toks = [[t] for t in content_opts]
        flat_opts = content_opts

        # Channels 0-2: from query_token_relevance_rich
        rich = self._wm.query_token_relevance_rich(
            flat_opts, context_tokens=ctx)
        blended = rich["blended"]
        max_b = max(blended) if blended else 1.0
        if max_b > 0:
            blended = [b / (max_b + 1e-8) for b in blended]
        self._wm.set_channel_override(0, blended)

        outside = rich["outside"]
        max_o = max(outside) if outside else 1.0
        if max_o > 0:
            outside = [o / (max_o + 1e-8) for o in outside]
        self._wm.set_channel_override(1, outside)

        self._wm.set_channel_override(2, rich["match_count"])

        # Channel 4: unpositioned relevance
        unpos = self._wm.query_token_relevance_unpositioned(
            flat_opts, context_tokens=ctx)
        max_u = max(unpos) if unpos else 1.0
        if max_u > 0:
            unpos = [u / (max_u + 1e-8) for u in unpos]
        self._wm.set_channel_override(4, unpos)

        # Channel 9: option coverage
        self._wm.set_channel_override(
            9, self._wm.compute_option_coverage(opt_toks))

        # Channel 12: sequence co-occurrence
        ch12 = self._wm.compute_sequence_cooccurrence(ctx, opt_toks)
        self._wm.set_channel_override(12, ch12)

        # Enrich context with top options by combined sequence signal
        scores = [(blended[i] + ch12[i], opt)
                  for i, opt in enumerate(content_opts)]
        scores.sort(reverse=True)
        self.context_tokens = self.context_tokens + ["sequence:"] + [
            opt for _, opt in scores[:3]]

        info["query_sequence_computed"] = True
        info["query_sequence_channels"] = [0, 1, 2, 4, 9, 12]

        self._queried_this_round = True
        return 0.0  # queries are free — value comes from accuracy improvement

    # ── Activation manipulation controls ──

    def _do_focus(self, info: dict) -> float:
        """Remove bottom 50% of activated nodes each call.

        Stackable: 1 call = 50% removed, 2 calls = 75%, 3 calls = 87.5%.
        Removes weakly-activated corpus noise so that activation-dependent
        channels compute tighter, more discriminative signals.
        """
        if not self._wm:
            return -0.1

        wm = self._wm
        act = wm._ctx_activation
        if len(act) <= 10:
            info["focus_skip"] = "already_small"
            return -0.05  # nothing to prune

        before = len(act)
        # Remove bottom 50% of activations (stackable: 2 calls = 75% removed)
        sorted_act = sorted(act.items(), key=lambda x: x[1], reverse=True)
        keep_count = max(len(sorted_act) // 2, 1)
        keep = {nid for nid, _ in sorted_act[:keep_count]}
        pruned = [nid for nid in list(act.keys()) if nid not in keep]
        for nid in pruned:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["focus_before"] = before
        info["focus_after"] = len(act)
        info["focus_pruned"] = len(pruned)
        return -0.05  # small cost

    def _do_suppress(self, info: dict) -> float:
        """Remove answer option tokens from activation state.

        When optionState loads answer options into context_tokens, those
        tokens become activated. For domains where the correct answer is
        NOT in the original context (e.g., Sequence: "Jan Feb Mar → April"),
        this self-activation biases channels 6/12/20/28 toward wrong answers
        that happen to appear in context. Suppress cleans this contamination.
        """
        if not self._wm:
            return -0.1

        wm = self._wm
        ans = self._pending_answers
        if not ans:
            info["suppress_skip"] = "no_answers"
            return -0.05

        candidates = ans.get("candidates", [])
        suppressed = 0
        for token in candidates:
            nid = wm.vocab.get(token)
            if nid is not None and nid in wm._ctx_activation:
                del wm._ctx_activation[nid]
                wm._ctx_activation_count.pop(nid, None)
                suppressed += 1

        if suppressed:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["suppress_count"] = suppressed
        info["suppress_candidates"] = len(candidates)
        return -0.05

    def _do_boost(self, info: dict) -> float:
        """Spread activation one hop outward, adding up to 20 nodes per call.

        Stackable: each call adds 20 new neighbor nodes at decayed weight
        (parent × 0.5). Multiple calls expand the frontier progressively.
        """
        if not self._wm:
            return -0.1

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["boost_skip"] = "no_activation"
            return -0.05

        # Collect neighbors of currently activated nodes
        new_activations = {}
        for nid, act_val in list(act.items()):
            if act_val < 0.01:
                continue
            decayed = act_val * 0.5
            for nb_id in wm._neighbors.get(nid, set()):
                if nb_id not in act:
                    # Keep the strongest propagation if multiple parents
                    if nb_id not in new_activations or new_activations[nb_id] < decayed:
                        new_activations[nb_id] = decayed

        # Cap at 20 new nodes per call (stackable: multiple calls expand further)
        max_add = 20
        added = 0
        if new_activations:
            # Sort by activation strength, add strongest first
            sorted_new = sorted(new_activations.items(), key=lambda x: x[1], reverse=True)
            for nb_id, nb_act in sorted_new:
                if added >= max_add:
                    break
                act[nb_id] = nb_act
                added += 1

        if added:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["boost_added"] = added
        info["boost_total"] = len(act)
        return -0.05

    def _do_dampen(self, info: dict) -> float:
        """Reduce all activation weights by a decay factor (0.7).

        Scales down every activation value without removing any nodes.
        Stackable: 3 calls = 0.343x original. Creates headroom for
        subsequent boost/retrieve to have more relative impact.

        Prunes nodes that decay below 0.01 threshold.
        """
        if not self._wm:
            return -0.1

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["dampen_skip"] = "no_activation"
            return -0.05

        decay = 0.7
        before = len(act)
        to_remove = []
        for nid in act:
            act[nid] *= decay
            if act[nid] < 0.01:
                to_remove.append(nid)

        for nid in to_remove:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["dampen_decay"] = decay
        info["dampen_pruned"] = len(to_remove)
        info["dampen_remaining"] = len(act)
        return -0.05

    def _do_prune(self, info: dict) -> float:
        """Decay weak edges around activated nodes.

        For each activated node, find edges below median weight and
        decay them by 0.5x. Stackable: 2 calls = 0.25x on weak edges,
        3 calls = 0.125x. Edges that decay below 0.01 are removed.

        Caps at 20 activated nodes sampled per call for fixed cost.
        """
        if not self._wm:
            return -0.1

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["prune_skip"] = "no_activation"
            return -0.05

        import random as _rng

        # Sample up to 20 activated nodes
        act_items = list(act.items())
        if len(act_items) > 20:
            act_items = sorted(act_items, key=lambda x: x[1], reverse=True)[:20]

        decayed_count = 0
        removed_count = 0

        for nid, _ in act_items:
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue

            # Get edge weights for this node's neighbors
            edge_weights = []
            for nb_id in nbs:
                edge = wm._edges.get((nid, nb_id))
                if edge:
                    edge_weights.append(edge[0])

            if not edge_weights:
                continue

            # Median weight — edges below this are "weak"
            edge_weights.sort()
            median = edge_weights[len(edge_weights) // 2]

            # Decay edges below median by 0.5x
            for nb_id in list(nbs):
                edge = wm._edges.get((nid, nb_id))
                if edge and edge[0] < median:
                    edge[0] *= 0.5
                    decayed_count += 1
                    # Remove if decayed below threshold
                    if edge[0] < 0.01:
                        del wm._edges[(nid, nb_id)]
                        nbs.discard(nb_id)
                        # Remove reverse edge too
                        rev = wm._edges.get((nb_id, nid))
                        if rev:
                            del wm._edges[(nb_id, nid)]
                            wm._neighbors.get(nb_id, set()).discard(nid)
                        removed_count += 1

        if decayed_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["prune_decayed"] = decayed_count
        info["prune_removed"] = removed_count
        info["prune_nodes_checked"] = len(act_items)
        return -0.05

    def _do_scatter(self, info: dict) -> float:
        """Lightly activate random WM nodes.

        Adds 10 random nodes at 0.1 weight. Stackable: multiple calls
        add more random nodes. Introduces exploratory signal that may
        connect to answer tokens through unexpected paths, enriching
        channels like activated_edge_sum and pivot_affinity.
        """
        if not self._wm:
            return -0.1

        import random as _rng

        wm = self._wm
        vocab_size = len(wm.vocab)
        if vocab_size < 20:
            info["scatter_skip"] = "vocab_too_small"
            return -0.05

        # Sample 10 random node IDs
        _SCATTER_N = 10
        _SCATTER_WEIGHT = 0.1
        all_ids = list(wm.vocab.values())
        added = 0
        for _ in range(_SCATTER_N * 2):  # oversample to skip already-activated
            nid = _rng.choice(all_ids)
            if nid not in wm._ctx_activation:
                wm._ctx_activation[nid] = _SCATTER_WEIGHT
                added += 1
            if added >= _SCATTER_N:
                break

        if added:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["scatter_added"] = added
        info["scatter_total_activated"] = len(wm._ctx_activation)
        return -0.05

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
        """Called after absorption. Reward-neutral (0.0).

        Absorb's value comes from improving WM signal for future decisions,
        not from immediate reward. The -0.1 enrichment cost still applies
        to prevent spam.
        """
        return 0.0

    def _on_skip(self, info: dict) -> float:
        """Called on skip. Return reward."""
        return 0.0

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return (options_list, correct_idx) for content selection.
        Override in subclasses that use optionState."""
        return [], 0

    # ── D6+ Generate-Mode Bridge ──
    # Universal progression from MC selection to free generation.
    # Subclasses only need to override _get_generate_answer() to opt in.
    #
    # D6: Assisted generate — correct answer pre-loaded into output_buffer.
    #     AN just calls submit. Teaches: "submit after generate works."
    # D7: Generate + verify — correct answer seeded into working_buffer.
    #     AN must call generate, then submit. TextGen sees the answer in
    #     its prompt, so output likely contains it.
    # D8: Free generate — no seeding. AN calls generate with natural
    #     context, submit graded by contained match.
    # D9: No MC options ever shown. AN must retrieve → generate → submit.
    #     Correct answer must appear in output. Full autonomy.
    # D10: Exact match required. Highest precision.

    def _get_generate_answer(self) -> str | None:
        """Return the correct answer string for generate-mode grading.

        Default: derive from _get_content_options(). Subclasses with a
        stored correct_answer attribute can override for efficiency.
        Returns None if no answer is available (disables generate mode).
        """
        opts, ci = self._get_content_options()
        if opts and 0 <= ci < len(opts):
            return opts[ci]
        return None

    def _is_generate_mode(self) -> bool:
        """True when env uses generate-mode submit grading. Default: False.

        Envs that use TextGen grading must override this to opt in.
        MC-only envs never enter generate mode regardless of difficulty.
        """
        return False

    def _setup_generate_round(self):
        """Pre-load buffers for D6+ generate mode after a new question.

        Called automatically by subclasses that opt into generate mode.
        D6: answer → output_buffer (AN just submits)
        D7: answer → working_buffer (AN must generate, answer in prompt)
        D8+: nothing pre-loaded (AN generates from scratch)
        """
        d = getattr(self, 'difficulty', 1)
        if d < 6:
            return

        answer = self._get_generate_answer()
        if answer is None:
            return

        answer_tokens = answer.split() if ' ' in answer else [answer]

        if d == 6:
            # D6: pre-load answer into output buffer — AN just submits
            self.output_buffer = list(answer_tokens)
        elif d == 7:
            # D7: seed answer into working buffer — TextGen sees it in prompt
            self.working_buffer = self.working_buffer + ["answer:"] + answer_tokens
            self.output_buffer = []
        else:
            # D8+: nothing pre-loaded — AN generates from scratch
            self.output_buffer = []

    def _grade_generate_submit(self, info: dict) -> float:
        """Grade a generate-mode submit. Called by _do_submit when D6+.

        Returns reward. Sets info["correct"], info["generated"], etc.
        Advances the round via _on_content_selected(-1, ...).
        """
        d = getattr(self, 'difficulty', 1)
        answer = self._get_generate_answer()
        if answer is None:
            info["correct"] = False
            return self._on_content_selected(-1, "", info)

        generated = self.output_buffer
        gen_lower = " ".join(t.lower() for t in generated)
        answer_lower = answer.lower()

        if d >= 10:
            # D10: exact match
            correct = gen_lower.strip() == answer_lower.strip()
        elif d >= 9:
            # D9: contained match, no options ever shown
            correct = answer_lower in gen_lower
        else:
            # D6-D8: contained match (lenient)
            correct = answer_lower in gen_lower

        info["correct"] = correct
        info["generated"] = list(generated)
        info["expected"] = answer
        info["generate_difficulty"] = d

        # Route through _on_content_selected to advance round + track stats.
        # Pass "" as option since there's no MC selection.
        base_reward = self._on_content_selected(-1, answer if correct else "", info)

        # Bonus scaling for higher generate tiers
        if correct:
            if d >= 10:
                reward = base_reward * 1.5  # precision bonus
            elif d >= 9:
                reward = base_reward * 1.2  # autonomy bonus
            else:
                reward = base_reward
        else:
            # Softer penalty at D6-D7 (learning bridge)
            if d <= 7:
                reward = max(base_reward, -0.3)
            else:
                reward = base_reward

        return reward

    def _trim_options_for_difficulty(self, options: list[str], correct_idx: int
                                     ) -> tuple[list[str], int, dict | None]:
        """Reduce option count at lower difficulties: D1=2, D2=3, D3=4, D4+=all.

        Keeps the correct answer and randomly samples distractors to fill.
        Returns (trimmed_options, new_correct_idx, old_to_new_index_map).
        old_to_new is None when no trimming occurs, otherwise maps
        original indices to their positions in the trimmed list.
        """
        import random
        difficulty = getattr(self, 'difficulty', 4)
        max_opts = {1: 2, 2: 3, 3: 4, 4: 5}.get(difficulty, len(options))
        if len(options) <= max_opts:
            return options, correct_idx, None

        correct_answer = options[correct_idx]
        distractor_indices = [i for i in range(len(options)) if i != correct_idx]
        keep_indices = random.sample(distractor_indices, max_opts - 1)
        # Place correct answer at random position
        new_pos = random.randint(0, max_opts - 1)
        kept_distractors = [options[i] for i in keep_indices]
        trimmed = list(kept_distractors)
        trimmed.insert(new_pos, correct_answer)

        # Build old→new index mapping
        old_to_new = {correct_idx: new_pos}
        new_idx = 0
        for old_idx in keep_indices:
            if new_idx == new_pos:
                new_idx += 1  # skip the slot where correct answer was inserted
            old_to_new[old_idx] = new_idx
            new_idx += 1

        return trimmed, new_pos, old_to_new

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Handle content option selection. Return reward.
        Override in subclasses that use optionState."""
        return 0.0

    def _on_done(self, info: dict):
        """Called when episode ends. Add summary stats to info."""
        pass

    def _get_correct_idx(self) -> int:
        """Return index of the correct control action.

        Default policy: query tokens (if channels disabled) → retrieve → optionState.
        Override in subclass for different workflows.
        """
        # If WM channels are attenuated or disabled and query tokens haven't
        # filled them yet, prefer calling the appropriate query token first
        channels_need_query = False
        if self._wm:
            if self._wm._disabled_channels:
                channels_need_query = True
            if self._wm._channel_attenuation < 1.0:
                channels_need_query = True
        if channels_need_query:
            all_ch = set(range(13))
            unfilled = all_ch - set(self._wm._channel_overrides.keys())
            if unfilled:
                # Map disabled channels to query tokens that fill them
                query_map = {
                    # query_direct fills: ch3, ch5, ch10, ch11
                    3: CTRL_QUERY_DIRECT, 5: CTRL_QUERY_DIRECT,
                    10: CTRL_QUERY_DIRECT, 11: CTRL_QUERY_DIRECT,
                    # query_sequence fills: ch0, ch1, ch2, ch4, ch9, ch12
                    0: CTRL_QUERY_SEQUENCE, 1: CTRL_QUERY_SEQUENCE,
                    2: CTRL_QUERY_SEQUENCE, 4: CTRL_QUERY_SEQUENCE,
                    9: CTRL_QUERY_SEQUENCE, 12: CTRL_QUERY_SEQUENCE,
                    # query_compare fills: ch6, ch7, ch8
                    6: CTRL_QUERY_COMPARE, 7: CTRL_QUERY_COMPARE,
                    8: CTRL_QUERY_COMPARE,
                }
                for ch_idx in sorted(unfilled):
                    qt = query_map.get(ch_idx)
                    if qt:
                        for i, opt in enumerate(self.options):
                            if opt == qt:
                                return i

        # If retrieve is available and hasn't been called yet, prefer it
        if not self._has_retrieved:
            for i, opt in enumerate(self.options):
                if opt == CTRL_RETRIEVE:
                    return i
        # If content is pending, prefer submit (selects via confidence)
        if self._pending_content:
            for i, opt in enumerate(self.options):
                if opt == CTRL_SUBMIT:
                    return i
        # Otherwise, prefer optionState (loads content for submit)
        for i, opt in enumerate(self.options):
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_absorbable_content(self) -> list[str]:
        """Return tokens that would be absorbed. Override for custom content."""
        return list(self.context_tokens)

    # ── Interface ──

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"] if self.context_tokens else []

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return len(self.options)

    def render(self, screen=None) -> None:
        pass
