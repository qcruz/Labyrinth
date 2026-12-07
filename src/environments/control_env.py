"""
ControlEnv — Base class for environments using the control token architecture.

In control-token environments, the AN's option space contains ONLY control
tokens (generalized workflow primitives). Content exists in the string buffer
and is acted upon by control tokens. This separation ensures the AN learns
transferable workflow skills.

Buffer architecture:
  - token_buffer: single-token slot, written by writeText (most activated node)
  - string_buffer: accumulates tokens via appendText, generate writes here,
    environment pre-fills on reset. Cleared by clearText.
  - Tokens in string_buffer are treated as WM addresses — control tokens that
    need context information look up the corresponding WM nodes, never the text.
  - Only writeText, appendText, clearText, generate, and readActivation can place text in buffers.
  - readActivation builds string_buffer from WM activation state (nodes above cutoff).
  - Environment input activates WM but does NOT fill string_buffer. Buffer starts empty.
  - context_tokens is a property alias for string_buffer (backward compat).

All control tokens except writeText/appendText/clearText/generate operate
purely on WM activation state (_ctx_activation). They read string_buffer
tokens as addresses to find WM node IDs, but never modify the text.

Subclasses implement:
  - _on_reset(): set up initial context/state (sets context_tokens which fills string_buffer)
  - _on_control(token, info): handle each control token action, return reward
  - _get_content_options(): return (options, correct_idx) for MC selection

The base class manages:
  - Control token availability (gating)
  - Step counting and limits
  - No-response penalties
  - Cooldown for repeated tokens
  - Buffer management (string_buffer + token_buffer)
  - Confidence-weighted absorption
"""

import torch
from .base import Environment


# ── Universal Control Tokens ──
# These are registered in WM vocabulary by set_tools()

CTRL_RETRIEVE = "«retrieve»"       # Spread activation to WM neighbors
CTRL_GENERATE = "«generate»"       # Call TextGen, write to string_buffer
CTRL_REVIEW = "«review»"           # Suppress weakly-connected activations
CTRL_SUBMIT = "«submit»"           # Commit answer to environment
CTRL_ABSORB = "«absorb»"           # Observe string_buffer tokens into WM
CTRL_SKIP = "«skip»"               # Pass without acting
CTRL_OPTION_STATE = "«optionState»"  # Activate answer candidates in WM

# Phase 2: AN-directed retrieval — pure activation queries
CTRL_QUERY_DIRECT = "«query_direct»"      # Activate top-K neighbors of string_buffer tokens
CTRL_QUERY_COMPARE = "«query_compare»"    # Strengthen activation of related token pairs
CTRL_QUERY_SEQUENCE = "«query_sequence»"  # Activate sequence co-occurrence matches

# Phase 3: Sub-expression operations — pure activation
CTRL_DECOMPOSE = "«decompose»"    # Pivot-search string_buffer addresses, activate results
CTRL_REPHRASE = "«rephrase»"      # Pair-search string_buffer addresses, activate results

# Phase 5: Activation manipulation
CTRL_FOCUS = "«focus»"            # Narrow activation to top-K strongest nodes
CTRL_SUPPRESS = "«suppress»"      # Remove answer option tokens from activation
CTRL_BOOST = "«boost»"            # Spread activation one hop outward from current
CTRL_DAMPEN = "«dampen»"          # Reduce all activation weights by decay factor
CTRL_PRUNE = "«prune»"            # Decay weak edges around activated nodes
CTRL_SCATTER = "«scatter»"        # Lightly activate random WM nodes

# Phase 9: Signal processing — activation filters
CTRL_SHARPEN = "«sharpen»"        # Square activations: strong get stronger, weak get weaker
CTRL_NORMALIZE = "«normalize»"    # Rescale all activations to 0-1 range
CTRL_GATE = "«gate»"              # Hard threshold: zero everything below mean activation
CTRL_ISOLATE = "«isolate»"        # Keep only local maxima (nodes stronger than all neighbors)

# Phase 6: Text buffer manipulation
CTRL_WRITE_TEXT = "«writeText»"    # Write most-activated token to token_buffer
CTRL_APPEND_TEXT = "«appendText»"  # Move token_buffer → string_buffer
CTRL_CLEAR_TEXT = "«clearText»"    # Clear string_buffer

# Phase 7: Activation-to-buffer bridge
CTRL_READ_ACTIVATION = "«readActivation»"  # Build string_buffer from WM activation state

# Phase 8: Edge-aware queries
CTRL_QUERY_EDGE = "«query_edge»"  # Activate neighbors with high connection_strength + edge_activation

# Phase 10: Combination controls — multi-step activation operations
CTRL_AMPLIFY = "«amplify»"        # gate + boost: threshold then spread survivors 1 hop
CTRL_CONTRAST = "«contrast»"      # isolate + dampen: keep peaks, decay non-peaks further
CTRL_SWEEP = "«sweep»"            # retrieve + suppress: spread then remove option tokens
CTRL_REFINE = "«refine»"          # prune + gate: decay weak edges then zero weak activations
CTRL_PROBE = "«probe»"            # query_direct + boost: 2-hop neighbor exploration in one step
CTRL_CONVERGE = "«converge»"      # re-weight activations by fan-in from other activated nodes
CTRL_WRITE_TOP = "«writeTop»"     # write top-1 activation directly to string_buffer (single step)
CTRL_READ_FILTERED = "«readFiltered»"  # read only convergent nodes (fan-in >= 2 from active set)

# Phase 11: Variants & new controls (S84)
CTRL_ABSORB_SELECTIVE = "«absorbSelective»"  # absorb only top-K activated tokens from buffer
CTRL_ABSORB_WEAK = "«absorbWeak»"            # absorb at fixed low weight (0.1), ignoring confidence
CTRL_QUERY_RANK = "«query_rank»"             # pick 1 token, write top-K neighbors to string_buffer
CTRL_WRITE_PIVOT = "«writePivot»"            # write token with most shared neighbors with context
CTRL_WRITE_SEQUENCE = "«writeSequence»"      # write next token from best-matching WM sequence
CTRL_GENERATE_CONSTRAINED = "«generateConstrained»"  # generate filtered to WM-known tokens
CTRL_REWIND = "«rewind»"                     # restore string_buffer to previous state
CTRL_SAMPLE_BUFFER = "«sampleBuffer»"        # sample random buffer token, activate in WM

# Phase 12: Data-transform controls (S86 A/B test)
CTRL_EQUILIBRATE = "«equilibrate»"           # rescale activations by mean edge weight to active set
CTRL_SPREAD = "«spread»"                     # 1-hop spread from top-K peaks only, edge-weighted
CTRL_BRIDGE = "«bridge»"                     # BFS shortest path between two activated clusters
CTRL_CLUSTER = "«cluster»"                   # boost nodes in tight local clusters, reduce isolates
CTRL_SORT_EDGE = "«sortByEdge»"              # rewrite activations proportional to active edge count
CTRL_CONSENSUS = "«consensus»"               # RANSAC-style consensus: keep inlier core, deactivate outliers
CTRL_HISTOGRAM = "«histogram»"               # histogram equalization on activations by edge weight bins

# Display names for logging (strip delimiters)
CTRL_DISPLAY_NAMES = {t: t.strip("«»") for t in [
    CTRL_RETRIEVE, CTRL_GENERATE, CTRL_SUBMIT,
    CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE, CTRL_QUERY_SEQUENCE,
    CTRL_DECOMPOSE, CTRL_REPHRASE,
    CTRL_FOCUS, CTRL_SUPPRESS, CTRL_BOOST, CTRL_DAMPEN, CTRL_PRUNE, CTRL_SCATTER,
    CTRL_SHARPEN, CTRL_NORMALIZE, CTRL_GATE, CTRL_ISOLATE,
    CTRL_WRITE_TEXT, CTRL_APPEND_TEXT, CTRL_CLEAR_TEXT,
    CTRL_READ_ACTIVATION, CTRL_QUERY_EDGE,
    CTRL_AMPLIFY, CTRL_CONTRAST, CTRL_SWEEP, CTRL_REFINE, CTRL_PROBE,
    CTRL_CONVERGE, CTRL_WRITE_TOP, CTRL_READ_FILTERED,
    CTRL_ABSORB_SELECTIVE, CTRL_ABSORB_WEAK, CTRL_QUERY_RANK,
    CTRL_WRITE_PIVOT, CTRL_WRITE_SEQUENCE, CTRL_GENERATE_CONSTRAINED,
    CTRL_REWIND, CTRL_SAMPLE_BUFFER,
    CTRL_EQUILIBRATE, CTRL_SPREAD,
    CTRL_BRIDGE, CTRL_CLUSTER, CTRL_SORT_EDGE, CTRL_CONSENSUS, CTRL_HISTOGRAM,
]}

ALL_CONTROL_TOKENS = [
    CTRL_RETRIEVE, CTRL_GENERATE,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE, CTRL_QUERY_SEQUENCE,
    CTRL_DECOMPOSE, CTRL_REPHRASE,
    CTRL_FOCUS, CTRL_SUPPRESS, CTRL_BOOST, CTRL_DAMPEN, CTRL_PRUNE, CTRL_SCATTER,
    CTRL_SHARPEN, CTRL_NORMALIZE, CTRL_GATE, CTRL_ISOLATE,
    CTRL_WRITE_TEXT, CTRL_APPEND_TEXT, CTRL_CLEAR_TEXT,
    CTRL_READ_ACTIVATION, CTRL_QUERY_EDGE,
    CTRL_AMPLIFY, CTRL_CONTRAST, CTRL_SWEEP, CTRL_REFINE, CTRL_PROBE,
    CTRL_CONVERGE, CTRL_WRITE_TOP, CTRL_READ_FILTERED,
    CTRL_ABSORB_SELECTIVE, CTRL_ABSORB_WEAK, CTRL_QUERY_RANK,
    CTRL_WRITE_PIVOT, CTRL_WRITE_SEQUENCE, CTRL_GENERATE_CONSTRAINED,
    CTRL_REWIND, CTRL_SAMPLE_BUFFER,
    CTRL_EQUILIBRATE, CTRL_SPREAD,
    CTRL_BRIDGE, CTRL_CLUSTER, CTRL_SORT_EDGE, CTRL_CONSENSUS, CTRL_HISTOGRAM,
]


def compute_intrinsic_reward(conf_pred: float, nov_before: float, nov_after: float,
                             growth_rate: float = 0.5) -> float:
    """Compute intrinsic reward from head predictions and WM state.

    This is the core of the self-sufficient reward loop. The reward
    combines two signals:

    1. Confidence verification: did the confidence head correctly predict
       the transition direction? Rewards accurate self-knowledge.
       - conf_pred > 0.5 predicted "moving to more familiar"
       - If novelty actually decreased (more familiar), that's correct → positive
       - If novelty increased (less familiar), confidence was wrong → negative

    2. Exploration bonus: small positive signal proportional to WM growth rate.
       Prevents the agent from staying in familiar territory forever.

    Args:
        conf_pred: Confidence head output [0,1]. >0.5 = predicted more familiar.
        nov_before: Novelty (familiarity) of state before action.
        nov_after: Novelty (familiarity) of state after action.
        growth_rate: WM growth rate [0,1] from wm.compute_growth_rate().

    Returns:
        Intrinsic reward in roughly [-1, 1] range.
    """
    # Direction: positive = moved to more familiar state
    actual_delta = nov_after - nov_before  # positive = more familiar
    predicted_more_familiar = conf_pred > 0.5

    # Confidence verification reward
    # Agreement between prediction and reality
    if predicted_more_familiar and actual_delta > 0:
        # Correctly predicted move to familiar → reward proportional to both
        conf_reward = 0.5 * conf_pred * actual_delta
    elif not predicted_more_familiar and actual_delta <= 0:
        # Correctly predicted move to unfamiliar → smaller reward
        conf_reward = 0.2 * (1.0 - conf_pred) * abs(actual_delta)
    else:
        # Wrong prediction → negative reward proportional to error magnitude
        conf_reward = -0.3 * abs(actual_delta)

    # Exploration bonus: reward WM growth (diminishes as growth slows)
    # growth_rate is 0.5 when stagnant (sigmoid neutral), >0.5 when growing
    exploration_bonus = 0.1 * max(0.0, growth_rate - 0.5)

    return conf_reward + exploration_bonus


# Default step limit before forced end
DEFAULT_MAX_STEPS = 30

# Minimum steps before submit is available (prevent instant submit)
MIN_STEPS_TO_SUBMIT = 1


class ControlEnv(Environment):
    """
    Base class for control-token environments.

    The AN picks from control tokens only. Content is in the string_buffer.
    Subclasses define what each control action does for their domain.

    Buffers:
      - string_buffer: main text buffer (env fills, generate writes, clearText clears)
      - token_buffer: single-token staging slot (writeText writes, appendText moves to string_buffer)
      - context_tokens: property alias for string_buffer (backward compat for subclasses)
    """

    OBS_SIZE = 32

    # ── context_tokens property: alias for string_buffer ──
    @property
    def context_tokens(self) -> list[str]:
        return self.string_buffer

    @context_tokens.setter
    def context_tokens(self, value: list[str]):
        self.string_buffer = list(value) if value is not None else []

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS,
                 enabled_controls: list[str] | None = None,
                 max_steps_per_round: int = 6):
        """
        Args:
            max_steps: Maximum steps per episode.
            enabled_controls: Which control tokens are available.
                None = all. List = only those listed.
            max_steps_per_round: Max steps before forced submit within a round.
        """
        self.max_steps = max_steps
        self.max_steps_per_round = max_steps_per_round
        self._enabled_controls = set(enabled_controls) if enabled_controls is not None else None
        self._timeout_penalty = -1.0
        self._max_consecutive_same = 0
        self._enrichment_count = 0
        self._controls_before_submit = 0
        self._steps_this_round = 0
        self._per_control_cost = {}
        self._wm = None
        self._textgen = None
        self._an = None
        self._scoring_an = None

        # State — canonical buffers
        self.string_buffer: list[str] = []   # Main text buffer (env fills, generate/writeText/appendText write)
        self.token_buffer: str = ""           # Single-token staging slot (writeText writes)

        # Deprecated buffer aliases — kept for subclass compat, map to string_buffer
        # working_buffer and output_buffer are real attributes but their content
        # is not used by any control handler. Subclasses that set them in _on_reset
        # won't break, but the values are ignored by the new control flow.
        self.working_buffer: list[str] = []
        self.output_buffer: list[str] = []

        self.step_count = 0
        self.submitted = False
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Pending content from optionState — submit uses these
        self._pending_content: list[str] = []
        self._pending_correct_idx: int = -1
        self._pending_confidences: list[float] = []
        self._pending_selection: dict | None = None
        self._pending_answers: dict | None = None
        self._last_submit_data: dict | None = None

        # Retrieve tracking
        self._has_retrieved: bool = False

        # Query tracking
        self._queried_this_round: bool = False

    # Identity sequences give each control token a unique WM neighborhood.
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
        [CTRL_DECOMPOSE, "split", "break", "chunk", "resolve", "pivot"],
        [CTRL_DECOMPOSE, "decompose", "parts", "subexpr", "fragment"],
        [CTRL_REPHRASE, "combine", "pair", "merge", "rephrase", "restate"],
        [CTRL_REPHRASE, "synonym", "alternate", "reword", "bridge"],
        [CTRL_SHARPEN, "contrast", "enhance", "square", "intensify", "clarify"],
        [CTRL_SHARPEN, "accentuate", "distinguish", "separate", "highlight"],
        [CTRL_NORMALIZE, "scale", "balance", "equalize", "standardize", "calibrate"],
        [CTRL_NORMALIZE, "level", "adjust", "range", "relative"],
        [CTRL_GATE, "threshold", "cutoff", "binary", "hard", "clip"],
        [CTRL_GATE, "floor", "minimum", "zero", "discard", "below"],
        [CTRL_ISOLATE, "peak", "maximum", "local", "standout", "dominant"],
        [CTRL_ISOLATE, "apex", "outlier", "extreme", "independent", "unique"],
        [CTRL_WRITE_TEXT, "print", "token", "write", "output", "display"],
        [CTRL_WRITE_TEXT, "text", "character", "symbol", "address"],
        [CTRL_APPEND_TEXT, "append", "add", "push", "concat", "string"],
        [CTRL_APPEND_TEXT, "build", "extend", "grow", "sequence"],
        [CTRL_CLEAR_TEXT, "clear", "erase", "reset", "empty", "wipe"],
        [CTRL_CLEAR_TEXT, "blank", "clean", "flush", "delete"],
        [CTRL_READ_ACTIVATION, "read", "sense", "perceive", "observe", "scan"],
        [CTRL_READ_ACTIVATION, "listen", "look", "gather", "collect", "survey"],
        [CTRL_QUERY_EDGE, "edge", "connection", "strength", "coactivation", "bond"],
        [CTRL_QUERY_EDGE, "linked", "coupled", "associated", "paired", "joined"],
        [CTRL_AMPLIFY, "threshold", "spread", "strong", "explore", "gate"],
        [CTRL_AMPLIFY, "amplify", "boost", "filter", "neighborhood", "expand"],
        [CTRL_CONTRAST, "peak", "decay", "sharpen", "isolate", "dampen"],
        [CTRL_CONTRAST, "contrast", "separate", "distinguish", "enhance", "reduce"],
        [CTRL_SWEEP, "spread", "remove", "context", "clean", "suppress"],
        [CTRL_SWEEP, "sweep", "retrieve", "clear", "options", "expand"],
        [CTRL_REFINE, "prune", "threshold", "clean", "edge", "activation"],
        [CTRL_REFINE, "refine", "trim", "gate", "noise", "quality"],
        [CTRL_PROBE, "neighbor", "hop", "deep", "explore", "spread"],
        [CTRL_PROBE, "probe", "expand", "query", "two", "reach"],
        [CTRL_CONVERGE, "converge", "fan", "count", "incoming", "hub"],
        [CTRL_CONVERGE, "spoke", "overlap", "confirm", "multiple", "paths"],
        [CTRL_WRITE_TOP, "write", "top", "best", "highest", "pick"],
        [CTRL_WRITE_TOP, "select", "output", "answer", "strongest", "emit"],
        [CTRL_READ_FILTERED, "read", "converged", "filtered", "hub", "discovered"],
        [CTRL_READ_FILTERED, "connected", "shared", "multiple", "paths", "gather"],
    ]

    def set_tools(self, wm, textgen=None, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an
        if self._wm:
            self._wm.register_control_tokens(ALL_CONTROL_TOKENS)
            for seq in self._CONTROL_IDENTITY_SEQS * 5:
                self._wm.observe_sequence(seq)

    def _get_scoring_state(self, opt_tokens, context_tokens=None):
        """Get WM state for scoring using activation-based band fingerprint."""
        return self._wm.get_compact_state_activated(opt_tokens)

    def _get_absorb_weight(self) -> float:
        """AN confidence as absorption weight."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            if c is None:
                return 1.0
            val = c.item() if isinstance(c, torch.Tensor) else float(c)
            return max(0.1, val)
        return 1.0

    def _get_confidence(self) -> float:
        """Current AN confidence value (scalar transition confidence)."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            if c is None:
                return 0.5
            return c.item() if isinstance(c, torch.Tensor) else float(c)
        return 0.5

    def _compute_context_weights(self, confidence: float,
                                  context: list[str] | None = None,
                                  ) -> dict[str, float]:
        """Position-based context weighting modulated by AN confidence."""
        import math
        ctx = context if context is not None else self.string_buffer
        if not ctx:
            return {}

        k = 3.0
        steepness = k * (1.0 - confidence)
        n = len(ctx)

        raw = []
        for i in range(n):
            raw.append(math.exp(-i * steepness / max(n, 1)))

        mean_w = sum(raw) / n if n > 0 else 1.0
        if mean_w < 1e-8:
            mean_w = 1e-8

        weights = {}
        for i, token in enumerate(ctx):
            w = raw[i] / mean_w
            if token not in weights or w > weights[token]:
                weights[token] = w

        return weights

    # ── Control token availability ──

    def _available_controls(self) -> list[str]:
        """Return list of currently available control tokens."""
        available = []

        for ct in ALL_CONTROL_TOKENS:
            if self._enabled_controls is not None and ct not in self._enabled_controls:
                continue

            if ct == CTRL_GENERATE and (not self._textgen or not hasattr(self._textgen, 'generate')):
                continue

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
        self.string_buffer = []
        self.token_buffer = ""
        self.working_buffer = []
        self.output_buffer = []
        self._pending_content = []
        self._pending_correct_idx = -1
        self._pending_confidences = []
        self._pending_selection = None
        self._pending_answers = None
        self._has_retrieved = False
        self._queried_this_round = False
        self._last_control = None
        self._consecutive_count = 0
        self._enrichment_count = 0
        self._absorb_count = 0
        self._controls_before_submit = 0
        self._steps_this_round = 0
        self._per_control_cost = {}
        self._decompose_count = 0
        self._buffer_history: list[list[str]] = []  # for rewind control
        self._on_reset()
        # Capture context for WM activation, then clear string_buffer.
        # Environment input activates the WM but does NOT fill the buffer.
        # Only control tokens (readActivation, writeText, etc.) can fill it.
        self._initial_context = list(self.string_buffer)
        self.string_buffer = []
        self._setup_generate_round()
        self._refresh_options()
        return torch.zeros(self.OBS_SIZE)

    def _refresh_options(self):
        """Build option set from available control tokens."""
        self.options = self._available_controls()
        if not self.options:
            self.options = [CTRL_SKIP, CTRL_SUBMIT]
        self.correct_idx = self._get_correct_idx()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)

        # Append chosen control to string_buffer (AN sees its own history)
        self.string_buffer.append(chosen)

        info = {"correct": correct, "control": chosen,
                "step": self.step_count, "confidence": self._get_confidence()}

        # Track consecutive same-control usage
        _FREE_CONTROLS_CONSEC = {CTRL_OPTION_STATE, CTRL_SUBMIT, CTRL_SKIP}
        if chosen == self._last_control and chosen not in _FREE_CONTROLS_CONSEC:
            self._consecutive_count += 1
        else:
            self._consecutive_count = 1
        self._last_control = chosen

        # Consecutive cooldown
        if (self._max_consecutive_same > 0
                and self._consecutive_count > self._max_consecutive_same
                and chosen not in _FREE_CONTROLS_CONSEC):
            info["cooldown_forced"] = True
            chosen = CTRL_OPTION_STATE
            info["control"] = chosen

        # Per-round step cap
        self._steps_this_round += 1
        if (self.max_steps_per_round > 0
                and self._steps_this_round >= self.max_steps_per_round
                and chosen != CTRL_SUBMIT):
            info["round_cap_forced"] = True
            chosen = CTRL_SUBMIT
            info["control"] = chosen

        reward = 0.0

        if chosen != CTRL_SUBMIT:
            self._controls_before_submit += 1

        # Save buffer snapshot for rewind (cap history at 10)
        _BUFFER_MODIFY = {CTRL_GENERATE, CTRL_WRITE_TOP, CTRL_WRITE_TEXT,
                          CTRL_APPEND_TEXT, CTRL_CLEAR_TEXT, CTRL_READ_ACTIVATION,
                          CTRL_READ_FILTERED, CTRL_WRITE_PIVOT, CTRL_WRITE_SEQUENCE,
                          CTRL_GENERATE_CONSTRAINED, CTRL_QUERY_RANK}
        if chosen in _BUFFER_MODIFY:
            self._buffer_history.append(list(self.string_buffer))
            if len(self._buffer_history) > 10:
                self._buffer_history = self._buffer_history[-10:]

        # ── Dispatch control tokens ──
        if chosen == CTRL_RETRIEVE:
            self._has_retrieved = True
            reward = self._do_retrieve(info)
        elif chosen == CTRL_GENERATE:
            reward = self._do_generate(info)
        elif chosen == CTRL_SUBMIT:
            reward = self._do_submit(info)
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
        elif chosen == CTRL_SHARPEN:
            reward = self._do_sharpen(info)
        elif chosen == CTRL_NORMALIZE:
            reward = self._do_normalize(info)
        elif chosen == CTRL_GATE:
            reward = self._do_gate(info)
        elif chosen == CTRL_ISOLATE:
            reward = self._do_isolate(info)
        elif chosen == CTRL_WRITE_TEXT:
            reward = self._do_write_text(info)
        elif chosen == CTRL_APPEND_TEXT:
            reward = self._do_append_text(info)
        elif chosen == CTRL_CLEAR_TEXT:
            reward = self._do_clear_text(info)
        elif chosen == CTRL_READ_ACTIVATION:
            reward = self._do_read_activation(info)
        elif chosen == CTRL_QUERY_EDGE:
            reward = self._do_query_edge(info)
        elif chosen == CTRL_AMPLIFY:
            reward = self._do_amplify(info)
        elif chosen == CTRL_CONTRAST:
            reward = self._do_contrast(info)
        elif chosen == CTRL_SWEEP:
            reward = self._do_sweep(info)
        elif chosen == CTRL_REFINE:
            reward = self._do_refine(info)
        elif chosen == CTRL_PROBE:
            reward = self._do_probe(info)
        elif chosen == CTRL_CONVERGE:
            reward = self._do_converge(info)
        elif chosen == CTRL_WRITE_TOP:
            reward = self._do_write_top(info)
        elif chosen == CTRL_READ_FILTERED:
            reward = self._do_read_filtered(info)
        elif chosen == CTRL_ABSORB_SELECTIVE:
            reward = self._do_absorb_selective(info)
        elif chosen == CTRL_ABSORB_WEAK:
            reward = self._do_absorb_weak(info)
        elif chosen == CTRL_QUERY_RANK:
            reward = self._do_query_rank(info)
        elif chosen == CTRL_WRITE_PIVOT:
            reward = self._do_write_pivot(info)
        elif chosen == CTRL_WRITE_SEQUENCE:
            reward = self._do_write_sequence(info)
        elif chosen == CTRL_GENERATE_CONSTRAINED:
            reward = self._do_generate_constrained(info)
        elif chosen == CTRL_REWIND:
            reward = self._do_rewind(info)
        elif chosen == CTRL_SAMPLE_BUFFER:
            reward = self._do_sample_buffer(info)
        elif chosen == CTRL_EQUILIBRATE:
            reward = self._do_equilibrate(info)
        elif chosen == CTRL_SPREAD:
            reward = self._do_spread(info)
        elif chosen == CTRL_BRIDGE:
            reward = self._do_bridge(info)
        elif chosen == CTRL_CLUSTER:
            reward = self._do_cluster(info)
        elif chosen == CTRL_SORT_EDGE:
            reward = self._do_sort_edge(info)
        elif chosen == CTRL_CONSENSUS:
            reward = self._do_consensus(info)
        elif chosen == CTRL_HISTOGRAM:
            reward = self._do_histogram(info)
        else:
            reward = self._on_control(chosen, info)

        # Flat per-step cost (tiebreaker — real efficiency signal comes
        # from per-round reward redistribution in the training loop)
        _FREE_CONTROLS = {CTRL_SUBMIT}
        if chosen not in _FREE_CONTROLS:
            reward -= 0.01

        # Check done conditions
        done = False
        if self.submitted:
            done = True
        elif self.step_count >= self.max_steps:
            reward += self._timeout_penalty
            info["timeout"] = True
            done = True

        if done:
            self._on_done(info)

        if not done:
            self._refresh_options()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    # ── Text buffer controls (only controls that modify text) ──

    def _do_write_text(self, info: dict) -> float:
        """Write the most-activated WM token to token_buffer.

        No filtering — highest activation wins. The AN learns to manage
        activation state (via focus/suppress/dampen) to control what
        writeText produces.
        """
        if not self._wm or not self._wm._ctx_activation:
            info["write_text_empty"] = True
            return 0.0

        # Find most activated node
        act = self._wm._ctx_activation
        best_id = max(act, key=act.get)
        best_token = self._wm.reverse_vocab.get(best_id, "")

        if not best_token:
            info["write_text_empty"] = True
            return 0.0

        self.token_buffer = best_token
        info["write_text_token"] = best_token
        info["write_text_activation"] = act[best_id]
        return 0.0

    def _do_append_text(self, info: dict) -> float:
        """Move token_buffer contents to string_buffer. Clears token_buffer."""
        if not self.token_buffer:
            info["append_text_empty"] = True
            return 0.0

        self.string_buffer.append(self.token_buffer)
        info["append_text_token"] = self.token_buffer
        info["string_buffer_len"] = len(self.string_buffer)
        self.token_buffer = ""
        return 0.0

    def _do_clear_text(self, info: dict) -> float:
        """Clear the string_buffer."""
        old_len = len(self.string_buffer)
        self.string_buffer = []
        self.token_buffer = ""
        info["clear_text_removed"] = old_len
        return 0.0

    def _do_read_activation(self, info: dict) -> float:
        """Build string_buffer from current WM activation state.

        Reads _ctx_activation, takes nodes above the cutoff threshold (0.65),
        sorts by activation level descending, and fills string_buffer with
        their token text. This is the bridge from WM activation → text buffer.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        if not wm._ctx_activation:
            info["read_activation_empty"] = True
            return 0.0

        _READ_ACT_CUTOFF = 0.65

        # Collect nodes above cutoff, sorted by activation descending
        above = [(nid, act) for nid, act in wm._ctx_activation.items()
                 if act >= _READ_ACT_CUTOFF]
        if not above:
            info["read_activation_below_cutoff"] = True
            return 0.0

        above.sort(key=lambda x: x[1], reverse=True)

        # Build string_buffer from token text (clear first, this is a fresh read)
        self.string_buffer = []
        for nid, act in above:
            token_text = wm.reverse_vocab.get(nid)
            if token_text and token_text not in ALL_CONTROL_TOKENS:
                self.string_buffer.append(token_text)

        info["read_activation_count"] = len(self.string_buffer)
        info["read_activation_cutoff"] = _READ_ACT_CUTOFF
        return 0.0

    # ── Pure-activation controls ──

    def _do_retrieve(self, info: dict) -> float:
        """Spread activation to WM neighbors of currently activated nodes.

        Pure activation — no text modification. Activates top-N strongest
        unactivated neighbors weighted by parent activation × edge weight.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        if not wm._ctx_activation:
            info["retrieve_empty"] = True
            return 0.0

        _RETRIEVE_MAX_NEW = 10
        _RETRIEVE_CTX_SAMPLE = 20

        act_items = list(wm._ctx_activation.items())
        if len(act_items) > _RETRIEVE_CTX_SAMPLE:
            act_items = sorted(act_items, key=lambda x: x[1], reverse=True)[:_RETRIEVE_CTX_SAMPLE]

        candidates = {}
        for nid, act_val in act_items:
            for nb_id in wm._neighbors.get(nid, set()):
                if nb_id not in wm._ctx_activation:
                    ew = wm._get_raw_edge_weight(nid, nb_id)
                    spread_val = act_val * min(ew, 1.0) * 0.5
                    if spread_val > candidates.get(nb_id, 0):
                        candidates[nb_id] = spread_val

        if len(candidates) > _RETRIEVE_MAX_NEW:
            top = sorted(candidates.items(), key=lambda x: -x[1])[:_RETRIEVE_MAX_NEW]
            candidates = dict(top)

        for nb_id, val in candidates.items():
            wm._ctx_activation[nb_id] = val

        if candidates:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["retrieve_activated"] = len(candidates)
        return 0.0

    def _do_decompose(self, info: dict) -> float:
        """Pivot-search string_buffer addresses, activate results.

        Reads tokens from string_buffer as WM addresses, generates all
        2- and 3-token combinations, pivot-searches each, and activates
        the found pivot nodes. No text output — pure activation.
        """
        import random as _rng
        from itertools import combinations

        if not self._wm:
            return 0.0

        # Read string_buffer tokens as WM addresses
        content = [t for t in self.string_buffer
                   if t and t not in ALL_CONTROL_TOKENS and t in self._wm.vocab]

        if len(content) < 2:
            info["decompose_empty"] = True
            return 0.0

        combos = list(combinations(content, 2))
        if len(content) >= 3:
            combos.extend(combinations(content, 3))

        if len(combos) > 15:
            combos = _rng.sample(combos, 15)

        wm = self._wm
        activated_count = 0
        all_pivots = []

        for combo in combos:
            try:
                pivots = wm.find_pivot_candidates(list(combo), k=5)
            except Exception:
                continue
            for token, score in pivots:
                all_pivots.append((token, score, list(combo)))
                tid = wm.vocab.get(token)
                if tid is not None and tid not in wm._ctx_activation:
                    wm._ctx_activation[tid] = min(score, 1.0) * 0.7
                    activated_count += 1
            if activated_count >= 10:
                break

        if activated_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["decompose_activated"] = activated_count
        info["decompose_combos_searched"] = len(combos)
        info["decompose_pivots"] = [(t, f"{s:.3f}", c) for t, s, c in all_pivots[:10]]

        self._decompose_count = getattr(self, '_decompose_count', 0) + 1
        return 0.0

    def _do_rephrase(self, info: dict) -> float:
        """Pair-search string_buffer addresses, activate results.

        Similar to decompose but only pairs. Pure activation.
        """
        import random as _rng
        from itertools import combinations

        if not self._wm:
            return 0.0

        content = [t for t in self.string_buffer
                   if t and t not in ALL_CONTROL_TOKENS and t in self._wm.vocab]

        if len(content) < 2:
            info["rephrase_empty"] = True
            return 0.0

        all_pairs = list(combinations(content, 2))
        if len(all_pairs) > 15:
            all_pairs = _rng.sample(all_pairs, 15)

        wm = self._wm
        activated_count = 0
        all_pivots = []

        for pair in all_pairs:
            try:
                pivots = wm.find_pivot_candidates(list(pair), k=3)
            except Exception:
                continue
            for token, score in pivots:
                all_pivots.append((token, score, list(pair)))
                tid = wm.vocab.get(token)
                if tid is not None and tid not in wm._ctx_activation:
                    wm._ctx_activation[tid] = min(score, 1.0) * 0.6
                    activated_count += 1
            if activated_count >= 5:
                break

        if activated_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["rephrase_activated"] = activated_count
        info["rephrase_pairs_searched"] = len(all_pairs)
        return 0.0

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with string_buffer as prompt, write output to string_buffer."""
        if not self._textgen or not self._textgen._trained:
            return 0.0

        prompt = self.string_buffer[-15:] if self.string_buffer else []
        if not prompt:
            return 0.0

        try:
            gen = self._textgen.generate(
                prompt, max_tokens=15, temperature=0.8,
                top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            # Append generated tokens to string_buffer
            self.string_buffer.extend(new_tokens)
            info["generated"] = new_tokens
            return 0.0
        except Exception:
            return 0.0

    def _do_review(self, info: dict) -> float:
        """Suppress weakly-connected activation nodes.

        Pure activation — no text modification. Scores each activated node
        by connection strength to its neighbors, suppresses bottom quartile.
        """
        if not self._wm or not self._wm._ctx_activation:
            info["review_empty"] = True
            return 0.0

        wm = self._wm
        act = wm._ctx_activation

        if len(act) <= 5:
            info["review_skip"] = "already_small"
            return 0.0

        # Score each activated node by mean edge weight to other activated nodes
        node_scores = {}
        act_set = set(act.keys())
        for nid in list(act.keys()):
            nbs = wm._neighbors.get(nid, set())
            active_nbs = nbs & act_set
            if active_nbs:
                total_w = sum(wm._get_raw_edge_weight(nid, nb) for nb in active_nbs)
                node_scores[nid] = total_w / len(active_nbs)
            else:
                node_scores[nid] = 0.0

        # Suppress bottom 25% by score
        sorted_nodes = sorted(node_scores.items(), key=lambda x: x[1])
        n_suppress = max(1, len(sorted_nodes) // 4)
        suppressed = 0
        for nid, _ in sorted_nodes[:n_suppress]:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)
            suppressed += 1

        if suppressed:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["review_suppressed"] = suppressed
        info["review_remaining"] = len(act)
        info["review_confidence"] = self._get_confidence()
        return 0.0

    def _do_evaluate(self, info: dict) -> float:
        """Suppress activation of worst-scored answer option.

        Uses scoring AN to rank answer candidates, suppresses the lowest-
        scored one's activation. Removes from _pending_answers metadata.
        """
        if not self._pending_answers or not self._an or not self._wm:
            info["evaluate_empty"] = True
            return 0.0

        candidates = self._pending_answers["candidates"]
        if len(candidates) <= 1:
            info["evaluate_too_few"] = True
            return 0.0

        # Score via scoring AN
        opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
        ctx_t, opt_t = self._get_scoring_state(opt_tokens)

        scorer = self._scoring_an or self._an
        with torch.no_grad():
            logits, _ = scorer((ctx_t, opt_t))

        worst_idx = logits.argmin().item()
        removed_token = candidates[worst_idx]

        # Update _pending_answers metadata
        old_correct_idx = self._pending_answers["correct_idx"]
        new_candidates = [c for i, c in enumerate(candidates) if i != worst_idx]

        if worst_idx == old_correct_idx:
            new_correct_idx = -1
        elif worst_idx < old_correct_idx:
            new_correct_idx = old_correct_idx - 1
        else:
            new_correct_idx = old_correct_idx

        self._pending_answers["candidates"] = new_candidates
        self._pending_answers["correct_idx"] = new_correct_idx

        # Suppress activation of removed answer token
        if self._wm._ctx_activation:
            wm = self._wm
            for word in removed_token.split():
                tid = wm.vocab.get(word)
                if tid is not None and tid in wm._ctx_activation:
                    del wm._ctx_activation[tid]
                    wm._ctx_activation_count.pop(tid, None)
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["evaluate_removed"] = removed_token
        info["evaluate_remaining"] = len(new_candidates)
        info["evaluate_logits"] = logits.tolist()
        return 0.0

    def _do_submit(self, info: dict) -> float:
        """Submit: WM-scored answer selection using AN scoring head."""
        if self._pending_answers and self._wm:
            ans = self._pending_answers
            candidates = ans["candidates"]
            correct_idx = ans["correct_idx"]
            correct_answer = ans["correct_answer"]

            opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
            scoring_ctx = list(self.string_buffer)
            ctx_t, opt_t = self._get_scoring_state(opt_tokens, context_tokens=scoring_ctx)

            scorer = self._scoring_an or self._an
            if scorer is not None and opt_t is not None and opt_t.numel() > 0:
                with torch.no_grad():
                    logits, _ = scorer.forward((ctx_t.unsqueeze(0), opt_t.unsqueeze(0)))
                    wm_signal = logits.squeeze(0)
                selected_idx = wm_signal.argmax().item()
            else:
                selected_idx = 0
                wm_signal = None

            if opt_t is not None:
                # Capture novelty targets from content-option scoring pass
                _nov_tgt = getattr(self._wm, '_last_novelty_targets', None)
                self._last_submit_data = {
                    "ctx_t": ctx_t.detach(),
                    "opt_t": opt_t.detach(),
                    "correct_idx": correct_idx,
                    "novelty_targets": _nov_tgt.detach() if _nov_tgt is not None else None,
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

            reward = self._on_content_selected(
                selected_idx, selected_option, info)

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
            # Capture new question context for WM activation, clear buffer
            self._initial_context = list(self.string_buffer)
            self.string_buffer = []
            self._setup_generate_round()

            return reward

        # D6+ generate mode: grade string_buffer against correct answer
        if self._is_generate_mode():
            reward = self._grade_generate_submit(info)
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
            # Capture new question context for WM activation, clear buffer
            self._initial_context = list(self.string_buffer)
            self.string_buffer = []
            self._setup_generate_round()
            return reward

        # No pending answers — submitted without optionState
        if hasattr(self, '_on_content_selected'):
            info["empty_submit"] = True
            bare = (self._controls_before_submit == 0)
            info["bare_submit"] = bare
            reward = self._on_content_selected(-1, "", info)
            if info.get("content_selected") is None:
                info["content_selected"] = "submit"

            self._steps_this_round = 0
            self._controls_before_submit = 0
            self._per_control_cost = {}
            info["new_question"] = True
            # Capture new question context for WM activation, clear buffer
            self._initial_context = list(self.string_buffer)
            self.string_buffer = []
            return reward

        # Fallback
        self.submitted = True
        info["output"] = list(self.string_buffer)
        return self._on_submit(info)

    def _get_num_submit(self) -> int:
        return 1

    _MAX_ABSORB_PER_EPISODE = 3

    def _do_absorb(self, info: dict) -> float:
        """Absorb string_buffer tokens (as WM addresses) into WM.

        Reads string_buffer, observes the token sequence to WM weighted
        by AN confidence. Also activates absorbed tokens.
        """
        self._absorb_count += 1

        if self._absorb_count > self._MAX_ABSORB_PER_EPISODE:
            info["absorb_capped"] = True
            return 0.0

        if not self._wm:
            return 0.0

        # Read string_buffer as content to absorb (filter out control tokens)
        content = [t for t in self.string_buffer if t and t not in ALL_CONTROL_TOKENS]
        if not content:
            return 0.0

        import random as _rng
        if len(content) > 15:
            content = _rng.sample(content, 15)

        novelty = self._measure_novelty(content)
        info["novelty"] = novelty

        w = self._get_absorb_weight()
        self._wm.observe_sequence(content, weight_multiplier=w, edge_sample_rate=0.25)
        info["absorbed"] = content
        info["absorb_weight"] = w

        # Activate absorbed tokens
        wm = self._wm
        wm.activate_context(content)
        info["absorb_activated"] = len(content)

        # Strengthen edges between currently activated nodes
        if wm._ctx_activation:
            activated_ids = list(wm._ctx_activation.keys())
            strengthened = 0
            for i in range(len(activated_ids)):
                for j in range(i + 1, min(i + 10, len(activated_ids))):
                    a, b = activated_ids[i], activated_ids[j]
                    if b in wm._neighbors.get(a, set()):
                        boost = w * 0.1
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

        return self._on_absorb(content, w, info)

    def _measure_novelty(self, tokens: list[str]) -> float:
        """Measure how novel a token sequence is to the WM."""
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
                novel_count += 1
            else:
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
        """Activate answer candidates in WM. Pure activation — no text modification.

        Loads env-provided answer options, activates their tokens in
        _ctx_activation, and stores metadata in _pending_answers for submit.
        Does NOT append candidates to string_buffer.
        """
        # Generate-mode: no MC options
        if self._is_generate_mode():
            info["option_state_blocked"] = True
            info["generate_mode"] = True
            return 0.0

        content_opts, correct_idx = self._get_content_options()
        if not content_opts:
            info["option_state_empty"] = True
            return 0.0

        # Trim options based on difficulty
        content_opts, correct_idx, old_to_new = self._trim_options_for_difficulty(
            content_opts, correct_idx)

        correct_answer = content_opts[correct_idx]
        candidates = list(content_opts)

        # Activate candidate tokens in WM
        if self._wm:
            wm = self._wm
            activated = 0
            for token in candidates:
                for word in (token.split() if ' ' in token else [token]):
                    tid = wm.vocab.get(word)
                    if tid is not None:
                        # Activate at moderate level (not too strong, not too weak)
                        wm._ctx_activation[tid] = max(
                            wm._ctx_activation.get(tid, 0), 0.5)
                        activated += 1
            if activated:
                wm._ctx_emb_dirty = True
                wm._cached_activation_summary = None
            info["option_state_activated"] = activated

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

    # ── Pure-activation query controls ──

    def _do_query_direct(self, info: dict) -> float:
        """Activate top-K neighbors of string_buffer address tokens.

        Reads string_buffer tokens as WM addresses, finds their direct
        neighbors, activates the strongest ones. Pure activation.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        # Collect WM node IDs from string_buffer tokens
        address_ids = []
        for t in self.string_buffer:
            if t and t not in ALL_CONTROL_TOKENS:
                tid = wm.vocab.get(t)
                if tid is not None:
                    address_ids.append(tid)

        if not address_ids:
            info["query_direct_empty"] = True
            return 0.0

        # For each address, activate its top-5 neighbors
        activated_count = 0
        for nid in address_ids[:10]:  # cap at 10 addresses
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue
            # Sort neighbors by edge weight
            nb_scores = []
            for nb_id in nbs:
                ew = wm._get_raw_edge_weight(nid, nb_id)
                nb_scores.append((nb_id, ew))
            nb_scores.sort(key=lambda x: x[1], reverse=True)

            for nb_id, ew in nb_scores[:5]:
                if nb_id not in wm._ctx_activation:
                    wm._ctx_activation[nb_id] = min(ew, 1.0) * 0.6
                    activated_count += 1

        if activated_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["query_direct_activated"] = activated_count
        self._queried_this_round = True
        return 0.0

    def _do_query_compare(self, info: dict) -> float:
        """Strengthen activation of tokens that share sequences/edges.

        Reads string_buffer addresses, finds pairs with strong WM
        connections, boosts activation of tokens in their shared
        neighborhoods. Pure activation.
        """
        import random as _rng
        from itertools import combinations

        if not self._wm:
            return 0.0

        wm = self._wm
        content = [t for t in self.string_buffer
                   if t and t not in ALL_CONTROL_TOKENS and t in wm.vocab]
        if len(content) < 2:
            info["query_compare_empty"] = True
            return 0.0

        combos = list(combinations(content, 2))
        if len(combos) > 10:
            combos = _rng.sample(combos, 10)

        strengthened = 0
        for combo in combos:
            ids = [wm.vocab[t] for t in combo]

            # Check shared sequences
            seq_sets = [wm._token_sequences.get(tid, set()) for tid in ids]
            shared_seqs = seq_sets[0] & seq_sets[1] if len(seq_sets) == 2 else set()

            # Check shared neighbors
            nb_sets = [wm._neighbors.get(tid, set()) for tid in ids]
            shared_nbs = nb_sets[0] & nb_sets[1] if len(nb_sets) == 2 else set()

            # Boost activation of shared neighbors
            if shared_nbs or shared_seqs:
                for nb_id in list(shared_nbs)[:5]:
                    old = wm._ctx_activation.get(nb_id, 0)
                    wm._ctx_activation[nb_id] = min(old + 0.3, 1.0)
                    strengthened += 1
                # Also boost the pair tokens themselves
                for tid in ids:
                    old = wm._ctx_activation.get(tid, 0)
                    wm._ctx_activation[tid] = min(old + 0.2, 1.0)

        if strengthened:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["query_compare_strengthened"] = strengthened
        info["query_compare_pairs_tested"] = len(combos)
        self._queried_this_round = True
        return 0.0

    def _do_query_sequence(self, info: dict) -> float:
        """Activate co-occurrence matches for string_buffer addresses using edge metadata.

        For each string_buffer token, finds neighbors with high connection_strength
        (many co-occurrences) and active edge_activation (recently co-activated).
        Replaces sequence-ID-based lookup with rich edge metadata.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        address_ids = []
        for t in self.string_buffer:
            if t and t not in ALL_CONTROL_TOKENS:
                tid = wm.vocab.get(t)
                if tid is not None:
                    address_ids.append(tid)

        if not address_ids:
            info["query_sequence_empty"] = True
            return 0.0

        from src.world_model.token_graph_world_model import _E_CS, _E_EA

        activated_count = 0
        for nid in address_ids[:8]:
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue

            # Score neighbors by connection_strength (co-occurrence count)
            # weighted by edge_activation (recency of co-occurrence)
            scored = []
            for nb_id in nbs:
                e = wm._edges.get((nid, nb_id)) or wm._edges.get((nb_id, nid))
                if e and len(e) > _E_EA:
                    cs = e[_E_CS]
                    ea = e[_E_EA]
                    score = cs * (0.5 + 0.5 * ea)  # weight by recency
                    scored.append((nb_id, score))

            # Activate top-scoring neighbors not already activated
            scored.sort(key=lambda x: x[1], reverse=True)
            for co_id, score in scored[:5]:
                if co_id not in wm._ctx_activation:
                    wm._ctx_activation[co_id] = min(score / 10.0, 0.8)
                    activated_count += 1

        if activated_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["query_sequence_activated"] = activated_count
        self._queried_this_round = True
        return 0.0

    def _do_query_edge(self, info: dict) -> float:
        """Activate neighbors connected by strong, recently-active edges.

        Uses edge_activation (recency) as primary filter and connection_strength
        (frequency) as scoring. Activates the strongest recently-co-occurring
        neighbors of currently activated nodes. Operates on WM activation state
        directly (no string_buffer needed).
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        from src.world_model.token_graph_world_model import _E_CS, _E_EA

        # Get top activated nodes as seeds
        top_active = sorted(wm._ctx_activation.items(), key=lambda x: x[1], reverse=True)[:10]
        if not top_active:
            info["query_edge_empty"] = True
            return 0.0

        _EA_CUTOFF = 0.3  # only edges that have been recently co-activated
        candidates: dict[int, float] = {}

        for nid, nid_act in top_active:
            nbs = wm._neighbors.get(nid, set())
            for nb_id in nbs:
                if nb_id in wm._ctx_activation:
                    continue  # skip already-activated
                e = wm._edges.get((nid, nb_id)) or wm._edges.get((nb_id, nid))
                if not e or len(e) <= _E_EA:
                    continue
                ea = e[_E_EA]
                if ea < _EA_CUTOFF:
                    continue
                cs = e[_E_CS]
                score = cs * ea * nid_act  # strength × recency × seed activation
                if nb_id not in candidates or score > candidates[nb_id]:
                    candidates[nb_id] = score

        # Activate top candidates
        activated_count = 0
        top_cands = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:8]
        for co_id, score in top_cands:
            wm._ctx_activation[co_id] = min(score / 5.0, 0.8)
            activated_count += 1

        if activated_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["query_edge_activated"] = activated_count
        self._queried_this_round = True
        return 0.0

    # ── Activation manipulation controls ──

    def _do_focus(self, info: dict) -> float:
        """Remove bottom 50% of activated nodes each call."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) <= 10:
            info["focus_skip"] = "already_small"
            return 0.0

        before = len(act)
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
        return 0.0

    def _do_suppress(self, info: dict) -> float:
        """Remove answer option tokens from activation state."""
        if not self._wm:
            return 0.0

        wm = self._wm
        ans = self._pending_answers
        if not ans:
            info["suppress_skip"] = "no_answers"
            return 0.0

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
        return 0.0

    def _do_boost(self, info: dict) -> float:
        """Spread activation one hop outward, adding up to 20 nodes per call."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["boost_skip"] = "no_activation"
            return 0.0

        new_activations = {}
        for nid, act_val in list(act.items()):
            if act_val < 0.01:
                continue
            decayed = act_val * 0.5
            for nb_id in wm._neighbors.get(nid, set()):
                if nb_id not in act:
                    if nb_id not in new_activations or new_activations[nb_id] < decayed:
                        new_activations[nb_id] = decayed

        max_add = 20
        added = 0
        if new_activations:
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
        return 0.0

    def _do_dampen(self, info: dict) -> float:
        """Reduce all activation weights by a decay factor (0.7)."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["dampen_skip"] = "no_activation"
            return 0.0

        decay = 0.7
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
        return 0.0

    def _do_prune(self, info: dict) -> float:
        """Decay weak edges around activated nodes."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["prune_skip"] = "no_activation"
            return 0.0

        import random as _rng

        act_items = list(act.items())
        if len(act_items) > 20:
            act_items = sorted(act_items, key=lambda x: x[1], reverse=True)[:20]

        decayed_count = 0
        removed_count = 0

        for nid, _ in act_items:
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue

            edge_weights = []
            for nb_id in nbs:
                edge = wm._edges.get((nid, nb_id))
                if edge:
                    edge_weights.append(edge[0])

            if not edge_weights:
                continue

            edge_weights.sort()
            median = edge_weights[len(edge_weights) // 2]

            for nb_id in list(nbs):
                edge = wm._edges.get((nid, nb_id))
                if edge and edge[0] < median:
                    edge[0] *= 0.5
                    decayed_count += 1
                    if edge[0] < 0.01:
                        del wm._edges[(nid, nb_id)]
                        nbs.discard(nb_id)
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
        return 0.0

    def _do_scatter(self, info: dict) -> float:
        """Lightly activate random WM nodes."""
        if not self._wm:
            return 0.0

        import random as _rng

        wm = self._wm
        vocab_size = len(wm.vocab)
        if vocab_size < 20:
            info["scatter_skip"] = "vocab_too_small"
            return 0.0

        _SCATTER_N = 10
        _SCATTER_WEIGHT = 0.1
        all_ids = list(wm.vocab.values())
        added = 0
        for _ in range(_SCATTER_N * 2):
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
        return 0.0

    def _do_sharpen(self, info: dict) -> float:
        """Square activations: strong get stronger, weak get weaker (contrast enhancement)."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["sharpen_skip"] = "no_activation"
            return 0.0

        # Find max for normalization before squaring
        max_val = max(act.values())
        if max_val < 1e-6:
            return 0.0

        to_remove = []
        for nid in act:
            # Normalize to 0-1, square, scale back
            normalized = act[nid] / max_val
            act[nid] = (normalized ** 2) * max_val
            if act[nid] < 0.01:
                to_remove.append(nid)

        for nid in to_remove:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["sharpen_pruned"] = len(to_remove)
        info["sharpen_remaining"] = len(act)
        return 0.0

    def _do_normalize(self, info: dict) -> float:
        """Rescale all activations to 0-1 range (remove magnitude bias)."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 2:
            info["normalize_skip"] = "too_few"
            return 0.0

        min_val = min(act.values())
        max_val = max(act.values())
        spread = max_val - min_val
        if spread < 1e-6:
            info["normalize_skip"] = "flat"
            return 0.0

        for nid in act:
            act[nid] = (act[nid] - min_val) / spread

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["normalize_min"] = round(min_val, 4)
        info["normalize_max"] = round(max_val, 4)
        info["normalize_count"] = len(act)
        return 0.0

    def _do_gate(self, info: dict) -> float:
        """Hard threshold: zero everything below mean activation."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 2:
            info["gate_skip"] = "too_few"
            return 0.0

        mean_val = sum(act.values()) / len(act)
        before = len(act)
        to_remove = [nid for nid, v in act.items() if v < mean_val]
        for nid in to_remove:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["gate_threshold"] = round(mean_val, 4)
        info["gate_removed"] = len(to_remove)
        info["gate_remaining"] = len(act)
        return 0.0

    def _do_isolate(self, info: dict) -> float:
        """Keep only local maxima — nodes whose activation exceeds all neighbors."""
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 2:
            info["isolate_skip"] = "too_few"
            return 0.0

        # Find local maxima: node is a peak if its activation > all activated neighbors
        peaks = set()
        for nid, val in act.items():
            neighbors = wm._neighbors.get(nid, set())
            is_peak = True
            for nb_id in neighbors:
                if nb_id in act and act[nb_id] >= val:
                    is_peak = False
                    break
            if is_peak:
                peaks.add(nid)

        if not peaks:
            # No clear peaks — keep top 5 instead
            sorted_act = sorted(act.items(), key=lambda x: x[1], reverse=True)
            peaks = {nid for nid, _ in sorted_act[:5]}

        before = len(act)
        to_remove = [nid for nid in list(act.keys()) if nid not in peaks]
        for nid in to_remove:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["isolate_peaks"] = len(peaks)
        info["isolate_removed"] = len(to_remove)
        return 0.0

    # ── Phase 10: Combination controls ──

    def _do_amplify(self, info: dict) -> float:
        """Gate + boost: threshold at mean, then spread survivors 1 hop.

        Finds strong signals and explores their neighborhoods in one step.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 2:
            info["amplify_skip"] = "too_few"
            return 0.0

        # Step 1: Gate — remove below mean
        mean_val = sum(act.values()) / len(act)
        to_remove = [nid for nid, v in act.items() if v < mean_val]
        for nid in to_remove:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        # Step 2: Boost — spread survivors 1 hop (up to 15 new nodes)
        new_activations = {}
        for nid, act_val in list(act.items()):
            if act_val < 0.01:
                continue
            decayed = act_val * 0.5
            for nb_id in wm._neighbors.get(nid, set()):
                if nb_id not in act:
                    if nb_id not in new_activations or new_activations[nb_id] < decayed:
                        new_activations[nb_id] = decayed

        added = 0
        if new_activations:
            sorted_new = sorted(new_activations.items(), key=lambda x: x[1], reverse=True)
            for nb_id, nb_act in sorted_new[:15]:
                act[nb_id] = nb_act
                added += 1

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["amplify_gated"] = len(to_remove)
        info["amplify_boosted"] = added
        info["amplify_remaining"] = len(act)
        return 0.0

    def _do_contrast(self, info: dict) -> float:
        """Isolate + dampen: keep local maxima, decay non-peaks further.

        Aggressive landscape sharpening — peaks stay, everything else fades.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 2:
            info["contrast_skip"] = "too_few"
            return 0.0

        # Step 1: Find local maxima (isolate logic)
        peaks = set()
        for nid, val in act.items():
            neighbors = wm._neighbors.get(nid, set())
            is_peak = True
            for nb_id in neighbors:
                if nb_id in act and act[nb_id] >= val:
                    is_peak = False
                    break
            if is_peak:
                peaks.add(nid)

        if not peaks:
            sorted_act = sorted(act.items(), key=lambda x: x[1], reverse=True)
            peaks = {nid for nid, _ in sorted_act[:5]}

        # Step 2: Dampen non-peaks by 0.5 (stronger than normal dampen's 0.7)
        to_remove = []
        dampened = 0
        for nid in list(act.keys()):
            if nid not in peaks:
                act[nid] *= 0.5
                if act[nid] < 0.01:
                    to_remove.append(nid)
                else:
                    dampened += 1

        for nid in to_remove:
            del act[nid]
            wm._ctx_activation_count.pop(nid, None)

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["contrast_peaks"] = len(peaks)
        info["contrast_dampened"] = dampened
        info["contrast_removed"] = len(to_remove)
        return 0.0

    def _do_sweep(self, info: dict) -> float:
        """Retrieve + suppress: spread activation, then remove option tokens.

        Explores what connects to context besides the answer options.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        if not wm._ctx_activation:
            info["sweep_skip"] = "no_activation"
            return 0.0

        # Step 1: Retrieve — spread to neighbors (same as _do_retrieve)
        _SWEEP_MAX_NEW = 10
        _SWEEP_CTX_SAMPLE = 20

        act_items = list(wm._ctx_activation.items())
        if len(act_items) > _SWEEP_CTX_SAMPLE:
            act_items = sorted(act_items, key=lambda x: x[1], reverse=True)[:_SWEEP_CTX_SAMPLE]

        candidates = {}
        for nid, act_val in act_items:
            for nb_id in wm._neighbors.get(nid, set()):
                if nb_id not in wm._ctx_activation:
                    ew = wm._get_raw_edge_weight(nid, nb_id)
                    spread_val = act_val * min(ew, 1.0) * 0.5
                    if spread_val > candidates.get(nb_id, 0):
                        candidates[nb_id] = spread_val

        if len(candidates) > _SWEEP_MAX_NEW:
            top = sorted(candidates.items(), key=lambda x: -x[1])[:_SWEEP_MAX_NEW]
            candidates = dict(top)

        for nb_id, val in candidates.items():
            wm._ctx_activation[nb_id] = val

        # Step 2: Suppress — remove option tokens from activation
        ans = self._pending_answers
        suppressed = 0
        if ans:
            for token in ans.get("candidates", []):
                nid = wm.vocab.get(token)
                if nid is not None and nid in wm._ctx_activation:
                    del wm._ctx_activation[nid]
                    wm._ctx_activation_count.pop(nid, None)
                    suppressed += 1

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["sweep_retrieved"] = len(candidates)
        info["sweep_suppressed"] = suppressed
        return 0.0

    def _do_refine(self, info: dict) -> float:
        """Prune + gate: decay weak edges around activated nodes, then zero weak activations.

        Cleans up noise in both graph structure and activation state.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["refine_skip"] = "no_activation"
            return 0.0

        # Step 1: Light prune — decay weak edges around top-15 activated nodes
        act_items = sorted(act.items(), key=lambda x: x[1], reverse=True)[:15]
        decayed_count = 0

        for nid, _ in act_items:
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue
            edge_weights = []
            for nb_id in nbs:
                edge = wm._edges.get((nid, nb_id))
                if edge:
                    edge_weights.append(edge[0])
            if not edge_weights:
                continue
            median_w = sorted(edge_weights)[len(edge_weights) // 2]
            for nb_id in nbs:
                edge = wm._edges.get((nid, nb_id))
                if edge and edge[0] < median_w * 0.5:
                    edge_list = list(edge)
                    edge_list[0] *= 0.8
                    wm._edges[(nid, nb_id)] = edge_list
                    decayed_count += 1

        # Step 2: Gate — remove below-mean activations
        if len(act) >= 2:
            mean_val = sum(act.values()) / len(act)
            to_remove = [nid for nid, v in act.items() if v < mean_val]
            for nid in to_remove:
                del act[nid]
                wm._ctx_activation_count.pop(nid, None)
        else:
            to_remove = []

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["refine_edges_decayed"] = decayed_count
        info["refine_gated"] = len(to_remove)
        info["refine_remaining"] = len(act)
        return 0.0

    def _do_probe(self, info: dict) -> float:
        """Query_direct + boost: 2-hop neighbor exploration in one step.

        Finds direct neighbors of string_buffer tokens, then spreads from those.
        """
        if not self._wm:
            return 0.0

        wm = self._wm

        # Step 1: Query direct — activate neighbors of string_buffer addresses
        address_ids = []
        for t in self.string_buffer:
            if t and t not in ALL_CONTROL_TOKENS:
                tid = wm.vocab.get(t)
                if tid is not None:
                    address_ids.append(tid)

        if not address_ids:
            info["probe_empty"] = True
            return 0.0

        hop1_activated = {}
        for nid in address_ids[:8]:
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue
            nb_scores = []
            for nb_id in nbs:
                ew = wm._get_raw_edge_weight(nid, nb_id)
                nb_scores.append((nb_id, ew))
            nb_scores.sort(key=lambda x: x[1], reverse=True)
            for nb_id, ew in nb_scores[:4]:
                if nb_id not in wm._ctx_activation:
                    val = min(ew, 1.0) * 0.6
                    wm._ctx_activation[nb_id] = val
                    hop1_activated[nb_id] = val

        # Step 2: Boost from hop-1 results — spread to hop-2
        hop2_added = 0
        new_activations = {}
        for nid, act_val in hop1_activated.items():
            decayed = act_val * 0.4
            for nb_id in wm._neighbors.get(nid, set()):
                if nb_id not in wm._ctx_activation:
                    if nb_id not in new_activations or new_activations[nb_id] < decayed:
                        new_activations[nb_id] = decayed

        if new_activations:
            sorted_new = sorted(new_activations.items(), key=lambda x: x[1], reverse=True)
            for nb_id, nb_act in sorted_new[:10]:
                wm._ctx_activation[nb_id] = nb_act
                hop2_added += 1

        if hop1_activated or hop2_added:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["probe_hop1"] = len(hop1_activated)
        info["probe_hop2"] = hop2_added
        self._queried_this_round = True
        return 0.0

    def _do_converge(self, info: dict) -> float:
        """Re-weight each activated node by fan-in from other activated nodes.

        For each activated node, count how many OTHER activated nodes it shares
        an edge with (fan-in from active set). Multiply activation by
        (1 + log2(fan_in)). Nodes connected to many active nodes get boosted;
        isolated nodes stay flat. This surfaces "hub" tokens that multiple
        context paths converge on — the spoke signal.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 3:
            info["converge_skip"] = "too_few"
            return 0.0

        import math

        active_set = set(act.keys())

        # Count fan-in: for each activated node, how many other activated nodes
        # share an edge with it?
        fan_in = {}
        total_weight = {}
        for nid in active_set:
            nbs = wm._neighbors.get(nid, set())
            active_nbs = nbs & active_set
            count = len(active_nbs)
            fan_in[nid] = count
            # Also sum edge weights from active neighbors
            if count > 0:
                w_sum = 0.0
                for nb_id in active_nbs:
                    w_sum += wm._get_raw_edge_weight(nb_id, nid)
                total_weight[nid] = w_sum

        # Re-weight: activation *= (1 + log2(fan_in)) for fan_in >= 2
        # fan_in 0-1: no boost (lonely node)
        # fan_in 2: 2x, fan_in 4: 3x, fan_in 8: 4x, etc.
        boosted = 0
        for nid in active_set:
            fi = fan_in.get(nid, 0)
            if fi >= 2:
                multiplier = 1.0 + math.log2(fi)
                act[nid] *= multiplier
                boosted += 1

        if boosted:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["converge_boosted"] = boosted
        info["converge_total"] = len(active_set)
        info["converge_max_fanin"] = max(fan_in.values()) if fan_in else 0
        return 0.0

    def _do_write_top(self, info: dict) -> float:
        """Write the highest-activation WM token directly to string_buffer.

        Single-step equivalent of writeText + appendText. Skips the
        token_buffer staging area — puts the top activated token straight
        into string_buffer for immediate use by submit.
        """
        if not self._wm or not self._wm._ctx_activation:
            info["write_top_empty"] = True
            return 0.0

        act = self._wm._ctx_activation
        best_id = max(act, key=act.get)
        best_token = self._wm.reverse_vocab.get(best_id, "")

        if not best_token or best_token in ALL_CONTROL_TOKENS:
            info["write_top_empty"] = True
            return 0.0

        self.string_buffer.append(best_token)
        info["write_top_token"] = best_token
        info["write_top_activation"] = act[best_id]
        return 0.0

    def _do_read_filtered(self, info: dict) -> float:
        """Read only convergent WM nodes into string_buffer.

        Filters activated nodes to those with fan-in >= 2 from the active
        set (connected to multiple other activated nodes). This surfaces
        tokens that multiple activation paths converge on — discovered
        hub tokens rather than directly activated ones.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 3:
            info["read_filtered_empty"] = True
            return 0.0

        active_set = set(act.keys())

        # Find nodes with fan-in >= 2 from active set
        convergent = []
        for nid in active_set:
            nbs = wm._neighbors.get(nid, set())
            fan_in = len(nbs & active_set)
            if fan_in >= 2:
                token_text = wm.reverse_vocab.get(nid)
                if token_text and token_text not in ALL_CONTROL_TOKENS:
                    convergent.append((nid, act[nid], fan_in, token_text))

        if not convergent:
            info["read_filtered_empty"] = True
            return 0.0

        # Sort by activation descending
        convergent.sort(key=lambda x: x[1], reverse=True)

        self.string_buffer = [token_text for _, _, _, token_text in convergent]
        info["read_filtered_count"] = len(convergent)
        info["read_filtered_max_fanin"] = max(fi for _, _, fi, _ in convergent)
        return 0.0

    # ── Subclass hooks ──

    def _on_reset(self):
        """Called during reset. Set up initial context, content, etc.
        Subclasses set self.context_tokens (which fills string_buffer)."""
        pass

    def _on_control(self, token: str, info: dict) -> float:
        """Handle a subclass-defined control token. Return reward."""
        return 0.0

    def _on_submit(self, info: dict) -> float:
        """Grade the submitted output. Return reward."""
        return 0.0

    def _on_absorb(self, content: list[str], weight: float, info: dict) -> float:
        """Called after absorption. Reward-neutral."""
        return 0.0

    def _on_skip(self, info: dict) -> float:
        """Called on skip."""
        return 0.0

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return (options_list, correct_idx) for content selection.
        Override in subclasses that use optionState."""
        return [], 0

    # ── D6+ Generate-Mode Bridge ──

    def _get_generate_answer(self) -> str | None:
        """Return the correct answer string for generate-mode grading."""
        opts, ci = self._get_content_options()
        if opts and 0 <= ci < len(opts):
            return opts[ci]
        return None

    def _is_generate_mode(self) -> bool:
        """True when env uses generate-mode submit grading."""
        return False

    def _setup_generate_round(self):
        """Pre-load string_buffer for D6+ generate mode after a new question."""
        d = getattr(self, 'difficulty', 1)
        if d < 6:
            return

        answer = self._get_generate_answer()
        if answer is None:
            return

        answer_tokens = answer.split() if ' ' in answer else [answer]

        if d == 6:
            # D6: pre-load answer into string_buffer — AN just submits
            self.string_buffer.extend(answer_tokens)
        elif d == 7:
            # D7: seed answer into string_buffer — TextGen sees it in prompt
            self.string_buffer.extend(["answer:"] + answer_tokens)

    def _grade_generate_submit(self, info: dict) -> float:
        """Grade a generate-mode submit."""
        d = getattr(self, 'difficulty', 1)
        answer = self._get_generate_answer()
        if answer is None:
            info["correct"] = False
            return self._on_content_selected(-1, "", info)

        # Use string_buffer as generated output
        generated = self.string_buffer
        gen_lower = " ".join(t.lower() for t in generated)
        answer_lower = answer.lower()

        if d >= 10:
            correct = gen_lower.strip() == answer_lower.strip()
        elif d >= 9:
            correct = answer_lower in gen_lower
        else:
            correct = answer_lower in gen_lower

        info["correct"] = correct
        info["generated"] = list(generated)
        info["expected"] = answer
        info["generate_difficulty"] = d

        reward = self._on_content_selected(-1, answer if correct else "", info)
        return reward

    def _trim_options_for_difficulty(self, options: list[str], correct_idx: int
                                     ) -> tuple[list[str], int, dict | None]:
        """Reduce option count at lower difficulties."""
        import random
        difficulty = getattr(self, 'difficulty', 4)
        max_opts = {1: 2, 2: 3, 3: 4, 4: 5}.get(difficulty, len(options))
        if len(options) <= max_opts:
            return options, correct_idx, None

        correct_answer = options[correct_idx]
        distractor_indices = [i for i in range(len(options)) if i != correct_idx]
        keep_indices = random.sample(distractor_indices, max_opts - 1)
        new_pos = random.randint(0, max_opts - 1)
        kept_distractors = [options[i] for i in keep_indices]
        trimmed = list(kept_distractors)
        trimmed.insert(new_pos, correct_answer)

        old_to_new = {correct_idx: new_pos}
        new_idx = 0
        for old_idx in keep_indices:
            if new_idx == new_pos:
                new_idx += 1
            old_to_new[old_idx] = new_idx
            new_idx += 1

        return trimmed, new_pos, old_to_new

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Handle content option selection. Return reward."""
        return 0.0

    def _on_done(self, info: dict):
        """Called when episode ends."""
        pass

    def _get_correct_idx(self) -> int:
        """Return index of the correct control action."""
        # Prefer optionState as default correct action
        for i, opt in enumerate(self.options):
            if opt == CTRL_OPTION_STATE:
                return i
        for i, opt in enumerate(self.options):
            if opt == CTRL_SUBMIT:
                return i
        return 0

    # ── Phase 11: Variants & new controls (S84) ──

    def _do_absorb_selective(self, info: dict) -> float:
        """Absorb only the top-K most-activated tokens from string_buffer.

        Unlike full absorb which takes the entire buffer, this filters to
        tokens that have strong WM activation — the AN is saying "remember
        only the parts I'm confident about."
        """
        self._absorb_count += 1
        if self._absorb_count > self._MAX_ABSORB_PER_EPISODE:
            info["absorb_selective_capped"] = True
            return 0.0

        if not self._wm:
            return 0.0

        content = [t for t in self.string_buffer if t and t not in ALL_CONTROL_TOKENS]
        if not content:
            return 0.0

        # Score each token by its current WM activation
        wm = self._wm
        scored = []
        for t in content:
            tid = wm.vocab.get(t)
            if tid is not None:
                act_val = wm._ctx_activation.get(tid, 0.0)
                scored.append((t, act_val))
            else:
                scored.append((t, 0.0))

        # Keep top-5 by activation
        scored.sort(key=lambda x: x[1], reverse=True)
        selected = [t for t, _ in scored[:5]]

        if not selected:
            return 0.0

        w = self._get_absorb_weight()
        wm.observe_sequence(selected, weight_multiplier=w, edge_sample_rate=0.25)
        wm.activate_context(selected)
        wm._ctx_emb_dirty = True

        info["absorb_selective_tokens"] = selected
        info["absorb_selective_weight"] = w
        return self._on_absorb(selected, w, info)

    def _do_absorb_weak(self, info: dict) -> float:
        """Absorb string_buffer at a fixed low weight, ignoring confidence.

        Always uses weight=0.1 regardless of confidence head output.
        Lets the AN deliberately store uncertain material.
        """
        self._absorb_count += 1
        if self._absorb_count > self._MAX_ABSORB_PER_EPISODE:
            info["absorb_weak_capped"] = True
            return 0.0

        if not self._wm:
            return 0.0

        content = [t for t in self.string_buffer if t and t not in ALL_CONTROL_TOKENS]
        if not content:
            return 0.0

        import random as _rng
        if len(content) > 15:
            content = _rng.sample(content, 15)

        FIXED_WEIGHT = 0.1
        self._wm.observe_sequence(content, weight_multiplier=FIXED_WEIGHT,
                                  edge_sample_rate=0.25)
        self._wm.activate_context(content)
        self._wm._ctx_emb_dirty = True

        info["absorb_weak_tokens"] = content
        info["absorb_weak_weight"] = FIXED_WEIGHT
        return self._on_absorb(content, FIXED_WEIGHT, info)

    def _do_query_rank(self, info: dict) -> float:
        """Pick the most-activated buffer token, write its top-K neighbors to string_buffer.

        Bridges querying and writing in one step. The AN gets WM neighbor
        information directly in the buffer for subsequent writeTop/submit.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        content = [t for t in self.string_buffer
                   if t and t not in ALL_CONTROL_TOKENS and t in wm.vocab]
        if not content:
            info["query_rank_empty"] = True
            return 0.0

        # Pick the most-activated token from buffer
        best_token = None
        best_act = -1.0
        for t in content:
            tid = wm.vocab[t]
            act_val = wm._ctx_activation.get(tid, 0.0)
            if act_val > best_act:
                best_act = act_val
                best_token = t

        if best_token is None:
            info["query_rank_empty"] = True
            return 0.0

        # Get top-K neighbors by edge weight
        tid = wm.vocab[best_token]
        neighbors = wm._get_top_neighbors(tid)
        neighbors.sort(key=lambda x: x[1], reverse=True)

        written = 0
        for nb_id, weight in neighbors[:5]:
            nb_token = wm.reverse_vocab.get(nb_id, "")
            if nb_token and nb_token not in ALL_CONTROL_TOKENS:
                self.string_buffer.append(nb_token)
                # Also activate the neighbor
                wm._ctx_activation[nb_id] = min(
                    wm._ctx_activation.get(nb_id, 0) + 0.3, 1.0)
                written += 1

        if written:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["query_rank_seed"] = best_token
        info["query_rank_written"] = written
        self._queried_this_round = True
        return 0.0

    def _do_write_pivot(self, info: dict) -> float:
        """Write the token with most shared neighbors with current context.

        Instead of raw activation (writeTop), picks the node that best
        bridges the currently activated concepts — the pivot node.
        """
        if not self._wm or not self._wm._ctx_activation:
            info["write_pivot_empty"] = True
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        active_set = set(act.keys())

        if len(active_set) < 2:
            info["write_pivot_empty"] = True
            return 0.0

        # Score each activated node by how many other activated nodes are neighbors
        best_id = None
        best_fan_in = -1
        for nid in active_set:
            nbs = wm._neighbors.get(nid, set())
            fan_in = len(nbs & active_set)
            if fan_in > best_fan_in:
                best_fan_in = fan_in
                best_id = nid

        if best_id is None:
            info["write_pivot_empty"] = True
            return 0.0

        token = wm.reverse_vocab.get(best_id, "")
        if not token or token in ALL_CONTROL_TOKENS:
            info["write_pivot_empty"] = True
            return 0.0

        self.string_buffer.append(token)
        info["write_pivot_token"] = token
        info["write_pivot_fan_in"] = best_fan_in
        return 0.0

    def _do_write_sequence(self, info: dict) -> float:
        """Write the next token from the best-matching WM sequence.

        Looks at the string_buffer as a partial sequence, finds WM sequences
        that match it, and writes the next token in the best match.
        Leverages WM sequential knowledge for text production.
        """
        if not self._wm:
            info["write_sequence_empty"] = True
            return 0.0

        wm = self._wm
        content = [t for t in self.string_buffer
                   if t and t not in ALL_CONTROL_TOKENS and t in wm.vocab]
        if not content:
            info["write_sequence_empty"] = True
            return 0.0

        # Use last 3 tokens as search context
        search_ctx = content[-3:]
        ctx_ids = [wm.vocab[t] for t in search_ctx]

        # Find sequences containing the last token at various positions
        last_id = ctx_ids[-1]
        candidate_seqs = wm._token_sequences.get(last_id, set())
        if not candidate_seqs:
            info["write_sequence_empty"] = True
            return 0.0

        # For each candidate sequence, check if the context matches
        # by looking for the token at consecutive positions
        from collections import Counter
        next_token_votes: Counter = Counter()

        for seq_id in list(candidate_seqs)[:50]:  # Cap search
            # Find positions of last_id in this sequence
            for pos in range(wm._max_seq_pos + 1):
                if seq_id in wm._token_pos_sequences.get((last_id, pos), set()):
                    # Check if preceding tokens match context
                    match_count = 1
                    for offset, cid in enumerate(reversed(ctx_ids[:-1]), 1):
                        check_pos = pos - offset
                        if check_pos < 0:
                            break
                        if seq_id in wm._token_pos_sequences.get((cid, check_pos), set()):
                            match_count += 1
                        else:
                            break

                    # Look for next token at pos+1
                    next_pos = pos + 1
                    for nid in wm.reverse_vocab:
                        if seq_id in wm._token_pos_sequences.get((nid, next_pos), set()):
                            next_token_votes[nid] += match_count
                            break  # One token per position per seq

        if not next_token_votes:
            info["write_sequence_empty"] = True
            return 0.0

        # Pick the most-voted next token
        best_id = next_token_votes.most_common(1)[0][0]
        token = wm.reverse_vocab.get(best_id, "")
        if not token or token in ALL_CONTROL_TOKENS:
            info["write_sequence_empty"] = True
            return 0.0

        self.string_buffer.append(token)
        info["write_sequence_token"] = token
        info["write_sequence_votes"] = next_token_votes.most_common(1)[0][1]
        return 0.0

    def _do_generate_constrained(self, info: dict) -> float:
        """Call TextGen but filter output to WM-known tokens only.

        Like generate, but each output token must exist in WM vocabulary.
        Forces generation to stay within known territory.
        """
        if not self._textgen or not self._textgen._trained:
            return 0.0
        if not self._wm:
            return 0.0

        prompt = self.string_buffer[-15:] if self.string_buffer else []
        if not prompt:
            return 0.0

        try:
            gen = self._textgen.generate(
                prompt, max_tokens=15, temperature=0.8,
                top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]

            # Filter to WM-known tokens
            wm_vocab = self._wm.vocab
            filtered = [t for t in new_tokens
                        if t in wm_vocab and t not in ALL_CONTROL_TOKENS]

            if filtered:
                self.string_buffer.extend(filtered)
                info["generate_constrained"] = filtered
                info["generate_constrained_filtered"] = len(new_tokens) - len(filtered)
            else:
                info["generate_constrained_all_filtered"] = True

            return 0.0
        except Exception:
            return 0.0

    def _do_rewind(self, info: dict) -> float:
        """Restore string_buffer to its state before the last buffer-modifying control.

        Gives the AN an undo capability. If no history exists, does nothing.
        """
        if not self._buffer_history:
            info["rewind_empty"] = True
            return 0.0

        old_buffer = self._buffer_history.pop()
        info["rewind_from_len"] = len(self.string_buffer)
        info["rewind_to_len"] = len(old_buffer)
        self.string_buffer = old_buffer
        return 0.0

    def _do_sample_buffer(self, info: dict) -> float:
        """Sample a random token from string_buffer and activate it in WM.

        Creates a feedback loop: generate text -> sample from it ->
        activate WM context from own output -> generate more.
        """
        import random as _rng

        if not self._wm:
            return 0.0

        content = [t for t in self.string_buffer
                   if t and t not in ALL_CONTROL_TOKENS]
        if not content:
            info["sample_buffer_empty"] = True
            return 0.0

        sampled = _rng.choice(content)
        wm = self._wm

        # Activate the sampled token and its neighbors
        tid = wm.vocab.get(sampled)
        if tid is not None:
            wm._ctx_activation[tid] = min(
                wm._ctx_activation.get(tid, 0) + 0.5, 1.0)
            # Light spread to immediate neighbors
            nbs = wm._neighbors.get(tid, set())
            for nb_id in list(nbs)[:5]:
                wm._ctx_activation[nb_id] = min(
                    wm._ctx_activation.get(nb_id, 0) + 0.15, 1.0)
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["sample_buffer_token"] = sampled
        return 0.0

    def _do_equilibrate(self, info: dict) -> float:
        """Rescale each activated node's activation by its mean edge weight to the active set.

        For each activated node, compute the average edge weight to other activated
        nodes it shares an edge with. Multiply activation by (mean_edge_weight / global_mean).
        Nodes that are strongly connected to the current active set get boosted;
        weakly connected nodes get reduced. This is an edge-weight normalization
        of the activation landscape.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 3:
            info["equilibrate_skip"] = "too_few"
            return 0.0

        active_set = set(act.keys())

        # Global mean edge weight: sample up to 200 edges for efficiency
        edges_list = list(wm._edges.values())
        if not edges_list:
            return 0.0
        import random as _rng
        sample = _rng.sample(edges_list, min(200, len(edges_list)))
        global_mean = max(sum(e[1] for e in sample) / len(sample), 0.01)

        # Per-node: mean edge weight to active neighbors
        adjusted = 0
        for nid in list(active_set):
            nbs = wm._neighbors.get(nid, set())
            active_nbs = nbs & active_set
            if not active_nbs:
                continue
            w_sum = 0.0
            for nb_id in active_nbs:
                w_sum += wm._get_raw_edge_weight(nid, nb_id)
            mean_w = w_sum / len(active_nbs)
            # Scale activation: mean_w / global_mean, clamped to [0.2, 3.0]
            scale = max(0.2, min(3.0, mean_w / global_mean))
            act[nid] = min(act[nid] * scale, 1.0)
            adjusted += 1

        if adjusted:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["equilibrate_adjusted"] = adjusted
        info["equilibrate_total"] = len(active_set)
        return 0.0

    def _do_spread(self, info: dict) -> float:
        """Activate 1-hop neighbors of the top-K strongest activated nodes only.

        Unlike the shelved 'retrieve' (spread from ALL activated nodes) or
        'boost' (spread from ALL equally), spread is targeted: only the top 5
        strongest activations propagate, weighted by edge strength. This builds
        on the isolate pattern — find peaks, then expand from them.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if not act:
            info["spread_empty"] = True
            return 0.0

        # Find top-5 strongest activations
        sorted_act = sorted(act.items(), key=lambda x: x[1], reverse=True)
        peaks = sorted_act[:5]

        spread_count = 0
        for nid, peak_val in peaks:
            nbs = wm._neighbors.get(nid, set())
            if not nbs:
                continue
            # Score neighbors by edge weight
            nb_scores = []
            for nb_id in nbs:
                if nb_id not in act:  # only spread to inactive nodes
                    ew = wm._get_raw_edge_weight(nid, nb_id)
                    nb_scores.append((nb_id, ew))
            nb_scores.sort(key=lambda x: x[1], reverse=True)
            # Activate top 4 neighbors per peak, scaled by edge weight and peak activation
            for nb_id, ew in nb_scores[:4]:
                new_val = min(ew, 1.0) * peak_val * 0.5
                if nb_id in act:
                    act[nb_id] = max(act[nb_id], new_val)
                else:
                    act[nb_id] = new_val
                    spread_count += 1

        if spread_count:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["spread_peaks"] = len(peaks)
        info["spread_new_nodes"] = spread_count
        return 0.0

    def _do_bridge(self, info: dict) -> float:
        """BFS shortest path between two distant activated peaks.

        Finds the two highest-activation nodes that do NOT share a direct edge,
        then runs BFS to find the shortest path between them through the WM graph.
        Activates all intermediate path nodes and writes the path tokens to buffer.
        Useful for analogies, multi-step reasoning, and discovering relational chains.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 2:
            info["bridge_skip"] = "too_few"
            return 0.0

        # Find two strongest activated nodes that aren't direct neighbors
        sorted_act = sorted(act.items(), key=lambda x: x[1], reverse=True)
        source, target = None, None
        for i, (nid_a, _) in enumerate(sorted_act):
            for nid_b, _ in sorted_act[i + 1:]:
                nbs_a = wm._neighbors.get(nid_a, set())
                if nid_b not in nbs_a:
                    source, target = nid_a, nid_b
                    break
            if source is not None:
                break

        if source is None:
            # All top nodes are directly connected — no bridge needed
            info["bridge_skip"] = "all_connected"
            return 0.0

        # BFS from source to target, max depth 6
        from collections import deque
        visited = {source: None}
        queue = deque([(source, 0)])
        found = False
        while queue:
            current, depth = queue.popleft()
            if depth >= 6:
                continue
            for nb in wm._neighbors.get(current, set()):
                if nb not in visited:
                    visited[nb] = current
                    if nb == target:
                        found = True
                        break
                    queue.append((nb, depth + 1))
            if found:
                break

        if not found:
            info["bridge_skip"] = "no_path"
            return 0.0

        # Reconstruct path
        path = []
        node = target
        while node is not None:
            path.append(node)
            node = visited[node]
        path.reverse()

        # Activate intermediate path nodes, write path tokens to buffer
        intermediates = path[1:-1]  # exclude source and target (already active)
        activated = 0
        path_tokens = []
        rev_vocab = {v: k for k, v in wm.vocab.items()} if hasattr(wm, 'vocab') else {}
        for nid in path:
            token = rev_vocab.get(nid, f"#{nid}")
            path_tokens.append(token)
        for nid in intermediates:
            if nid not in act:
                act[nid] = 0.5
                activated += 1
            else:
                act[nid] = min(act[nid] + 0.3, 1.0)

        if activated:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        # Write path to buffer
        if path_tokens:
            self.string_buffer = path_tokens

        info["bridge_path_len"] = len(path)
        info["bridge_activated"] = activated
        return 0.0

    def _do_cluster(self, info: dict) -> float:
        """Compute local clustering coefficient per activated node. Boost clustered, reduce isolated.

        For each activated node, measure what fraction of its activated neighbors
        are also neighbors of each other (triangle density). Nodes in tight clusters
        get boosted; nodes whose neighbors don't connect to each other get reduced.
        This is the graph-theoretic clustering coefficient adapted to the active set.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 4:
            info["cluster_skip"] = "too_few"
            return 0.0

        active_set = set(act.keys())

        # Compute local clustering coefficient for each activated node
        coefficients = {}
        for nid in active_set:
            nbs = wm._neighbors.get(nid, set())
            active_nbs = list(nbs & active_set)
            k = len(active_nbs)
            if k < 2:
                coefficients[nid] = 0.0
                continue
            # Count edges among active neighbors (sample if too many)
            import random as _rng
            if k <= 15:
                triangle_edges = 0
                for i, a in enumerate(active_nbs):
                    a_nbs = wm._neighbors.get(a, set())
                    for b in active_nbs[i + 1:]:
                        if b in a_nbs:
                            triangle_edges += 1
                possible = k * (k - 1) // 2
                coefficients[nid] = triangle_edges / possible if possible > 0 else 0.0
            else:
                # Sample 50 pairs
                hits = 0
                samples = 50
                for _ in range(samples):
                    a, b = _rng.sample(active_nbs, 2)
                    a_nbs = wm._neighbors.get(a, set())
                    if b in a_nbs:
                        hits += 1
                coefficients[nid] = hits / samples

        if not coefficients:
            return 0.0

        # Rescale activations: multiply by (0.3 + 1.4 * cc)
        # cc=0 → 0.3x (reduced), cc=0.5 → 1.0x (neutral), cc=1.0 → 1.7x (boosted)
        adjusted = 0
        for nid in active_set:
            cc = coefficients.get(nid, 0.0)
            scale = 0.3 + 1.4 * cc
            act[nid] = min(act[nid] * scale, 1.0)
            adjusted += 1

        if adjusted:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        mean_cc = sum(coefficients.values()) / len(coefficients) if coefficients else 0.0
        info["cluster_adjusted"] = adjusted
        info["cluster_mean_cc"] = round(mean_cc, 4)
        return 0.0

    def _do_sort_edge(self, info: dict) -> float:
        """Sort activations by connectivity: rewrite values proportional to active edge count.

        For each activated node, count how many edges it has to other activated nodes.
        Then rewrite activation values so the most-connected node gets the highest
        activation and the least-connected gets the lowest, preserving relative ordering
        by connectivity. This is a rank-based transform — activation magnitude becomes
        a pure function of local connectivity structure.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 3:
            info["sort_edge_skip"] = "too_few"
            return 0.0

        active_set = set(act.keys())

        # Count active edges per node
        edge_counts = {}
        for nid in active_set:
            nbs = wm._neighbors.get(nid, set())
            edge_counts[nid] = len(nbs & active_set)

        # Sort by edge count, assign linearly spaced activation values
        sorted_nodes = sorted(edge_counts.items(), key=lambda x: x[1])
        n = len(sorted_nodes)
        for rank, (nid, _) in enumerate(sorted_nodes):
            # Linear map: rank 0 → 0.1, rank n-1 → 1.0
            act[nid] = 0.1 + 0.9 * (rank / max(n - 1, 1))

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["sort_edge_nodes"] = n
        info["sort_edge_max_edges"] = sorted_nodes[-1][1] if sorted_nodes else 0
        return 0.0

    def _do_consensus(self, info: dict) -> float:
        """RANSAC-style consensus detection among activated nodes.

        Samples random triads of activated nodes. A triad is "consistent" if all
        three pairs share edges (triangle). Count how often each node appears in
        consistent triads. Nodes that frequently appear in triangles are "inliers"
        (part of the consensus). Nodes that rarely appear are "outliers" (noise).
        Deactivate outlier nodes that fall below the consensus threshold.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 5:
            info["consensus_skip"] = "too_few"
            return 0.0

        import random as _rng

        active_list = list(act.keys())
        n = len(active_list)

        # Sample triads: min(100, n*3) random samples
        n_samples = min(100, n * 3)
        inlier_count = {nid: 0 for nid in active_list}
        total_appearances = {nid: 0 for nid in active_list}

        for _ in range(n_samples):
            triad = _rng.sample(active_list, min(3, n))
            if len(triad) < 3:
                continue
            a, b, c = triad
            # Check if all three pairs share edges (complete triangle)
            nbs_a = wm._neighbors.get(a, set())
            nbs_b = wm._neighbors.get(b, set())
            is_triangle = (b in nbs_a and c in nbs_a and c in nbs_b)

            for nid in triad:
                total_appearances[nid] += 1
                if is_triangle:
                    inlier_count[nid] += 1

        # Compute consensus ratio per node
        deactivated = 0
        for nid in active_list:
            total = total_appearances[nid]
            if total < 3:
                continue  # too few samples to judge
            ratio = inlier_count[nid] / total
            if ratio < 0.1:
                # Outlier: appears in very few triangles — deactivate
                del act[nid]
                deactivated += 1
            elif ratio < 0.3:
                # Weak: reduce activation
                act[nid] *= 0.4

        if deactivated:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

        info["consensus_sampled"] = n_samples
        info["consensus_deactivated"] = deactivated
        info["consensus_survived"] = len(act)
        return 0.0

    def _do_histogram(self, info: dict) -> float:
        """Histogram equalization on activations using edge weight distribution.

        Bins activated nodes by their mean edge weight to the active set. Then
        redistributes activation values so that each bin gets equal representation
        in the activation spectrum. Nodes in sparse edge-weight bins get boosted,
        nodes in dense bins get compressed. This removes magnitude bias and spreads
        information evenly across the activation range — analogous to histogram
        equalization in image processing.
        """
        if not self._wm:
            return 0.0

        wm = self._wm
        act = wm._ctx_activation
        if len(act) < 4:
            info["histogram_skip"] = "too_few"
            return 0.0

        active_set = set(act.keys())

        # Compute mean edge weight per node to active neighbors
        edge_means = {}
        for nid in active_set:
            nbs = wm._neighbors.get(nid, set())
            active_nbs = nbs & active_set
            if not active_nbs:
                edge_means[nid] = 0.0
                continue
            w_sum = sum(wm._get_raw_edge_weight(nid, nb) for nb in active_nbs)
            edge_means[nid] = w_sum / len(active_nbs)

        if not edge_means:
            return 0.0

        # Sort by edge mean, assign equalized activations
        sorted_nodes = sorted(edge_means.items(), key=lambda x: x[1])
        n = len(sorted_nodes)
        for rank, (nid, _) in enumerate(sorted_nodes):
            # CDF mapping: rank → uniform [0.1, 1.0]
            act[nid] = 0.1 + 0.9 * (rank / max(n - 1, 1))

        wm._ctx_emb_dirty = True
        wm._cached_activation_summary = None

        info["histogram_nodes"] = n
        return 0.0

    def _get_absorbable_content(self) -> list[str]:
        """Return tokens that would be absorbed."""
        return [t for t in self.string_buffer if t and t not in ALL_CONTROL_TOKENS]

    # ── Interface ──

    def get_problem_tokens(self) -> list[str]:
        return self.string_buffer + ["?"] if self.string_buffer else []

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.string_buffer

    def get_initial_context(self) -> list[str]:
        """Return the environment's initial question context for WM activation.

        This is captured from string_buffer after _on_reset() and before
        the buffer is cleared. The training loop should use this for
        wm.activate_context() instead of get_context_tokens().
        """
        return getattr(self, '_initial_context', self.string_buffer)

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return len(self.options)

    def render(self, screen=None) -> None:
        pass
