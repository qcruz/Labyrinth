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

# Phase 2: AN-directed retrieval — locally-scoped WM queries
CTRL_QUERY_DIRECT = "query_direct"      # Pick token → WM returns top-K neighbors + weights
CTRL_QUERY_COMPARE = "query_compare"    # Pick two tokens → WM returns 6-channel comparison
CTRL_QUERY_SEQUENCE = "query_sequence"  # Pick token → WM returns positional co-occurrence hits

ALL_CONTROL_TOKENS = [
    CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE, CTRL_QUERY_SEQUENCE,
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

        # Pending content from optionState — submit uses these
        self._pending_content: list[str] = []
        self._pending_correct_idx: int = -1
        self._pre_option_context: list[str] = []  # context before optionState appended options

        # Retrieve query mode: targeted WM retrieval
        self._in_retrieve_query: bool = False
        self._retrieve_options: list[str] = []
        self._retrieve_correct_idx: int = 0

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
        ["retrieve", "search", "find", "lookup", "query", "fetch"],
        ["retrieve", "neighbors", "context", "pull", "gather"],
        ["optionState", "choose", "pick", "select", "decide", "option"],
        ["optionState", "answer", "content", "choice", "respond"],
        ["generate", "write", "compose", "create", "produce", "output"],
        ["generate", "text", "words", "sentence", "draft"],
        ["review", "check", "assess", "evaluate", "quality", "confidence"],
        ["review", "inspect", "verify", "proofread"],
        ["submit", "commit", "send", "finalize", "done", "complete"],
        ["submit", "deliver", "finish", "accept"],
        ["absorb", "learn", "memorize", "store", "remember", "retain"],
        ["absorb", "integrate", "knowledge", "encode"],
        ["skip", "pass", "ignore", "next", "decline", "abstain"],
        ["skip", "bypass", "omit", "continue"],
        ["query_direct", "neighbors", "lookup", "direct", "adjacent", "nearby"],
        ["query_direct", "explore", "expand", "inspect", "probe"],
        ["query_compare", "compare", "match", "similarity", "relate", "versus"],
        ["query_compare", "difference", "contrast", "overlap", "shared"],
        ["query_sequence", "sequence", "pattern", "position", "order", "cooccur"],
        ["query_sequence", "chain", "progression", "series", "follow"],
    ]

    def set_tools(self, wm, textgen=None, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an
        if self._wm:
            # Register control tokens so their WM signal is zeroed
            self._wm.register_control_tokens(ALL_CONTROL_TOKENS)
            # Give each control token a unique WM neighborhood
            for seq in self._CONTROL_IDENTITY_SEQS * 5:
                self._wm.observe_sequence(seq)

    def _get_absorb_weight(self) -> float:
        """AN confidence as absorption weight."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            val = c.item() if c.dim() == 0 else c.mean().item()
            return max(0.1, val)
        return 1.0

    def _get_confidence(self) -> float:
        """Current AN confidence value."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            c = self._an.last_confidence
            if c.dim() == 0:
                return c.item()
            return c.mean().item()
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
            if ct == CTRL_SUBMIT and not self._pending_content and not self.output_buffer:
                continue  # nothing to submit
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
        self._pending_content = []
        self._pending_correct_idx = -1
        self._in_retrieve_query = False
        self._retrieve_options = []
        self._retrieve_correct_idx = 0
        self._has_retrieved = False
        self._queried_this_round = False
        self._on_reset()
        self._refresh_options()
        return torch.zeros(self.OBS_SIZE)

    def _refresh_options(self):
        """Build option set from available control tokens (or retrieve query mode)."""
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

        else:
            # Subclass-defined control token
            reward = self._on_control(chosen, info)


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
            if (t not in seen and len(t) > 1
                    and t not in ALL_CONTROL_TOKENS
                    and not t.startswith("<") and t != "?"):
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

        Pulls neighbors of the query token into working buffer and
        updates context with retrieved information.
        """
        if not self._wm:
            return -0.1

        info["query_token"] = query_token
        new_tokens = []
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS) | {query_token}

        # Primary: direct neighbors of the query token
        qid = self._wm.vocab.get(query_token)
        if qid is not None:
            for nb_id in list(self._wm._neighbors.get(qid, set()))[:10]:
                nb = self._wm.reverse_vocab.get(nb_id)
                if (nb and nb not in exclude
                        and len(nb) > 1 and not nb.startswith("<")):
                    new_tokens.append(nb)
                    exclude.add(nb)
                if len(new_tokens) >= 5:
                    break

        # Fallback: pivot candidates seeded by the query token
        if len(new_tokens) < 3:
            try:
                pivots = self._wm.find_pivot_candidates([query_token], k=10)
                for token, score in pivots:
                    if token not in exclude and len(token) > 1:
                        new_tokens.append(token)
                        exclude.add(token)
                    if len(new_tokens) >= 5:
                        break
            except Exception:
                pass

        self.working_buffer.extend(new_tokens)
        # Update context with retrieved info
        if new_tokens:
            self.context_tokens = (
                self.context_tokens
                + ["context:"] + new_tokens
            )
        info["retrieved"] = new_tokens
        return -0.1  # small cost for the retrieval step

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

    # Base reward for attempting content selection (even if wrong).
    # Must offset the wrong-answer penalty (-1.0) so that at random
    # accuracy (20% on 5-choice), expected submit reward is positive:
    #   0.2 * (1.0 + 2.0) + 0.8 * (1.0 - 1.0) = +0.6
    # This ensures the AN discovers optionState→submit before needing
    # to optimize accuracy. Correct answers still get a large bonus.
    ATTEMPT_REWARD = 1.0

    def _do_submit(self, info: dict) -> float:
        """Submit: if content is pending from optionState, select via AN
        confidence and score. Otherwise, submit output buffer."""
        if self._pending_content and self._an and self._wm:
            # Content selection via AN forward pass
            # Use pre-option context — including answer options in context
            # poisons sequence intersection and dilutes WM signal
            opt_tokens = [[t] for t in self._pending_content]
            select_ctx = self._pre_option_context or self.context_tokens
            ctx_t, opt_t = self._wm.get_compact_state_structured(
                opt_tokens, context_tokens=select_ctx)
            with torch.no_grad():
                logits, value = self._an((ctx_t, opt_t))
                selected_idx = logits.argmax().item()

            selected_option = self._pending_content[selected_idx]
            correct = (selected_idx == self._pending_correct_idx)

            info["correct"] = correct
            info["content_selected"] = selected_option
            info["content_options"] = list(self._pending_content)
            info["confidence"] = self._get_confidence()

            # Expose content selection tensors for training.
            # collect_episodes uses these to create a trainable step
            # so the AN learns to discriminate content options.
            info["_content_ctx"] = ctx_t.clone()
            info["_content_opts"] = opt_t.clone()
            info["_content_correct_idx"] = self._pending_correct_idx

            # Base attempt reward + subclass accuracy reward
            reward = self.ATTEMPT_REWARD + self._on_content_selected(
                selected_idx, selected_option, info)

            # Reset for next round
            self._pending_content = []
            self._pending_correct_idx = -1
            self._pre_option_context = []
            self._has_retrieved = False
            self._queried_this_round = False

            # submitted flag is set by _on_content_selected if episode ends
            # (e.g. last round in MC env sets self.submitted = True)
            return reward

        # No pending content — standard submit
        self.submitted = True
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
        """Load content options into context buffer for later submit.

        Does NOT switch the option space — the AN still sees control tokens.
        Content options are stored as pending and added to context so the
        AN can see them. Submit will use the AN's confidence to select.
        """
        content_opts, correct_idx = self._get_content_options()
        if not content_opts:
            info["option_state_empty"] = True
            return -0.1

        self._pending_content = content_opts
        self._pending_correct_idx = correct_idx
        self._pre_option_context = list(self.context_tokens)  # save before appending

        # Add content options to context so the AN can see them
        self.context_tokens = self.context_tokens + ["options:"] + content_opts

        info["option_state_loaded"] = True
        info["num_content_options"] = len(content_opts)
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
        """Compute recency/pivot-based per-option channels on demand.

        Fills: ch6 (edge_recency), ch7 (multihop_recency),
               ch8 (pivot_affinity).
        Also enriches context with top-scoring options.
        """
        if not self._wm:
            return -0.1

        content_opts, _ = self._get_content_options()
        if not content_opts:
            info["query_compare_empty"] = True
            return -0.1

        ctx = self.context_tokens or []
        opt_toks = [[t] for t in content_opts]

        ch6 = self._wm.compute_edge_recency(ctx, opt_toks)
        ch7 = self._wm.compute_multihop_edge_recency(ctx, opt_toks)
        ch8 = self._wm.compute_pivot_affinity(ctx, opt_toks)
        self._wm.set_channel_override(6, ch6)
        self._wm.set_channel_override(7, ch7)
        self._wm.set_channel_override(8, ch8)

        # Enrich context with top options by combined recency/pivot signal
        scores = [(ch6[i] + ch7[i] + ch8[i], opt)
                  for i, opt in enumerate(content_opts)]
        scores.sort(reverse=True)
        self.context_tokens = self.context_tokens + ["recency:"] + [
            opt for _, opt in scores[:3]]

        info["query_compare_computed"] = True
        info["query_compare_channels"] = [6, 7, 8]

        self._queried_this_round = True
        return 0.0  # queries are free — value comes from accuracy improvement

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
