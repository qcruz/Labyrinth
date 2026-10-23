"""
Source Evaluation — Agent learns to assess information source quality.

Built on the control token architecture: the AN picks from control tokens
only (absorb, skip, review, retrieve, submit). Content from the source
is shown in context and acted upon by controls.

Source types:
  - Reliable: real sequences drawn from well-connected WM regions
  - Unreliable: fabricated sequences with shuffled/random tokens
  - Mixed: real structure but with some corrupted tokens

Key learning signal: the AN's confidence when choosing 'absorb' becomes
the weight_multiplier for WM edge creation. High confidence on reliable
sources = strong edges. Low confidence on unreliable = weak/no edges.

Episode structure (per round):
  1. Context shows source content + topic
  2. AN picks control: absorb, skip, review, retrieve, submit
  3. Absorb: content → WM at confidence weight. Reward if source reliable.
  4. Skip: move on. Reward if source unreliable.
  5. Review: get confidence signal (informational, no direct reward).
  6. Submit: end round, move to verification question.
  7. Retrieve: enrich working buffer from WM (may help review/decision).

After absorb/skip decision, a verification question tests whether the
right choice was made.

Requires WM via set_tools(). Uses WM content as the source of
"reliable" information — no external data injected.
"""

import random
import torch
from .control_env import ControlEnv, CTRL_ABSORB, CTRL_SKIP, CTRL_REVIEW, CTRL_RETRIEVE, CTRL_SUBMIT, CTRL_OPTION_STATE


class SourceEvaluationEnv(ControlEnv):
    """
    Agent evaluates source quality using control tokens only.
    Content is in context — controls decide what to do with it.
    """

    def __init__(self, difficulty: int = 1, rounds: int = 6,
                 max_steps_per_round: int = 5):
        # Start with core controls: absorb, skip, review
        # retrieve and submit available but gated contextually
        super().__init__(max_steps=rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.max_steps_per_round = max_steps_per_round

        # Per-round state
        self.current_round = 0
        self.source_type = "reliable"
        self.source_tokens: list[str] = []
        self.topic_tokens: list[str] = []
        self.round_decided = False  # absorb or skip chosen this round
        self.steps_this_round = 0

        # Scoring
        self.correct_absorbs = 0
        self.correct_skips = 0
        self.bad_absorbs = 0
        self.missed_absorbs = 0
        self.reviews_before_decision = 0

    def _on_reset(self):
        self.current_round = 0
        self.correct_absorbs = 0
        self.correct_skips = 0
        self.bad_absorbs = 0
        self.missed_absorbs = 0
        self.reviews_before_decision = 0
        self._new_round()

    def _new_round(self):
        """Set up a new source evaluation round."""
        self.round_decided = False
        self.steps_this_round = 0
        self.working_buffer = []
        self.output_buffer = []

        self.topic_tokens = self._sample_topic()
        self.source_type = self._pick_source_type()
        self.source_tokens = self._generate_source(self.source_type)

        # Context shows the source content
        self.context_tokens = (
            ["source:"]
            + self.source_tokens[:10]
            + ["about:"]
            + self.topic_tokens[:3]
        )

    def _is_control_available(self, token: str) -> bool:
        """Gate controls based on round state."""
        if self.round_decided:
            # After decision, only submit to move to next round
            return token == CTRL_SUBMIT
        if token == CTRL_SUBMIT:
            # Can't submit until a decision is made
            return self.round_decided
        if token == CTRL_OPTION_STATE:
            # Not used in this env
            return False
        if token == "generate":
            # Not used in this env
            return False
        return super()._is_control_available(token)

    def _get_correct_idx(self) -> int:
        """Correct action: absorb reliable, skip unreliable, review mixed."""
        for i, opt in enumerate(self.options):
            if self.source_type == "reliable" and opt == CTRL_ABSORB:
                return i
            if self.source_type == "unreliable" and opt == CTRL_SKIP:
                return i
            if self.source_type == "mixed" and opt == CTRL_REVIEW:
                return i
        return 0

    def _get_absorbable_content(self) -> list[str]:
        """The source tokens are what gets absorbed."""
        return list(self.source_tokens)

    # ── Control handlers ──

    def _on_absorb(self, content, weight, info):
        """Score the absorption decision."""
        self.round_decided = True
        info["source_type"] = self.source_type
        info["absorb_weight"] = weight

        if self.source_type == "reliable":
            self.correct_absorbs += 1
            return 1.5
        elif self.source_type == "unreliable":
            self.bad_absorbs += 1
            return -2.0
        else:  # mixed
            return -0.3

    def _on_skip(self, info):
        """Score the skip decision."""
        self.round_decided = True
        info["source_type"] = self.source_type

        if self.source_type == "unreliable":
            self.correct_skips += 1
            return 1.0
        elif self.source_type == "reliable":
            self.missed_absorbs += 1
            return -0.5
        else:  # mixed
            return 0.3

    def _on_submit(self, info):
        """Submit = advance to next round."""
        self.current_round += 1
        info["rounds_completed"] = self.current_round

        if self.current_round >= self.max_rounds:
            # Final round done
            return 0.0

        # Start next round
        self._new_round()
        return 0.0

    def _do_review(self, info):
        """Review gives the AN information about source quality via confidence."""
        if not self.round_decided:
            self.reviews_before_decision += 1

        # Check WM corroboration as a quality signal
        corroboration = self._check_corroboration()
        info["corroboration"] = corroboration
        info["source_type"] = self.source_type
        info["review_confidence"] = self._get_confidence()

        # After review, update context with corroboration signal
        corr_label = "strong" if corroboration > 0.5 else "weak" if corroboration > 0.2 else "none"
        self.context_tokens = (
            ["source:"]
            + self.source_tokens[:10]
            + ["about:"]
            + self.topic_tokens[:3]
            + ["corroboration:", corr_label]
        )
        return 0.0  # informational only

    def _do_retrieve(self, info):
        """Retrieve WM context about the topic — helps inform decision."""
        reward = super()._do_retrieve(info)
        # Add retrieved context to display
        if self.working_buffer:
            self.context_tokens = (
                ["source:"]
                + self.source_tokens[:8]
                + ["about:"]
                + self.topic_tokens[:3]
                + ["wm_context:"]
                + self.working_buffer[:5]
            )
        return reward

    def _check_corroboration(self) -> float:
        """Check if source tokens have WM edge support."""
        if not self._wm or not self.source_tokens:
            return 0.0

        hits = 0
        total = 0
        for i in range(len(self.source_tokens) - 1):
            t1 = self.source_tokens[i]
            t2 = self.source_tokens[i + 1]
            id1 = self._wm.vocab.get(t1)
            id2 = self._wm.vocab.get(t2)
            if id1 is not None and id2 is not None:
                total += 1
                edge = self._wm._edges.get((id1, id2))
                if edge and edge["weight"] > 0.1:
                    hits += 1
        if total == 0:
            return 0.0
        return hits / total

    def _on_done(self, info):
        """Summary stats."""
        total = (self.correct_absorbs + self.correct_skips
                 + self.bad_absorbs + self.missed_absorbs)
        info["correct_absorbs"] = self.correct_absorbs
        info["correct_skips"] = self.correct_skips
        info["bad_absorbs"] = self.bad_absorbs
        info["missed_absorbs"] = self.missed_absorbs
        info["decision_accuracy"] = ((self.correct_absorbs + self.correct_skips)
                                     / max(total, 1))
        info["reviews_before_decision"] = self.reviews_before_decision
        info["rounds_completed"] = self.current_round

    # ── Step override for per-round step tracking ──

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1

        # If we've exhausted steps this round without deciding, force skip
        if (self.steps_this_round >= self.max_steps_per_round
                and not self.round_decided):
            # Auto-skip: ran out of time without deciding
            info_stub = {"forced_skip": True}
            self._on_skip(info_stub)
            self.round_decided = True

        return super().step(action)

    # ── Source generation (same as before) ──

    def _sample_topic(self) -> list[str]:
        if not self._wm or not self._wm.vocab:
            return ["unknown", "topic"]
        candidates = []
        vocab_items = list(self._wm.vocab.items())
        random.shuffle(vocab_items)
        for token, node_id in vocab_items[:200]:
            if len(token) < 3 or token.startswith("<"):
                continue
            neighbors = self._wm._neighbors.get(node_id, set())
            if 3 <= len(neighbors) <= 50:
                candidates.append((token, node_id))
            if len(candidates) >= 20:
                break
        if not candidates:
            return ["unknown", "topic"]
        seed_token, seed_id = random.choice(candidates)
        neighbors = list(self._wm._neighbors.get(seed_id, set()))
        if not neighbors:
            return [seed_token]
        topic = [seed_token]
        random.shuffle(neighbors)
        for nb_id in neighbors[:3]:
            nb_token = self._wm.reverse_vocab.get(nb_id)
            if nb_token and len(nb_token) >= 2 and not nb_token.startswith("<"):
                topic.append(nb_token)
        return topic

    def _pick_source_type(self) -> str:
        r = random.random()
        if self.difficulty <= 1:
            return "reliable" if r < 0.7 else "unreliable"
        elif self.difficulty <= 2:
            return "reliable" if r < 0.5 else "unreliable"
        else:
            if r < 0.4:
                return "reliable"
            elif r < 0.7:
                return "unreliable"
            else:
                return "mixed"

    def _generate_source(self, source_type: str) -> list[str]:
        if source_type == "reliable":
            return self._gen_reliable()
        elif source_type == "unreliable":
            return self._gen_unreliable()
        else:
            return self._gen_mixed()

    def _gen_reliable(self) -> list[str]:
        if not self._wm or not self.topic_tokens:
            return ["information", "about", "this", "topic"]
        seed = self.topic_tokens[0]
        seed_id = self._wm.vocab.get(seed)
        if seed_id is None:
            return self.topic_tokens[:5]
        sequence = [seed]
        current_id = seed_id
        visited = {seed_id}
        for _ in range(7):
            neighbors = self._wm._neighbors.get(current_id, set())
            cands = []
            for nb_id in neighbors:
                if nb_id in visited:
                    continue
                nb_token = self._wm.reverse_vocab.get(nb_id)
                if nb_token and len(nb_token) >= 2 and not nb_token.startswith("<"):
                    edge = self._wm._edges.get((current_id, nb_id))
                    w = edge["weight"] if edge else 0.0
                    cands.append((nb_id, nb_token, w))
            if not cands:
                break
            cands.sort(key=lambda x: x[2], reverse=True)
            pick = random.choice(cands[:5])
            sequence.append(pick[1])
            visited.add(pick[0])
            current_id = pick[0]
        return sequence

    def _gen_unreliable(self) -> list[str]:
        if not self._wm or not self._wm.vocab:
            return ["wrong", "bad", "fake", "data"]
        all_tokens = [t for t in self._wm.vocab.keys()
                      if len(t) >= 2 and not t.startswith("<")]
        if len(all_tokens) < 8:
            return ["wrong", "bad", "fake", "data"]
        topic_ids = set()
        for t in self.topic_tokens:
            tid = self._wm.vocab.get(t)
            if tid is not None:
                topic_ids.add(tid)
                topic_ids.update(self._wm._neighbors.get(tid, set()))
        unrelated = [t for t in all_tokens
                     if self._wm.vocab.get(t) not in topic_ids]
        if len(unrelated) < 6:
            unrelated = all_tokens
        random.shuffle(unrelated)
        return [self.topic_tokens[0]] + unrelated[:6]

    def _gen_mixed(self) -> list[str]:
        reliable = self._gen_reliable()
        if len(reliable) < 4:
            return reliable
        result = list(reliable)
        all_tokens = [t for t in self._wm.vocab.keys()
                      if len(t) >= 2 and not t.startswith("<")]
        if not all_tokens:
            return result
        n_corrupt = max(1, len(result) // 3)
        corrupt_idx = random.sample(range(1, len(result)),
                                    min(n_corrupt, len(result) - 1))
        for idx in corrupt_idx:
            result[idx] = random.choice(all_tokens)
        return result
