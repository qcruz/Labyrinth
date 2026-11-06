"""
Llama Conversation — Autonomous model-to-model dialogue via ControlEnv.

Summertalk drives a live conversation with Llama using standard control
tokens. The AN learns WHEN to absorb, retrieve, generate content, and
submit — all through reward signal.

Episode structure:
  1. Llama opens with a statement on a random topic
  2. Llama's message is absorbed into WM
  3. AN uses control tokens to build a response:
     - optionState → select content tokens (from TextGen + WM pivots)
     - absorb → re-absorb Llama's message for deeper WM encoding
     - retrieve → pull WM neighbors into working buffer
     - review → re-observe own output through WM
     - submit → send output buffer to Llama for grading
  4. Llama grades response (1-5) → reward
  5. Conversation advances for max_exchanges rounds

Difficulty levels:
  D1: Auto-absorb, 3 exchanges, simple topics. Reward: content submitted + length
  D2: AN controls absorb, 5 exchanges, broader topics. Reward: WM growth (nodes/edges)
  D3: Full control, 7 exchanges, all topics. Reward: WM growth + transfer improvement
  D4: 10 exchanges, empty seed. Reward: all D3 + model initiates topic
  D5: Unlimited exchanges, empty seed. Reward: sustained WM growth rate

Requires live ollama at http://localhost:11434, or falls back to
pre-cached responses for offline testing.
"""

import json
import random
import re
import urllib.request

import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    ALL_CONTROL_TOKENS,
)


LLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3.1"

TOPICS_D1 = [
    "What is photosynthesis",
    "What causes earthquakes",
    "What is the water cycle",
    "What causes the seasons to change",
    "How does the digestive system work",
]

TOPICS_D2 = TOPICS_D1 + [
    "How does memory work in the brain",
    "How do vaccines work",
    "How does electricity flow through wires",
    "What are black holes",
    "How do ecosystems maintain balance",
    "What causes ocean currents",
    "How does the immune system fight disease",
    "How do birds navigate during migration",
]

TOPICS_D3 = TOPICS_D2 + [
    "Explain how computers process information",
    "What is the theory of evolution",
    "How do languages develop over time",
    "What is climate change",
    "What are the properties of sound waves",
    "What causes volcanic eruptions",
    "How do plants communicate with each other",
    "What is quantum mechanics",
    "How does DNA replication work",
    "What causes the northern lights",
    "How do economies grow and contract",
]

# Pre-cached fallback responses for offline testing
FALLBACK_RESPONSES = [
    "The process involves converting light energy into chemical energy through chlorophyll molecules in plant cells.",
    "Tectonic plates moving beneath the surface create pressure that releases as seismic waves.",
    "Water evaporates from oceans, forms clouds through condensation, and returns as precipitation.",
    "The tilt of Earth's axis relative to its orbital plane causes different amounts of sunlight to reach different regions.",
    "Food is broken down mechanically and chemically as it passes through the stomach and intestines.",
]


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-\u2013\u2014/]', ' ', text)
    tokens = [t for t in text.split() if len(t) > 0]
    return [re.sub(r'[^a-z0-9.]', '', t) for t in tokens
            if re.sub(r'[^a-z0-9.]', '', t)]


def _call_llama(prompt: str, max_tokens: int = 150, temperature: float = 0.7) -> str:
    try:
        data = json.dumps({
            'model': LLAMA_MODEL,
            'prompt': prompt,
            'stream': False,
            'options': {'temperature': temperature, 'num_predict': max_tokens}
        }).encode()
        req = urllib.request.Request(
            LLAMA_URL, data=data,
            headers={'Content-Type': 'application/json'})
        resp = urllib.request.urlopen(req, timeout=60)
        return json.loads(resp.read())['response'].strip()
    except Exception:
        return ""


def _grade_response(topic: str, llama_said: str, summertalk_said: str) -> tuple[int, str]:
    prompt = (
        f"You are grading a student's response in a conversation about: {topic}\n\n"
        f"Your statement: {llama_said[:200]}\n\n"
        f"Student's response: {summertalk_said}\n\n"
        f"Grade the response from 1-5:\n"
        f"1 = Incoherent or completely irrelevant\n"
        f"2 = Somewhat related but mostly wrong or unclear\n"
        f"3 = On topic but shallow or partially correct\n"
        f"4 = Good, relevant, and mostly accurate\n"
        f"5 = Excellent, insightful, and accurate\n\n"
        f"Respond with ONLY the number (1-5) followed by a brief explanation."
    )
    response = _call_llama(prompt, max_tokens=50, temperature=0.3)
    if not response:
        return 3, "grading failed"
    grade = 3
    for char in response:
        if char.isdigit() and 1 <= int(char) <= 5:
            grade = int(char)
            break
    return grade, response[:100]


class LlamaConversationEnv(ControlEnv):
    """
    Live model-to-model conversation using standard control tokens.

    The AN builds responses token-by-token via optionState, then submits
    for Llama grading. Multiple exchanges per episode.

    Requires WM via set_tools(). TextGen optional (improves content candidates).
    """

    def __init__(self, difficulty: int = 1, max_steps: int = 60):
        super().__init__(max_steps=max_steps)
        self.difficulty = difficulty
        self._llama_available = None

        # Difficulty settings
        if difficulty <= 1:
            self.max_exchanges = 3
            self.topics = TOPICS_D1
            self._auto_absorb = True
            self._min_tokens_to_submit = 1
        elif difficulty == 2:
            self.max_exchanges = 5
            self.topics = TOPICS_D2
            self._auto_absorb = False
            self._min_tokens_to_submit = 1
        else:
            self.max_exchanges = 7
            self.topics = TOPICS_D3
            self._auto_absorb = False
            self._min_tokens_to_submit = 2

        # Episode state
        self.exchange = 0
        self.topic = ""
        self.llama_message = ""
        self.llama_tokens: list[str] = []
        self.absorbed_this_exchange = False
        self.total_grade = 0.0
        self.num_responses = 0
        self.transcript: list[dict] = []
        self._generated_responses: list[str] = []  # Full TextGen responses awaiting selection
        self._used_generate_this_exchange = False
        self._wm_snapshot = (0, 0)  # (nodes, edges) at start of exchange

    def _get_wm_size(self) -> tuple[int, int]:
        if self._wm:
            diag = self._wm.get_diagnostics()
            return diag["total_nodes"], diag["total_edges"]
        return 0, 0

    def _check_llama(self) -> bool:
        if self._llama_available is not None:
            return self._llama_available
        test = _call_llama("Say ok", max_tokens=5)
        self._llama_available = len(test) > 0
        return self._llama_available

    def _on_reset(self):
        self.exchange = 0
        self.absorbed_this_exchange = False
        self.total_grade = 0.0
        self.num_responses = 0
        self.transcript = []
        self._generated_responses = []
        self._used_generate_this_exchange = False
        self._wm_snapshot = self._get_wm_size()

        self.topic = random.choice(self.topics)

        # 50% model goes first, 50% llama goes first
        # Both cases: conversation starts with just "hello"
        self._model_goes_first = random.random() < 0.5

        if self._model_goes_first:
            self.llama_message = ""
            self.llama_tokens = []
            self.context_tokens = ["hello"]
        else:
            # Llama gets "hello", responds naturally
            if self._check_llama():
                self.llama_message = _call_llama("hello", max_tokens=150)
            else:
                self.llama_message = random.choice(FALLBACK_RESPONSES)

            self.llama_tokens = _tokenize(self.llama_message)
            self.transcript.append({
                "speaker": "llama", "text": self.llama_message[:200],
            })

            if self._auto_absorb and self._wm and self.llama_tokens:
                self._wm.observe_sequence(self.llama_tokens)
                self.absorbed_this_exchange = True

            self.context_tokens = ["hello"] + self.llama_tokens[:10]

    def _is_control_available(self, token: str) -> bool:
        if token == CTRL_SUBMIT:
            return len(self.output_buffer) >= self._min_tokens_to_submit
        if token == CTRL_ABSORB:
            if self._auto_absorb:
                return False  # D1: handled automatically
            return not self.absorbed_this_exchange
        if token == CTRL_REVIEW:
            return len(self.output_buffer) >= 2
        if token == CTRL_GENERATE:
            # Available whenever TextGen exists — no gating
            return (self._textgen is not None
                    and hasattr(self._textgen, 'generate')
                    and self._textgen._trained)
        if token == CTRL_SKIP:
            return False  # no skipping in conversation
        return super()._is_control_available(token)

    def _get_correct_idx(self) -> int:
        # Ideal workflow: retrieve → generate → optionState (select response) → submit
        for i, opt in enumerate(self.options):
            if not self.absorbed_this_exchange and opt == CTRL_ABSORB:
                return i
            if not self._generated_responses and not self.output_buffer and opt == CTRL_RETRIEVE:
                return i
            if not self._generated_responses and opt == CTRL_GENERATE:
                return i
            if self._generated_responses and opt == CTRL_OPTION_STATE:
                return i  # select from generated responses
            if len(self.output_buffer) >= self._min_tokens_to_submit and opt == CTRL_SUBMIT:
                return i
        return 0

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with full context, store complete response as one option.

        Each generate call produces one full response string. Multiple calls
        accumulate multiple response options. optionState then picks from them.
        """
        if not self._textgen or not self._textgen._trained:
            info["generate_failed"] = True
            return -0.1

        # Build prompt from full current context
        prompt_tokens = ["format", "a", "response", "from", "this", "context:"] + list(self.context_tokens)

        try:
            gen = self._textgen.generate(
                prompt_tokens, max_tokens=20,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt_tokens):]
            filtered = [t for t in new_tokens
                        if t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                        and len(t) > 0]
        except Exception:
            info["generate_failed"] = True
            return -0.1

        if not filtered:
            info["generate_empty"] = True
            return -0.05

        # Store full response as one selectable option
        response_text = " ".join(filtered)
        self._generated_responses.append(response_text)
        self._used_generate_this_exchange = True

        # Add to context so subsequent generates see previous output
        self.context_tokens = (
            self.context_tokens[:10]
            + [f"[gen{len(self._generated_responses)}]:"] + filtered
        )

        info["action"] = "generate"
        info["generated_response"] = response_text
        info["num_responses_available"] = len(self._generated_responses)
        return 0.1

    def _get_content_options(self) -> tuple[list[str], int]:
        """Content options: full generated responses if available, else WM pivots."""
        # Generated responses available — each is a full response string
        if self._generated_responses:
            candidates = list(self._generated_responses)
            # Score each by WM relevance of its tokens to context
            best_idx, best_score = 0, -1.0
            for i, resp in enumerate(candidates):
                score = sum(self._token_relevance(t) for t in resp.split()[:5])
                if score > best_score:
                    best_score = score
                    best_idx = i
            return candidates, best_idx

        # No generation: WM pivot candidates only
        candidates = []
        exclude = set(self.output_buffer[-3:]) | set(ALL_CONTROL_TOKENS)

        if self._wm:
            seed = self.context_tokens[-5:] if self.context_tokens else _tokenize(self.topic)[:2]
            try:
                pivots = self._wm.find_pivot_candidates(seed, k=20)
                for token, _ in pivots:
                    if (token not in candidates
                            and token not in exclude
                            and not token.startswith("<")):
                        candidates.append(token)
                    if len(candidates) >= 5:
                        break
            except Exception:
                pass

        if not candidates:
            return [], 0

        best_idx, best_score = 0, -1.0
        for i, token in enumerate(candidates):
            score = self._token_relevance(token)
            if score > best_score:
                best_score = score
                best_idx = i

        return candidates, best_idx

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

    def _do_option_state(self, info: dict) -> float:
        """Select content and add to response buffer.

        If generated responses exist, each option is a full response string.
        The selected response replaces the output buffer entirely.
        Otherwise falls back to single-token WM pivot selection.
        """
        content_opts, correct_idx = self._get_content_options()
        if not content_opts:
            info["option_state_empty"] = True
            return -0.1

        # Score options via WM + scoring head
        # For full responses, tokenize each for WM scoring
        if self._generated_responses:
            opt_tokens = [resp.split()[:5] for resp in content_opts]
        else:
            opt_tokens = [[t] for t in content_opts]

        cand_set = set()
        for opt in opt_tokens:
            cand_set.update(opt)
        scoring_ctx = [t for t in self.context_tokens if t not in cand_set]

        selected_idx = 0
        if self._wm:
            ctx_t, opt_t = self._wm.get_compact_state_structured(
                opt_tokens, context_tokens=scoring_ctx)
            if opt_t is not None and opt_t.numel() > 0:
                import torch
                n_data_ch = opt_t.shape[1] - 1  # exclude control token ID
                wm_channels = opt_t[:, :n_data_ch]
                ch_min = wm_channels.min(dim=0, keepdim=True).values
                ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
                norm_channels = (wm_channels - ch_min) / ch_range
                if self._an is not None and hasattr(self._an, 'scoring_head'):
                    with torch.no_grad():
                        scores = self._an.scoring_head(norm_channels).squeeze(-1)
                    selected_idx = scores.argmax().item()
                    # Log scoring detail when multiple generated responses
                    if self._generated_responses and len(content_opts) > 1:
                        info["mlp_scores"] = {
                            i: {"score": scores[i].item(),
                                "preview": content_opts[i][:60]}
                            for i in range(len(content_opts))
                        }
                        info["mlp_selected"] = selected_idx
                else:
                    selected_idx = norm_channels.sum(dim=-1).argmax().item()

        selected = content_opts[selected_idx]
        correct = (selected_idx == correct_idx)

        if self._generated_responses:
            # Full response selected — replace output buffer
            self.output_buffer = selected.split()
            # Remove selected from pool
            self._generated_responses.remove(selected)
            info["mode"] = "response_select"
        else:
            # Single token selection
            self.output_buffer.append(selected)
            info["mode"] = "token_select"

        info["token"] = selected
        info["correct"] = correct
        info["candidates"] = content_opts

        # Update context with response progress
        self.context_tokens = (
            self.context_tokens[:10]
            + ["response:"] + self.output_buffer[-8:]
        )
        return 0.1

    def _do_submit(self, info: dict) -> float:
        """Override: submit sends output buffer to Llama for grading.

        Bypasses standard ControlEnv content-selection-at-submit flow.
        Sets content_selected so collect_episodes tracks accuracy:
          D1: correct = non-empty submit
          D2+: correct = non-empty submit AND absorbed this exchange
        """
        self.submitted = False  # don't end episode — multi-exchange
        reward = self._on_submit(info)

        # Hook into collect_episodes accuracy tracking
        # Composite: each exchange scores up to 2 attempts worth of credit
        # - 1 attempt + correct for non-empty submit (base workflow)
        # - 1 attempt + correct if absorbed OR generated (deeper engagement)
        has_content = len(self.output_buffer) > 0 or info.get("buffer_len", 0) > 0
        engaged = self.absorbed_this_exchange or self._used_generate_this_exchange

        # Base attempt: did you submit content?
        info["content_selected"] = True
        info["correct"] = has_content and engaged if self.difficulty >= 2 else has_content

        # Log workflow quality for diagnostics
        info["convo_generated"] = self._used_generate_this_exchange
        info["convo_absorbed"] = self.absorbed_this_exchange

        # Reset per-round state for next exchange
        self._enrichment_count = 0
        self._controls_before_submit = 0
        self._per_control_cost = {}
        self._has_retrieved = False
        self._queried_this_round = False
        self._pending_answers = None
        self._generated_responses = []  # clear for next exchange
        self._used_generate_this_exchange = False

        return reward

    def _get_absorbable_content(self) -> list[str]:
        if self.llama_tokens:
            return list(self.llama_tokens)
        # Model goes first — absorb topic knowledge from context
        return [t for t in self.context_tokens
                if t not in ("conversation:", "topic:", "knowledge:", "composing:",
                             "response:", "generated:", "available:")]

    def _on_absorb(self, content, weight, info):
        self.absorbed_this_exchange = True
        info["absorbed_topic"] = self.topic
        return 0.3  # positive for engaging with content

    def _do_retrieve(self, info: dict) -> float:
        """Pull WM knowledge into context.

        When Llama message exists: re-prime activations with it and pivot-hop.
        When context is sparse (model-first): seed from WM recency signals —
        most recently observed nodes + pivot hops from there.
        """
        if not self._wm:
            return 0.0

        info["action"] = "retrieve_context"
        new_tokens = []
        exclude = set(self.working_buffer) | set(self.output_buffer) | set(ALL_CONTROL_TOKENS)

        if self.llama_tokens:
            # Standard: re-prime with Llama's message and pivot-hop
            self._wm.observe_tokens(self.llama_tokens[:15], read_only=True)
            seed = self.llama_tokens[-5:]
        elif self.working_buffer:
            # Have some composed context — pivot from that
            seed = self.working_buffer[-5:]
        else:
            # Sparse context (model-first, nothing composed yet):
            # Use WM recency — most recently observed nodes as seeds
            recency_pairs = []
            for nid in range(len(self._wm._node_recency)):
                r = self._wm._node_recency[nid]
                if r > 0.01:
                    token = self._wm.reverse_vocab.get(nid, "")
                    if token and len(token) > 1 and not token.startswith("<"):
                        recency_pairs.append((token, r))
            recency_pairs.sort(key=lambda x: -x[1])
            seed = [t for t, _ in recency_pairs[:5]]
            info["recency_seed"] = seed

        if seed:
            try:
                pivots = self._wm.find_pivot_candidates(seed, k=30)
                # Score by edge count — prefer less common (lower count)
                scored = []
                for token, _ in pivots:
                    if token.startswith("<") or token in exclude:
                        continue
                    tid = self._wm.vocab.get(token)
                    ec = len(self._wm._neighbors.get(tid, [])) if tid is not None else 0
                    scored.append((token, ec))
                # Sort ascending — least connected first (outliers)
                scored.sort(key=lambda x: x[1])
                for token, _ in scored:
                    new_tokens.append(token)
                    exclude.add(token)
                    if len(new_tokens) >= 5:
                        break
            except Exception:
                pass

        # Fallback: if pivots returned nothing, sample random WM nodes
        # preferring less common ones (outliers)
        if not new_tokens and self._wm and self._wm.vocab:
            all_nodes = []
            for token, tid in self._wm.vocab.items():
                if token.startswith("<") or token in exclude:
                    continue
                ec = len(self._wm._neighbors.get(tid, []))
                all_nodes.append((token, ec))
            if all_nodes:
                # Sample 30 random, take 5 least connected
                sample = random.sample(all_nodes, min(30, len(all_nodes)))
                sample.sort(key=lambda x: x[1])
                for token, _ in sample[:5]:
                    new_tokens.append(token)
                    exclude.add(token)

        if new_tokens:
            # Add retrieved tokens to context
            self.context_tokens = (
                self.context_tokens
                + ["retrieved:"] + new_tokens
            )
        info["retrieved"] = new_tokens
        return 0.0

    def _do_review(self, info: dict) -> float:
        """Re-observe own output through WM for coherence."""
        if self._wm and self.output_buffer:
            self._wm.observe_tokens(self.output_buffer, read_only=True)
        info["action"] = "review_output"
        info["buffer_len"] = len(self.output_buffer)
        return 0.0

    def _on_submit(self, info: dict) -> float:
        """Submit response to Llama. Reward varies by difficulty."""
        output_text = " ".join(self.output_buffer) if self.output_buffer else ""
        info["output_text"] = output_text
        info["buffer_len"] = len(self.output_buffer)

        if not output_text:
            self.num_responses += 1
            return -0.2  # penalty for empty submit

        if self.difficulty <= 1:
            # D1: base reward + length bonus (capped at 10 tokens)
            reward = 0.5 + 0.1 * min(len(self.output_buffer), 10)
            # Bonus if response differs from Llama's tokens
            if self.llama_tokens and self.output_buffer:
                overlap = set(self.output_buffer) & set(self.llama_tokens)
                if len(overlap) < len(self.output_buffer) * 0.5:
                    reward += 0.3
        else:
            # D2+: base reward + WM growth from this exchange
            reward = 0.3
            cur_nodes, cur_edges = self._get_wm_size()
            prev_nodes, prev_edges = self._wm_snapshot
            new_nodes = cur_nodes - prev_nodes
            new_edges = cur_edges - prev_edges
            reward += 0.1 * new_nodes + 0.01 * new_edges
            info["wm_growth"] = {"new_nodes": new_nodes, "new_edges": new_edges}

        self.num_responses += 1

        self.transcript.append({
            "speaker": "summertalk",
            "text": output_text,
            "tokens": list(self.output_buffer),
        })

        # Advance conversation
        self.exchange += 1
        if self.exchange < self.max_exchanges:
            self._advance_conversation()
            # Reset buffers for next exchange but don't end episode
            self.output_buffer = []
            self.working_buffer = []
            self.absorbed_this_exchange = self._auto_absorb
            self.submitted = False  # allow another submit
            # Snapshot WM for next exchange
            self._wm_snapshot = self._get_wm_size()
        # else: episode ends via done check

        return reward

    def _offline_grade(self, output_text: str) -> int:
        """Simple offline grading when Llama unavailable."""
        tokens = _tokenize(output_text)
        if not tokens:
            return 1
        # WM coverage
        if self._wm:
            known = sum(1 for t in tokens if t in self._wm.vocab)
            coverage = known / len(tokens)
        else:
            coverage = 0.0
        # Diversity
        diversity = len(set(tokens)) / len(tokens) if tokens else 0
        # Topic relevance via WM edges
        relevance = 0.0
        if self._wm:
            topic_tokens = _tokenize(self.topic)
            for tt in topic_tokens:
                tid = self._wm.vocab.get(tt)
                if tid is None:
                    continue
                for ot in tokens:
                    oid = self._wm.vocab.get(ot)
                    if oid is not None:
                        relevance += self._wm._get_raw_edge_weight(tid, oid)
            relevance = min(relevance / max(len(tokens), 1), 1.0)

        score = 0.3 * coverage + 0.3 * diversity + 0.4 * relevance
        # Map to 1-5
        if score > 0.6:
            return 4
        elif score > 0.4:
            return 3
        elif score > 0.2:
            return 2
        return 1

    def _advance_conversation(self):
        """Get Llama's natural reply to summertalk's last message."""
        last_text = " ".join(self.output_buffer) if self.output_buffer else self.topic
        if self._check_llama():
            self.llama_message = _call_llama(last_text, max_tokens=150)
        else:
            self.llama_message = random.choice(FALLBACK_RESPONSES)

        self.llama_tokens = _tokenize(self.llama_message)
        self.transcript.append({
            "speaker": "llama", "text": self.llama_message[:200]
        })

        # D1: auto-absorb Llama's message. D2+: AN must choose absorb
        if self._auto_absorb and self._wm and self.llama_tokens:
            self._wm.observe_sequence(self.llama_tokens)

        # Update context for new exchange
        self.context_tokens = (
            ["conversation:", self.topic.lower().split()[0]]
            + self.llama_tokens[:10]
        )

    def _on_done(self, info):
        info["transcript"] = self.transcript
        info["num_responses"] = self.num_responses
        info["exchanges"] = self.exchange
        if self._wm:
            info["wm_nodes"] = self._wm.get_diagnostics()["total_nodes"]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)

        # Episode ends when all exchanges done OR timeout
        if not done and self.exchange >= self.max_exchanges:
            done = True
            self._on_done(info)

        return obs, reward, done, info
