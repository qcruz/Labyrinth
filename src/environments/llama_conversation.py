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
  D1: Auto-absorb, 3 exchanges, simple topics, heavy guardrails
  D2: AN controls absorb, 5 exchanges, broader topics
  D3: Full control, 7 exchanges, all topics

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
            self._min_tokens_to_submit = 3
        elif difficulty == 2:
            self.max_exchanges = 5
            self.topics = TOPICS_D2
            self._auto_absorb = False
            self._min_tokens_to_submit = 3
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
        self._generated_tokens: list[str] = []  # TextGen output awaiting selection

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
        self._generated_tokens = []
        self._model_goes_first = False

        self.topic = random.choice(self.topics)
        topic_tokens = _tokenize(self.topic)

        # 50% chance model goes first (must learn to seed its own context)
        if random.random() < 0.5:
            self._model_goes_first = True
            self.llama_message = ""
            self.llama_tokens = []

            # Context starts sparse — just the topic. Model must use
            # retrieve/optionState to build context before generating.
            self.context_tokens = ["conversation:", "topic:"] + topic_tokens

            self.transcript.append({
                "speaker": "system", "text": f"Topic: {self.topic}",
                "topic": self.topic, "model_first": True
            })
        else:
            # Llama opens
            if self._check_llama():
                self.llama_message = _call_llama(self.topic, max_tokens=150)
            else:
                self.llama_message = random.choice(FALLBACK_RESPONSES)

            self.llama_tokens = _tokenize(self.llama_message)
            self.transcript.append({
                "speaker": "llama", "text": self.llama_message[:200],
                "topic": self.topic
            })

            # Initial absorption into WM
            if self._wm and self.llama_tokens:
                self._wm.observe_sequence(self.llama_tokens)

            # D1: auto-absorb (AN doesn't need to learn absorb yet)
            if self._auto_absorb:
                self.absorbed_this_exchange = True

            # Set initial context with Llama's message
            self.context_tokens = (
                ["conversation:", self.topic.lower().split()[0]]
                + self.llama_tokens[:10]
            )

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
        # Ideal workflow: absorb → retrieve → generate → optionState (select from gen) → submit
        for i, opt in enumerate(self.options):
            if not self.absorbed_this_exchange and opt == CTRL_ABSORB:
                return i
            if not self.output_buffer and not self._generated_tokens and opt == CTRL_RETRIEVE:
                return i
            if not self._generated_tokens and not self.output_buffer and opt == CTRL_GENERATE:
                return i
            if self._generated_tokens and opt == CTRL_OPTION_STATE:
                return i  # select from generated tokens
            if not self.output_buffer and opt == CTRL_OPTION_STATE:
                return i
            if len(self.output_buffer) >= self._min_tokens_to_submit and opt == CTRL_SUBMIT:
                return i
            if self.output_buffer and opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with formatted context prompt, store result for optionState.

        Prompt format: "format a response - " + conversation context.
        Generated tokens go into _generated_tokens and are added to context
        as the "response:" section. The AN then uses optionState to select
        from these tokens to build the output buffer.
        """
        if not self._textgen or not self._textgen._trained:
            info["generate_failed"] = True
            return -0.1

        # Build prompt from context: topic + any llama message + working buffer
        topic_tokens = _tokenize(self.topic)
        prompt_tokens = ["format", "a", "response"] + topic_tokens[:4]
        if self.llama_tokens:
            prompt_tokens = prompt_tokens + self.llama_tokens[:8]
        if self.working_buffer:
            prompt_tokens = prompt_tokens + self.working_buffer[-5:]

        try:
            gen = self._textgen.generate(
                prompt_tokens, max_tokens=15,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt_tokens):]
            # Filter out special tokens
            filtered = [t for t in new_tokens
                        if t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                        and len(t) > 0]
            self._generated_tokens = filtered[:10]  # cap at 10 candidates
        except Exception:
            self._generated_tokens = []
            info["generate_failed"] = True
            return -0.1

        if not self._generated_tokens:
            info["generate_empty"] = True
            return -0.05

        # Add generated tokens to context as response preview
        self.context_tokens = (
            ["conversation:", self.topic.lower().split()[0]]
            + self.llama_tokens[:8]
            + ["generated:"] + self._generated_tokens
        )

        info["action"] = "generate"
        info["generated"] = list(self._generated_tokens)
        return 0.1  # small positive for using the tool

    def _get_content_options(self) -> tuple[list[str], int]:
        """Content candidates: generated tokens if available, else WM pivots."""
        # After generate: present generated tokens as selectable options
        if self._generated_tokens:
            candidates = list(self._generated_tokens)
            # Best = highest WM connectivity to conversation context
            best_idx, best_score = 0, -1.0
            for i, token in enumerate(candidates):
                score = self._token_relevance(token)
                if score > best_score:
                    best_score = score
                    best_idx = i
            return candidates, best_idx

        # No generation: fall back to WM pivots + basic candidates
        candidates = []
        exclude = set(self.output_buffer[-3:]) | set(ALL_CONTROL_TOKENS)

        # WM pivot candidates
        if self._wm:
            seed = self.context_tokens[-5:] if self.context_tokens else _tokenize(self.topic)[:2]
            try:
                pivots = self._wm.find_pivot_candidates(seed, k=20)
                for token, _ in pivots:
                    if (token not in candidates and len(token) > 1
                            and token not in exclude
                            and not token.startswith("<")):
                        candidates.append(token)
                    if len(candidates) >= 5:
                        break
            except Exception:
                pass

        # Fallback
        if len(candidates) < 3:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                        "for", "it", "with", "on", "this", "from", "are"]
            for t in fallback:
                if t not in candidates and t not in exclude:
                    candidates.append(t)
                if len(candidates) >= 5:
                    break

        if not candidates:
            return ["the", "is", "a"], 0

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
        """Override: dual-purpose optionState based on conversation state.

        BEFORE generate (no generated tokens): selected token goes to
        working_buffer — the AN is composing a prompt for TextGen.

        AFTER generate (generated tokens available): selected token goes to
        output_buffer — the AN is building its response from TextGen output.

        The AN learns: optionState before generate = prompt engineering,
        optionState after generate = response selection.
        """
        content_opts, correct_idx = self._get_content_options()
        if not content_opts:
            info["option_state_empty"] = True
            return -0.1

        # WM-scored selection via AN scoring head
        opt_tokens = [[t] for t in content_opts]
        cand_set = set(content_opts)
        scoring_ctx = [t for t in self.context_tokens if t not in cand_set]

        selected_idx = 0
        if self._wm:
            ctx_t, opt_t = self._wm.get_compact_state_structured(
                opt_tokens, context_tokens=scoring_ctx)
            if opt_t is not None and opt_t.numel() > 0:
                import torch
                wm_channels = opt_t[:, :15]
                ch_min = wm_channels.min(dim=0, keepdim=True).values
                ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
                norm_channels = (wm_channels - ch_min) / ch_range
                if self._an is not None and hasattr(self._an, 'scoring_head'):
                    with torch.no_grad():
                        scores = self._an.scoring_head(norm_channels).squeeze(-1)
                    selected_idx = scores.argmax().item()
                else:
                    selected_idx = norm_channels.sum(dim=-1).argmax().item()

        selected = content_opts[selected_idx]
        correct = (selected_idx == correct_idx)

        # Dual-purpose: prompt engineering vs response building
        if self._generated_tokens:
            # POST-GENERATE: building response from TextGen output
            self.output_buffer.append(selected)
            info["action"] = "write"
            info["mode"] = "response_select"
            info["from_textgen"] = True

            # Consume from generated pool
            if selected in self._generated_tokens:
                self._generated_tokens.remove(selected)
        else:
            # PRE-GENERATE: composing prompt for TextGen
            self.working_buffer.append(selected)
            info["action"] = "prompt_compose"
            info["mode"] = "prompt_compose"
            info["from_textgen"] = False

        info["token"] = selected
        info["correct"] = correct
        info["candidates"] = content_opts

        # Update context to reflect current state
        if self._generated_tokens:
            self.context_tokens = (
                ["conversation:", self.topic.lower().split()[0]]
                + self.llama_tokens[:8]
                + ["response:"] + self.output_buffer[-6:]
                + ["available:"] + self._generated_tokens[:5]
            )
        elif self.output_buffer:
            self.context_tokens = (
                ["conversation:", self.topic.lower().split()[0]]
                + self.llama_tokens[:8]
                + ["response:"] + self.output_buffer[-6:]
            )
        else:
            self.context_tokens = (
                ["conversation:", self.topic.lower().split()[0]]
                + self.llama_tokens[:8]
                + (["composing:"] + self.working_buffer[-5:] if self.working_buffer else [])
            )
        return 0.1

    def _do_submit(self, info: dict) -> float:
        """Override: submit sends output buffer to Llama for grading.

        Bypasses standard ControlEnv content-selection-at-submit flow.
        """
        self.submitted = False  # don't end episode — multi-exchange
        reward = self._on_submit(info)

        # Reset per-round state for next exchange
        self._enrichment_count = 0
        self._controls_before_submit = 0
        self._per_control_cost = {}
        self._has_retrieved = False
        self._queried_this_round = False
        self._pending_answers = None
        self._generated_tokens = []  # clear for next exchange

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
                pivots = self._wm.find_pivot_candidates(seed, k=15)
                for token, _ in pivots:
                    if (len(token) > 1 and not token.startswith("<")
                            and token not in exclude):
                        new_tokens.append(token)
                        exclude.add(token)
                    if len(new_tokens) >= 5:
                        break
            except Exception:
                pass

        self.working_buffer.extend(new_tokens)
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
        """Submit output to Llama for grading."""
        output_text = " ".join(self.output_buffer) if self.output_buffer else ""
        info["output_text"] = output_text
        info["buffer_len"] = len(self.output_buffer)

        if not output_text:
            grade, explanation = 1, "empty response"
        elif self._check_llama():
            grade, explanation = _grade_response(
                self.topic, self.llama_message, output_text)
        else:
            # Offline: score via WM coverage + diversity
            grade = self._offline_grade(output_text)
            explanation = "offline grading"

        self.num_responses += 1
        self.total_grade += grade
        info["grade"] = grade
        info["grade_explanation"] = explanation

        # Reward: grade 1→0.0, grade 2→0.25, grade 3→0.5, grade 4→0.75, grade 5→1.0
        reward = (grade - 1) / 4.0

        self.transcript.append({
            "speaker": "summertalk",
            "text": output_text,
            "grade": grade,
            "tokens": list(self.output_buffer),
            "explanation": explanation[:80]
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
        """Get Llama's next message and set up for next exchange."""
        if self._check_llama():
            context = f"Continue a conversation about: {self.topic}\n"
            for entry in self.transcript[-4:]:
                if entry.get("speaker") == "llama" and "text" in entry:
                    context += f"You said: {entry['text'][:100]}\n"
                elif entry.get("text"):
                    context += f"They said: {entry['text'][:100]}\n"
            context += "Continue with your next point (1-2 sentences):"
            self.llama_message = _call_llama(context, max_tokens=100)
        else:
            self.llama_message = random.choice(FALLBACK_RESPONSES)

        self.llama_tokens = _tokenize(self.llama_message)
        self.transcript.append({
            "speaker": "llama", "text": self.llama_message[:200]
        })

        # Absorb new message into WM
        if self._wm and self.llama_tokens:
            self._wm.observe_sequence(self.llama_tokens)

        # Update context for new exchange
        self.context_tokens = (
            ["conversation:", self.topic.lower().split()[0]]
            + self.llama_tokens[:10]
        )

    def _on_done(self, info):
        info["transcript"] = self.transcript
        info["num_responses"] = self.num_responses
        info["avg_grade"] = self.total_grade / max(self.num_responses, 1)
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
