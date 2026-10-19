"""
Llama Conversation — Autonomous model-to-model dialogue.

Summertalk drives a live conversation with Llama by selecting from
a variable-width option set that includes both content tokens and
control tokens. The AN learns what each option does through reward.

Action space (variable, typically 8-11 options per step):
  - 6-8 content tokens (from TextGen + WM pivots + fallback)
  - Control tokens (introduced incrementally through training):
    <submit>     — send current output buffer to Llama for grading
    <absorb>     — re-absorb Llama's message into WM (deeper encoding)
    <feed_input> — re-observe Llama's input through WM (prime context)
    <feed_self>  — re-observe own output through WM (coherence check)

The AN handles variable option counts via sinusoidal PE (validated).
Control tokens are WM vocabulary entries — the AN learns their meaning
through the same 12-channel signal as any other token.

Episode structure:
  1. Llama opens with a statement on a random topic
  2. Llama's message is absorbed into WM
  3. Each step, AN picks from content + control tokens
  4. Content tokens append to output buffer
  5. <submit> sends buffer to Llama for grading → reward
  6. After max_steps without submit, auto-submit
  7. Conversation advances for max_exchanges rounds

Llama is ONLY used for:
  - Generating conversation content (as the other participant)
  - Grading Summertalk's outputs (as evaluator)
  - Never as Summertalk's own capability

Requires live ollama at http://localhost:11434
"""

import json
import random
import re
import urllib.request

import torch
from .base import Environment


LLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3.1"

TOPICS = [
    "Tell me about photosynthesis",
    "What causes earthquakes",
    "How does memory work in the brain",
    "Explain how computers process information",
    "What is the water cycle",
    "How do vaccines work",
    "What causes the seasons to change",
    "How does electricity flow through wires",
    "What are black holes",
    "How do ecosystems maintain balance",
    "What is the theory of evolution",
    "How do languages develop over time",
    "What causes ocean currents",
    "How does the immune system fight disease",
    "What is climate change",
    "How do birds navigate during migration",
    "What are the properties of sound waves",
    "How does the digestive system work",
    "What causes volcanic eruptions",
    "How do plants communicate with each other",
    "What is quantum mechanics",
    "How does DNA replication work",
    "What causes the northern lights",
    "How do economies grow and contract",
    "What is the history of mathematics",
]

# Control tokens — live in WM vocab like any other token
CTRL_SUBMIT = "<submit>"
CTRL_ABSORB = "<absorb>"
CTRL_FEED_INPUT = "<feed_input>"
CTRL_FEED_SELF = "<feed_self>"

ALL_CONTROL_TOKENS = [CTRL_SUBMIT, CTRL_ABSORB, CTRL_FEED_INPUT, CTRL_FEED_SELF]

MAX_STEPS_PER_EXCHANGE = 20  # auto-submit if AN never picks <submit>
MIN_TOKENS_TO_SUBMIT = 3     # need at least 3 tokens before <submit> is available


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)
    tokens = [t for t in text.split() if len(t) > 0]
    return [re.sub(r'[^a-z0-9.]', '', t) for t in tokens
            if re.sub(r'[^a-z0-9.]', '', t)]


def _call_llama(prompt: str, max_tokens: int = 150, temperature: float = 0.7) -> str:
    """Call Llama via ollama API. Returns empty string on failure."""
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
    """Have Llama grade Summertalk's response on a 1-5 scale."""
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


class LlamaConversationEnv(Environment):
    """
    Live model-to-model conversation with variable-width action space.

    Each step the AN picks from 8-11 options: content tokens + control
    tokens. The AN learns when to write, when to submit, when to
    re-read input — all through reward signal, not scripted phases.

    Requires WM and TextGen via set_tools().
    Requires live ollama server.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 10  # approximate — actual varies per step

    def __init__(self, max_exchanges: int = 3, max_steps: int = MAX_STEPS_PER_EXCHANGE,
                 enabled_controls: list[str] | None = None,
                 auto_submit_len: int = 8):
        self.max_exchanges = max_exchanges
        self.max_steps = max_steps
        # Which control tokens the AN can see (None = all available)
        self._enabled_controls = set(enabled_controls) if enabled_controls is not None else None
        # Auto-submit after this many content tokens (when <submit> not enabled)
        self._auto_submit_len = auto_submit_len
        self._wm = None
        self._textgen = None
        self._llama_available = None

        # Episode state
        self.exchange = 0
        self.step_in_exchange = 0
        self.output_buffer: list[str] = []
        self.topic = ""
        self.llama_message = ""
        self.llama_tokens: list[str] = []
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.absorbed_this_exchange = False

        # Tracking
        self.total_grade = 0.0
        self.num_responses = 0
        self.transcript: list[dict] = []

    def set_tools(self, wm, textgen, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an
        # Ensure control tokens exist in WM vocabulary and are zero-signal
        if self._wm:
            for ct in ALL_CONTROL_TOKENS:
                if ct not in self._wm.vocab:
                    self._wm.observe_sequence([ct])
            self._wm.register_control_tokens(ALL_CONTROL_TOKENS)

    def _get_absorb_weight(self) -> float:
        """Use AN confidence as absorption weight when available."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            return max(0.1, self._an.last_confidence.item())
        return 1.0

    def _check_llama(self) -> bool:
        if self._llama_available is not None:
            return self._llama_available
        test = _call_llama("Say ok", max_tokens=5)
        self._llama_available = len(test) > 0
        return self._llama_available

    def reset(self) -> torch.Tensor:
        self.exchange = 0
        self.step_in_exchange = 0
        self.output_buffer = []
        self.total_grade = 0.0
        self.num_responses = 0
        self.transcript = []
        self.absorbed_this_exchange = False

        # Llama opens the conversation
        self.topic = random.choice(TOPICS)
        if self._check_llama():
            self.llama_message = _call_llama(self.topic, max_tokens=150)
        else:
            self.llama_message = "The world is full of interesting phenomena to explore."

        self.llama_tokens = _tokenize(self.llama_message)
        self.transcript.append({
            "speaker": "llama", "text": self.llama_message[:200],
            "topic": self.topic
        })

        # Initial absorption into WM
        if self._wm and self.llama_tokens:
            self._wm.observe_sequence(self.llama_tokens)

        self._refresh_options()
        return self._get_obs()

    def _refresh_options(self):
        """Build variable-width option set: content tokens + control tokens."""
        # Build context
        base_context = (
            ["conversation:", self.topic.lower().split()[0]]
            + self.llama_tokens[:10]
        )
        if self.output_buffer:
            self.context_tokens = base_context + ["response:"] + self.output_buffer[-6:]
        else:
            self.context_tokens = base_context

        # ── Content candidates (target: 6-8) ──
        candidates = []
        recent = self.output_buffer[-3:] if self.output_buffer else _tokenize(self.topic)[:2]
        exclude = set(self.output_buffer[-3:]) | set(ALL_CONTROL_TOKENS)

        # TextGen candidates
        if self._textgen and hasattr(self._textgen, 'generate') and self._textgen._trained:
            try:
                gen = self._textgen.generate(
                    recent, max_tokens=10, temperature=1.0, top_k=30)
                new = gen[len(recent):]
                for t in new:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                            and t not in exclude):
                        candidates.append(t)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # WM pivot candidates
        if self._wm and len(candidates) < 8:
            try:
                pivots = self._wm.find_pivot_candidates(
                    self.context_tokens[-5:], k=20)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in exclude and len(token) > 1
                            and token not in ALL_CONTROL_TOKENS):
                        candidates.append(token)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # Fallback to reach minimum 6 content tokens
        if len(candidates) < 6:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                        "for", "it", "with", "on", "was", "are", "be", "this",
                        "from", "or", "an", "by"]
            for t in fallback:
                if t not in candidates and t not in exclude:
                    candidates.append(t)
                if len(candidates) >= 6:
                    break

        content_options = candidates[:8]

        # ── Control tokens (context-dependent + phase-gated availability) ──
        control_options = []

        def _ctrl_allowed(token: str) -> bool:
            """Check if this control token is enabled in the current phase."""
            if self._enabled_controls is None:
                return True  # all controls enabled
            return token in self._enabled_controls

        # <submit> available once we have enough tokens
        if len(self.output_buffer) >= MIN_TOKENS_TO_SUBMIT and _ctrl_allowed(CTRL_SUBMIT):
            control_options.append(CTRL_SUBMIT)

        # <absorb> available once per exchange (re-absorb for deeper encoding)
        if not self.absorbed_this_exchange and _ctrl_allowed(CTRL_ABSORB):
            control_options.append(CTRL_ABSORB)

        # <feed_input> always available (re-prime WM with Llama's message)
        if _ctrl_allowed(CTRL_FEED_INPUT):
            control_options.append(CTRL_FEED_INPUT)

        # <feed_self> available when we have output to re-read
        if len(self.output_buffer) >= 2 and _ctrl_allowed(CTRL_FEED_SELF):
            control_options.append(CTRL_FEED_SELF)

        # ── Combine into variable-width option set ──
        self.options = content_options + control_options

        # Best option = highest WM connectivity (for content) or submit (if buffer is long)
        best_idx, best_score = 0, -1.0
        for i, opt in enumerate(self.options):
            if opt in ALL_CONTROL_TOKENS:
                # Give submit a moderate score when buffer is decent length
                if opt == CTRL_SUBMIT and len(self.output_buffer) >= 8:
                    score = 0.5
                else:
                    score = 0.0
            else:
                score = self._token_relevance(opt)
            if score > best_score:
                best_score = score
                best_idx = i
        self.correct_idx = best_idx

    def _token_relevance(self, token: str) -> float:
        """Score how relevant a token is to the current conversation context."""
        if not self._wm:
            return 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        score = 0.0
        check_tokens = self.context_tokens[-8:]
        for ct in check_tokens:
            cid = self._wm.vocab.get(ct)
            if cid is not None:
                score += self._wm._get_raw_edge_weight(cid, tid)
        return score

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "step": self.step_in_exchange,
                "exchange": self.exchange, "chosen": chosen,
                "num_options": len(self.options)}

        self.step_in_exchange += 1
        reward = 0.0

        # ── Handle control tokens ──
        if chosen == CTRL_SUBMIT:
            reward = self._do_submit(info)

        elif chosen == CTRL_ABSORB:
            # Re-absorb Llama's message for deeper WM encoding
            # Confidence-weighted: AN's certainty modulates edge strength
            if self._wm and self.llama_tokens:
                w = self._get_absorb_weight()
                self._wm.observe_sequence(self.llama_tokens,
                                          weight_multiplier=w)
            self.absorbed_this_exchange = True
            info["action"] = "absorb"
            reward = 0.05  # small positive — engagement
            self._refresh_options()

        elif chosen == CTRL_FEED_INPUT:
            # Re-observe Llama's input through WM (primes activations)
            if self._wm:
                self._wm.observe_tokens(self.llama_tokens[:15], read_only=True)
            info["action"] = "feed_input"
            reward = 0.0  # neutral
            self._refresh_options()

        elif chosen == CTRL_FEED_SELF:
            # Re-observe own output through WM (coherence check)
            if self._wm and self.output_buffer:
                self._wm.observe_tokens(self.output_buffer, read_only=True)
            info["action"] = "feed_self"
            reward = 0.0  # neutral
            self._refresh_options()

        # ── Content token ──
        else:
            self.output_buffer.append(chosen)
            info["action"] = "write"
            relevance = self._token_relevance(chosen)
            reward = min(0.15, relevance * 0.05)

            # Auto-submit: when <submit> not enabled, submit after N content tokens
            submit_enabled = (self._enabled_controls is None
                              or CTRL_SUBMIT in self._enabled_controls)
            auto_submit = (not submit_enabled
                           and len(self.output_buffer) >= self._auto_submit_len)

            if self.step_in_exchange >= self.max_steps or auto_submit:
                reward = self._do_submit(info)
            else:
                self._refresh_options()

        done = self.exchange >= self.max_exchanges
        if done:
            info["transcript"] = self.transcript
            info["num_responses"] = self.num_responses
            info["avg_grade"] = (self.total_grade / max(self.num_responses, 1))
            info["wm_nodes"] = (self._wm.get_diagnostics()["total_nodes"]
                                if self._wm else 0)

        return self._get_obs(), reward, done, info

    def _do_submit(self, info: dict) -> float:
        """Submit current output buffer for grading."""
        output_text = " ".join(self.output_buffer) if self.output_buffer else ""
        info["output"] = output_text
        info["action"] = "submit"
        info["buffer_len"] = len(self.output_buffer)

        if not output_text:
            # Empty submission — worst outcome
            grade, explanation = 1, "empty response"
        elif self._check_llama():
            grade, explanation = _grade_response(
                self.topic, self.llama_message, output_text)
        else:
            grade, explanation = 2, "llama unavailable"

        self.num_responses += 1
        self.total_grade += grade
        info["grade"] = grade
        info["grade_explanation"] = explanation

        # Reward: always non-negative for responding
        # grade 1→0.0, grade 2→0.25, grade 3→0.5, grade 4→0.75, grade 5→1.0
        grade_reward = (grade - 1) / 4.0

        self.transcript.append({
            "speaker": "summertalk", "action": "respond",
            "text": output_text, "grade": grade,
            "tokens_chosen": list(self.output_buffer),
            "buffer_len": len(self.output_buffer),
            "steps_taken": self.step_in_exchange,
            "explanation": explanation[:80]
        })

        # Advance to next exchange
        self.exchange += 1
        self.step_in_exchange = 0
        self.output_buffer = []
        self.absorbed_this_exchange = False

        if self.exchange < self.max_exchanges:
            self._advance_conversation()

        return grade_reward

    def _advance_conversation(self):
        """Get Llama's next message and absorb it."""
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
            self.llama_message = "That is interesting. Can you elaborate?"

        self.llama_tokens = _tokenize(self.llama_message)
        self.transcript.append({
            "speaker": "llama", "text": self.llama_message[:200]
        })

        # Absorb new message into WM
        if self._wm and self.llama_tokens:
            self._wm.observe_sequence(self.llama_tokens)

        self._refresh_options()

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
