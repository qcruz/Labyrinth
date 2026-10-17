"""
Llama Interaction — AN learns the absorb-then-generate loop.

The AN interacts with pre-cached Llama responses and learns that
absorbing content to WM before generating with TextGen produces
better output. This teaches the self-directed learning loop:

  see topic → receive Llama response → absorb to WM → build prompt
  → generate with TextGen → get rewarded for quality

Episode structure (per topic):
  Phase 1 — INTAKE (2 rounds):
    Options: absorb, skip, next_response, ask_detail, go_generate
    Absorbing adds the response tokens to WM, enriching it.
    Skipping moves on without absorbing.

  Phase 2 — PRODUCE (PROMPT_LEN rounds):
    Same as TextProductionEnv — AN selects prompt tokens, then
    TextGen generates a continuation. Scored by quality.

The key learning: absorbing relevant content in Phase 1 leads to
higher quality generation in Phase 2 (more WM edges, better pivots,
richer prompt candidates).

Uses pre-cached responses from data/llama_response_cache.json to
avoid live API calls during training.
"""

import json
import os
import random
import re

import torch
from .base import Environment


CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "llama_response_cache.json"
)

# How many prompt-selection rounds before generation
PROMPT_LEN = 3


def _tokenize(text: str) -> list[str]:
    """Simple tokenization matching corpus tokenizer."""
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)
    tokens = [t for t in text.split() if len(t) > 0]
    return [re.sub(r'[^a-z0-9.]', '', t) for t in tokens if re.sub(r'[^a-z0-9.]', '', t)]


def _load_cache() -> list[dict]:
    """Load pre-cached Llama responses."""
    if not os.path.exists(CACHE_PATH):
        return []
    with open(CACHE_PATH) as f:
        raw = json.load(f)
    # Pre-tokenize responses
    entries = []
    for item in raw:
        tokens = _tokenize(item["response"])
        if len(tokens) >= 10:
            entries.append({
                "topic": item["topic"],
                "context": _tokenize(item["prompt"])[:8],
                "response_tokens": tokens,
            })
    return entries


class LlamaInteractionEnv(Environment):
    """
    AN learns to absorb Llama responses and use them for generation.

    Requires WM and TextGen to be set via set_tools().
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_rounds: int = 30):
        self.max_rounds = max_rounds
        self._wm = None
        self._textgen = None
        self._cache = _load_cache()

        # Episode state
        self.round = 0
        self.phase = "intake"  # "intake" or "produce"
        self.intake_step = 0
        self.prompt_step = 0
        self.prompt_buffer: list[str] = []
        self.current_entry: dict = {}
        self.absorbed_this_episode = False
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Scoring
        self.total_score = 0.0
        self.generations = 0
        self.absorptions = 0

    def set_tools(self, wm, textgen, an=None):
        self._wm = wm
        self._textgen = textgen
        self._an = an

    def _get_absorb_weight(self) -> float:
        """Use AN confidence as absorption weight when available."""
        if self._an is not None and hasattr(self._an, 'last_confidence'):
            return max(0.1, self._an.last_confidence.item())
        return 1.0

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.total_score = 0.0
        self.generations = 0
        self.absorptions = 0
        self._start_new_topic()
        return self._get_obs()

    def _start_new_topic(self):
        """Pick a new topic and enter intake phase."""
        if not self._cache:
            # Fallback if no cache
            self.current_entry = {
                "topic": "general",
                "context": ["write", "about", "something"],
                "response_tokens": ["the", "world", "is", "full", "of",
                                    "interesting", "things", "to", "learn", "about"],
            }
        else:
            self.current_entry = random.choice(self._cache)

        self.phase = "intake"
        self.intake_step = 0
        self.prompt_step = 0
        self.absorbed_this_episode = False
        self.prompt_buffer = list(self.current_entry["context"][:3])
        self._setup_intake_options()

    def _setup_intake_options(self):
        """Set up intake phase — AN decides what to do with the response."""
        entry = self.current_entry
        # Show topic + first chunk of response as context
        response_preview = entry["response_tokens"][:15]
        self.context_tokens = (
            ["topic:", entry["topic"]]
            + ["response:"]
            + response_preview
        )

        # Options: absorb the response, skip it, see more, or jump to generate
        self.options = ["absorb", "skip", "more_detail", "ask_related", "generate"]

        # "absorb" is correct — it leads to better generation
        self.correct_idx = 0

    def _setup_produce_options(self):
        """Set up production phase — AN selects prompt tokens."""
        self.context_tokens = (
            ["topic:", self.current_entry["topic"]]
            + ["prompt:"]
            + self.prompt_buffer
        )

        candidates = []

        # TextGen suggestions
        if (self._textgen and hasattr(self._textgen, 'generate')
                and self._textgen._trained):
            try:
                gen = self._textgen.generate(
                    self.prompt_buffer, max_tokens=8,
                    temperature=1.0, top_k=30)
                new_tokens = gen[len(self.prompt_buffer):]
                for t in new_tokens:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                            and t not in self.prompt_buffer[-3:]):
                        candidates.append(t)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # WM pivot supplements
        if self._wm and len(candidates) < 8:
            try:
                pivots = self._wm.find_pivot_candidates(
                    self.prompt_buffer[-3:], k=15)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in self.prompt_buffer[-3:]
                            and len(token) > 1):
                        candidates.append(token)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # Fallback
        if len(candidates) < 5:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                        "for", "it", "with", "on", "was", "are", "be"]
            for t in fallback:
                if t not in candidates and t not in self.prompt_buffer[-3:]:
                    candidates.append(t)
                if len(candidates) >= 8:
                    break

        random.shuffle(candidates)
        self.options = candidates[:5]

        # Best option = highest WM connectivity to prompt
        best_idx = 0
        best_score = -1
        for i, opt in enumerate(self.options):
            score = self._token_quality(opt)
            if score > best_score:
                best_score = score
                best_idx = i
        self.correct_idx = best_idx

    def _token_quality(self, token: str) -> float:
        if not self._wm:
            return 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        score = 0.0
        for pt in self.prompt_buffer[-5:]:
            pid = self._wm.vocab.get(pt)
            if pid is not None:
                score += self._wm._get_raw_edge_weight(pid, tid)
        return score

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "phase": self.phase}

        if self.phase == "intake":
            reward = self._handle_intake(chosen, info)
        else:
            reward = self._handle_produce(chosen, correct, info)

        done = self.round >= self.max_rounds
        if done:
            info["avg_score"] = self.total_score / max(self.generations, 1)
            info["total_generations"] = self.generations
            info["total_absorptions"] = self.absorptions

        return self._get_obs(), reward, done, info

    def _handle_intake(self, chosen: str, info: dict) -> float:
        self.intake_step += 1
        entry = self.current_entry
        reward = 0.0

        if chosen == "absorb":
            # Absorb response tokens to WM
            if self._wm:
                w = self._get_absorb_weight()
                self._wm.observe_sequence(entry["response_tokens"],
                                          weight_multiplier=w)
                self.absorbed_this_episode = True
                self.absorptions += 1
            reward = 0.5  # Small positive for absorbing
            info["absorbed"] = True
            # Move to produce phase
            self.phase = "produce"
            self._setup_produce_options()

        elif chosen == "skip":
            # Skip without absorbing — go straight to produce
            reward = 0.0
            self.phase = "produce"
            self._setup_produce_options()

        elif chosen == "more_detail":
            # Show more of the response
            start = min(15 + self.intake_step * 10, len(entry["response_tokens"]))
            end = min(start + 15, len(entry["response_tokens"]))
            if start < len(entry["response_tokens"]):
                extra = entry["response_tokens"][start:end]
                self.context_tokens = (
                    ["topic:", entry["topic"]]
                    + ["continued:"]
                    + extra
                )
            reward = -0.1  # Small cost for dithering
            # Stay in intake but with updated view
            if self.intake_step >= 3:
                self.phase = "produce"
                self._setup_produce_options()

        elif chosen == "ask_related":
            # Show a different cached response (if available)
            others = [e for e in self._cache if e["topic"] != entry["topic"]]
            if others:
                related = random.choice(others)
                self.context_tokens = (
                    ["topic:", related["topic"]]
                    + ["response:"]
                    + related["response_tokens"][:15]
                )
                self.current_entry = related
            reward = -0.1
            if self.intake_step >= 3:
                self.phase = "produce"
                self._setup_produce_options()

        elif chosen == "generate":
            # Jump straight to produce
            reward = 0.0
            self.phase = "produce"
            self._setup_produce_options()

        else:
            self.phase = "produce"
            self._setup_produce_options()

        return reward

    def _handle_produce(self, chosen: str, correct: bool, info: dict) -> float:
        self.prompt_buffer.append(chosen)
        self.prompt_step += 1

        if self.prompt_step < PROMPT_LEN:
            reward = 0.3 if correct else -0.1
            self._setup_produce_options()
            return reward

        # Prompt complete — generate and score
        reward, gen_info = self._generate_and_score()
        info.update(gen_info)
        info["phase"] = "generate"
        self.generations += 1
        self.total_score += reward

        # Absorption bonus: if absorbed and score is good, extra reward
        if self.absorbed_this_episode and reward > 0:
            bonus = 0.5
            reward += bonus
            info["absorption_bonus"] = bonus

        # Start new topic
        self._start_new_topic()
        return reward

    def _generate_and_score(self) -> tuple[float, dict]:
        if not self._textgen or not self._textgen._trained:
            return 0.0, {"generated": "", "score_detail": "no textgen"}

        gen_tokens = self._textgen.generate(
            self.prompt_buffer, max_tokens=12,
            temperature=0.8, top_k=30, repetition_penalty=1.3)

        new_tokens = gen_tokens[len(self.prompt_buffer):]
        if not new_tokens:
            return -0.5, {"generated": "", "score_detail": "empty"}

        text = " ".join(gen_tokens)

        # WM coverage
        wm_coverage = 0.0
        if self._wm:
            known = sum(1 for t in new_tokens if t in self._wm.vocab)
            wm_coverage = known / len(new_tokens)

        # Diversity
        diversity = len(set(new_tokens)) / len(new_tokens)

        # Bigram coherence
        bigram_score = 0.0
        if self._wm and len(new_tokens) >= 2:
            hits = 0
            all_tokens = self.prompt_buffer + new_tokens
            total_bigrams = len(new_tokens) - 1
            for i in range(len(self.prompt_buffer) - 1, len(all_tokens) - 1):
                t1 = all_tokens[i]
                t2 = all_tokens[i + 1]
                id1 = self._wm.vocab.get(t1)
                id2 = self._wm.vocab.get(t2)
                if id1 is not None and id2 is not None:
                    w = self._wm._get_raw_edge_weight(id1, id2)
                    if w > 0:
                        hits += 1
            bigram_score = hits / max(total_bigrams, 1)

        # Topic relevance: do generated tokens relate to the topic?
        topic_raw = self.current_entry.get("topic", "").lower()
        topic_tokens = [t for t in re.sub(r'[^a-z0-9\s]', '', topic_raw).split() if t]
        topic_score = 0.0
        if self._wm and topic_tokens:
            topic_hits = 0
            for t in new_tokens:
                tid = self._wm.vocab.get(t)
                if tid is None:
                    continue
                for tt in topic_tokens:
                    ttid = self._wm.vocab.get(tt)
                    if ttid is not None:
                        w = self._wm._get_raw_edge_weight(tid, ttid)
                        if w > 0:
                            topic_hits += 1
                            break
            topic_score = topic_hits / len(new_tokens)

        quality = (0.3 * wm_coverage + 0.2 * diversity
                   + 0.25 * bigram_score + 0.25 * topic_score)
        reward = quality * 4.0 - 1.0

        return reward, {
            "generated": text,
            "wm_coverage": round(wm_coverage, 3),
            "diversity": round(diversity, 3),
            "bigram_coherence": round(bigram_score, 3),
            "topic_relevance": round(topic_score, 3),
            "quality": round(quality, 3),
            "absorbed_first": self.absorbed_this_episode,
        }

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
