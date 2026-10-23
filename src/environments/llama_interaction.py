"""
Llama Interaction — AN learns the absorb-then-generate loop via control tokens.

The AN interacts with pre-cached Llama responses and learns that
absorbing content to WM before generating with TextGen produces
better output. Uses universal control tokens:

  1. Topic + Llama response shown in context
  2. `absorb` — take response into WM (confidence-weighted)
  3. `retrieve` — pull WM neighbors into working buffer
  4. `generate` — call TextGen with working buffer as prompt
  5. `review` — assess output quality
  6. `submit` — output scored for quality

The key learning: absorbing relevant content before generating leads
to higher quality output (more WM edges → better TextGen prompts).

Uses pre-cached responses from data/llama_response_cache.json.
"""

import json
import os
import random
import re
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)


CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "llama_response_cache.json"
)


def _load_cache() -> list[dict]:
    if not os.path.exists(CACHE_PATH):
        return []
    try:
        with open(CACHE_PATH) as f:
            raw = json.load(f)
    except (json.JSONDecodeError, IOError):
        return []

    entries = []
    for item in raw:
        topic = item.get("topic", "unknown")
        resp = item.get("response", "")
        tokens = re.findall(r'\b\w+\b', resp.lower())
        if tokens:
            context = re.findall(r'\b\w+\b', topic.lower())[:5]
            entries.append({
                "topic": topic,
                "context": context or ["general"],
                "response_tokens": tokens,
            })
    return entries


class LlamaInteractionEnv(ControlEnv):
    """
    AN learns to absorb Llama responses and use them for generation.

    Requires WM and TextGen via set_tools().
    Multiple rounds — each submit scores and starts a new topic.
    """

    def __init__(self, max_rounds: int = 10, max_steps_per_round: int = 10):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round
        self._cache = _load_cache()

        self.current_entry: dict = {}
        self.round_num = 0
        self.steps_this_round = 0
        self.absorbed_this_topic = False

        # Scoring
        self.total_score = 0.0
        self.generations = 0
        self.absorptions = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.absorbed_this_topic = False
        self.total_score = 0.0
        self.generations = 0
        self.absorptions = 0
        self._start_new_topic()

    def _start_new_topic(self):
        if not self._cache:
            self.current_entry = {
                "topic": "general",
                "context": ["write", "about", "something"],
                "response_tokens": ["the", "world", "is", "full", "of",
                                    "interesting", "things", "to", "learn"],
            }
        else:
            self.current_entry = random.choice(self._cache)

        self.absorbed_this_topic = False
        self.working_buffer = list(self.current_entry["context"][:3])
        self.output_buffer = []
        self.steps_this_round = 0

        # Show topic + response preview in context
        entry = self.current_entry
        response_preview = entry["response_tokens"][:12]
        self.context_tokens = (
            ["topic:", entry["topic"]]
            + ["response:"]
            + response_preview
        )

    def _is_control_available(self, token: str) -> bool:
        if token == CTRL_OPTION_STATE:
            return False
        if token == CTRL_SKIP:
            return False
        if token == CTRL_SUBMIT:
            return len(self.output_buffer) > 0
        if token == CTRL_REVIEW:
            return len(self.output_buffer) > 0
        if token == CTRL_GENERATE:
            return self._textgen is not None and hasattr(self._textgen, 'generate')
        if token == CTRL_ABSORB:
            return not self.absorbed_this_topic
        return super()._is_control_available(token)

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            # Absorb first if haven't yet
            if not self.absorbed_this_topic and opt == CTRL_ABSORB:
                return i
            # Then retrieve
            if self.absorbed_this_topic and not self.output_buffer and opt == CTRL_RETRIEVE:
                return i
            # Then generate
            if not self.output_buffer and opt == CTRL_GENERATE:
                return i
            # Then submit
            if self.output_buffer and opt == CTRL_SUBMIT:
                return i
        return 0

    def _get_absorbable_content(self) -> list[str]:
        """Absorb the Llama response tokens."""
        return list(self.current_entry["response_tokens"])

    def _on_absorb(self, content, weight, info):
        self.absorbed_this_topic = True
        self.absorptions += 1
        info["absorbed_topic"] = self.current_entry["topic"]
        return 0.5  # positive for absorbing

    def _do_retrieve(self, info: dict) -> float:
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:] if self.working_buffer else self.context_tokens[-3:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=15)
            for token, score in pivots:
                if token not in exclude and len(token) > 1 and not token.startswith("<"):
                    new_tokens.append(token)
                    exclude.add(token)
                if len(new_tokens) >= 4:
                    break
        except Exception:
            pass

        if len(new_tokens) < 3:
            for seed in seed_tokens:
                sid = self._wm.vocab.get(seed)
                if sid is None:
                    continue
                for nb_id in list(self._wm._neighbors.get(sid, set()))[:6]:
                    nb = self._wm.reverse_vocab.get(nb_id)
                    if nb and nb not in exclude and len(nb) > 1 and not nb.startswith("<"):
                        new_tokens.append(nb)
                        exclude.add(nb)
                    if len(new_tokens) >= 4:
                        break
                if len(new_tokens) >= 4:
                    break

        self.working_buffer.extend(new_tokens)
        self.context_tokens = (
            ["topic:", self.current_entry["topic"]]
            + ["context:"] + self.working_buffer[-6:]
        )
        info["retrieved"] = new_tokens
        return -0.1

    def _do_generate(self, info: dict) -> float:
        if not self._textgen or not self._textgen._trained:
            return -0.1

        try:
            prompt = self.working_buffer[-8:]
            gen = self._textgen.generate(
                prompt, max_tokens=12,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            self.output_buffer = list(new_tokens)
            self.generations += 1
            info["generated"] = new_tokens
            return 0.1
        except Exception:
            return -0.1

    def _on_submit(self, info: dict) -> float:
        """Score output quality."""
        tokens = self.output_buffer
        info["output"] = " ".join(tokens)
        info["absorbed_this_topic"] = self.absorbed_this_topic

        if not tokens:
            return -0.5

        # WM coverage
        wm_coverage = 0.0
        if self._wm:
            known = sum(1 for t in tokens if t in self._wm.vocab)
            wm_coverage = known / len(tokens)

        diversity = len(set(tokens)) / len(tokens)

        bigram_score = 0.0
        if self._wm and len(tokens) >= 2:
            hits = 0
            all_tokens = self.working_buffer[-3:] + tokens
            for i in range(len(all_tokens) - 1):
                id1 = self._wm.vocab.get(all_tokens[i])
                id2 = self._wm.vocab.get(all_tokens[i + 1])
                if id1 is not None and id2 is not None:
                    if self._wm._get_raw_edge_weight(id1, id2) > 0:
                        hits += 1
            bigram_score = hits / max(len(all_tokens) - 1, 1)

        quality = 0.4 * wm_coverage + 0.3 * diversity + 0.3 * bigram_score
        reward = quality * 4.0 - 1.0

        info["quality"] = round(quality, 3)
        info["wm_coverage"] = round(wm_coverage, 3)

        self.total_score += max(reward, 0)
        self.round_num += 1

        if self.round_num < self.max_rounds:
            self._start_new_topic()
            self.submitted = False

        return reward

    def _on_done(self, info):
        info["avg_score"] = self.total_score / max(self.generations, 1)
        info["total_generations"] = self.generations
        info["total_absorptions"] = self.absorptions
        info["rounds_completed"] = self.round_num

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
