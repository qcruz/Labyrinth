"""
Text Production — AN learns retrieval policies for quality text generation.

Progressive difficulty (all require generate → submit workflow):
  D1: Correct = generate was called at any point this round.
  D2: Correct = generate called AND output_buffer non-empty at submit.
  D3: Correct = output contains ANY target word from topic.
  D4: Correct = output contains ALL target words from topic.
  D5: Correct = output contains target words consecutively (phrase).
  D6+: GenTrain crossover — output must contain the masked answer from
       a cloze question drawn from the GenTrain question bank.

Multiple rounds per episode — each submit scores and starts a new topic.
"""

import random
import time
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

_TEXTPROD_DB_LAST_SAVED: float = 0
_TEXTPROD_DB_SAVE_INTERVAL = 150  # ~every 5 epochs


def _maybe_save_textprod_db(db):
    global _TEXTPROD_DB_LAST_SAVED
    now = time.time()
    if now - _TEXTPROD_DB_LAST_SAVED > _TEXTPROD_DB_SAVE_INTERVAL:
        db.save()
        _TEXTPROD_DB_LAST_SAVED = now


TOPICS = [
    {"context": ["write", "about", "the", "sun", "and", "light"],
     "seed": ["the", "sun"], "targets": ["sun", "light"]},
    {"context": ["write", "about", "water", "and", "oceans"],
     "seed": ["water", "flows"], "targets": ["water", "oceans"]},
    {"context": ["write", "about", "plants", "and", "growth"],
     "seed": ["plants", "need"], "targets": ["plants", "growth"]},
    {"context": ["write", "about", "the", "human", "brain"],
     "seed": ["the", "brain"], "targets": ["human", "brain"]},
    {"context": ["write", "about", "gravity", "and", "physics"],
     "seed": ["gravity", "is"], "targets": ["gravity", "physics"]},
    {"context": ["write", "about", "history", "and", "civilization"],
     "seed": ["ancient", "civilizations"], "targets": ["history", "civilization"]},
    {"context": ["write", "about", "atoms", "and", "molecules"],
     "seed": ["atoms", "are"], "targets": ["atoms", "molecules"]},
    {"context": ["write", "about", "weather", "and", "climate"],
     "seed": ["the", "weather"], "targets": ["weather", "climate"]},
    {"context": ["write", "about", "animals", "and", "ecosystems"],
     "seed": ["animals", "live"], "targets": ["animals", "ecosystems"]},
    {"context": ["write", "about", "energy", "and", "electricity"],
     "seed": ["energy", "is"], "targets": ["energy", "electricity"]},
    {"context": ["write", "about", "the", "earth", "and", "geology"],
     "seed": ["the", "earth"], "targets": ["earth", "geology"]},
    {"context": ["write", "about", "music", "and", "sound"],
     "seed": ["sound", "travels"], "targets": ["music", "sound"]},
    {"context": ["write", "about", "food", "and", "nutrition"],
     "seed": ["food", "provides"], "targets": ["food", "nutrition"]},
    {"context": ["write", "about", "space", "and", "stars"],
     "seed": ["stars", "are"], "targets": ["space", "stars"]},
    {"context": ["write", "about", "language", "and", "communication"],
     "seed": ["language", "is"], "targets": ["language", "communication"]},
]


class TextProductionEnv(ControlEnv):
    """
    AN learns retrieval policies for quality text generation.

    All levels require generate → submit workflow. Difficulty controls
    what correctness check is applied:
      D1: generate was called (just use the tool)
      D2: generate called + non-empty output
      D3: output contains any target word
      D4: output contains all target words
      D5: output contains target words consecutively (phrase)
      D6+: GenTrain crossover — output must contain masked answer from cloze question

    Requires WM and TextGen via set_tools().
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 6):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, min(10, difficulty))
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self.current_topic: dict = {}
        self.round_num = 0
        self.steps_this_round = 0
        self.total_score = 0.0
        self.generations = 0
        self._generated_this_round = False

        # D6+ cloze questions — own DB with independent difficulty tracking
        self._textprod_db = None
        self._current_cloze: dict | None = None
        self._masked_answer: list[str] = []

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _ensure_db(self):
        """Lazy-load TextProd's own question DB."""
        if self._textprod_db is None:
            from ..data_generators.textprod_db import TextProdDB
            self._textprod_db = TextProdDB()
            self._textprod_db.load()

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.total_score = 0.0
        self.generations = 0
        self._generated_this_round = False
        self._current_cloze = None
        self._masked_answer = []
        self._new_topic()

    def _new_topic(self):
        self.working_buffer = []
        self.output_buffer = []
        self.steps_this_round = 0
        self._generated_this_round = False

        # Cumulative mix: pick this round's difficulty level
        self._round_diff = random.randint(1, self.difficulty)

        if self._round_diff >= 6:
            # D6+ round: pull cloze question from TextProd's own DB
            self._ensure_db()
            q = self._textprod_db.sample_question(difficulty=min(self._round_diff - 3, 5))
            if q is not None:
                self._current_cloze = q
                self._masked_answer = list(q["masked_tokens"])
                self.current_topic = {
                    "context": list(q["context_tokens"]),
                    "seed": list(q["context_tokens"][-3:]),
                    "targets": list(q["masked_tokens"]),
                }
                self.context_tokens = list(q["context_tokens"])
                return
            # Fallback to regular topic if DB empty
        self._current_cloze = None
        self._masked_answer = []
        self.current_topic = random.choice(TOPICS)
        self.context_tokens = list(self.current_topic["context"])

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if not self._generated_this_round and opt == CTRL_GENERATE:
                return i
            if self._generated_this_round and opt == CTRL_SUBMIT:
                return i
        return 0

    def _do_retrieve(self, info: dict) -> float:
        """Retrieve WM neighbors to enrich the prompt buffer."""
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:] if self.working_buffer else self.context_tokens[-3:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        # Pivot candidates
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

        # Neighbor fallback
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
            self.current_topic["context"] + ["prompt:"] + self.working_buffer[-6:]
        )
        info["retrieved"] = new_tokens
        return -0.1

    def _do_generate(self, info: dict) -> float:
        """Call TextGen with working buffer as prompt."""
        if not self._textgen or not self._textgen._trained:
            return -0.1

        # Use context topic words as seed if buffer is empty
        prompt = self.working_buffer[-8:] if self.working_buffer else self.current_topic["seed"]

        try:
            gen = self._textgen.generate(
                prompt, max_tokens=12,
                temperature=0.8, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            self.output_buffer = list(new_tokens)
            self._generated_this_round = True
            info["generated"] = new_tokens
            return 0.1
        except Exception:
            return -0.1

    def _score_and_advance(self, info: dict) -> float:
        """Score the output and advance to next round. Returns reward."""
        new_tokens = self.output_buffer
        output_lower = [t.lower() for t in new_tokens]
        info["output"] = " ".join(new_tokens)
        info["content_selected"] = "submit"

        targets = self.current_topic.get("targets", [])
        info["targets"] = targets

        # Cumulative difficulty mix: each round picks uniformly from 1..difficulty
        round_diff = random.randint(1, self.difficulty)
        info["round_difficulty"] = round_diff

        # Correctness depends on round difficulty
        if round_diff <= 1:
            # D1: correct if generate was called this round
            correct = self._generated_this_round
            reward = 2.0 if correct else -1.0

        elif round_diff <= 2:
            # D2: correct if generate was called AND submit has output
            correct = self._generated_this_round and len(new_tokens) > 0
            reward = 2.0 if correct else -1.0

        elif round_diff <= 3:
            # D3: output contains ANY target word
            correct = any(t.lower() in output_lower for t in targets) if targets else False
            reward = 2.0 if correct else -1.0

        elif round_diff <= 4:
            # D4: output contains ALL target words
            correct = all(t.lower() in output_lower for t in targets) if targets else False
            reward = 2.0 if correct else -1.0

        elif round_diff <= 5:
            # D5: output contains target words consecutively (phrase match)
            correct = False
            if targets and len(new_tokens) >= len(targets):
                target_lower = [t.lower() for t in targets]
                for i in range(len(output_lower) - len(target_lower) + 1):
                    if output_lower[i:i + len(target_lower)] == target_lower:
                        correct = True
                        break
            reward = 2.0 if correct else -1.0

        else:
            # D6+: GenTrain crossover — output must contain masked answer
            correct = False
            if self._masked_answer and new_tokens:
                masked_lower = [t.lower() for t in self._masked_answer]
                if len(masked_lower) == 1:
                    # Single word: just check containment
                    correct = masked_lower[0] in output_lower
                else:
                    # Multi-word: check consecutive match
                    for i in range(len(output_lower) - len(masked_lower) + 1):
                        if output_lower[i:i + len(masked_lower)] == masked_lower:
                            correct = True
                            break
            info["expected"] = " ".join(self._masked_answer)

            # Record attempt in TextProd's own DB for independent difficulty tracking
            if self._current_cloze is not None and self._textprod_db is not None:
                self._textprod_db.record_attempt(self._current_cloze["id"], correct)

            reward = 2.0 if correct else -1.0

        info["correct"] = correct
        self.total_score += reward
        self.generations += 1
        self._advance_round()
        return reward

    def _advance_round(self):
        """Move to next round or end episode."""
        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_topic()
        else:
            self.submitted = True

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        return self._score_and_advance(info)

    def _on_done(self, info):
        info["avg_score"] = self.total_score / max(self.generations, 1)
        info["total_generations"] = self.generations
        info["rounds_completed"] = self.round_num
        # Periodic save of TextProd DB
        if self._textprod_db is not None:
            _maybe_save_textprod_db(self._textprod_db)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        return obs, reward, done, info
