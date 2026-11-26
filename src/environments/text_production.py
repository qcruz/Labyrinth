"""
Text Production — AN learns retrieval policies for quality text generation.

Uniform scoring at all levels: output must contain the full ordered answer text.

D1-D3: Static topics with target words as the answer.
D4+: Cloze questions from TextProd DB — output must contain the masked answer.

Context uses ? as the blank placeholder.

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


from ..data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


def _build_topics() -> list[dict]:
    """Build static topic pool from factual data + general knowledge.

    Each topic has short context with ?, seed tokens that prime TextGen
    toward the answer, and a single-word answer. The answer appears in
    the seed so TextGen is primed to produce it.
    """
    topics = []

    # Geography: "the capital of France is ?" → Paris
    for country, capital in CAPITALS.items():
        topics.append({
            "context": ["the", "capital", "of", country, "is", "?"],
            "seed": [country, capital],
            "answer": capital,
        })
        topics.append({
            "context": [capital, "is", "the", "capital", "of", "?"],
            "seed": [capital, country],
            "answer": country,
        })

    # Continents: "France is in ?" → Europe
    for continent, countries in CONTINENTS.items():
        for country in countries:
            topics.append({
                "context": [country, "is", "in", "?"],
                "seed": [country, continent],
                "answer": continent,
            })

    # Categories: "cat is a ?" → mammal
    for category, members in CATEGORIES.items():
        for member in members:
            topics.append({
                "context": [member, "is", "a", "?"],
                "seed": [member, category],
                "answer": category,
            })
            topics.append({
                "context": ["a", "?", "is", "a", category],
                "seed": [category, member],
                "answer": member,
            })

    # Elements: "the symbol for oxygen is ?" → O
    for element, props in ELEMENTS.items():
        topics.append({
            "context": ["the", "symbol", "for", element, "is", "?"],
            "seed": [element, props["symbol"]],
            "answer": props["symbol"],
        })

    # Days: "after Monday comes ?" → Tuesday
    for i, day in enumerate(DAYS):
        next_day = DAYS[(i + 1) % len(DAYS)]
        topics.append({
            "context": ["after", day, "comes", "?"],
            "seed": [day, next_day],
            "answer": next_day,
        })

    # Months: "after January comes ?" → February
    for i, month in enumerate(MONTHS):
        next_month = MONTHS[(i + 1) % len(MONTHS)]
        topics.append({
            "context": ["after", month, "comes", "?"],
            "seed": [month, next_month],
            "answer": next_month,
        })

    # General knowledge (original topics with answer in seed)
    topics.extend([
        {"context": ["the", "sun", "produces", "?"],
         "seed": ["sun", "light"], "answer": "light"},
        {"context": ["?", "covers", "the", "earth"],
         "seed": ["water", "ocean"], "answer": "water"},
        {"context": ["?", "need", "sunlight"],
         "seed": ["plants", "grow"], "answer": "plants"},
        {"context": ["the", "?", "controls", "the", "body"],
         "seed": ["brain", "human"], "answer": "brain"},
        {"context": ["?", "pulls", "objects", "down"],
         "seed": ["gravity", "force"], "answer": "gravity"},
        {"context": ["?", "are", "building", "blocks"],
         "seed": ["atoms", "matter"], "answer": "atoms"},
        {"context": ["the", "?", "changes", "daily"],
         "seed": ["weather", "climate"], "answer": "weather"},
        {"context": ["?", "provides", "energy"],
         "seed": ["food", "nutrition"], "answer": "food"},
        {"context": ["?", "are", "balls", "of", "gas"],
         "seed": ["stars", "space"], "answer": "stars"},
    ])

    return topics


TOPICS = _build_topics()


class TextProductionEnv(ControlEnv):
    """
    AN learns retrieval policies for quality text generation.

    Uniform scoring: output must contain the full ordered answer text.
    D1-D3 use static topics (target words as answer).
    D4+ use cloze questions from TextProd DB (masked tokens as answer).

    Requires WM and TextGen via set_tools().
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 6):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, difficulty)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self.current_topic: dict = {}
        self.round_num = 0
        self.steps_this_round = 0
        self.total_score = 0.0
        self.generations = 0
        self._generated_this_round = False

        # Cloze questions — own DB with independent difficulty tracking
        self._textprod_db = None
        self._current_cloze: dict | None = None
        self._masked_answer: list[str] = []
        self._answer_text: str = ""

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

        if self._round_diff >= 4:
            # D4+ round: pull cloze question from TextProd's own DB
            self._ensure_db()
            q = self._textprod_db.sample_question(difficulty=min(self._round_diff - 1, 10))
            if q is not None:
                self._current_cloze = q
                self._masked_answer = list(q["masked_tokens"])
                self._answer_text = " ".join(self._masked_answer)
                self.current_topic = {
                    "context": list(q["context_tokens"]),
                    "seed": list(q["context_tokens"][-3:]),
                    "answer": " ".join(q["masked_tokens"]),
                }
                self.context_tokens = list(q["context_tokens"])
                return
            # Fallback to regular topic if DB empty
        self._current_cloze = None
        self._masked_answer = []
        self.current_topic = random.choice(TOPICS)
        self._answer_text = self.current_topic["answer"]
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
        """Score the output and advance to next round. Returns reward.

        Uniform scoring: output must contain the full ordered answer text.
        """
        new_tokens = self.output_buffer
        output_text = " ".join(t.lower() for t in new_tokens)
        info["output"] = " ".join(new_tokens)
        info["content_selected"] = "submit"
        info["round_difficulty"] = self._round_diff
        info["expected"] = self._answer_text

        # Uniform check: does output contain the full answer (ordered)?
        answer_lower = self._answer_text.lower()
        correct = answer_lower in output_text if answer_lower and output_text else False

        reward = 2.0 if correct else -1.0

        # Record attempt for DB-sourced questions (D4+)
        if self._round_diff >= 4 and self._current_cloze is not None and self._textprod_db is not None:
            self._textprod_db.record_attempt(self._current_cloze["id"], correct)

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
