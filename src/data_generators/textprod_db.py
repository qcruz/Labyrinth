"""
TextProd Question Database — unified next-token prediction format.

All questions stored as: context_tokens (prefix), answer (next token),
distractors (4 wrong options). Sources:
  - MathDB: arithmetic, algebra, physics, logic → converted to next-token
  - GenTrain: cloze passages → answer is the masked token(s)
  - Fact completions: "France capital" → "Paris"

Same tier system: 10 tiers, percentile-ranked, freshness-weighted sampling.
"""

from src.utils.run_io import atomic_output, read_json_retry
from src.data_generators.arithmetic import validate as validate_arithmetic

import hashlib
import json
import os
import random
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "data", "textprod_db.json")

MATH_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                             "data", "math_db.json")

GENTRAIN_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                 "data", "gentrain_db.json")

WIKICOMP_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                 "data", "wikicomp_db.json")

RERANK_MIN_ATTEMPTS = 1
NUM_TIERS = 10
MAX_PER_ANSWER = 5


def _make_id(content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:12]
    return f"tp_{h}"


class TextProdDB:
    """Persistent question database for TextProd — unified next-token format."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.questions: list[dict] = []
        self.stats = {"total_attempts": 0, "last_refresh": 0}
        self._loaded = False

    def load(self):
        """Load DB from disk. Import from sources if empty, refresh on every load."""
        if os.path.exists(self.db_path):
            try:
                data = read_json_retry(self.db_path)
                if isinstance(data, dict):
                    self.questions = data.get("questions", [])
                    self.stats = data.get("stats", self.stats)
            except (json.JSONDecodeError, IOError) as exc:
                raise RuntimeError(f"Unable to read TextProd database {self.db_path}") from exc
        self._loaded = True

        if not self.questions:
            self._import_all_sources()
        else:
            # Check for new sources on every load
            self.refresh()

    def save(self):
        """Save DB to disk (retires hopeless, reranks tiers before saving)."""
        self.retire_hopeless()
        self.unretire_sample()
        self.rerank_questions()
        self.flush()

    def flush(self):
        """Persist attempts without changing sampling, retirement or tier state."""
        data = {
            "version": 2,
            "questions": self.questions,
            "stats": self.stats,
        }
        with atomic_output(self.db_path) as f:
            json.dump(data, f)

    def _import_all_sources(self):
        """Import from all sources."""
        self._import_from_math_db()
        self._import_from_gentrain()
        self._import_from_wikicomp()
        self._import_from_facts()
        self._import_from_analogies()
        self._import_from_sequences()
        self._import_from_word_relations()
        self._import_python()
        self._import_vision()
        self._import_audio()
        self._import_media_curriculum()
        if self.questions:
            self.save()

    def _import_from_math_db(self):
        """Import MathDB questions as next-token prediction.

        Math question: context_tokens=["3", "+", "7", "=", "?"]
        → TextProd: context_tokens=["3", "+", "7", "="], answer="10"
        """
        if not os.path.exists(MATH_DB_PATH):
            # Try generating fresh
            try:
                from .math_db import MathDB
                mdb = MathDB()
                mdb.load()
            except Exception:
                return
            math_questions = mdb.questions
        else:
            try:
                with open(MATH_DB_PATH) as f:
                    mdata = json.load(f)
                math_questions = mdata.get("questions", [])
            except (json.JSONDecodeError, IOError):
                return

        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        imported = 0

        for mq in math_questions:
            if mq.get("retired", False):
                continue

            correct = mq.get("correct", "")
            if not correct:
                continue

            # A restored older source database may still contain left-to-right labels.
            try:
                validate_arithmetic(mq.get("context_tokens", []), correct,
                                    mq.get("distractors", []), mq.get("q_type"))
            except ValueError:
                continue

            # Truncate at first "?" to make it a pure prefix (last-token format)
            full_ctx = list(mq.get("context_tokens", []))
            ctx = []
            for t in full_ctx:
                if t == "?":
                    break
                ctx.append(t)

            if not ctx:
                continue

            # Cap duplicate answers
            if answer_counts.get(correct, 0) >= MAX_PER_ANSWER:
                continue

            # Build distractors
            distractors = list(mq.get("distractors", []))[:4]
            # Pad if needed
            while len(distractors) < 4:
                try:
                    val = int(correct)
                    d = str(val + random.choice([-7, -5, -3, 3, 5, 7]))
                    if d != correct and d not in distractors:
                        distractors.append(d)
                    else:
                        distractors.append(f"x{len(distractors)}")
                except ValueError:
                    distractors.append(f"wrong_{len(distractors)}")

            q_id = _make_id("math_" + " ".join(ctx) + "|" + correct)
            if q_id in existing_ids:
                continue

            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": correct,
                "distractors": distractors[:4],
                "q_type": mq.get("q_type", "math"),
                "source": "math",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[correct] = answer_counts.get(correct, 0) + 1
            imported += 1

        return imported

    def _import_from_gentrain(self):
        """Import GenTrain cloze questions as last-token prediction.

        GenTrain format: context with ? at mask position, masked_tokens = answer.
        Conversion: context = everything before the ?, answer = first masked token.
        This makes it true last-token prediction (predict what comes next).
        """
        if not os.path.exists(GENTRAIN_DB_PATH):
            return 0

        try:
            with open(GENTRAIN_DB_PATH) as f:
                gt_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return 0

        gt_questions = gt_data.get("questions", [])
        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            _ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else "")
            if _ans:
                answer_counts[_ans] = answer_counts.get(_ans, 0) + 1

        imported = 0
        for gq in gt_questions:
            if gq.get("retired", False):
                continue

            masked = gq.get("masked_tokens", [])
            if not masked:
                continue

            # Answer is the first masked token
            answer = masked[0]
            if not answer or len(answer) < 2:
                continue

            if answer_counts.get(answer, 0) >= MAX_PER_ANSWER:
                continue

            # Context = everything before the first ? (true last-token format)
            full_ctx = list(gq.get("context_tokens", []))
            ctx = []
            for t in full_ctx:
                if t in ("?", "[BLANK]", "_"):
                    break
                ctx.append(t)

            if len(ctx) < 3:
                continue

            # Build distractors from other masked tokens in the DB
            distractors = []
            for other in random.sample(gt_questions, min(50, len(gt_questions))):
                if other is gq:
                    continue
                other_masked = other.get("masked_tokens", [])
                if other_masked and other_masked[0] != answer:
                    d = other_masked[0]
                    if d not in distractors and len(d) >= 2:
                        distractors.append(d)
                if len(distractors) >= 4:
                    break

            while len(distractors) < 4:
                distractors.append(f"wrong_{len(distractors)}")

            q_id = _make_id("gt_" + " ".join(ctx[-5:]) + "|" + answer)
            if q_id in existing_ids:
                continue

            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": answer,
                "distractors": distractors[:4],
                "q_type": "cloze",
                "source": "gentrain",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
            imported += 1

        return imported

    def _import_from_wikicomp(self):
        """Import WikiCompletion cloze questions as next-token prediction."""
        if not os.path.exists(WIKICOMP_DB_PATH):
            return 0

        try:
            with open(WIKICOMP_DB_PATH) as f:
                wc_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return 0

        wc_questions = wc_data.get("questions", [])
        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            _ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else "")
            if _ans:
                answer_counts[_ans] = answer_counts.get(_ans, 0) + 1

        imported = 0
        for wq in wc_questions:
            if wq.get("retired", False):
                continue

            answer = wq.get("correct", "")
            if not answer or len(answer) < 2:
                continue

            if answer_counts.get(answer, 0) >= MAX_PER_ANSWER:
                continue

            # Context = everything before "?"
            full_ctx = list(wq.get("context_tokens", []))
            ctx = []
            for t in full_ctx:
                if t in ("?", "[BLANK]", "_"):
                    break
                ctx.append(t)

            if len(ctx) < 3:
                continue

            # Use existing distractors from WikiComp
            distractors = list(wq.get("distractors", []))[:4]
            while len(distractors) < 4:
                distractors.append(f"wrong_{len(distractors)}")

            q_id = _make_id("wc_" + " ".join(ctx[-5:]) + "|" + answer)
            if q_id in existing_ids:
                continue

            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": answer,
                "distractors": distractors[:4],
                "q_type": "wikicomp",
                "source": "wikicomp",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
            imported += 1

        return imported

    def _import_from_facts(self):
        """Import fact completion questions from facts_generator.

        Format: ["France", "has_capital"] → "Paris"
        """
        try:
            from .facts_generator import CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS
        except ImportError:
            return 0

        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            _ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else "")
            if _ans:
                answer_counts[_ans] = answer_counts.get(_ans, 0) + 1

        imported = 0
        questions_to_add = []

        # Capital facts: "France has_capital" → "Paris"
        capitals_list = list(CAPITALS.items())
        for country, capital in capitals_list:
            if answer_counts.get(capital, 0) >= MAX_PER_ANSWER:
                continue
            distractor_pool = [c for _, c in capitals_list if c != capital]
            distractors = random.sample(distractor_pool, min(4, len(distractor_pool)))
            questions_to_add.append((
                [country, "has_capital"], capital, distractors, "fact_capital"
            ))
            # Reverse: "Paris is_capital_of" → "France"
            if answer_counts.get(country, 0) < MAX_PER_ANSWER:
                rev_dist = [c for c, _ in capitals_list if c != country]
                questions_to_add.append((
                    [capital, "is_capital_of"], country,
                    random.sample(rev_dist, min(4, len(rev_dist))), "fact_capital"
                ))

        # Continent membership: "Europe includes" → "France"
        for continent, countries in CONTINENTS.items():
            all_countries = [c for cs in CONTINENTS.values() for c in cs]
            for country in countries:
                if answer_counts.get(country, 0) >= MAX_PER_ANSWER:
                    continue
                dist = [c for c in all_countries if c != country]
                questions_to_add.append((
                    [continent, "includes"], country,
                    random.sample(dist, min(4, len(dist))), "fact_continent"
                ))

        # Element properties: "hydrogen has_symbol" → "H"
        for elem, props in ELEMENTS.items():
            for prop_name, prop_val in props.items():
                if answer_counts.get(prop_val, 0) >= MAX_PER_ANSWER:
                    continue
                dist = [p[prop_name] for e, p in ELEMENTS.items()
                        if e != elem and prop_name in p and p[prop_name] != prop_val]
                if len(dist) < 2:
                    continue
                questions_to_add.append((
                    [elem, f"has_{prop_name}"], prop_val,
                    random.sample(dist, min(4, len(dist))), "fact_element"
                ))

        # Category membership: "mammal includes" → "cat"
        all_members = [m for ms in CATEGORIES.values() for m in ms]
        for cat, members in CATEGORIES.items():
            for member in members:
                if answer_counts.get(member, 0) >= MAX_PER_ANSWER:
                    continue
                dist = [m for m in all_members if m != member]
                questions_to_add.append((
                    [cat, "includes"], member,
                    random.sample(dist, min(4, len(dist))), "fact_category"
                ))

        # Day/month sequences: "Monday followed_by" → "Tuesday"
        for i in range(len(DAYS)):
            day = DAYS[i]
            nxt = DAYS[(i + 1) % len(DAYS)]
            if answer_counts.get(nxt, 0) >= MAX_PER_ANSWER:
                continue
            dist = [d for d in DAYS if d != nxt]
            questions_to_add.append((
                [day, "followed_by"], nxt,
                random.sample(dist, min(4, len(dist))), "fact_sequence"
            ))

        for i in range(len(MONTHS)):
            month = MONTHS[i]
            nxt = MONTHS[(i + 1) % len(MONTHS)]
            if answer_counts.get(nxt, 0) >= MAX_PER_ANSWER:
                continue
            dist = [m for m in MONTHS if m != nxt]
            questions_to_add.append((
                [month, "followed_by"], nxt,
                random.sample(dist, min(4, len(dist))), "fact_sequence"
            ))

        for ctx, answer, distractors, q_type in questions_to_add:
            q_id = _make_id("fact_" + " ".join(ctx) + "|" + answer)
            if q_id in existing_ids:
                continue
            while len(distractors) < 4:
                distractors.append(f"wrong_{len(distractors)}")
            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": answer,
                "distractors": distractors[:4],
                "q_type": q_type,
                "source": "facts",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
            imported += 1

        return imported

    def _import_from_analogies(self):
        """Import analogy questions: A relation B :: C relation → D.

        Uses facts_generator data to build cross-entity analogies.
        """
        try:
            from .facts_generator import CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES
        except ImportError:
            return 0

        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            _ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else "")
            if _ans:
                answer_counts[_ans] = answer_counts.get(_ans, 0) + 1

        imported = 0
        pairs_by_relation: dict[str, list[tuple[str, str]]] = {}

        # Build relation→pairs mapping
        for country, capital in CAPITALS.items():
            pairs_by_relation.setdefault("has_capital", []).append((country, capital))
        for continent, countries in CONTINENTS.items():
            for country in countries:
                pairs_by_relation.setdefault("is_in", []).append((country, continent))
        for elem, props in ELEMENTS.items():
            if "symbol" in props:
                pairs_by_relation.setdefault("has_symbol", []).append((elem, props["symbol"]))
        for cat, members in CATEGORIES.items():
            for member in members:
                pairs_by_relation.setdefault("is_a", []).append((member, cat))

        for relation, pairs in pairs_by_relation.items():
            if len(pairs) < 3:
                continue
            for i, (a, b) in enumerate(pairs):
                for j, (c, d) in enumerate(pairs):
                    if i == j:
                        continue
                    if answer_counts.get(d, 0) >= MAX_PER_ANSWER:
                        continue
                    ctx = [a, relation, b, "::", c, relation]
                    dist = [p[1] for k, p in enumerate(pairs) if k != j and p[1] != d]
                    if len(dist) < 2:
                        continue
                    distractors = random.sample(dist, min(4, len(dist)))
                    while len(distractors) < 4:
                        distractors.append(f"wrong_{len(distractors)}")

                    q_id = _make_id("ana_" + " ".join(ctx) + "|" + d)
                    if q_id in existing_ids:
                        continue

                    self.questions.append({
                        "id": q_id,
                        "context_tokens": ctx,
                        "answer": d,
                        "distractors": distractors[:4],
                        "q_type": "analogy",
                        "source": "analogy",
                        "difficulty_tier": 1,
                        "attempts": 0,
                        "correct_count": 0,
                        "last_used": None,
                        "retired": False,
                    })
                    existing_ids.add(q_id)
                    answer_counts[d] = answer_counts.get(d, 0) + 1
                    imported += 1

        return imported

    def _import_from_sequences(self):
        """Import sequence completion questions.

        Format: ["2", "4", "6"] → "8"
        """
        try:
            from .facts_generator import DAYS, MONTHS
        except ImportError:
            DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
                    "Friday", "Saturday", "Sunday"]
            MONTHS = ["January", "February", "March", "April", "May", "June",
                      "July", "August", "September", "October", "November", "December"]

        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            _ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else "")
            if _ans:
                answer_counts[_ans] = answer_counts.get(_ans, 0) + 1

        imported = 0
        sequences = []

        # Number sequences (counting by 1, 2, 3, 5)
        for step in [1, 2, 3, 5]:
            for start in range(0, 20, max(1, step)):
                seq = [str(start + i * step) for i in range(4)]
                answer = str(start + 4 * step)
                sequences.append((seq, answer, "sequence_arithmetic"))

        # Alphabet sequences
        alpha = list("abcdefghijklmnopqrstuvwxyz")
        for i in range(len(alpha) - 3):
            seq = alpha[i:i+3]
            answer = alpha[i+3]
            sequences.append((seq, answer, "sequence_alpha"))

        # Day sequences (windows of 3→next)
        for i in range(len(DAYS)):
            seq = [DAYS[(i+j) % len(DAYS)] for j in range(3)]
            answer = DAYS[(i+3) % len(DAYS)]
            sequences.append((seq, answer, "sequence_days"))

        # Month sequences (windows of 3→next)
        for i in range(len(MONTHS)):
            seq = [MONTHS[(i+j) % len(MONTHS)] for j in range(3)]
            answer = MONTHS[(i+3) % len(MONTHS)]
            sequences.append((seq, answer, "sequence_months"))

        for ctx, answer, q_type in sequences:
            if answer_counts.get(answer, 0) >= MAX_PER_ANSWER:
                continue
            # Distractors: nearby values
            if q_type == "sequence_arithmetic":
                try:
                    val = int(answer)
                    dist = [str(val + d) for d in [-3, -1, 1, 3] if str(val + d) != answer]
                except ValueError:
                    dist = []
            elif q_type == "sequence_alpha":
                idx = alpha.index(answer) if answer in alpha else -1
                dist = [alpha[max(0, min(25, idx + d))] for d in [-2, -1, 1, 2]
                        if 0 <= idx + d < 26 and alpha[idx + d] != answer]
            elif q_type == "sequence_days":
                dist = [d for d in DAYS if d != answer]
            elif q_type == "sequence_months":
                dist = [m for m in MONTHS if m != answer]
            else:
                dist = []

            distractors = dist[:4]
            while len(distractors) < 4:
                distractors.append(f"wrong_{len(distractors)}")

            q_id = _make_id("seq_" + " ".join(ctx) + "|" + answer)
            if q_id in existing_ids:
                continue

            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": answer,
                "distractors": distractors[:4],
                "q_type": q_type,
                "source": "sequence",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
            imported += 1

        return imported

    def _import_from_word_relations(self):
        """Import word relation questions (synonyms, antonyms, definitions).

        Format: ["synonym", "of", "happy"] → "joyful"
        """
        try:
            from ..environments.word_relations import (
                SYNONYMS, ANTONYMS, DEFINITIONS, PART_WHOLE,
            )
        except ImportError:
            return 0

        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            _ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else "")
            if _ans:
                answer_counts[_ans] = answer_counts.get(_ans, 0) + 1

        imported = 0
        questions_to_add = []

        # All answer tokens for distractor pool
        all_words = set()
        for a, b in SYNONYMS:
            all_words.update([a, b])
        for a, b in ANTONYMS:
            all_words.update([a, b])
        for defn, word in DEFINITIONS:
            all_words.add(word)
        for part, whole in PART_WHOLE:
            all_words.update([part, whole])

        all_words_list = list(all_words)

        # Synonyms: "synonym of happy" → "joyful"
        for a, b in SYNONYMS:
            if answer_counts.get(b, 0) < MAX_PER_ANSWER:
                dist = [w for w in all_words_list if w != b and w != a]
                questions_to_add.append((
                    ["synonym", "of", a], b,
                    random.sample(dist, min(4, len(dist))), "synonym"
                ))
            # Reverse
            if answer_counts.get(a, 0) < MAX_PER_ANSWER:
                dist = [w for w in all_words_list if w != a and w != b]
                questions_to_add.append((
                    ["synonym", "of", b], a,
                    random.sample(dist, min(4, len(dist))), "synonym"
                ))

        # Antonyms: "opposite of hot" → "cold"
        for a, b in ANTONYMS:
            if answer_counts.get(b, 0) < MAX_PER_ANSWER:
                dist = [w for w in all_words_list if w != b and w != a]
                questions_to_add.append((
                    ["opposite", "of", a], b,
                    random.sample(dist, min(4, len(dist))), "antonym"
                ))
            if answer_counts.get(a, 0) < MAX_PER_ANSWER:
                dist = [w for w in all_words_list if w != a and w != b]
                questions_to_add.append((
                    ["opposite", "of", b], a,
                    random.sample(dist, min(4, len(dist))), "antonym"
                ))

        # Definitions: "a large body of salt water" → "ocean"
        for defn_text, word in DEFINITIONS:
            if answer_counts.get(word, 0) >= MAX_PER_ANSWER:
                continue
            ctx = defn_text.split()
            dist = [w for _, w in DEFINITIONS if w != word]
            questions_to_add.append((
                ctx, word,
                random.sample(dist, min(4, len(dist))), "definition"
            ))

        # Part-whole: "wheel is_part_of" → "car"
        for part, whole in PART_WHOLE:
            if answer_counts.get(whole, 0) < MAX_PER_ANSWER:
                dist = [w for _, w in PART_WHOLE if w != whole]
                questions_to_add.append((
                    [part, "is_part_of"], whole,
                    random.sample(dist, min(4, len(dist))), "part_whole"
                ))

        for ctx, answer, distractors, q_type in questions_to_add:
            q_id = _make_id("wr_" + " ".join(ctx) + "|" + answer)
            if q_id in existing_ids:
                continue
            while len(distractors) < 4:
                distractors.append(f"wrong_{len(distractors)}")
            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": answer,
                "distractors": distractors[:4],
                "q_type": q_type,
                "source": "word_relations",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
            imported += 1

        return imported

    def _import_python(self):
        path = os.path.join(os.path.dirname(DB_PATH), "coding", "pilot.json")
        if os.path.abspath(self.db_path) != os.path.abspath(DB_PATH) or not os.path.exists(path):
            return 0
        ids = {q["id"] for q in self.questions}
        try:
            new = [q for q in read_json_retry(path)["questions"] if q["id"] not in ids]
        except TimeoutError:
            print("Coding import deferred until next refresh", flush=True)
            return 0
        self.questions.extend(new)
        return len(new)

    def _import_vision(self):
        """Import only the exposure split, preserving all existing counters and retirements."""
        path = os.path.join(os.path.dirname(DB_PATH), "vision", "pilot.json")
        if os.path.abspath(self.db_path) != os.path.abspath(DB_PATH) or not os.path.isfile(path):
            return 0
        try:
            pilot = read_json_retry(path)
        except TimeoutError:
            print("Image import deferred until next refresh", flush=True)
            return 0
        if pilot["split"] != "train":
            raise ValueError("Expected the training split of the image pilot")
        ids = {q["id"] for q in self.questions}
        new = []
        for q in pilot["questions"]:
            if q["id"] in ids:
                continue
            if (q["source"] not in {"bitmap_v1", "mnist_train"} or len(q["image"]) != 8
                    or any(type(x) is not int or not 0 <= x < 256 for x in q["image"])):
                raise ValueError("Invalid image pilot row")
            ids.add(q["id"])
            new.append(q)
        self.questions.extend(new)
        return len(new)

    def _import_audio(self):
        path = os.path.join(os.path.dirname(DB_PATH), "audio", "pilot.json")
        if os.path.abspath(self.db_path) != os.path.abspath(DB_PATH) or not os.path.isfile(path):
            return 0
        try:
            pilot = read_json_retry(path)
        except TimeoutError:
            print("Audio import deferred until next refresh",flush=True)
            return 0
        if pilot["split"] != "train":
            raise ValueError("Expected audio training data")
        from src.tools.audio_gen import encode
        ids = {q["id"] for q in self.questions}
        new = []
        for q in pilot["questions"]:
            if q["id"] in ids:
                continue
            if q["source"] != "tones_train":
                raise ValueError("Unexpected audio source")
            encode(q["audio"])
            ids.add(q["id"])
            new.append(q)
        self.questions.extend(new)
        return len(new)

    def _import_media_curriculum(self):
        path = os.path.join(os.path.dirname(self.db_path), "media_v2.json")
        if not os.path.isfile(path):
            return 0
        data = read_json_retry(path)
        if data["split"] != "train":
            raise ValueError("Expected media training split")
        ids = {q["id"] for q in self.questions}
        new = []
        for q in data["questions"]:
            if q["id"] in ids:
                continue
            kind = q["q_type"].split("_")[0]
            generation = "_generate_" in q["q_type"]
            frame = q["media_target" if generation else kind]
            if (q["source"] != "media_v2_train" or kind not in ("image", "audio")
                    or q.get("generate") != (kind if generation else None)
                    or (generation and ("image" in q or "audio" in q))
                    or len(frame) != (8 if kind == "image" else 64)
                    or any(type(x) is not int or not 0 <= x <= 255 for x in frame)):
                raise ValueError("Invalid media example")
            ids.add(q["id"])
            new.append(q)
        self.questions.extend(new)
        return len(new)

    def refresh(self):
        """Re-import any new questions from all sources."""
        added = 0
        added += self._import_from_math_db() or 0
        added += self._import_from_gentrain() or 0
        added += self._import_from_wikicomp() or 0
        added += self._import_from_facts() or 0
        added += self._import_from_analogies() or 0
        added += self._import_from_sequences() or 0
        added += self._import_from_word_relations() or 0
        added += self._import_python()
        vision = self._import_vision() + self._import_audio() + self._import_media_curriculum()
        if added:
            self.save()
        elif vision:
            self.flush()
        return added + vision

    def active_questions(self) -> list[dict]:
        result = []
        for q in self.questions:
            if q.get("retired", False):
                continue
            # Ensure question has a valid answer
            ans = q.get("answer") or (q.get("masked_tokens", [None])[0] if q.get("masked_tokens") else None)
            if not ans:
                continue
            result.append(q)
        return result

    def sample_question(self, difficulty: int = 1) -> dict | None:
        """Sample a question randomly from the full active pool.

        Flat random selection with freshness weighting (less-seen questions
        are more likely to be sampled). Difficulty level is tracked for
        progress indication only — it does not filter questions.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: untested question
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # Freshness weighting across full pool
        weights = []
        for q in pool:
            attempts = q.get("attempts", 0)
            w = 1.0 / (1.0 + attempts ** 0.5)
            weights.append(w)

        total = sum(weights)
        if total == 0:
            return random.choice(pool)

        r = random.random() * total
        cumulative = 0
        for q, w in zip(pool, weights):
            cumulative += w
            if cumulative >= r:
                return q
        return pool[-1]

    def record_attempt(self, question_id: str, correct: bool) -> bool:
        """Record an attempt. Returns True if this was the first correct answer."""
        first_correct = False
        for q in self.questions:
            if q.get("id") == question_id:
                if "audio" in q or "image" in q:
                    self.stats["image_scoring"] = "exact_label_v2"
                    q["label_attempts"] = q.get("label_attempts",0) + 1
                    q["label_hits"] = q.get("label_hits",0) + int(correct)
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    old_cc = q.get("correct_count", 0)
                    q["correct_count"] = old_cc + 1
                    if old_cc == 0:
                        first_correct = True
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1
                break
        return first_correct

    def retire_hopeless(self):
        """Retire a sample of questions that have never been answered correctly.

        Checks ~2% of active questions per call. For each with 0 correct and
        attempts > 0: retirement probability = attempts / 100 (capped at 1.0).
        Called inside save() so it runs periodically during training.
        """
        active = self.active_questions()
        if not active:
            return 0

        sample_size = max(1, len(active) // 50)  # ~2%
        sample = random.sample(active, min(sample_size, len(active)))

        retired = 0
        for q in sample:
            attempts = q.get("attempts", 0)
            correct = q.get("correct_count", 0)
            if attempts > 0 and correct == 0:
                prob = min(attempts / 100.0, 1.0)
                if random.random() < prob:
                    q["retired"] = True
                    q["retire_reason"] = "hopeless"
                    retired += 1

        if retired:
            self.stats["retired_hopeless"] = self.stats.get("retired_hopeless", 0) + retired
        return retired

    def unretire_sample(self):
        """Give a small number of retired questions a second chance.

        Each save, ~1% of retired questions are checked. Each checked
        question has a 10% chance of being unretired (attempts/correct reset).
        """
        # A deliberate curation decision must survive random second chances.
        retired = [q for q in self.questions if q.get("retired", False)
                   and not str(q.get("retire_reason", "")).startswith("curated_")]
        if not retired:
            return 0

        sample_size = max(1, len(retired) // 100)  # ~1%
        sample = random.sample(retired, min(sample_size, len(retired)))

        unretired = 0
        for q in sample:
            if random.random() < 0.10:
                q["retired"] = False
                q["attempts"] = 0
                q["correct_count"] = 0
                unretired += 1

        if unretired:
            self.stats["unretired"] = self.stats.get("unretired", 0) + unretired
        return unretired

    def rerank_questions(self):
        """Re-rank by percentile into 10 tiers."""
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        to_rank = [(q.get("correct_count", q.get("correct", 0)) / q["attempts"], q) for q in rankable]
        to_rank.sort(key=lambda x: x[0], reverse=True)
        n = len(to_rank)
        for i, (rate, q) in enumerate(to_rank):
            tier = min(NUM_TIERS, int(i / n * NUM_TIERS) + 1) if n > 0 else 1
            q["difficulty_tier"] = tier

        self.stats["last_rerank"] = int(time.time())

    def summary(self) -> dict:
        active = self.active_questions()
        retired = [q for q in self.questions if q.get("retired", False)]
        tiers = {}
        sources = {}
        types = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            tiers[t] = tiers.get(t, 0) + 1
            s = q.get("source", "unknown")
            sources[s] = sources.get(s, 0) + 1
            qt = q.get("q_type", "unknown")
            types[qt] = types.get(qt, 0) + 1
        return {
            "total_questions": len(self.questions),
            "active": len(active),
            "retired": len(retired),
            "tiers": tiers,
            "sources": sources,
            "types": types,
            "total_attempts": self.stats.get("total_attempts", 0),
        }
