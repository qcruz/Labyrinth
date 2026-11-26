"""
Math Question Database — pre-generated arithmetic, word problems, and algebra.

Sources questions from TokenMath-style generators (single-step) and AdvancedMath
generators (multi-step, word problems, algebra, fractions, percentages).
Tracks its own attempt stats, difficulty tiers, and retirement independently.

Same system: fixed 10pp rate bands, 0% retirement, 10% untested slot,
sliding scale difficulty sampling.
"""

import hashlib
import json
import os
import random
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "data", "math_db.json")

RERANK_MIN_ATTEMPTS = 1
NUM_TIERS = 10


def _make_id(content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:12]
    return f"math_{h}"


# ---------------------------------------------------------------------------
# Question generators
# ---------------------------------------------------------------------------

def _gen_basic(count: int = 300) -> list[dict]:
    """Basic arithmetic: small numbers (≤10), addition/subtraction only."""
    questions = []
    seen = set()
    for _ in range(count * 3):
        if len(questions) >= count:
            break
        op_type = random.choice([0, 1])  # add, sub only
        a = random.randint(0, 10)
        b = random.randint(0, 10)

        if op_type == 0:
            answer = a + b
        else:
            answer = a - b

        op_sym = ["+", "-"][op_type]
        context = [str(a), op_sym, str(b), "=", "?"]
        key = f"basic_{a}{op_sym}{b}"
        if key in seen:
            continue
        seen.add(key)

        distractors = _make_distractors(answer, nearby={a, b})
        questions.append(_build_question(context, answer, distractors, "basic"))
    return questions


def _gen_single_step(count: int = 500) -> list[dict]:
    """Single-step arithmetic: a op b = ?"""
    questions = []
    seen = set()
    for _ in range(count * 3):
        if len(questions) >= count:
            break
        op_type = random.choice([0, 1, 2])  # add, sub, mul
        if op_type == 2:
            a = random.randint(0, 30)
            b = random.randint(0, 12)
        else:
            a = random.randint(0, 50)
            b = random.randint(0, 50)

        if op_type == 0:
            answer = a + b
        elif op_type == 1:
            answer = a - b
        else:
            answer = a * b

        op_sym = ["+", "-", "*"][op_type]
        context = [str(a), op_sym, str(b), "=", "?"]
        key = f"{a}{op_sym}{b}"
        if key in seen:
            continue
        seen.add(key)

        distractors = _make_distractors(answer, nearby={a, b})
        questions.append(_build_question(context, answer, distractors, "single_step"))
    return questions


def _gen_two_step(count: int = 200) -> list[dict]:
    """Two-step arithmetic: a op1 b op2 c = ?"""
    questions = []
    seen = set()
    for _ in range(count * 3):
        if len(questions) >= count:
            break
        a = random.randint(1, 20)
        b = random.randint(1, 15)
        c = random.randint(1, 10)
        op1 = random.choice(["+", "-", "*"])
        op2 = random.choice(["+", "-"])

        if op1 == "+":
            mid = a + b
        elif op1 == "-":
            mid = a - b
        else:
            mid = a * b

        answer = mid + c if op2 == "+" else mid - c

        context = [str(a), op1, str(b), op2, str(c), "=", "?"]
        key = f"{a}{op1}{b}{op2}{c}"
        if key in seen:
            continue
        seen.add(key)

        distractors = _make_distractors(answer, nearby={a, b, c})
        questions.append(_build_question(context, answer, distractors, "two_step"))
    return questions


def _gen_three_step(count: int = 150) -> list[dict]:
    """Three-step arithmetic: a op1 b op2 c op3 d = ?"""
    questions = []
    seen = set()
    for _ in range(count * 3):
        if len(questions) >= count:
            break
        a = random.randint(1, 20)
        b = random.randint(1, 15)
        c = random.randint(1, 10)
        d = random.randint(1, 10)
        ops = [random.choice(["+", "-", "*"]) for _ in range(3)]

        result = a
        for op, val in zip(ops, [b, c, d]):
            if op == "+":
                result += val
            elif op == "-":
                result -= val
            else:
                result *= val

        context = [str(a), ops[0], str(b), ops[1], str(c), ops[2], str(d), "=", "?"]
        key = f"{a}{ops[0]}{b}{ops[1]}{c}{ops[2]}{d}"
        if key in seen:
            continue
        seen.add(key)

        distractors = _make_distractors(result, nearby={a, b, c, d})
        questions.append(_build_question(context, result, distractors, "three_step"))
    return questions


def _gen_word_problems(count: int = 150) -> list[dict]:
    """Simple word problems."""
    names = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    items = ["apples", "books", "coins", "cards", "marbles"]
    questions = []

    for _ in range(count * 3):
        if len(questions) >= count:
            break
        name = random.choice(names)
        item = random.choice(items)
        ptype = random.choice(["give", "receive", "combine", "split"])

        if ptype == "give":
            start = random.randint(5, 25)
            give = random.randint(1, start - 1)
            answer = start - give
            context = [name, "has", str(start), item, "gives", str(give), "away",
                       "how", "many", item, "left", "?"]
        elif ptype == "receive":
            start = random.randint(3, 20)
            receive = random.randint(1, 15)
            answer = start + receive
            context = [name, "has", str(start), item, "gets", str(receive), "more",
                       "how", "many", item, "total", "?"]
        elif ptype == "combine":
            a = random.randint(3, 20)
            b = random.randint(3, 20)
            answer = a + b
            name2 = random.choice([n for n in names if n != name])
            context = [name, "has", str(a), item, name2, "has", str(b), item,
                       "how", "many", item, "together", "?"]
        else:  # split
            parts = random.choice([2, 3, 4, 5])
            total = parts * random.randint(2, 10)
            answer = total // parts
            context = [name, "splits", str(total), item, "into", str(parts),
                       "equal", "groups", "how", "many", "per", "group", "?"]

        distractors = _make_distractors(answer, nearby=set(), min_val=0)
        questions.append(_build_question(context, answer, distractors, "word_problem"))
    return questions


def _gen_algebra(count: int = 150) -> list[dict]:
    """Algebra: solve for x, percentages, fractions."""
    questions = []

    for _ in range(count * 3):
        if len(questions) >= count:
            break
        ptype = random.choice(["solve_x", "percentage", "fraction"])

        if ptype == "solve_x":
            x = random.randint(1, 25)
            b = random.randint(1, 15)
            op = random.choice(["+", "-", "*"])
            if op == "+":
                result = x + b
            elif op == "-":
                result = x - b
            else:
                result = x * b
            context = ["x", op, str(b), "=", str(result), "what", "is", "x", "?"]
            answer = x

        elif ptype == "percentage":
            whole = random.choice([10, 20, 25, 40, 50, 80, 100, 200])
            pct = random.choice([10, 20, 25, 30, 50, 75])
            answer = whole * pct // 100
            context = ["what", "is", str(pct), "percent", "of", str(whole), "?"]

        else:  # fraction
            num = random.randint(1, 5)
            den = random.choice([2, 3, 4, 5])
            whole = den * random.randint(2, 10)
            answer = whole * num // den
            context = [str(num), "/", str(den), "of", str(whole), "is", "what", "?"]

        distractors = _make_distractors(answer, nearby=set(), min_val=0)
        questions.append(_build_question(context, answer, distractors, ptype))
    return questions


def _gen_nl_arithmetic(count: int = 200) -> list[dict]:
    """Natural language phrased arithmetic: 'what is A plus B?'"""
    questions = []
    seen = set()
    op_words = {0: "plus", 1: "minus", 2: "times"}

    for _ in range(count * 3):
        if len(questions) >= count:
            break
        op_type = random.choice([0, 1, 2])
        if op_type == 2:
            a = random.randint(0, 40)
            b = random.randint(0, 12)
        else:
            a = random.randint(0, 60)
            b = random.randint(0, 60)

        if op_type == 0:
            answer = a + b
        elif op_type == 1:
            answer = a - b
        else:
            answer = a * b

        key = f"nl_{a}_{op_type}_{b}"
        if key in seen:
            continue
        seen.add(key)

        context = ["what", "is", str(a), op_words[op_type], str(b), "?"]
        distractors = _make_distractors(answer, nearby={a, b})
        questions.append(_build_question(context, answer, distractors, "nl_arithmetic"))
    return questions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_distractors(answer: int, nearby: set, min_val: int | None = None,
                      count: int = 4) -> list[int]:
    """Generate distractor answers far from operands."""
    nearby_extended = set()
    for n in nearby:
        nearby_extended |= {n - 1, n, n + 1}
    nearby_extended.add(answer)

    distractors = set()
    offsets = [-10, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 10]
    random.shuffle(offsets)
    for off in offsets:
        d = answer + off
        if d != answer and d not in nearby_extended:
            if min_val is not None and d < min_val:
                continue
            distractors.add(d)
        if len(distractors) >= count + 2:
            break
    # Fallback
    while len(distractors) < count:
        d = answer + random.randint(-15, 15)
        if d != answer:
            if min_val is None or d >= min_val:
                distractors.add(d)
    return list(distractors)[:count]


def _build_question(context: list[str], answer: int, distractors: list[int],
                    q_type: str) -> dict:
    """Build a question dict."""
    q_id = _make_id(" ".join(context) + "|" + str(answer))
    return {
        "id": q_id,
        "context_tokens": context,
        "correct": str(answer),
        "correct_int": answer,
        "distractors": [str(d) for d in distractors],
        "q_type": q_type,
        "difficulty_tier": 1,  # start easy, reranked after attempts
        "attempts": 0,
        "correct_count": 0,
        "last_used": None,
        "retired": False,
    }


def generate_all_questions(max_per_type: int = 200) -> list[dict]:
    """Generate a full bank of math questions across all types."""
    all_q = []
    all_q.extend(_gen_basic(max_per_type * 2))
    all_q.extend(_gen_single_step(max_per_type * 3))
    all_q.extend(_gen_two_step(max_per_type))
    all_q.extend(_gen_three_step(max_per_type // 2))
    all_q.extend(_gen_word_problems(max_per_type // 2))
    all_q.extend(_gen_algebra(max_per_type // 2))
    all_q.extend(_gen_nl_arithmetic(max_per_type))

    # Deduplicate by ID
    seen = set()
    unique = []
    for q in all_q:
        if q["id"] not in seen:
            seen.add(q["id"])
            unique.append(q)

    random.shuffle(unique)
    return unique


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

class MathDB:
    """Persistent question database for TokenMath D6+ (crossover with AdvancedMath)."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.questions: list[dict] = []
        self.stats = {"total_attempts": 0, "last_rerank": 0}
        self._loaded = False

    def load(self):
        """Load DB from disk, generating fresh if empty."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path) as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("version") == 1:
                    self.questions = data.get("questions", [])
                    self.stats = data.get("stats", self.stats)
            except (json.JSONDecodeError, IOError):
                pass
        self._loaded = True

        if not self.questions:
            self._generate_initial()

    def _generate_initial(self):
        """Generate initial question bank."""
        self.questions = generate_all_questions()
        self.save()

    def backfill(self):
        """Add newly generated questions that aren't already in the DB."""
        existing_ids = {q["id"] for q in self.questions}
        new_qs = generate_all_questions()
        added = 0
        for q in new_qs:
            if q["id"] not in existing_ids:
                self.questions.append(q)
                existing_ids.add(q["id"])
                added += 1
        if added:
            self.save()
        return added

    def save(self):
        self.rerank_questions()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {
            "version": 1,
            "questions": self.questions,
            "stats": self.stats,
        }
        with open(self.db_path, "w") as f:
            json.dump(data, f)

    def active_questions(self) -> list[dict]:
        return [q for q in self.questions if not q.get("retired", False)]

    def sample_question(self, difficulty: int = 1) -> dict | None:
        """Sample a question using tier-based difficulty.

        Sliding scale: picks sub_diff from 1..difficulty, then filters
        to questions with tier <= sub_diff. Higher difficulty widens the
        pool to include harder-ranked questions.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: pick an untested question
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # Tier-based filtering — floor rises past D10
        floor = max(1, difficulty - (NUM_TIERS - 1))
        ceiling = min(NUM_TIERS, difficulty)
        sub_diff = random.randint(floor, max(floor, ceiling))
        tier_pool = [q for q in pool if floor <= q.get("difficulty_tier", 1) <= sub_diff]
        if tier_pool:
            pool = tier_pool

        # Freshness weighting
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

    def record_attempt(self, question_id: str, correct: bool):
        for q in self.questions:
            if q.get("id") == question_id:
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    q["correct_count"] = q.get("correct_count", 0) + 1
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1
                break

    def rerank_questions(self):
        """Re-rank by percentile — sort by success rate, distribute into 10 tiers.

        Top 10% → Tier 1 (easiest), bottom 10% → Tier 10 (hardest).
        Retirement: 0% (broken) and 100% (mastered) — only if 1000+ active.
        Always retires 0% questions with >10 attempts regardless of pool size.
        """
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        can_retire = len(active) >= 1000

        to_rank = []
        for q in rankable:
            rate = q["correct_count"] / q["attempts"]
            # Always retire 0% questions with >10 attempts (truly broken)
            if rate == 0.0 and q["attempts"] > 10:
                q["retired"] = True
                q["retire_reason"] = "broken"
            elif can_retire and rate == 0.0:
                q["retired"] = True
                q["retire_reason"] = "broken"
            elif can_retire and rate == 1.0:
                q["retired"] = True
                q["retire_reason"] = "mastered"
            else:
                to_rank.append((rate, q))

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
        for q in active:
            t = q.get("difficulty_tier", 0)
            tiers[t] = tiers.get(t, 0) + 1
        types = {}
        for q in active:
            qt = q.get("q_type", "unknown")
            types[qt] = types.get(qt, 0) + 1
        return {
            "total_questions": len(self.questions),
            "active": len(active),
            "retired": len(retired),
            "tiers": tiers,
            "types": types,
            "total_attempts": self.stats.get("total_attempts", 0),
        }
