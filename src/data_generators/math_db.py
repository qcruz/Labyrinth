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


def _eval_simple(a: int, op: str, b: int) -> int | None:
    """Evaluate a op b. Returns None if invalid."""
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    elif op == "/":
        if b != 0 and a % b == 0:
            return a // b
    return None


def _find_missing(target: int, op: str, position: str, known: int) -> int | None:
    """Find missing operand: known op ? = target (position=right) or ? op known = target (position=left)."""
    if position == "right":
        if op == "+":
            return target - known
        elif op == "-":
            return known - target
        elif op == "*":
            if known != 0 and target % known == 0:
                return target // known
    elif position == "left":
        if op == "+":
            return target - known
        elif op == "-":
            return target + known
        elif op == "*":
            if known != 0 and target % known == 0:
                return target // known
    return None


def _gen_equivalence_proofs(count: int = 200) -> list[dict]:
    """Equivalence proof questions: a op1 b = ? op2 c (find ?)."""
    questions = []
    seen = set()
    ops = ["+", "-", "*"]

    for _ in range(count * 5):
        if len(questions) >= count:
            break

        op1 = random.choice(ops)
        a = random.randint(1, 30)
        b = random.randint(1, 30)
        if op1 == "-" and a < b:
            a, b = b, a
        if op1 == "*":
            a = random.randint(1, 15)
            b = random.randint(1, 12)

        target = _eval_simple(a, op1, b)
        if target is None or target < 0:
            continue

        op2 = random.choice(ops)
        c = random.randint(1, min(20, max(1, abs(target))))

        # Randomly place ? on left or right of op2
        if random.random() < 0.5:
            answer = _find_missing(target, op2, "right", c)
            if answer is not None and 0 <= answer <= 200:
                context = [str(a), op1, str(b), "=", str(c), op2, "?"]
                key = f"eq_{a}{op1}{b}={c}{op2}?"
        else:
            answer = _find_missing(target, op2, "left", c)
            if answer is not None and 0 <= answer <= 200:
                context = [str(a), op1, str(b), "=", "?", op2, str(c)]
                key = f"eq_{a}{op1}{b}=?{op2}{c}"
            else:
                continue

        if answer is None or answer < 0:
            continue
        if key in seen:
            continue
        seen.add(key)

        distractors = _make_distractors(answer, nearby={a, b, c}, min_val=0)
        questions.append(_build_question(context, answer, distractors, "equivalence"))
    return questions


def _gen_logic_puzzles(count: int = 200) -> list[dict]:
    """Logic puzzle questions: causal, conditional, ordering, syllogism, set elimination."""
    questions = []

    # --- Causal associations ---
    causal = [
        (["rain", "causes", "?"], "wet", ["dry", "hot", "bright", "hard"]),
        (["sun", "causes", "?"], "warm", ["cold", "wet", "dark", "heavy"]),
        (["cloud", "causes", "?"], "rain", ["sun", "dry", "hot", "clear"]),
        (["snow", "causes", "?"], "cold", ["hot", "wet", "bright", "dry"]),
        (["storm", "causes", "?"], "wind", ["calm", "dry", "warm", "light"]),
        (["frost", "causes", "?"], "cold", ["hot", "warm", "dry", "soft"]),
        (["fire", "causes", "?"], "hot", ["cold", "wet", "dark", "soft"]),
        (["freeze", "causes", "?"], "ice", ["fire", "warm", "liquid", "soft"]),
        (["heat", "causes", "?"], "hot", ["cold", "frozen", "dark", "wet"]),
        (["boil", "causes", "?"], "steam", ["ice", "cold", "frozen", "solid"]),
        (["light", "causes", "?"], "grow", ["shrink", "dark", "cold", "fall"]),
        (["seed", "causes", "?"], "plant", ["rock", "metal", "fire", "ice"]),
        (["water", "causes", "?"], "grow", ["shrink", "burn", "freeze", "break"]),
        (["study", "causes", "?"], "learn", ["forget", "sleep", "break", "fall"]),
        (["sleep", "causes", "?"], "rest", ["work", "run", "burn", "fight"]),
        (["exercise", "causes", "?"], "strong", ["weak", "tired", "cold", "dark"]),
        (["eat", "causes", "?"], "energy", ["sleep", "cold", "dark", "empty"]),
        (["practice", "causes", "?"], "improve", ["forget", "break", "fall", "lose"]),
        (["push", "causes", "?"], "move", ["stop", "freeze", "break", "fall"]),
        (["drop", "causes", "?"], "fall", ["rise", "stop", "grow", "freeze"]),
    ]

    # --- If-then conditionals ---
    conditionals = [
        (["if", "rain", "then", "?"], "wet", ["dry", "hot", "bright", "hard"]),
        (["if", "sun", "then", "?"], "warm", ["cold", "wet", "dark", "heavy"]),
        (["if", "cloud", "then", "?"], "rain", ["sun", "dry", "hot", "clear"]),
        (["if", "fire", "then", "?"], "hot", ["cold", "wet", "dark", "soft"]),
        (["if", "freeze", "then", "?"], "cold", ["hot", "warm", "bright", "soft"]),
        (["if", "snow", "then", "?"], "cold", ["hot", "dry", "bright", "soft"]),
        (["if", "light", "then", "?"], "grow", ["shrink", "dark", "cold", "fall"]),
        (["if", "study", "then", "?"], "learn", ["forget", "sleep", "break", "fall"]),
        (["if", "sleep", "then", "?"], "rest", ["work", "run", "burn", "fight"]),
        (["if", "push", "then", "?"], "move", ["stop", "freeze", "break", "shrink"]),
        (["if", "drop", "then", "?"], "fall", ["rise", "stop", "grow", "freeze"]),
        (["if", "heat", "then", "?"], "hot", ["cold", "frozen", "dark", "wet"]),
        (["if", "exercise", "then", "?"], "strong", ["weak", "cold", "dark", "empty"]),
        (["if", "eat", "then", "?"], "energy", ["sleep", "cold", "dark", "empty"]),
        (["if", "practice", "then", "?"], "improve", ["forget", "break", "fall", "lose"]),
    ]

    # --- Two-step causal chains ---
    chains = [
        (["cloud", "causes", "rain", "rain", "causes", "?"], "wet",
         ["dry", "hot", "bright", "clear"]),
        (["seed", "causes", "plant", "plant", "causes", "?"], "grow",
         ["shrink", "burn", "freeze", "break"]),
        (["study", "causes", "learn", "learn", "causes", "?"], "know",
         ["forget", "sleep", "break", "fall"]),
        (["fire", "causes", "hot", "hot", "causes", "?"], "burn",
         ["freeze", "cold", "wet", "dark"]),
        (["storm", "causes", "rain", "rain", "causes", "?"], "wet",
         ["dry", "hot", "bright", "calm"]),
        (["cold", "causes", "freeze", "freeze", "causes", "?"], "ice",
         ["fire", "warm", "liquid", "steam"]),
        (["sun", "causes", "light", "light", "causes", "?"], "grow",
         ["shrink", "dark", "cold", "fall"]),
        (["eat", "causes", "energy", "energy", "causes", "?"], "strong",
         ["weak", "tired", "cold", "empty"]),
        (["practice", "causes", "improve", "improve", "causes", "?"], "strong",
         ["weak", "cold", "dark", "empty"]),
    ]

    # --- Conditionals with premises ---
    full_conditionals = [
        (["if", "it", "rains", "then", "ground", "is", "wet",
          "it", "is", "raining", "ground", "is", "?"], "wet",
         ["dry", "hot", "cold", "frozen"]),
        (["if", "temperature", "below", "zero", "then", "water", "freezes",
          "temperature", "is", "below", "zero", "water", "?"], "freezes",
         ["boils", "evaporates", "melts", "flows"]),
        (["if", "sun", "sets", "then", "sky", "is", "dark",
          "sun", "has", "set", "sky", "is", "?"], "dark",
         ["bright", "blue", "clear", "warm"]),
        (["if", "plant", "gets", "light", "then", "plant", "grows",
          "plant", "gets", "light", "plant", "?"], "grows",
         ["dies", "shrinks", "stops", "sleeps"]),
        (["if", "student", "studies", "then", "student", "passes",
          "student", "studies", "student", "?"], "passes",
         ["fails", "quits", "sleeps", "forgets"]),
    ]

    # --- Ordering ---
    names = ["Alice", "Bob", "Carol", "Dave", "Eve",
             "Frank", "Grace", "Hank", "Iris", "Jack"]
    properties = ["taller", "faster", "older", "heavier", "smarter"]
    for prop in properties:
        chain = random.sample(names, 4)
        # Who is most?
        ctx = [chain[0], "is", prop, "than", chain[1],
               chain[1], "is", prop, "than", chain[2],
               "who", "is", "most", prop, "?"]
        dist = [n for n in chain[1:]] + random.sample(
            [n for n in names if n not in chain], 1)
        questions.append(_build_question_str(ctx, chain[0], dist, "logic_ordering"))
        # Who is least?
        ctx2 = [chain[0], "is", prop, "than", chain[1],
                chain[1], "is", prop, "than", chain[2],
                "who", "is", "least", prop, "?"]
        dist2 = [n for n in chain[:2]] + random.sample(
            [n for n in names if n not in chain], 2)
        questions.append(_build_question_str(ctx2, chain[2], dist2, "logic_ordering"))

    # --- Syllogisms ---
    categories = {
        "mortal": ["Socrates", "Plato", "Aristotle", "Caesar", "Cleopatra"],
        "flying": ["eagle", "sparrow", "robin", "hawk", "falcon"],
        "aquatic": ["salmon", "trout", "tuna", "cod", "bass"],
        "metallic": ["iron", "copper", "gold", "silver", "tin"],
        "wooden": ["oak", "pine", "maple", "birch", "cedar"],
    }
    for category, members in categories.items():
        for member in members:
            ctx = ["all", members[0], "are", category,
                   member, "is", "a", members[0].lower(),
                   "therefore", member, "is", "?"]
            dist = [c for c in categories.keys() if c != category]
            questions.append(_build_question_str(ctx, category, dist, "logic_syllogism"))

    # --- Set elimination ---
    colors = ["red", "blue", "green", "yellow", "purple",
              "orange", "pink", "black", "white", "brown"]
    for _ in range(20):
        subset = random.sample(colors, 5)
        target = random.choice(subset)
        eliminated = [x for x in subset if x != target]
        random.shuffle(eliminated)
        ctx = ["answer", "is", "one", "of"] + subset
        for e in eliminated:
            ctx.extend(["not", e])
        ctx.extend(["answer", "is", "?"])
        questions.append(_build_question_str(ctx, target, eliminated, "logic_set"))

    # Build from templates
    for ctx, correct, dist in causal:
        questions.append(_build_question_str(ctx, correct, dist, "logic_causal"))
    for ctx, correct, dist in conditionals:
        questions.append(_build_question_str(ctx, correct, dist, "logic_conditional"))
    for ctx, correct, dist in chains:
        questions.append(_build_question_str(ctx, correct, dist, "logic_chain"))
    for ctx, correct, dist in full_conditionals:
        questions.append(_build_question_str(ctx, correct, dist, "logic_conditional"))

    random.shuffle(questions)
    return questions[:count]


def _gen_identity_equations(count: int = 150) -> list[dict]:
    """Mathematical identity and property equations.

    Covers: arithmetic identities, algebraic identities, exponent rules,
    logarithm properties, trigonometric identities, and mathematical constants.
    """
    questions = []

    # --- Arithmetic identities ---
    # Commutative: a + b = b + a
    for _ in range(15):
        a, b = random.randint(1, 30), random.randint(1, 30)
        ctx = [str(a), "+", str(b), "=", str(b), "+", "?"]
        questions.append(_build_question(ctx, a, _make_distractors(a, {b}), "identity"))
    # Commutative multiplication
    for _ in range(10):
        a, b = random.randint(2, 15), random.randint(2, 12)
        ctx = [str(a), "*", str(b), "=", str(b), "*", "?"]
        questions.append(_build_question(ctx, a, _make_distractors(a, {b}), "identity"))
    # Additive identity
    for a in range(0, 25):
        ctx = [str(a), "+", "0", "=", "?"]
        questions.append(_build_question(ctx, a, _make_distractors(a, {0}), "identity"))
    # Multiplicative identity
    for a in range(1, 25):
        ctx = [str(a), "*", "1", "=", "?"]
        questions.append(_build_question(ctx, a, _make_distractors(a, {1}), "identity"))
    # Zero property
    for a in range(1, 20):
        ctx = [str(a), "*", "0", "=", "?"]
        questions.append(_build_question(ctx, 0, _make_distractors(0, {a}, min_val=0), "identity"))
    # Distributive: a*(b+c) = a*b + a*c
    for _ in range(15):
        a = random.randint(2, 10)
        b = random.randint(1, 10)
        c = random.randint(1, 10)
        result = a * b + a * c
        ctx = [str(a), "*", "(", str(b), "+", str(c), ")", "=", "?"]
        questions.append(_build_question(ctx, result, _make_distractors(result, {a, b, c}), "identity"))

    # --- Exponent rules ---
    # a^0 = 1
    for a in [2, 3, 4, 5, 7, 10, 12, 15]:
        ctx = [str(a), "^", "0", "=", "?"]
        questions.append(_build_question(ctx, 1, _make_distractors(1, {a}, min_val=0), "exponent"))
    # a^1 = a
    for a in [2, 3, 5, 7, 10, 11, 13]:
        ctx = [str(a), "^", "1", "=", "?"]
        questions.append(_build_question(ctx, a, _make_distractors(a, set()), "exponent"))
    # Perfect squares
    for a in range(2, 16):
        ctx = [str(a), "^", "2", "=", "?"]
        questions.append(_build_question(ctx, a * a, _make_distractors(a * a, {a}), "exponent"))
    # Perfect cubes
    for a in range(2, 8):
        ctx = [str(a), "^", "3", "=", "?"]
        questions.append(_build_question(ctx, a ** 3, _make_distractors(a ** 3, {a}), "exponent"))
    # Square roots (reverse)
    for a in range(2, 16):
        ctx = ["sqrt", str(a * a), "=", "?"]
        questions.append(_build_question(ctx, a, _make_distractors(a, {a * a}), "exponent"))

    random.shuffle(questions)
    return questions[:count]


def _gen_physics_equations(count: int = 200) -> list[dict]:
    """Physics formula questions across difficulty levels.

    Simple: d = s*t, F = m*a, V = I*R
    Medium: KE = 0.5*m*v^2, gravitational PE, momentum
    Advanced: wave speed, ideal gas, Coulomb's law (conceptual)
    """
    questions = []

    # --- Kinematics: d = s * t ---
    for _ in range(20):
        s = random.randint(2, 20)
        t = random.randint(1, 10)
        d = s * t
        ctx = ["speed", str(s), "time", str(t), "distance", "=", "?"]
        questions.append(_build_question(ctx, d, _make_distractors(d, {s, t}), "physics_kinematics"))

    # Solve for speed: s = d / t
    for _ in range(15):
        s = random.randint(2, 15)
        t = random.randint(1, 8)
        d = s * t
        ctx = ["distance", str(d), "time", str(t), "speed", "=", "?"]
        questions.append(_build_question(ctx, s, _make_distractors(s, {d, t}), "physics_kinematics"))

    # Solve for time: t = d / s
    for _ in range(15):
        s = random.randint(2, 15)
        t = random.randint(1, 8)
        d = s * t
        ctx = ["distance", str(d), "speed", str(s), "time", "=", "?"]
        questions.append(_build_question(ctx, t, _make_distractors(t, {d, s}), "physics_kinematics"))

    # --- Newton's 2nd law: F = m * a ---
    for _ in range(20):
        m = random.randint(1, 20)
        a = random.randint(1, 10)
        f = m * a
        ctx = ["mass", str(m), "acceleration", str(a), "force", "=", "?"]
        questions.append(_build_question(ctx, f, _make_distractors(f, {m, a}), "physics_newton"))

    # Solve for mass
    for _ in range(10):
        m = random.randint(2, 15)
        a = random.randint(2, 10)
        f = m * a
        ctx = ["force", str(f), "acceleration", str(a), "mass", "=", "?"]
        questions.append(_build_question(ctx, m, _make_distractors(m, {f, a}), "physics_newton"))

    # --- Ohm's law: V = I * R ---
    for _ in range(20):
        i = random.randint(1, 15)
        r = random.randint(1, 20)
        v = i * r
        ctx = ["current", str(i), "resistance", str(r), "voltage", "=", "?"]
        questions.append(_build_question(ctx, v, _make_distractors(v, {i, r}), "physics_ohm"))

    # Solve for resistance
    for _ in range(10):
        i = random.randint(1, 10)
        r = random.randint(2, 15)
        v = i * r
        ctx = ["voltage", str(v), "current", str(i), "resistance", "=", "?"]
        questions.append(_build_question(ctx, r, _make_distractors(r, {v, i}), "physics_ohm"))

    # --- Momentum: p = m * v ---
    for _ in range(15):
        m = random.randint(1, 20)
        v = random.randint(1, 15)
        p = m * v
        ctx = ["mass", str(m), "velocity", str(v), "momentum", "=", "?"]
        questions.append(_build_question(ctx, p, _make_distractors(p, {m, v}), "physics_momentum"))

    # --- Work: W = F * d ---
    for _ in range(15):
        f = random.randint(2, 20)
        d = random.randint(1, 10)
        w = f * d
        ctx = ["force", str(f), "distance", str(d), "work", "=", "?"]
        questions.append(_build_question(ctx, w, _make_distractors(w, {f, d}), "physics_work"))

    # --- Power: P = W / t ---
    for _ in range(15):
        p = random.randint(2, 20)
        t = random.randint(1, 8)
        w = p * t
        ctx = ["work", str(w), "time", str(t), "power", "=", "?"]
        questions.append(_build_question(ctx, p, _make_distractors(p, {w, t}), "physics_power"))

    # --- Density: D = m / V ---
    for _ in range(15):
        d = random.randint(1, 10)
        v = random.randint(1, 10)
        m = d * v
        ctx = ["mass", str(m), "volume", str(v), "density", "=", "?"]
        questions.append(_build_question(ctx, d, _make_distractors(d, {m, v}), "physics_density"))

    # --- Pressure: P = F / A ---
    for _ in range(10):
        p = random.randint(2, 15)
        a = random.randint(1, 8)
        f = p * a
        ctx = ["force", str(f), "area", str(a), "pressure", "=", "?"]
        questions.append(_build_question(ctx, p, _make_distractors(p, {f, a}), "physics_pressure"))

    # --- Kinetic energy: KE = m*v^2/2 (use even products) ---
    for _ in range(15):
        m = random.choice([2, 4, 6, 8, 10])
        v = random.randint(1, 8)
        ke = m * v * v // 2
        ctx = ["mass", str(m), "velocity", str(v), "kinetic", "energy", "=", "?"]
        questions.append(_build_question(ctx, ke, _make_distractors(ke, {m, v}), "physics_energy"))

    # --- Gravitational PE: PE = m*g*h (g=10) ---
    for _ in range(15):
        m = random.randint(1, 10)
        h = random.randint(1, 10)
        pe = m * 10 * h
        ctx = ["mass", str(m), "height", str(h), "gravity", "10",
               "potential", "energy", "=", "?"]
        questions.append(_build_question(ctx, pe, _make_distractors(pe, {m, h}), "physics_energy"))

    # --- Wave speed: v = f * λ ---
    for _ in range(10):
        f = random.randint(2, 20)
        lam = random.randint(1, 10)
        v = f * lam
        ctx = ["frequency", str(f), "wavelength", str(lam), "wave", "speed", "=", "?"]
        questions.append(_build_question(ctx, v, _make_distractors(v, {f, lam}), "physics_wave"))

    random.shuffle(questions)
    return questions[:count]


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
    """Build a question dict with numeric answer."""
    q_id = _make_id(" ".join(context) + "|" + str(answer))
    return {
        "id": q_id,
        "context_tokens": context,
        "correct": str(answer),
        "correct_int": answer,
        "distractors": [str(d) for d in distractors],
        "q_type": q_type,
        "difficulty_tier": 1,
        "attempts": 0,
        "correct_count": 0,
        "last_used": None,
        "retired": False,
    }


def _build_question_str(context: list[str], answer: str, distractors: list[str],
                        q_type: str) -> dict:
    """Build a question dict with string answer."""
    q_id = _make_id(" ".join(context) + "|" + answer)
    return {
        "id": q_id,
        "context_tokens": context,
        "correct": answer,
        "correct_int": None,
        "distractors": list(distractors[:4]),
        "q_type": q_type,
        "difficulty_tier": 1,
        "attempts": 0,
        "correct_count": 0,
        "last_used": None,
        "retired": False,
    }


def generate_all_questions(max_per_type: int = 200) -> list[dict]:
    """Generate a full bank of math, logic, physics, and equivalence questions."""
    all_q = []
    all_q.extend(_gen_basic(max_per_type * 2))
    all_q.extend(_gen_single_step(max_per_type * 3))
    all_q.extend(_gen_two_step(max_per_type))
    all_q.extend(_gen_three_step(max_per_type // 2))
    all_q.extend(_gen_word_problems(max_per_type // 2))
    all_q.extend(_gen_algebra(max_per_type // 2))
    all_q.extend(_gen_nl_arithmetic(max_per_type))
    all_q.extend(_gen_equivalence_proofs(max_per_type))
    all_q.extend(_gen_logic_puzzles(max_per_type))
    all_q.extend(_gen_identity_equations(max_per_type))
    all_q.extend(_gen_physics_equations(max_per_type))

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
        """Sample a question using tier-weighted difficulty.

        D1-D10: Pick a tier uniformly from 1..D, then sample from that tier.
          D1 = 100% tier 1. D5 = 20% each tier 1-5. D10 = 10% each tier 1-10.

        D11+: All 10 tiers remain drawable, but probability shifts toward
        harder tiers. Weight for tier t = 1 + (D-10) * (t-1) / 9.
          D11: tier 1 weight=1.0, tier 10 weight=2.0 (mild skew)
          D20: tier 1 weight=1.0, tier 10 weight=11.0 (strong skew)
          D30: tier 1 weight=1.0, tier 10 weight=21.0 (very strong skew)
        Every tier always has weight >= 1.0, so all tiers stay reachable.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: pick an untested question
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # 15% chance: random from full pool (prevents tier lock-in)
        if random.random() < 0.15:
            target_tier = random.randint(1, NUM_TIERS)
        # Pick target tier
        elif difficulty <= NUM_TIERS:
            # D1-D10: uniform across tiers 1..D
            target_tier = random.randint(1, difficulty)
        else:
            # D11+: weighted across all 10 tiers, skewing harder
            excess = difficulty - NUM_TIERS
            weights = [1.0 + excess * (t - 1) / (NUM_TIERS - 1)
                       for t in range(1, NUM_TIERS + 1)]
            total_w = sum(weights)
            r = random.random() * total_w
            cumul = 0.0
            target_tier = NUM_TIERS
            for t, w in enumerate(weights, 1):
                cumul += w
                if cumul >= r:
                    target_tier = t
                    break

        tier_pool = [q for q in pool if q.get("difficulty_tier", 1) == target_tier]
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
        No retirement — all questions stay in the pool and get re-tiered.
        """
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        to_rank = [(q["correct_count"] / q["attempts"], q) for q in rankable]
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
