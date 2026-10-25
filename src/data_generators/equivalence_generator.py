"""
Equivalence Chain Generator

Generates verified equivalence chains of the form A = B = C where each term
is a different mathematical expression evaluating to the same value.

Architecture designed to expand into:
- Algebraic identities: (a+b)^2 = a^2 + 2ab + b^2
- Constants: pi, e, sqrt(2), golden ratio
- Complex numbers: i^2 = -1, (a+bi)(c+di)
- Properties: commutative, associative, distributive, identity, inverse

Expression types are modular — each returns (tokens, value) and is verified
before inclusion in a chain. New types are added by registering generators.

Usage:
    from src.data_generators.equivalence_generator import generate_equivalence_chains
    chains = generate_equivalence_chains(count=1000, difficulty=2)
    wm.pre_teach(chains)
"""

import math
import random
from fractions import Fraction
from typing import Callable


# ── Expression Generators ──
# Each returns (token_list, value) or None if it can't produce a valid expr.
# value is a Fraction for exact arithmetic (avoids float rounding issues).

ExprGenerator = Callable[[Fraction, int], tuple[list[str], Fraction] | None]


def _literal(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """Just the number itself."""
    if target.denominator == 1 and 0 <= target.numerator <= max_val * 3:
        return [str(target.numerator)], target
    return None


def _addition(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a + b = target"""
    t = int(target)
    if target.denominator != 1 or t < 0:
        return None
    a = random.randint(0, min(t, max_val))
    b = t - a
    if b > max_val * 3:
        return None
    return [str(a), "+", str(b)], Fraction(t)


def _subtraction(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a - b = target"""
    t = int(target)
    if target.denominator != 1:
        return None
    b = random.randint(0, max_val)
    a = t + b
    if a > max_val * 3 or a < 0:
        return None
    return [str(a), "-", str(b)], Fraction(t)


def _multiplication(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a * b = target"""
    t = int(target)
    if target.denominator != 1 or t < 0:
        return None
    # Find factor pairs
    factors = []
    for a in range(1, min(max_val, t) + 1):
        if t % a == 0:
            b = t // a
            if b <= max_val * 2:
                factors.append((a, b))
    if not factors:
        return None
    a, b = random.choice(factors)
    return [str(a), "*", str(b)], Fraction(t)


def _division(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a / b = target (exact division only)"""
    t = int(target)
    if target.denominator != 1 or t < 0:
        return None
    b = random.randint(1, max(1, min(max_val, 12)))
    a = t * b
    if a > max_val * 5:
        return None
    return [str(a), "/", str(b)], Fraction(t)


def _power(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a ^ b = target (small bases and exponents)"""
    t = int(target)
    if target.denominator != 1 or t < 1:
        return None
    # Check small powers
    for exp in [2, 3]:
        root = round(t ** (1 / exp))
        if root ** exp == t and 2 <= root <= min(max_val, 20):
            return [str(root), "^", str(exp)], Fraction(t)
    return None


def _double(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """2 * a = target (doubling identity)"""
    t = int(target)
    if target.denominator != 1 or t % 2 != 0 or t < 0:
        return None
    half = t // 2
    if half > max_val * 2:
        return None
    return [str(half), "+", str(half)], Fraction(t)


def _identity_add(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a + 0 = target (additive identity)"""
    t = int(target)
    if target.denominator != 1 or t < 0 or t > max_val * 3:
        return None
    return [str(t), "+", "0"], Fraction(t)


def _identity_mul(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a * 1 = target (multiplicative identity)"""
    t = int(target)
    if target.denominator != 1 or t < 0 or t > max_val * 3:
        return None
    return [str(t), "*", "1"], Fraction(t)


# ── Algebraic Identity Generators ──
# These produce equivalence chains for known algebraic identities,
# instantiated with concrete values.

def _square_expansion(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """(a+b)^2 expressed as a^2 + 2ab + b^2"""
    t = int(target)
    if target.denominator != 1 or t < 4:
        return None
    # Find a+b such that (a+b)^2 = t
    root = round(math.sqrt(t))
    if root * root != t or root < 2:
        return None
    # Pick a split a + b = root
    a = random.randint(1, root - 1)
    b = root - a
    result = a * a + 2 * a * b + b * b
    if result != t:
        return None
    return [str(a * a), "+", str(2 * a * b), "+", str(b * b)], Fraction(t)


def _difference_of_squares(target: Fraction, max_val: int) -> tuple[list[str], Fraction] | None:
    """a^2 - b^2 = (a+b)(a-b) — generates the factored form"""
    t = int(target)
    if target.denominator != 1 or t < 1:
        return None
    # Find a, b where a^2 - b^2 = t, i.e., (a+b)(a-b) = t
    # t = p * q where p = a+b, q = a-b, both same parity
    for q in range(1, min(max_val, int(math.sqrt(t)) + 1)):
        if t % q == 0:
            p = t // q
            if (p + q) % 2 == 0 and p > q:
                a = (p + q) // 2
                b = (p - q) // 2
                if a <= max_val and b <= max_val and a > b:
                    tokens = [str(a * a), "-", str(b * b)]
                    return tokens, Fraction(t)
    return None


# ── Constant Generators ──
# Introduce mathematical constants as tokens. These create associations
# between the constant symbol and its properties/values.

def generate_constant_sequences() -> list[list[str]]:
    """Generate teaching sequences for mathematical constants."""
    seqs = []

    # Pi relationships
    seqs.append(["pi", "=", "3.14159"])
    seqs.append(["2", "*", "pi", "=", "6.28318"])
    seqs.append(["pi", "/", "2", "=", "1.5708"])
    seqs.append(["circumference", "=", "2", "*", "pi", "*", "radius"])
    seqs.append(["area_circle", "=", "pi", "*", "radius", "^", "2"])
    seqs.append(["pi", "is", "irrational"])
    seqs.append(["pi", "is", "transcendental"])

    # Euler's number
    seqs.append(["e", "=", "2.71828"])
    seqs.append(["e", "^", "1", "=", "2.71828"])
    seqs.append(["ln", "e", "=", "1"])
    seqs.append(["e", "is", "irrational"])
    seqs.append(["e", "is", "transcendental"])

    # Square root of 2
    seqs.append(["sqrt2", "=", "1.41421"])
    seqs.append(["sqrt2", "^", "2", "=", "2"])
    seqs.append(["sqrt2", "is", "irrational"])
    seqs.append(["sqrt2", "is", "algebraic"])

    # Golden ratio
    seqs.append(["phi", "=", "1.61803"])
    seqs.append(["phi", "^", "2", "=", "phi", "+", "1"])
    seqs.append(["1", "/", "phi", "=", "phi", "-", "1"])

    # Imaginary unit (foundation for complex numbers)
    seqs.append(["i", "^", "2", "=", "-1"])
    seqs.append(["i", "^", "4", "=", "1"])
    seqs.append(["i", "*", "i", "=", "-1"])

    return seqs


def generate_complex_sequences(count: int = 100,
                                max_val: int = 10) -> list[list[str]]:
    """Generate teaching sequences for complex number arithmetic."""
    seqs = []

    for _ in range(count):
        a, b = random.randint(-max_val, max_val), random.randint(1, max_val)
        c, d = random.randint(-max_val, max_val), random.randint(1, max_val)

        # Addition: (a+bi) + (c+di) = (a+c) + (b+d)i
        seqs.append([f"{a}+{b}i", "+", f"{c}+{d}i", "=", f"{a+c}+{b+d}i"])

        # Multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
        real = a * c - b * d
        imag = a * d + b * c
        sign = "+" if imag >= 0 else ""
        seqs.append([f"{a}+{b}i", "*", f"{c}+{d}i", "=", f"{real}{sign}{imag}i"])

        # Magnitude: |a+bi| = sqrt(a^2 + b^2)
        mag_sq = a * a + b * b
        seqs.append(["|", f"{a}+{b}i", "|", "^", "2", "=", str(mag_sq)])

    return seqs


# ── Property Sequences ──
# Teach abstract mathematical properties with concrete examples.

def generate_property_sequences(max_val: int = 20,
                                 count: int = 200) -> list[list[str]]:
    """Generate sequences demonstrating mathematical properties."""
    seqs = []

    for _ in range(count):
        a = random.randint(0, max_val)
        b = random.randint(0, max_val)
        c = random.randint(1, max(1, max_val // 2))

        # Commutative: a + b = b + a
        seqs.append([str(a), "+", str(b), "=", str(b), "+", str(a)])
        seqs.append([str(a), "*", str(b), "=", str(b), "*", str(a)])

        # Associative: (a + b) + c = a + (b + c)
        seqs.append([str(a + b), "+", str(c), "=", str(a), "+", str(b + c)])

        # Distributive: a * (b + c) = a*b + a*c
        seqs.append([str(a), "*", str(b + c), "=",
                     str(a * b), "+", str(a * c)])

        # Zero property
        seqs.append([str(a), "*", "0", "=", "0"])

        # Even/odd
        if a % 2 == 0:
            seqs.append([str(a), "is", "even"])
        else:
            seqs.append([str(a), "is", "odd"])

        # Divisibility
        if a > 0 and b > 0 and a % b == 0:
            seqs.append([str(a), "divisible_by", str(b)])

    return seqs


# ── Chain Builder ──

# Registry of arithmetic expression generators by difficulty
EXPR_GENERATORS: dict[int, list[ExprGenerator]] = {
    1: [_literal, _addition, _subtraction, _double,
        _identity_add, _identity_mul],
    2: [_literal, _addition, _subtraction, _multiplication, _division,
        _double, _identity_add, _identity_mul],
    3: [_literal, _addition, _subtraction, _multiplication, _division,
        _power, _double, _square_expansion, _difference_of_squares,
        _identity_add, _identity_mul],
}


def _generate_one_chain(target: int, chain_length: int, difficulty: int,
                         max_val: int) -> list[str] | None:
    """
    Generate a single equivalence chain for the given target value.

    Returns tokenized chain like ["7", "+", "3", "=", "2", "*", "5", "=", "10"]
    or None if we can't build a chain of the requested length.
    """
    generators = EXPR_GENERATORS.get(difficulty, EXPR_GENERATORS[2])
    target_frac = Fraction(target)
    expressions: list[list[str]] = []
    seen_signatures: set[str] = set()

    # Weight identity generators lower to avoid trivial chains
    weights = []
    for g in generators:
        if g in (_identity_add, _identity_mul, _literal):
            weights.append(0.2)
        else:
            weights.append(1.0)

    attempts = 0
    while len(expressions) < chain_length and attempts < chain_length * 20:
        attempts += 1
        gen = random.choices(generators, weights=weights, k=1)[0]
        result = gen(target_frac, max_val)
        if result is None:
            continue
        tokens, value = result
        if value != target_frac:
            continue
        sig = " ".join(tokens)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        expressions.append(tokens)

    if len(expressions) < 2:
        return None

    # Build chain: expr1 = expr2 = expr3
    chain: list[str] = []
    for i, expr in enumerate(expressions):
        if i > 0:
            chain.append("=")
        chain.extend(expr)

    return chain


def generate_equivalence_chains(
    count: int = 500,
    difficulty: int = 2,
    max_val: int = 30,
    min_chain_length: int = 2,
    max_chain_length: int = 4,
) -> list[list[str]]:
    """
    Generate verified equivalence chains.

    Args:
        count: Number of chains to generate
        difficulty: 1=add/sub, 2=+mul/div, 3=+powers/algebraic
        max_val: Maximum operand value
        min_chain_length: Minimum expressions per chain
        max_chain_length: Maximum expressions per chain

    Returns:
        List of token sequences ready for wm.pre_teach()
    """
    chains: list[list[str]] = []
    targets_used: set[int] = set()

    attempts = 0
    while len(chains) < count and attempts < count * 5:
        attempts += 1
        target = random.randint(0, max_val * 2)
        chain_len = random.randint(min_chain_length, max_chain_length)

        chain = _generate_one_chain(target, chain_len, difficulty, max_val)
        if chain is not None:
            chains.append(chain)
            targets_used.add(target)

    return chains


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


def generate_proof_sequences(
    count: int = 1000,
    max_val: int = 30,
    ops: list[str] | None = None,
) -> list[list[str]]:
    """
    Generate completed proof-format sequences for WM pre-teaching.

    These match the EquivalenceProofEnv problem format with the answer
    filled in, so the WM can triangulate from context to answer.

    Formats:
        a op1 b = answer op2 c      (answer filled in)
        a op1 b = c op2 answer      (answer filled in)

    The WM needs to see these completed forms to build co-occurrence
    paths from the context tokens to the answer token.
    """
    if ops is None:
        ops = ["+", "-", "*"]

    seqs: list[list[str]] = []
    attempts = 0

    while len(seqs) < count and attempts < count * 5:
        attempts += 1

        # Generate left side: a op1 b
        op1 = random.choice(ops)
        a = random.randint(1, max_val)
        b = random.randint(1, max_val)
        if op1 == "-" and a < b:
            a, b = b, a

        target = _eval_simple(a, op1, b)
        if target is None or target < 1:
            continue

        # Generate right side: answer op2 c  or  c op2 answer
        op2 = random.choice(ops)
        c = random.randint(1, min(max_val, 12))

        # Randomly choose blank position
        if random.random() < 0.5:
            # c op2 answer = target → find answer
            answer = _find_missing(target, op2, "right", c)
            if answer is not None and 0 <= answer <= max_val * 3:
                # Full sequence with answer filled in
                seqs.append([str(a), op1, str(b), "=", str(c), op2, str(answer)])
        else:
            # answer op2 c = target → find answer
            answer = _find_missing(target, op2, "left", c)
            if answer is not None and 0 <= answer <= max_val * 3:
                seqs.append([str(a), op1, str(b), "=", str(answer), op2, str(c)])

    return seqs


def _find_missing(target: int, op: str, position: str, known: int) -> int | None:
    """Find the missing operand. position='right': known op ? = target."""
    if position == "right":
        if op == "+":
            return target - known
        elif op == "-":
            return known - target
        elif op == "*":
            if known != 0 and target % known == 0:
                return target // known
            return None
        elif op == "/":
            return known * target if target != 0 else None
    elif position == "left":
        if op == "+":
            return target - known
        elif op == "-":
            return target + known
        elif op == "*":
            if known != 0 and target % known == 0:
                return target // known
            return None
        elif op == "/":
            return target * known
    return None


def generate_true_false_sequences(
    count: int = 500,
    max_val: int = 20,
    ops: list[str] | None = None,
) -> list[list[str]]:
    """
    Generate true/false evaluation sequences for WM pre-teaching.

    Teaches the WM co-occurrence patterns between equations and their
    truth values. The AN should learn to read these signals to discriminate
    true from false equations.

    Formats:
        a op b = c TRUE           (correct equation)
        a op b = c FALSE          (incorrect equation)
        a op1 b = c op2 d TRUE    (cross-operation equivalence)
        a op1 b = c op2 d FALSE   (cross-operation non-equivalence)
    """
    if ops is None:
        ops = ["+", "-", "*"]

    seqs: list[list[str]] = []
    attempts = 0

    while len(seqs) < count and attempts < count * 5:
        attempts += 1

        op1 = random.choice(ops)
        a = random.randint(1, max_val)
        b = random.randint(1, max_val)
        if op1 == "-" and a < b:
            a, b = b, a

        lhs = _eval_simple(a, op1, b)
        if lhs is None or lhs < 0:
            continue

        # 50% true, 50% false
        if random.random() < 0.5:
            # TRUE: a op1 b = lhs
            seqs.append([str(a), op1, str(b), "=", str(lhs), "TRUE"])
        else:
            # FALSE: a op1 b = (lhs + small offset)
            offset = random.choice([-3, -2, -1, 1, 2, 3])
            wrong = lhs + offset
            if wrong >= 0:
                seqs.append([str(a), op1, str(b), "=", str(wrong), "FALSE"])

        # Cross-operation: a op1 b = c op2 d
        if len(seqs) < count:
            op2 = random.choice(ops)
            c = random.randint(1, min(max_val, 12))

            if random.random() < 0.5:
                # TRUE cross-operation
                d = _find_missing(lhs, op2, "right", c)
                if d is not None and 0 <= d <= max_val * 3:
                    seqs.append([str(a), op1, str(b), "=",
                                 str(c), op2, str(d), "TRUE"])
            else:
                # FALSE cross-operation (perturb d)
                d = _find_missing(lhs, op2, "right", c)
                if d is not None and 0 <= d <= max_val * 3:
                    offset = random.choice([-2, -1, 1, 2])
                    wrong_d = d + offset
                    if wrong_d >= 0:
                        seqs.append([str(a), op1, str(b), "=",
                                     str(c), op2, str(wrong_d), "FALSE"])

        # Commutative: a + b = b + a TRUE
        if len(seqs) < count and op1 in ("+", "*"):
            seqs.append([str(a), op1, str(b), "=",
                         str(b), op1, str(a), "TRUE"])

    return seqs


def equivalence_starter_library(tier: str = "standard") -> list[list[str]]:
    """
    Get a pre-built equivalence teaching set.

    Tiers:
        minimal:       ~200 chains, difficulty 1 (add/sub), values 0-10
        standard:      ~1000 chains, difficulty 2 (+mul/div), values 0-20
        comprehensive: ~3000 chains, difficulty 3 (+powers/algebra), values 0-30
                       + constants, properties, complex number foundations
    """
    if tier == "minimal":
        return generate_equivalence_chains(
            count=200, difficulty=1, max_val=10,
            min_chain_length=2, max_chain_length=3)

    elif tier == "standard":
        chains = generate_equivalence_chains(
            count=800, difficulty=2, max_val=20,
            min_chain_length=2, max_chain_length=4)
        chains.extend(generate_property_sequences(max_val=20, count=50))
        chains.extend(generate_true_false_sequences(count=300, max_val=20))
        random.shuffle(chains)
        return chains

    elif tier == "comprehensive":
        chains = generate_equivalence_chains(
            count=2000, difficulty=3, max_val=30,
            min_chain_length=2, max_chain_length=5)
        chains.extend(generate_property_sequences(max_val=30, count=200))
        chains.extend(generate_constant_sequences())
        chains.extend(generate_complex_sequences(count=50, max_val=5))
        chains.extend(generate_true_false_sequences(count=500, max_val=30))
        random.shuffle(chains)
        return chains

    else:
        raise ValueError(f"Unknown tier: {tier}. Use 'minimal', 'standard', or 'comprehensive'.")
