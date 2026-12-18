"""Deterministic, compositional TextProd problems with exact integer targets."""
from collections import Counter
from math import comb
import random

FAMILIES = ("algebra_linear", "calculus_derivative", "calculus_integral",
            "matrix_determinants", "combinations", "physics_work",
            "physics_velocity", "physics_capacitors")


def compose(family, count, rng):
    """Render and solve the same sequence of independently sampled terms."""
    draw = rng.randint
    if family == "algebra_linear":
        # Make the right side divisible after subtracting the constant terms.
        terms = [(draw(1, 8), draw(1, 12)) for _ in range(count)]
        slope = sum(a for a, _ in terms)
        intercept = sum(b for _, b in terms)
        rhs = slope * draw(10, 250) + intercept
        lhs = " + ".join(f"( {a} * x + {b} )" for a, b in terms)
        return f"solve {lhs} = {rhs} , x =", (rhs - intercept) // slope

    if family in ("calculus_derivative", "calculus_integral", "physics_work"):
        upper = draw(1, 2)
        terms = [(draw(1, 12), k) for k in rng.sample(range(1, 7), count)]
        if family == "calculus_derivative":
            expr = " + ".join(f"{a} * x ^ {k}" for a, k in terms)
            value = sum(a * k * upper ** (k - 1) for a, k in terms)
            return f"at x = {upper} , d/dx ( {expr} ) =", value
        # Multiples of k+1 give integral answers without rounding.
        expr = " + ".join(f"{a * (k+1)} * x ^ {k}" for a, k in terms)
        value = sum(a * upper ** (k + 1) for a, k in terms)
        if family == "physics_work":
            return (f"SI units , force F ( x ) = {expr} , work in J "
                    f"= integral from 0 to {upper} of F ( x ) dx ="), value
        return f"integral from 0 to {upper} of ( {expr} ) dx =", value

    if family == "matrix_determinants":
        matrices = [tuple(draw(1, 14) for _ in range(4)) for _ in range(count)]
        expr = " + ".join(f"det [ {a} , {b} ; {c} , {d} ]" for a,b,c,d in matrices)
        return f"{expr} =", sum(a*d - b*c for a,b,c,d in matrices)

    if family == "combinations":
        pairs = [(draw(5, 12), draw(2, 4)) for _ in range(count)]
        expr = " + ".join(f"( {n} choose {k} )" for n,k in pairs)
        return f"{expr} =", sum(comb(n, k) for n,k in pairs)

    if family == "physics_velocity":
        initial = draw(0, 20)
        stages = [(draw(1, 9), draw(1, 12)) for _ in range(count)]
        expr = " + ".join(f"( {a} m/s^2 * {t} s )" for a,t in stages)
        return (f"final velocity in m/s = {initial} m/s + {expr} =",
                initial + sum(a*t for a,t in stages))

    if family == "physics_capacitors":
        voltage = draw(1, 5)
        caps = [2 * draw(1, 10) for _ in range(count)]
        expr = " + ".join(f"{c} uF" for c in caps)
        return (f"parallel capacitors , energy in uJ = ( {expr} ) * ( {voltage} V ) ^ 2 / 2 =",
                sum(caps) * voltage**2 // 2)
    raise ValueError(f"Unknown family {family}")


def generate_advanced(per_level=20, seed=101):
    """Generate a bounded bank. Use a local RNG so training randomness is untouched."""
    from .textprod_db import _make_id

    rng = random.Random(seed)
    seen = set()
    counts = Counter()
    rows = []
    for level in range(6, 11):
        for family in FAMILIES:
            for _ in range(per_level):
                for _retry in range(1000):
                    prompt, answer = compose(family, level - 4, rng)
                    tokens = prompt.split()
                    if (0 < answer <= 500 and str(answer) not in tokens
                            and counts[answer] < 5 and prompt not in seen):
                        break
                else:
                    raise ValueError(f"Cannot fill {family} level {level} within answer limits")
                counts[answer] += 1
                seen.add(prompt)
                rows.append({
                    "id": _make_id("advanced_math_" + prompt + "|" + str(answer)),
                    "context_tokens": tokens,
                    "answer": str(answer),
                    "source": "advanced_math",
                    "q_type": family,
                    "difficulty_tier": level,
                    "generated_difficulty": level,
                    "phrase_count": level - 4,
                    "attempts": 0,
                    "correct_count": 0,
                    "last_used": None,
                    "retired": False,
                })
    return rows
