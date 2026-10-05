"""
Math Teaching Set Generator

Produces arithmetic token sequences in multiple representations for
pre-teaching the world model. The same mathematical fact is expressed
in different structures so the WM builds robust, multi-faceted knowledge.

Example: The fact "7 + 3 = 10" generates:
  ["7", "+", "3", "=", "10"]       standard
  ["3", "+", "7", "=", "10"]       commutative
  ["10", "-", "3", "=", "7"]       inverse (subtraction)
  ["10", "-", "7", "=", "3"]       inverse (other direction)
  ["10", "=", "7", "+", "3"]       result-first

This redundancy strengthens the WM's edges between related tokens
and builds the positional sequence index with multiple access paths
to the same knowledge.
"""

import random
from typing import Iterator


def _addition_family(a: int, b: int) -> list[list[str]]:
    """Generate all representations of a + b = c."""
    c = a + b
    seqs = [
        [str(a), "+", str(b), "=", str(c)],            # standard
        [str(c), "=", str(a), "+", str(b)],             # result-first
    ]
    if a != b:
        seqs.append([str(b), "+", str(a), "=", str(c)])  # commutative

    # Inverse: subtraction
    seqs.append([str(c), "-", str(a), "=", str(b)])
    if a != b:
        seqs.append([str(c), "-", str(b), "=", str(a)])

    return seqs


def _multiplication_family(a: int, b: int) -> list[list[str]]:
    """Generate all representations of a * b = c."""
    c = a * b
    seqs = [
        [str(a), "*", str(b), "=", str(c)],
        [str(c), "=", str(a), "*", str(b)],
    ]
    if a != b:
        seqs.append([str(b), "*", str(a), "=", str(c)])

    # Inverse: division (only if clean division)
    if a != 0:
        seqs.append([str(c), "/", str(a), "=", str(b)])
    if b != 0 and a != b:
        seqs.append([str(c), "/", str(b), "=", str(a)])

    return seqs


def _equivalence_chains(a: int, b: int) -> list[list[str]]:
    """Generate equivalence statements linking related facts."""
    c = a + b
    seqs = []

    # "7 + 3 = 10 = 5 + 5" (when another pair sums to same result)
    # Find another pair that sums to c
    for x in range(c + 1):
        y = c - x
        if (x, y) != (a, b) and (x, y) != (b, a) and x <= y:
            seqs.append([str(a), "+", str(b), "=", str(x), "+", str(y)])
            break  # just one equivalence per call

    return seqs


def generate_teaching_set(
    max_val: int = 20,
    include_addition: bool = True,
    include_subtraction: bool = True,
    include_multiplication: bool = True,
    include_equivalences: bool = True,
    repetitions: int = 1,
) -> list[list[str]]:
    """
    Generate a comprehensive teaching set covering arithmetic facts.

    Args:
        max_val: Maximum operand value
        include_addition: Generate a+b=c and inverses
        include_subtraction: Included via addition inverses
        include_multiplication: Generate a*b=c and inverses
        include_equivalences: Generate cross-fact equivalences
        repetitions: How many times to repeat the full set (with shuffling)

    Returns:
        List of token sequences ready for wm.pre_teach()
    """
    all_seqs = []

    if include_addition:
        for a in range(max_val + 1):
            for b in range(a, max_val + 1):  # a <= b to avoid redundant pairs
                all_seqs.extend(_addition_family(a, b))

                if include_equivalences:
                    all_seqs.extend(_equivalence_chains(a, b))

    if include_multiplication:
        mul_max = min(max_val, 12)  # keep multiplication manageable
        for a in range(mul_max + 1):
            for b in range(a, mul_max + 1):
                all_seqs.extend(_multiplication_family(a, b))

    # Repeat and shuffle for varied presentation order
    result = []
    for _ in range(repetitions):
        batch = list(all_seqs)
        random.shuffle(batch)
        result.extend(batch)

    return result


def generate_random_stream(
    max_val: int = 20,
    ops: list[str] | None = None,
    include_inverses: bool = True,
) -> Iterator[list[str]]:
    """
    Infinite generator of random arithmetic token sequences.
    Use this for continuous WM feeding (crawler-style).
    """
    if ops is None:
        ops = ["+", "-", "*"]

    while True:
        op = random.choice(ops)

        if op == "+":
            a = random.randint(0, max_val)
            b = random.randint(0, max_val)
            c = a + b
            yield [str(a), "+", str(b), "=", str(c)]
            if include_inverses:
                yield [str(c), "-", str(a), "=", str(b)]

        elif op == "-":
            c = random.randint(0, max_val * 2)
            a = random.randint(0, c)
            b = c - a
            yield [str(c), "-", str(a), "=", str(b)]
            if include_inverses:
                yield [str(a), "+", str(b), "=", str(c)]

        elif op == "*":
            a = random.randint(0, min(max_val, 12))
            b = random.randint(0, min(max_val, 12))
            c = a * b
            yield [str(a), "*", str(b), "=", str(c)]
            if include_inverses and a != 0:
                yield [str(c), "/", str(a), "=", str(b)]


def starter_library(tier: str = "standard", domain: str = "math") -> list[list[str]]:
    """
    Get a pre-built teaching set at the specified tier.

    Tiers:
        minimal:       Fast iteration, ~500 sequences, addition 0-10
        standard:      General training, ~5000 sequences, add/sub 0-20
        comprehensive: Scale testing, ~20000+ sequences, all ops 0-30
    """
    if domain != "math":
        raise ValueError(f"Unknown domain: {domain}. Currently only 'math' is supported.")

    if tier == "minimal":
        return generate_teaching_set(max_val=10, include_multiplication=False,
                                     include_equivalences=False, repetitions=1)
    elif tier == "standard":
        return generate_teaching_set(max_val=20, include_multiplication=True,
                                     include_equivalences=True, repetitions=2)
    elif tier == "comprehensive":
        return generate_teaching_set(max_val=30, include_multiplication=True,
                                     include_equivalences=True, repetitions=3)
    else:
        raise ValueError(f"Unknown tier: {tier}. Use 'minimal', 'standard', or 'comprehensive'.")
