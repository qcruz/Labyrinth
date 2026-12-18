"""Recompute the targets from rendered prompts, independently of generation."""
import json
import math
import re
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from scripts.add_advanced_math import append_pack
from src.data_generators.advanced_math import FAMILIES, generate_advanced
from src.data_generators.textprod_db import TextProdDB


def solve(prompt):
    def numbers(text):
        return list(map(int, re.findall(r"\b\d+\b", text)))

    if prompt.startswith("solve "):
        terms = [numbers(term) for term in re.findall(r"\((.*?)\)", prompt)]
        rhs = numbers(prompt)[-1]
        return Fraction(rhs - sum(b for a, b in terms), sum(a for a, b in terms)), len(terms)
    if "x ^" in prompt:
        terms = [tuple(map(int, row)) for row in re.findall(r"(\d+) \* x \^ (\d+)", prompt)]
        if "d/dx" in prompt:
            x = numbers(prompt)[0]
            return sum(a*k*x**(k-1) for a,k in terms), len(terms)
        x = int(re.search(r"to (\d+)", prompt)[1])
        return sum(Fraction(a*x**(k+1), k+1) for a,k in terms), len(terms)
    if prompt.startswith("det "):
        matrices = [numbers(part) for part in prompt.split(" + ")]
        return sum(a*d-b*c for a,b,c,d in matrices), len(matrices)
    if "choose" in prompt:
        pairs = [numbers(part) for part in prompt.split(" + ")]
        f = math.factorial
        return sum(f(n)//(f(k)*f(n-k)) for n,k in pairs), len(pairs)
    if "velocity" in prompt:
        first, *rest = prompt.split(" + ")
        velocity = numbers(first)[0]
        for part in rest:
            a, exponent, t = numbers(part)
            assert exponent == 2
            velocity += a*t
        return velocity, len(rest)
    if "capacitors" in prompt:
        *caps, voltage, exponent, divisor = numbers(prompt)
        return Fraction(sum(caps)*voltage**exponent, divisor), len(caps)
    raise ValueError(prompt)


class AdvancedMathTest(unittest.TestCase):
    def test_rendered_equations(self):
        bank = generate_advanced()
        self.assertEqual(len({tuple(q["context_tokens"]) for q in bank}), 800)
        self.assertEqual(Counter((q["q_type"], q["generated_difficulty"]) for q in bank),
                         {(family, level): 20 for family in FAMILIES for level in range(6, 11)})
        for q in bank:
            tokens = q["context_tokens"]
            self.assertEqual(tokens[-1], "=")
            self.assertNotIn(q["answer"], tokens)
            self.assertEqual(len(q["answer"].split()), 1)
            answer, count = solve(" ".join(tokens))
            self.assertEqual(str(answer), q["answer"])
            self.assertEqual(count, q["phrase_count"])
            self.assertEqual(count, q["generated_difficulty"] - 4)

    def test_preserve_history_and_import_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data" / "textprod_db.json"
            path.parent.mkdir()
            prior = dict(version=2, questions=[dict(context_tokens=["prior"], attempts=92, answer="42")], stats=dict(total_attempts=92))
            path.write_text(json.dumps(prior))
            with patch("scripts.add_advanced_math.snapshot", return_value="test"):
                self.assertEqual(append_pack(path, 101), 800)
                self.assertEqual(append_pack(path, 101), 0)
            self.assertEqual(json.loads(path.read_text())["stats"], prior["stats"])
            db = TextProdDB(path)
            db.questions = json.loads(path.read_text())["questions"]
            self.assertEqual(db.questions[0], prior["questions"][0])
            self.assertEqual(len(db.active_questions()), 801)
            for q in db.questions[1:]:
                self.assertEqual(q["source"], "advanced_math")
                self.assertNotIn("distractors", q)
                self.assertEqual(q["difficulty_tier"], q["generated_difficulty"])
                self.assertEqual(q["attempts"], 0)
                self.assertNotIn(q["answer"], q["context_tokens"])
                self.assertEqual(solve(" ".join(q["context_tokens"]))[0], int(q["answer"]))
