import unittest
from collections import Counter

from scripts.sandbox_eval import ProbeEnv
from src.data_generators.multiword import generate_multiword, SMALL, TENS


class MultiwordTest(unittest.TestCase):
    def test_bank(self):
        rows = generate_multiword()
        self.assertEqual(len({q["id"] for q in rows}), 300)
        self.assertEqual(Counter(q["answer_words"] for q in rows), {n:75 for n in range(2,6)})
        values = {word:i for i, word in enumerate(SMALL)}
        values.update({word:i*10 for i,word in enumerate(TENS)})
        for q in rows:
            tokens = q["context_tokens"]
            words = q["answer"].split()
            self.assertEqual(len(words), q["generated_difficulty"] - 5)
            self.assertNotIn(" " + q["answer"] + " ", " " + " ".join(tokens) + " ")
            if q["q_type"] == "multiword_sum":
                value = 0
                for i, w in enumerate(words):
                    if w in ("hundred", "thousand"):
                        continue
                    scale = {"hundred":100,"thousand":1000}.get(words[i+1] if i+1 < len(words) else "", 1)
                    value += values[w] * scale
                self.assertEqual(value, int(tokens[1]) + int(tokens[3]))
            elif q["q_type"] == "multiword_ranking":
                parts = " ".join(tokens[:-1]).split(" , ")[1:]
                self.assertEqual(words, [p.split()[0] for p in sorted(
                    parts, key=lambda p: -int(p.split()[1]))])
            else:
                self.assertEqual(words, sorted(tokens[2:-1]))

    def test_contiguous_scoring(self):
        env = ProbeEnv(max_rounds=1)
        for q in generate_multiword():
            env.question = q
            words = q["answer"].split()
            for output, hit in [(words, True), (["extra"] + words, True),
                                (words[:-1], False), ([words[1], words[0]] + words[2:], False),
                                (words[:1] + ["extra"] + words[1:], False)]:
                env.reset()
                env.string_buffer.extend(output)
                _, reward, _, info = env.step(env.options.index("«submit»"))
                self.assertEqual(info["correct"], hit)
                self.assertEqual(info["exact_match"], output == words)
                self.assertEqual(reward > 0, hit)
