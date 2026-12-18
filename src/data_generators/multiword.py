"""TextProd questions requiring a contiguous answer of two to five words."""
import random

from .textprod_db import _make_id

WORDS = ("red blue green yellow black white brown purple gold silver sun moon star "
         "light rain snow sky cloud wind fire water earth air stone tree leaf").split()
SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n):
    """American English without punctuation or 'and', from zero through 9999."""
    if not 0 <= n <= 9999:
        raise ValueError(n)
    if n < 20:
        return [SMALL[n]]
    if n < 100:
        return [TENS[n // 10]] + ([SMALL[n % 10]] if n % 10 else [])
    scale, name = (100, "hundred") if n < 1000 else (1000, "thousand")
    return [SMALL[n // scale], name] + (number_words(n % scale) if n % scale else [])


def generate_multiword(seed=101):
    rng = random.Random(seed)
    numbers = {size: [] for size in range(2, 6)}
    for n in range(20, 10000):
        size = len(number_words(n))
        if size in numbers:
            numbers[size].append(n)
    rows = []
    seen = set()

    def add(kind, prompt, words):
        answer = " ".join(words)
        if answer in seen or f" {answer} " in f" {prompt} ":
            return False
        seen.add(answer)
        level = len(words) + 5
        rows.append(dict(id=_make_id("multiword_" + prompt + "|" + answer),
                         source="multiword", q_type="multiword_" + kind,
                         context_tokens=prompt.split(), answer=answer,
                         difficulty_tier=level, generated_difficulty=level,
                         answer_words=len(words), attempts=0, correct_count=0,
                         last_used=None, retired=False))
        return True

    for size in range(2, 6):
        for n in rng.sample(numbers[size], 25):
            add("sum", f"write {n//2} + {n-n//2} in English words without and or punctuation =",
                number_words(n))
        for kind in ("alphabetical", "ranking"):
            added = 0
            while added < 25:
                words = rng.sample(WORDS, size)
                if kind == "alphabetical":
                    prompt = "sort alphabetically " + " ".join(words) + " ="
                    answer = sorted(words)
                else:
                    scores = rng.sample(range(1, 100), size)
                    pairs = " , ".join(f"{w} {s}" for w,s in zip(words, scores))
                    prompt = f"list names from highest to lowest score , {pairs} ="
                    answer = [w for _,w in sorted(zip(scores, words), reverse=True)]
                added += add(kind, prompt, answer)
    return rows
