"""
Logical Extrapolation Environment

Tests whether Summertalk can absorb knowledge from related Wikipedia articles
and use it to fill in blanks in a held-out article from the same topic cluster.

Protocol:
  1. Fetch N related Wikipedia articles on a topic
  2. Feed N-1 articles to Summer (WM) via observe_sequence()
  3. Hold out 1 article, blank out spans
  4. For each blank, Talk (AN) picks from 5 candidate tokens
  5. Score accuracy of fill-ins

Difficulty scales with blank percentage (10% to 70%+).

Actions: 0-4 (select fill-in candidate from options)
"""

import random
import re
import torch
from .base import Environment


# Topic clusters: groups of related Wikipedia articles
TOPIC_CLUSTERS = {
    "solar_system": [
        "Solar_System", "Sun", "Mercury_(planet)", "Venus",
        "Earth", "Mars", "Jupiter", "Saturn",
    ],
    "biology_basics": [
        "Cell_(biology)", "DNA", "Photosynthesis", "Evolution",
        "Bacteria", "Virus", "Ecosystem", "Mammal",
    ],
    "ancient_civilizations": [
        "Ancient_Egypt", "Roman_Empire", "Ancient_Greece",
        "Mesopotamia", "Indus_Valley_Civilisation",
        "Maya_civilization", "Persian_Empire", "Han_dynasty",
    ],
    "mathematics": [
        "Prime_number", "Pythagorean_theorem", "Pi",
        "Fibonacci_number", "Algebra", "Calculus",
        "Geometry", "Probability",
    ],
    "physics": [
        "Gravity", "Atom", "Speed_of_light", "Thermodynamics",
        "Quantum_mechanics", "Electricity", "Magnetism",
        "Nuclear_physics",
    ],
    "geography": [
        "Pacific_Ocean", "Amazon_rainforest", "Sahara",
        "Mount_Everest", "Great_Barrier_Reef", "Nile",
        "Antarctica", "Mediterranean_Sea",
    ],
}


def _tokenize_article(text: str) -> list[str]:
    """Tokenize article text into a flat list of tokens."""
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)

    keep_short = {"a", "i", ".", "is", "in", "on", "of", "to", "or", "an",
                  "no", "so", "do", "if", "as", "at", "by", "up", "it", "he",
                  "we", "be", "my"}
    tokens = []
    for t in text.split():
        t = re.sub(r'[^a-z0-9.]', '', t)
        if not t:
            continue
        if len(t) == 1 and t not in keep_short:
            continue
        tokens.append(t)
    return tokens


def _make_sequences(tokens: list[str], window: int = 6,
                    stride: int = 3) -> list[list[str]]:
    """Convert flat token list into overlapping sequences."""
    seqs = []
    for i in range(0, max(1, len(tokens) - window + 1), stride):
        w = tokens[i:i + window]
        if len(w) >= 3:
            seqs.append(w)
    return seqs


def prepare_extrapolation_data(
    articles: dict[str, str],
    test_article_title: str,
    blank_fraction: float = 0.1,
    min_token_freq: int = 2,
) -> dict:
    """
    Prepare teaching sequences and test problems from article texts.

    Args:
        articles: {title: plaintext} for all articles in cluster
        test_article_title: which article to hold out for testing
        blank_fraction: fraction of test article tokens to blank
        min_token_freq: minimum times a token must appear across
                        teaching articles to be a valid blank target

    Returns:
        {
            "teaching_sequences": list of token sequences for WM,
            "test_problems": list of {context, answer, position, tokens},
            "test_tokens": full token list of test article,
            "vocab": set of all tokens across teaching articles,
        }
    """
    # Tokenize all articles
    article_tokens = {}
    for title, text in articles.items():
        article_tokens[title] = _tokenize_article(text)

    # Build teaching sequences from all articles except test
    teaching_seqs = []
    vocab_counts: dict[str, int] = {}
    for title, tokens in article_tokens.items():
        if title == test_article_title:
            continue
        teaching_seqs.extend(_make_sequences(tokens))
        for t in tokens:
            vocab_counts[t] = vocab_counts.get(t, 0) + 1

    # Tokenize test article
    test_tokens = article_tokens[test_article_title]

    # Find blankable positions: tokens that appear in teaching articles
    # (so the WM has seen them and could plausibly predict them)
    blankable = []
    noise_words = {"the", "a", "an", "is", "in", "on", "of", "to", "and",
                   "or", "it", "as", "at", "by", ".", "was", "are", "be",
                   "for", "with", "that", "this", "from", "has", "had",
                   "have", "were", "been", "its", "not", "but", "also",
                   "which", "can", "more", "than", "into", "such", "most",
                   "other", "may", "some", "these", "there", "when", "will",
                   "all", "about", "one", "two", "many"}
    for i, token in enumerate(test_tokens):
        if token in noise_words:
            continue
        if vocab_counts.get(token, 0) >= min_token_freq:
            blankable.append(i)

    # Select positions to blank
    num_blanks = max(1, int(len(test_tokens) * blank_fraction))
    num_blanks = min(num_blanks, len(blankable))
    blank_positions = sorted(random.sample(blankable, num_blanks))

    # Build test problems
    all_content_tokens = [t for t in vocab_counts if t not in noise_words
                          and vocab_counts[t] >= min_token_freq]
    test_problems = []
    for pos in blank_positions:
        answer = test_tokens[pos]
        # Context: surrounding tokens (window of 5 on each side)
        ctx_start = max(0, pos - 5)
        ctx_end = min(len(test_tokens), pos + 6)
        context = test_tokens[ctx_start:pos] + ["___"] + test_tokens[pos + 1:ctx_end]

        # Generate distractors from the teaching vocabulary
        distractors = [t for t in all_content_tokens if t != answer]
        random.shuffle(distractors)
        distractors = distractors[:4]

        if len(distractors) < 4:
            continue

        test_problems.append({
            "context": context,
            "answer": answer,
            "distractors": distractors,
            "position": pos,
        })

    return {
        "teaching_sequences": teaching_seqs,
        "test_problems": test_problems,
        "test_tokens": test_tokens,
        "vocab": set(vocab_counts.keys()),
    }


class LogicalExtrapolationEnv(Environment):
    """
    Logical extrapolation: fill in blanks in a held-out article
    after absorbing related articles.

    Each episode presents max_rounds fill-in-the-blank problems
    from the test article. The WM should have absorbed the
    teaching articles before training begins.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, test_problems: list[dict], max_rounds: int = 50):
        self.all_problems = test_problems
        self.max_rounds = min(max_rounds, len(test_problems))

        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        # Current problem state
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._episode_problems = random.sample(
            self.all_problems, min(self.max_rounds, len(self.all_problems)))
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        problem = self._episode_problems[self.round]
        self.context_tokens = [t for t in problem["context"] if t != "___"]
        answer = problem["answer"]
        distractors = list(problem["distractors"])

        self.correct_idx = random.randint(0, 4)
        self.options = []
        d_idx = 0
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(answer)
            else:
                self.options.append(distractors[d_idx])
                d_idx += 1

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "accuracy": accuracy,
            "answer": self.options[self.correct_idx],
            "chosen": self.options[action] if action < len(self.options) else "?",
        }

        if not done:
            self._generate_problem()

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
