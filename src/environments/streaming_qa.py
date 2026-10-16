"""
Streaming QA — Temporal knowledge adaptation benchmark.

Inspired by the StreamingQA benchmark (Liška et al., ICML 2022).
Tests whether the system can absorb new knowledge over time without
forgetting previously learned facts.

Articles arrive in chronological periods. Questions are tied to a period
and answerable only from articles up to that point. The AN must use WM
retrieval to answer 5-way multiple choice questions.

Measures:
  - Per-period accuracy (can the system use newly absorbed knowledge?)
  - Backward accuracy (does absorbing new periods hurt old answers?)
  - Forward transfer (does old knowledge help on new-period questions?)

Training mode: standard 5-way QA episodes. Each episode picks a random
period, absorbs its articles into WM, then asks questions from that period.

Benchmark mode: sequential period absorption with full evaluation after
each period (run via experiments/streaming_qa_benchmark.py).

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment


# ── Built-in article corpus (news-style factual content) ──
# Each period represents a "quarter" of knowledge.
# Articles are token sequences; questions reference specific facts.

PERIODS = [
    {
        "name": "Q1_2020",
        "articles": [
            ["researchers", "discovered", "a", "new", "species", "of",
             "deep_sea", "fish", "called", "luminara", "in", "the",
             "pacific", "ocean"],
            ["the", "country", "of", "valdoria", "elected", "president",
             "elena", "marchetti", "in", "january", "2020"],
            ["scientists", "at", "cern", "announced", "the", "detection",
             "of", "a", "new", "particle", "called", "the", "zephyr",
             "boson"],
            ["mount", "aurora", "in", "valdoria", "erupted", "for",
             "the", "first", "time", "in", "500", "years"],
            ["the", "luminara", "fish", "has", "bioluminescent", "scales",
             "and", "lives", "at", "depths", "below", "3000", "meters"],
        ],
        "questions": [
            {
                "context": ["luminara", "was", "discovered", "in"],
                "answer": "pacific",
                "distractors": ["atlantic", "arctic", "indian", "mediterranean"],
            },
            {
                "context": ["valdoria", "elected", "president"],
                "answer": "elena",
                "distractors": ["sofia", "maria", "anna", "lucia"],
            },
            {
                "context": ["cern", "detected", "new", "particle", "called"],
                "answer": "zephyr",
                "distractors": ["quasar", "nexus", "prism", "helix"],
            },
            {
                "context": ["mount", "aurora", "is", "located", "in"],
                "answer": "valdoria",
                "distractors": ["estonia", "moldova", "latvia", "croatia"],
            },
            {
                "context": ["luminara", "fish", "has", "bioluminescent"],
                "answer": "scales",
                "distractors": ["eyes", "fins", "teeth", "tentacles"],
            },
        ],
    },
    {
        "name": "Q2_2020",
        "articles": [
            ["the", "zephyr", "boson", "has", "a", "mass", "of",
             "approximately", "750", "gigaelectronvolts"],
            ["president", "marchetti", "signed", "the", "green",
             "valdoria", "climate", "accord", "in", "april"],
            ["researchers", "found", "that", "luminara", "communicates",
             "using", "ultraviolet", "light", "pulses"],
            ["the", "city", "of", "novara", "became", "the", "new",
             "capital", "of", "valdoria", "replacing", "old", "terenza"],
            ["a", "magnitude", "6.2", "earthquake", "struck", "the",
             "coastal", "region", "of", "silvana", "island"],
        ],
        "questions": [
            {
                "context": ["zephyr", "boson", "mass", "approximately"],
                "answer": "750",
                "distractors": ["125", "500", "1000", "250"],
            },
            {
                "context": ["marchetti", "signed", "the", "climate"],
                "answer": "accord",
                "distractors": ["treaty", "protocol", "pact", "charter"],
            },
            {
                "context": ["luminara", "communicates", "using"],
                "answer": "ultraviolet",
                "distractors": ["infrared", "radio", "sonar", "magnetic"],
            },
            {
                "context": ["new", "capital", "of", "valdoria"],
                "answer": "novara",
                "distractors": ["terenza", "belluno", "rimini", "genova"],
            },
            {
                "context": ["earthquake", "struck", "coastal", "region"],
                "answer": "silvana",
                "distractors": ["corsica", "sardinia", "elba", "crete"],
            },
        ],
    },
    {
        "name": "Q3_2020",
        "articles": [
            ["dr", "yuki", "tanaka", "won", "the", "fields", "medal",
             "for", "work", "on", "topological", "quantum", "computing"],
            ["valdoria", "launched", "the", "solaris", "satellite",
             "into", "orbit", "around", "mars"],
            ["the", "luminara", "population", "was", "estimated", "at",
             "approximately", "12000", "individuals"],
            ["a", "new", "antibiotic", "called", "zerathrin", "was",
             "developed", "from", "deep_sea", "microbes"],
            ["the", "city", "of", "novara", "hosted", "the", "world",
             "science", "summit", "in", "september"],
        ],
        "questions": [
            {
                "context": ["fields", "medal", "awarded", "to"],
                "answer": "tanaka",
                "distractors": ["chen", "mueller", "patel", "okafor"],
            },
            {
                "context": ["valdoria", "satellite", "named"],
                "answer": "solaris",
                "distractors": ["aurora", "nexus", "vega", "titan"],
            },
            {
                "context": ["luminara", "population", "estimated"],
                "answer": "12000",
                "distractors": ["5000", "25000", "50000", "1000"],
            },
            {
                "context": ["new", "antibiotic", "called"],
                "answer": "zerathrin",
                "distractors": ["penicillin", "amoxicillin", "rifampin", "doxycycline"],
            },
            {
                "context": ["world", "science", "summit", "hosted", "in"],
                "answer": "novara",
                "distractors": ["terenza", "geneva", "vienna", "paris"],
            },
        ],
    },
    {
        "name": "Q4_2020",
        "articles": [
            ["the", "solaris", "satellite", "discovered", "water", "ice",
             "beneath", "the", "surface", "of", "mars"],
            ["president", "marchetti", "was", "awarded", "the", "global",
             "peace", "prize", "in", "december"],
            ["zerathrin", "proved", "effective", "against", "resistant",
             "strains", "of", "tuberculosis"],
            ["the", "mount", "aurora", "eruption", "created", "a", "new",
             "lake", "called", "lake", "crystalis"],
            ["dr", "tanaka", "founded", "the", "quantum", "research",
             "institute", "in", "novara", "valdoria"],
        ],
        "questions": [
            {
                "context": ["solaris", "discovered", "on", "mars"],
                "answer": "water",
                "distractors": ["methane", "gold", "iron", "helium"],
            },
            {
                "context": ["marchetti", "received", "the", "global"],
                "answer": "peace",
                "distractors": ["science", "climate", "health", "trade"],
            },
            {
                "context": ["zerathrin", "effective", "against"],
                "answer": "tuberculosis",
                "distractors": ["malaria", "influenza", "cholera", "measles"],
            },
            {
                "context": ["aurora", "eruption", "created", "lake"],
                "answer": "crystalis",
                "distractors": ["aurora", "terenza", "meridian", "solara"],
            },
            {
                "context": ["tanaka", "founded", "institute", "in"],
                "answer": "novara",
                "distractors": ["terenza", "tokyo", "geneva", "berlin"],
            },
        ],
    },
]


def streaming_qa_starter_library(tier: str = "standard") -> list[list[str]]:
    """Teaching sequences — all articles from all periods."""
    counts = {"minimal": 1, "standard": 2, "comprehensive": 4}
    n = counts.get(tier, 2)
    result = []
    for _ in range(n):
        for period in PERIODS:
            for article in period["articles"]:
                result.append(article)
    return result


class StreamingQAEnv(Environment):
    """
    Streaming QA environment for training.

    Each episode: pick a random period, present a question from it.
    WM should already contain the period's articles (absorbed during
    WM build or via set_absorbed_periods).

    For benchmark evaluation, use the streaming protocol in
    experiments/streaming_qa_benchmark.py instead.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, max_period: int | None = None):
        """
        Args:
            difficulty: 1=all periods available, 2=cross-period questions,
                       3=questions requiring multi-article reasoning
            max_period: limit to first N periods (None=all)
        """
        self.difficulty = difficulty
        self.max_period = max_period or len(PERIODS)
        self.periods = PERIODS[:self.max_period]

        self.round = 0
        self.max_rounds = 100
        self.correct_count = 0
        self.total_count = 0

        # Current question state
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.period_name: str = ""

    def reset(self) -> torch.Tensor:
        period = random.choice(self.periods)
        self.period_name = period["name"]

        q = random.choice(period["questions"])
        self.context_tokens = list(q["context"])

        # Build 5-way options
        distractors = random.sample(q["distractors"], min(4, len(q["distractors"])))
        self.options = distractors + [q["answer"]]
        random.shuffle(self.options)
        self.correct_idx = self.options.index(q["answer"])

        self.round += 1
        return self._get_obs()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        correct = (action == self.correct_idx)
        if correct:
            self.correct_count += 1
        self.total_count += 1

        reward = 1.0 if correct else 0.0
        info = {
            "correct": correct,
            "chosen": self.options[action] if action < len(self.options) else "?",
            "answer": self.options[self.correct_idx],
            "period": self.period_name,
            "accuracy": self.correct_count / max(self.total_count, 1),
        }

        return self._get_obs(), reward, True, info

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
