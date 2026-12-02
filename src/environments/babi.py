"""
bAbI QA Environment — Facebook's 20 QA tasks for reasoning evaluation.

Adapts the bAbI dataset to Labyrinth's environment interface. Each episode
presents a story (sequence of statements) followed by a question with 5
answer options. The WM absorbs the story context, and the AN picks the
correct answer.

This is Labyrinth's first external benchmark — a direct comparison against
published baselines on standardized reasoning tasks.

bAbI tasks:
  1. Single supporting fact       11. Basic coreference
  2. Two supporting facts         12. Conjunction
  3. Three supporting facts       13. Compound coreference
  4. Two argument relations       14. Time reasoning
  5. Three argument relations     15. Basic deduction
  6. Yes/No questions             16. Basic induction
  7. Counting                     17. Positional reasoning
  8. Lists/Sets                   18. Size reasoning
  9. Simple negation              19. Path finding
  10. Indefinite knowledge        20. Agent's motivations

Actions: 0-4 (select answer from options)
"""

import os
import random
import re
import torch
from .base import Environment


BABI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data", "babi", "tasks_1-20_v1-2", "en")

# Task name mapping
TASK_NAMES = {
    1: "single-supporting-fact",
    2: "two-supporting-facts",
    3: "three-supporting-facts",
    4: "two-arg-relations",
    5: "three-arg-relations",
    6: "yes-no-questions",
    7: "counting",
    8: "lists-sets",
    9: "simple-negation",
    10: "indefinite-knowledge",
    11: "basic-coreference",
    12: "conjunction",
    13: "compound-coreference",
    14: "time-reasoning",
    15: "basic-deduction",
    16: "basic-induction",
    17: "positional-reasoning",
    18: "size-reasoning",
    19: "path-finding",
    20: "agents-motivations",
}


def _task_file(task_id: int, split: str = "train") -> str:
    """Return the file path for a bAbI task."""
    return os.path.join(BABI_DIR, f"qa{task_id}_{TASK_NAMES[task_id]}_{split}.txt")


def parse_babi_file(path: str) -> list[dict]:
    """Parse a bAbI task file into stories.

    Returns list of dicts:
        {
            "statements": [["mary", "moved", "to", "the", "bathroom"], ...],
            "question": ["where", "is", "mary"],
            "answer": "bathroom",
        }
    """
    stories = []
    current_statements = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Parse line number and content
            parts = line.split(" ", 1)
            line_num = int(parts[0])
            content = parts[1]

            # Line number 1 means new story
            if line_num == 1:
                current_statements = []

            if "\t" in content:
                # Question line: "Where is Mary?\tanswer\tsupporting_ids"
                q_part, answer, *_ = content.split("\t")
                q_text = q_part.strip().rstrip("?").strip()
                q_tokens = _tokenize(q_text)
                answer = answer.strip().lower()

                stories.append({
                    "statements": [list(s) for s in current_statements],
                    "question": q_tokens,
                    "answer": answer,
                })
            else:
                # Statement line
                text = content.rstrip(".")
                tokens = _tokenize(text)
                current_statements.append(tokens)

    return stories


def _tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer with lowercasing."""
    return [w.lower().strip(".,!?;:'\"()[]") for w in text.split() if w.strip(".,!?;:'\"()[]")]


def extract_answer_pool(stories: list[dict]) -> list[str]:
    """Extract all unique answers from a task's stories."""
    return sorted(set(s["answer"] for s in stories))


def generate_teaching_sequences(stories: list[dict]) -> list[list[str]]:
    """Convert bAbI stories into WM teaching sequences.

    Each statement becomes a teaching sequence. This teaches the WM
    the vocabulary and co-occurrence patterns of bAbI language.
    """
    sequences = []
    seen = set()
    for story in stories:
        for stmt in story["statements"]:
            key = tuple(stmt)
            if key not in seen:
                seen.add(key)
                sequences.append(stmt)
    return sequences


class BabiEnv(Environment):
    """
    bAbI QA environment.

    Each episode: observe story statements, answer question from 5 options.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, task_id: int = 1, split: str = "train",
                 max_rounds: int = 100):
        self.task_id = task_id
        self.split = split
        self.max_rounds = max_rounds

        path = _task_file(task_id, split)
        if not os.path.exists(path):
            raise FileNotFoundError(f"bAbI data not found: {path}")

        self.stories = parse_babi_file(path)
        self.answer_pool = extract_answer_pool(self.stories)

        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        # Current problem state
        self.current_story: dict = {}
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.statement_tokens: list[list[str]] = []

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        story = random.choice(self.stories)
        self.current_story = story
        self.statement_tokens = story["statements"]
        self.context_tokens = list(story["question"])
        correct = story["answer"]

        # Build 5 options: correct + 4 distractors
        self.correct_idx = random.randint(0, 4)
        distractors = [a for a in self.answer_pool if a != correct]
        random.shuffle(distractors)

        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            else:
                if distractors:
                    self.options.append(distractors.pop())
                else:
                    self.options.append(f"unknown{i}")

    def get_problem_tokens(self) -> list[str]:
        """Return question tokens + ? marker.

        The story statements should be observed separately via
        get_statement_tokens() before calling this.
        """
        return self.context_tokens + ["?"]

    def get_statement_tokens(self) -> list[list[str]]:
        """Return the story statements for WM observation."""
        return self.statement_tokens

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        # Use full question as context — the WM now has question vocab
        # from QA teaching sequences, so triangulation can connect
        # "where is mary" → "mary" → "bathroom" through co-occurrence
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.correct_count += 1
            reward = 1.0
        else:
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "accuracy": accuracy,
            "task_id": self.task_id,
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
