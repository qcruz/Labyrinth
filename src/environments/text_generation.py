"""
Text Generation — Multi-token sequence generation toward conversational output.

The agent generates text token-by-token. Given a prompt (context tokens),
it picks the next token from 5 options, then the chosen token becomes
part of the context for the next step. This chains multiple predictions
into a coherent sequence.

This is a step toward conversational ability: instead of answering a
single question, the agent must produce a multi-token response where
each choice constrains the next.

Difficulty levels:
  1: 3-token generation from simple patterns (subject-verb-object)
  2: 5-token generation from corpus-trained patterns
  3: Open-ended generation with longer sequences

The WM provides triangulation at each step using the growing context.

Actions: 0-4 (select next token from options)
"""

import random
import torch
from .base import Environment


# Template-based generation targets
# Each is (prompt, continuation) where the agent must generate the continuation
SIMPLE_PATTERNS = [
    # Subject-verb patterns
    (["the", "cat"], ["sat", "on", "the"]),
    (["the", "dog"], ["ran", "to", "the"]),
    (["the", "bird"], ["flew", "over", "the"]),
    (["the", "fish"], ["swam", "in", "the"]),
    (["a", "big"], ["red", "ball", "fell"]),
    (["a", "small"], ["black", "cat", "sat"]),
    # Factual completions
    (["the", "capital", "of", "France"], ["is", "Paris"]),
    (["the", "capital", "of", "Germany"], ["is", "Berlin"]),
    (["the", "capital", "of", "Japan"], ["is", "Tokyo"]),
    (["cats", "are"], ["mammals", "that", "purr"]),
    (["dogs", "are"], ["mammals", "that", "bark"]),
    (["birds", "can"], ["fly", "and", "sing"]),
    # Simple responses
    (["hello", "how", "are"], ["you", "doing", "today"]),
    (["what", "is", "your"], ["name", "please"]),
    (["the", "sun", "is"], ["very", "bright", "today"]),
    (["water", "is"], ["clear", "and", "wet"]),
    (["the", "sky", "is"], ["blue", "and", "wide"]),
    (["i", "like", "to"], ["eat", "good", "food"]),
    (["we", "went", "to"], ["the", "big", "park"]),
    (["she", "said"], ["hello", "to", "me"]),
]

# Vocabulary pool for distractors, organized by rough category
VOCAB_POOL = {
    "noun": ["cat", "dog", "bird", "fish", "ball", "house", "tree", "car",
             "book", "sun", "moon", "water", "food", "park", "name",
             "Paris", "Berlin", "Tokyo", "mammals", "sky"],
    "verb": ["sat", "ran", "flew", "swam", "fell", "is", "are", "can",
             "doing", "said", "went", "like", "eat", "fly", "sing",
             "purr", "bark"],
    "adj": ["big", "small", "red", "black", "blue", "bright", "clear",
            "wide", "good", "very"],
    "other": ["the", "a", "of", "on", "in", "to", "and", "that", "how",
              "what", "your", "you", "we", "she", "i", "me", "today",
              "please", "hello", "over"],
}

ALL_VOCAB = []
for words in VOCAB_POOL.values():
    ALL_VOCAB.extend(words)
ALL_VOCAB = list(set(ALL_VOCAB))


def _teaching_sequences_from_patterns() -> list[list[str]]:
    """Generate teaching sequences from the pattern templates."""
    sequences = []
    for prompt, continuation in SIMPLE_PATTERNS:
        # Full sequence: prompt + continuation
        sequences.append(prompt + continuation)
        # Also teach subsequences for partial matching
        full = prompt + continuation
        for start in range(len(full) - 2):
            end = min(start + 5, len(full))
            sub = full[start:end]
            if len(sub) >= 3:
                sequences.append(sub)
    return sequences


def text_generation_starter_library(tier: str = "standard") -> list[list[str]]:
    """Teaching sequences for text generation patterns."""
    base = _teaching_sequences_from_patterns()
    if tier == "minimal":
        return base
    elif tier == "standard":
        return base * 3
    elif tier == "comprehensive":
        return base * 10
    else:
        raise ValueError(f"Unknown tier: {tier}")


class TextGenerationEnv(Environment):
    """
    Multi-token text generation environment.

    The agent generates a sequence token by token. At each step it
    sees the prompt + already-generated tokens as context, and picks
    the next token from 5 options. The episode ends when the full
    target continuation has been generated (or max steps reached).

    Reward: +2.0 per correct token, -1.0 per wrong token.
    The agent's choices become part of the context regardless of
    correctness (autoregressive — it must recover from mistakes).
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, max_gen_tokens: int = 3):
        self.difficulty = difficulty
        self.max_gen_tokens = max_gen_tokens
        self.round = 0
        self.max_rounds = 50  # fewer rounds since each has multiple steps
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        self.prompt: list[str] = []
        self.target: list[str] = []
        self.generated: list[str] = []
        self.gen_step: int = 0
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.round_correct: int = 0
        self._episode_done: bool = False

        if difficulty <= 1:
            self.patterns = [(p, c[:3]) for p, c in SIMPLE_PATTERNS
                             if len(c) >= 3]
            self.max_gen_tokens = 3
        elif difficulty <= 2:
            self.patterns = list(SIMPLE_PATTERNS)
            self.max_gen_tokens = max(max_gen_tokens, 3)
        else:
            self.patterns = list(SIMPLE_PATTERNS)
            self.max_gen_tokens = max(max_gen_tokens, 5)

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._episode_done = False
        self._start_new_round()
        return torch.zeros(self.OBS_SIZE)

    def _start_new_round(self) -> None:
        prompt, continuation = random.choice(self.patterns)
        self.prompt = list(prompt)
        self.target = list(continuation[:self.max_gen_tokens])
        self.generated = []
        self.gen_step = 0
        self.round_correct = 0
        self._generate_options()

    def _generate_options(self) -> None:
        if self.gen_step >= len(self.target):
            return

        correct = self.target[self.gen_step]
        self.correct_idx = random.randint(0, 4)

        # Build distractors from vocab, excluding correct answer
        distractors = [w for w in ALL_VOCAB if w != correct]
        random.shuffle(distractors)

        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            elif distractors:
                self.options.append(distractors.pop())
            else:
                self.options.append(f"unknown{i}")

    def get_problem_tokens(self) -> list[str]:
        # Context = prompt + already generated tokens + "?"
        return self.prompt + self.generated + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.prompt + self.generated

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.total_count += 1
        correct = (action == self.correct_idx)
        chosen_token = self.options[action]

        if correct:
            self.correct_count += 1
            self.round_correct += 1
            self.streak += 1
            reward = 2.0
        else:
            self.streak = 0
            reward = -1.0

        # Autoregressive: append chosen token (even if wrong)
        self.generated.append(chosen_token)
        self.gen_step += 1

        # Check if this generation round is done
        if self.gen_step >= len(self.target):
            self.round += 1
            if self.round >= self.max_rounds:
                self._episode_done = True
            else:
                self._start_new_round()
        else:
            self._generate_options()

        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "streak": self.streak,
            "accuracy": accuracy,
            "score": self.correct_count,
        }

        return torch.zeros(self.OBS_SIZE), reward, self._episode_done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
