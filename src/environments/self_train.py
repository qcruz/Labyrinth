"""
SelfTrain — AN-directed learning environment via control tokens.

The agent chooses WHAT to learn by selecting topics, reading content,
and deciding what to absorb into WM. Evaluated on whether absorption
improved accuracy on related questions.

Flow per round:
  1. AN sees topic options (e.g., "chemistry", "geography", "animals")
  2. AN picks a topic via optionState
  3. Content from that topic appears in context (corpus passage)
  4. AN can retrieve, review, absorb (selective WM learning)
  5. Mini-quiz: question related to absorbed content
  6. Reward based on quiz accuracy — incentivizes absorbing useful content

Difficulty levels:
  D1: Quiz question directly from absorbed passage (verbatim recall)
  D2: Quiz requires combining absorbed content with existing WM knowledge
  D3: AN sees only topic names (no passage preview), must pick blindly

This environment tests self-directed learning — the agent learns to
choose topics that fill WM gaps and absorb strategically.

Actions: Control tokens only. Content selection via optionState.
"""

import json
import os
import random
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_SKIP,
)


# Topic pools with associated corpus keywords
TOPIC_POOLS = {
    "chemistry": ["element", "atom", "molecule", "chemical", "reaction",
                   "bond", "electron", "proton", "compound", "acid"],
    "physics": ["force", "energy", "mass", "velocity", "momentum",
                "gravity", "light", "wave", "particle", "quantum"],
    "biology": ["cell", "organism", "species", "evolution", "gene",
                "protein", "dna", "ecosystem", "photosynthesis", "membrane"],
    "geography": ["continent", "ocean", "mountain", "river", "climate",
                   "population", "capital", "island", "desert", "forest"],
    "history": ["war", "empire", "revolution", "dynasty", "civilization",
                "treaty", "century", "king", "republic", "colony"],
    "astronomy": ["planet", "star", "galaxy", "orbit", "solar",
                   "universe", "telescope", "comet", "nebula", "moon"],
    "math_concepts": ["equation", "function", "variable", "theorem",
                       "proof", "integer", "fraction", "geometry", "algebra",
                       "calculus"],
    "animals": ["mammal", "reptile", "bird", "fish", "insect",
                "predator", "habitat", "migration", "extinction", "species"],
    "technology": ["computer", "algorithm", "network", "software", "data",
                    "processor", "memory", "circuit", "digital", "binary"],
    "earth_science": ["volcano", "earthquake", "plate", "erosion", "mineral",
                       "fossil", "sediment", "atmosphere", "glacier", "tectonic"],
}


def _load_corpus_sequences() -> list[list[str]]:
    """Load corpus sequences."""
    corpus_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "data", "text_corpus", "corpus.json")
    if not os.path.exists(corpus_path):
        return []
    with open(corpus_path) as f:
        data = json.load(f)
    return data.get("sequences", [])


_CORPUS_CACHE: list[list[str]] | None = None


def _get_corpus() -> list[list[str]]:
    global _CORPUS_CACHE
    if _CORPUS_CACHE is None:
        _CORPUS_CACHE = _load_corpus_sequences()
    return _CORPUS_CACHE


def _find_topic_passages(topic: str, max_passages: int = 5) -> list[list[str]]:
    """Find corpus sequences related to a topic."""
    keywords = TOPIC_POOLS.get(topic, [])
    if not keywords:
        return []

    corpus = _get_corpus()
    keyword_set = set(k.lower() for k in keywords)
    matches = []

    for seq in corpus:
        seq_lower = set(t.lower() for t in seq)
        overlap = seq_lower & keyword_set
        if len(overlap) >= 2:  # at least 2 keyword matches
            matches.append((len(overlap), seq))

    # Sort by relevance (most keyword matches first)
    matches.sort(key=lambda x: x[0], reverse=True)
    return [seq for _, seq in matches[:max_passages]]


def _make_quiz_from_passage(
    passage: list[str], topic_keywords: list[str]
) -> tuple[list[str], str, list[str]] | None:
    """Create a fill-in-the-blank quiz from an absorbed passage.

    Returns (question_context, correct_answer, distractors) or None.
    """
    # Find a content-rich token in the passage to quiz on
    candidates = []
    for i, token in enumerate(passage):
        if (len(token) >= 3 and token.lower() not in {
            "the", "and", "for", "are", "was", "were", "with", "that",
            "this", "from", "has", "had", "have", "not", "but", "its",
            "can", "will", "been", "also", "into", "than", "which",
        } and any(c.isalpha() for c in token)):
            # Prefer topic-related tokens
            weight = 3 if token.lower() in set(k.lower() for k in topic_keywords) else 1
            candidates.extend([(i, token)] * weight)

    if not candidates:
        return None

    gap_idx, correct = random.choice(candidates)

    # Build question context
    question = list(passage)
    question[gap_idx] = "___"

    # Distractors: other content tokens from corpus
    corpus = _get_corpus()
    distractors = set()
    for seq in random.sample(corpus, min(50, len(corpus))):
        for t in seq:
            if (len(t) >= 3 and t != correct
                    and any(c.isalpha() for c in t)
                    and t.lower() not in {"the", "and", "for", "are", "was"}):
                distractors.add(t)
            if len(distractors) >= 10:
                break
        if len(distractors) >= 10:
            break

    return question, correct, list(distractors)[:8]


class SelfTrainEnv(ControlEnv):
    """
    Self-directed learning environment.

    Each round: pick topic → read passage → absorb → quiz.
    Reward comes from quiz accuracy, incentivizing strategic absorption.
    """

    # Phases within a round
    PHASE_TOPIC = "topic"       # picking a topic
    PHASE_STUDY = "study"       # reading/absorbing passage
    PHASE_QUIZ = "quiz"         # answering quiz question

    def __init__(self, difficulty: int = 1, max_rounds: int = 30,
                 max_steps_per_round: int = 8):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = max(1, min(3, difficulty))
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self._phase = self.PHASE_TOPIC
        self._current_topic: str = ""
        self._passage: list[str] = []
        self._quiz_question: list[str] = []
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self._absorbed_this_round = False

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_round()

    def _new_round(self):
        """Start a new topic selection round."""
        self.steps_this_round = 0
        self._phase = self.PHASE_TOPIC
        self._absorbed_this_round = False

        # Pick 5 random topics as options
        topics = list(TOPIC_POOLS.keys())
        random.shuffle(topics)
        self._topic_options = topics[:5]

        if self.difficulty >= 3:
            # D3: just topic names, no preview
            self.context_tokens = ["choose", "a", "topic", "to", "study", "?"]
        else:
            # D1-D2: show topic names in context
            self.context_tokens = ["choose", "topic", ":"] + self._topic_options + ["?"]

        self.working_buffer = list(self.context_tokens)

        # Pre-select correct idx (topic selection has no "correct" answer,
        # but we need it for the optionState mechanism)
        self._answer_correct_idx = 0  # any choice is valid
        self._answer_options = list(self._topic_options)

    def _start_study_phase(self, topic: str):
        """Load passage for selected topic and enter study phase."""
        self._current_topic = topic
        self._phase = self.PHASE_STUDY

        passages = _find_topic_passages(topic)
        if passages:
            self._passage = random.choice(passages)
        else:
            # Fallback: random corpus passage
            corpus = _get_corpus()
            self._passage = random.choice(corpus) if corpus else ["no", "content"]

        # Show passage in context for study
        self.context_tokens = ["topic", ":", topic, "|"] + list(self._passage)
        self.working_buffer = list(self._passage)

    def _start_quiz_phase(self):
        """Create quiz from studied passage."""
        self._phase = self.PHASE_QUIZ
        keywords = TOPIC_POOLS.get(self._current_topic, [])

        quiz = _make_quiz_from_passage(self._passage, keywords)
        if quiz is None:
            # Fallback: skip to next round
            self.round_num += 1
            if self.round_num < self.max_rounds:
                self._new_round()
            else:
                self.submitted = True
            return

        question, correct, distractors = quiz

        self.context_tokens = ["quiz", ":"] + question
        self.working_buffer = list(question)

        # Build 5 options
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        pool = list(distractors)
        random.shuffle(pool)

        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(f"unknown_{i}")

    def _is_control_available(self, token: str) -> bool:
        if token == CTRL_SKIP:
            return False
        if token == CTRL_GENERATE:
            # Generate only in study phase
            return self._phase == self.PHASE_STUDY and super()._is_control_available(token)
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        if self._phase == self.PHASE_TOPIC:
            # Topic selection — any choice is "correct"
            return list(self._answer_options), self._answer_correct_idx
        elif self._phase == self.PHASE_QUIZ:
            return list(self._answer_options), self._answer_correct_idx
        else:
            # Study phase — no content options (use absorb/retrieve instead)
            return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        if self._phase == self.PHASE_TOPIC:
            # Topic selected — transition to study phase
            selected_topic = option if option in TOPIC_POOLS else self._topic_options[0]
            info["topic_selected"] = selected_topic
            self._start_study_phase(selected_topic)
            return 0.1  # small reward for making a choice

        elif self._phase == self.PHASE_STUDY:
            # During study, optionState→submit transitions to quiz
            self._start_quiz_phase()
            return 0.0

        else:
            # Quiz phase — grade the answer
            self.total_count += 1
            correct = (idx == self._answer_correct_idx)
            info["correct"] = correct
            info["selected"] = option
            info["expected"] = self._answer_options[self._answer_correct_idx]
            info["topic"] = self._current_topic
            info["absorbed"] = self._absorbed_this_round

            if correct:
                self.correct_count += 1
                # Bonus for absorbing before answering correctly
                reward = 2.0 + (0.5 if self._absorbed_this_round else 0.0)
            else:
                reward = -1.0

            self.round_num += 1
            if self.round_num < self.max_rounds:
                self._new_round()
            else:
                self.submitted = True

            return reward

    def _do_absorb(self, info: dict) -> float:
        """Override to track absorption for bonus reward."""
        reward = super()._do_absorb(info)
        self._absorbed_this_round = True
        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)

        if not done:
            reward += -0.02

            # Auto-transition from study to quiz after enough steps
            if (self._phase == self.PHASE_STUDY
                    and self.steps_this_round >= self.max_steps_per_round - 2):
                self._start_quiz_phase()

        return obs, reward, done, info
