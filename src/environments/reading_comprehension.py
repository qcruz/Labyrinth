"""
Reading Comprehension — Recall-based questions from book chapters.

After the WM absorbs a chapter, the AN answers MC questions testing
whether the content was retained:
  1. Word presence: "Which word appeared in this passage?"
  2. Co-occurrence: "Which word appeared near [token]?"
  3. Character/name recall: "Which name appeared in this chapter?"

Uses ControlEnv with optionState. Questions generated programmatically
from the actual book text — no external question sources.

Books loaded from data/book_library/ (Gutenberg fiction, chapter-segmented JSON).
"""

import json
import os
import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

LIBRARY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                            "data", "book_library")

# Common words excluded from questions (too easy / uninformative)
STOP_WORDS = {
    "the", "a", "an", "is", "was", "were", "are", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "but", "or",
    "nor", "not", "so", "yet", "both", "either", "neither", "each",
    "every", "all", "any", "few", "more", "most", "other", "some", "such",
    "no", "only", "own", "same", "than", "too", "very", "just", "because",
    "if", "when", "while", "where", "how", "what", "which", "who", "whom",
    "this", "that", "these", "those", "i", "me", "my", "myself", "we",
    "our", "ours", "you", "your", "he", "him", "his", "she", "her", "it",
    "its", "they", "them", "their", "then", "there", "here", "up", "out",
    "about", "over", "again", "once", "also", "much", "even", "still",
    "said", "one", "two", "upon", "now", "well", "like", "know", "see",
    "come", "make", "go", "get", "take", "think", "say",
}

# Punctuation tokens to skip
PUNCT = set(".,;:!?-—–'\"()[]{}…")


def load_book_library() -> list[dict]:
    """Load all books from the library directory."""
    books = []
    if not os.path.isdir(LIBRARY_DIR):
        from src.tools.corpus_sources import excerpt_books
        return excerpt_books()
    for fname in sorted(os.listdir(LIBRARY_DIR)):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(LIBRARY_DIR, fname)) as f:
                    books.append(json.load(f))
            except (json.JSONDecodeError, OSError):
                continue
    if not books:
        from src.tools.corpus_sources import excerpt_books
        return excerpt_books()
    return books


def _content_words(tokens: list[str]) -> list[str]:
    """Filter to meaningful content words."""
    return [t for t in tokens if t not in STOP_WORDS and t not in PUNCT
            and len(t) > 2 and t.isalpha()]


def _is_name(token: str) -> bool:
    """Heuristic: original token was likely a proper name if it's longer and uncommon."""
    return len(token) > 3 and token.isalpha()


class ReadingComprehensionEnv(ControlEnv):
    """
    MC recall questions from book chapters.

    Each episode: pick a book + chapter, present passage context,
    then ask recall questions via optionState. Multiple rounds per episode.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4, passage_len: int = 40):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        # Scale passage length with difficulty
        if difficulty >= 6:
            passage_len = 80
        elif difficulty >= 4:
            passage_len = 60
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round
        self.passage_len = passage_len

        self._books: list[dict] = []
        self._distractor_pool: list[str] = []  # words from ALL books for distractors

        # Current state
        self._current_book: dict | None = None
        self._current_chapter: dict | None = None
        self._passage_tokens: list[str] = []
        self._passage_content: list[str] = []  # content words in passage
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._question_type: str = ""

        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)
        self._load_books()

    def _load_books(self):
        """Load book library and build distractor pool."""
        self._books = load_book_library()
        if not self._books:
            return

        # Build global distractor pool from all books
        all_words = set()
        for book in self._books:
            for ch in book.get("chapters", []):
                all_words.update(_content_words(ch["tokens"][:500]))
        self._distractor_pool = list(all_words)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._new_question()

    def _new_question(self):
        """Generate a new recall question from a random chapter passage."""
        if not self._books:
            # Fallback if no books loaded
            self.context_tokens = ["no", "books", "available"]
            self._answer_options = ["unknown"] * 5
            self._answer_correct_idx = 0
            return

        # Pick random book and chapter
        self._current_book = random.choice(self._books)
        chapters = self._current_book.get("chapters", [])
        if not chapters:
            self._current_book = self._books[0]
            chapters = self._current_book.get("chapters", [])

        self._current_chapter = random.choice(chapters)
        tokens = self._current_chapter["tokens"]

        # Pick a random passage window
        if len(tokens) > self.passage_len:
            start = random.randint(0, len(tokens) - self.passage_len)
            self._passage_tokens = tokens[start:start + self.passage_len]
        else:
            self._passage_tokens = list(tokens)

        self._passage_content = _content_words(self._passage_tokens)

        # Choose question type based on difficulty
        if self.difficulty <= 1:
            self._question_type = "word_presence"
        elif self.difficulty <= 2:
            self._question_type = random.choice(["word_presence", "cooccurrence"])
        elif self.difficulty <= 5:
            # D3-D5: all structured question types
            self._question_type = random.choice(
                ["word_presence", "cooccurrence", "next_word"])
        elif self.difficulty <= 8:
            # D6-D8: NL phrasing + all types
            self._question_type = random.choice(
                ["word_presence_nl", "cooccurrence_nl", "next_word_nl"])
        else:
            # D9-D10: hardest NL MC
            self._question_type = random.choice(
                ["word_presence_nl", "cooccurrence_nl", "next_word_nl"])

        self._build_question()
        self.steps_this_round = 0

    def _build_question(self):
        """Build MC options for the current question type."""
        base_type = self._question_type.replace("_nl", "")
        if base_type == "word_presence":
            self._build_word_presence()
        elif base_type == "cooccurrence":
            self._build_cooccurrence()
        elif base_type == "next_word":
            self._build_next_word()
        else:
            self._build_word_presence()
        # Apply NL wrapping for D6+ question types
        if self._question_type.endswith("_nl"):
            self._apply_nl_context()

    def _build_word_presence(self):
        """Which word appeared in this passage?"""
        if not self._passage_content:
            self._passage_content = ["unknown"]

        correct = random.choice(self._passage_content)

        # Distractors: words from other books/chapters not in this passage
        passage_set = set(self._passage_tokens)
        distractors = [w for w in self._distractor_pool
                       if w not in passage_set and w != correct]
        random.shuffle(distractors)
        distractors = distractors[:4]

        # Pad if needed
        while len(distractors) < 4:
            distractors.append(f"word{len(distractors)}")

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

        # Context: book title + passage preview + question
        title = self._current_book["title"].lower().split()[:3]
        preview = self._passage_tokens[:15]
        self.context_tokens = title + ["passage:"] + preview + ["which", "word", "appeared", "?"]
        self.working_buffer = list(preview)

    def _build_cooccurrence(self):
        """Which word appeared near [anchor]?"""
        if len(self._passage_content) < 3:
            return self._build_word_presence()

        # Pick an anchor word and find a neighbor
        anchor_idx = random.randint(2, len(self._passage_tokens) - 3)
        anchor = self._passage_tokens[anchor_idx]
        if anchor in STOP_WORDS or anchor in PUNCT:
            return self._build_word_presence()

        # Neighbor: within 3 tokens of anchor, content word
        window = self._passage_tokens[max(0, anchor_idx - 3):anchor_idx + 4]
        neighbors = [t for t in window if t != anchor and t not in STOP_WORDS
                     and t not in PUNCT and len(t) > 2]
        if not neighbors:
            return self._build_word_presence()

        correct = random.choice(neighbors)
        passage_set = set(self._passage_tokens)
        distractors = [w for w in self._distractor_pool
                       if w not in passage_set and w != correct]
        random.shuffle(distractors)
        distractors = distractors[:4]
        while len(distractors) < 4:
            distractors.append(f"word{len(distractors)}")

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

        title = self._current_book["title"].lower().split()[:3]
        self.context_tokens = title + ["near", anchor, "which", "word", "?"]
        self.working_buffer = [anchor]

    def _build_next_word(self):
        """What word comes next after [context]?"""
        tokens = self._passage_tokens
        if len(tokens) < 10:
            return self._build_word_presence()

        # Pick a position and use preceding tokens as context
        pos = random.randint(5, len(tokens) - 2)
        context_window = tokens[pos - 4:pos]
        correct = tokens[pos]

        if correct in PUNCT or correct in STOP_WORDS:
            return self._build_word_presence()

        distractors = [w for w in self._distractor_pool if w != correct]
        random.shuffle(distractors)
        distractors = distractors[:4]
        while len(distractors) < 4:
            distractors.append(f"word{len(distractors)}")

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

        title = self._current_book["title"].lower().split()[:3]
        self.context_tokens = title + ["next:"] + context_window + ["?"]
        self.working_buffer = list(context_window)

    def _apply_nl_context(self):
        """Wrap structured context in natural language for D6+."""
        base_type = self._question_type.replace("_nl", "")
        title = self._current_book["title"].lower().split()[:3] if self._current_book else []
        preview = self._passage_tokens[:15]
        if base_type == "word_presence":
            self.context_tokens = (["from", "the", "passage"] + title +
                                   preview + ["which", "of", "these", "words",
                                   "appeared", "in", "the", "text", "?"])
        elif base_type == "cooccurrence":
            anchor = self.working_buffer[0] if self.working_buffer else "?"
            self.context_tokens = (["in", "the", "passage"] + title +
                                   ["which", "word", "appeared", "near",
                                   anchor, "in", "the", "text", "?"])
        elif base_type == "next_word":
            ctx_words = self.working_buffer[-4:] if self.working_buffer else []
            self.context_tokens = (["in", "the", "passage"] + title +
                                   ["what", "word", "comes", "after"] +
                                   ctx_words + ["?"])

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if len(self.working_buffer) <= 3 and opt == CTRL_RETRIEVE:
                return i
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]
        info["question_type"] = self._question_type
        info["book"] = self._current_book["title"] if self._current_book else ""

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 1.0
        else:
            self.streak = 0
            reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _do_retrieve(self, info: dict) -> float:
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-5:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=15)
            for token, score in pivots:
                if token not in exclude and len(token) > 1 and not token.startswith("<"):
                    new_tokens.append(token)
                    exclude.add(token)
                if len(new_tokens) >= 4:
                    break
        except Exception:
            pass

        if len(new_tokens) < 3 and seed_tokens:
            for seed in seed_tokens:
                sid = self._wm.vocab.get(seed)
                if sid is None:
                    continue
                for nb_id in list(self._wm._neighbors.get(sid, set()))[:6]:
                    nb = self._wm.reverse_vocab.get(nb_id)
                    if nb and nb not in exclude and len(nb) > 1 and not nb.startswith("<"):
                        new_tokens.append(nb)
                        exclude.add(nb)
                    if len(new_tokens) >= 4:
                        break
                if len(new_tokens) >= 4:
                    break

        self.working_buffer.extend(new_tokens)
        self.context_tokens = self.context_tokens[:-1] + ["context:"] + self.working_buffer[-5:] + ["?"]
        info["retrieved"] = new_tokens
        return -0.1

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        return obs, reward, done, info
