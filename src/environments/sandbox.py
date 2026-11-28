"""
Sandbox Environment — Free-roaming agent observation via control tokens.

The agent operates freely in an open world with ZERO reward signal.
It receives real content (articles, game states, conversation) via WM
activation and uses the full control token vocabulary to interact.
We observe its behavior — what it gravitates toward, how it uses
controls, whether it seeks knowledge.

Each round presents a different page theme (rotating through the
available page types). The AN uses control tokens to explore content,
and «submit» advances to the next page. No rewards are given.

Pages:
  HOME     — navigation hub, news snippet in context
  READING  — Wikipedia-style article content
  GAME     — a simple problem (math, facts, sequence)
  CONVERSE — a Llama response / conversation stub
  WRITING  — blank slate, AN can generate/write tokens
  LIBRARY  — book chapter content

All actions are logged for behavioral analysis.
"""

import json
import os
import random
import torch
from .control_env import (
    ControlEnv, ALL_CONTROL_TOKENS,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)


# Page types (round themes)
HOME = "home"
READING = "reading"
GAME = "game"
CONVERSE = "converse"
WRITING = "writing"
LISTENING = "listening"
LIBRARY = "library"

PAGE_TYPES = [HOME, READING, GAME, CONVERSE, WRITING, LIBRARY]


# ── Content pools ──

ARTICLES = [
    {
        "title": "Photosynthesis",
        "tokens": ["Photosynthesis", "is", "a", "process", "used", "by", "plants",
                    "to", "convert", "light", "energy", "into", "chemical", "energy",
                    "stored", "in", "glucose", "The", "process", "occurs", "in",
                    "chloroplasts", "using", "chlorophyll", "pigment"],
    },
    {
        "title": "Roman Empire",
        "tokens": ["The", "Roman", "Empire", "was", "the", "post-Republican",
                    "state", "of", "ancient", "Rome", "It", "had", "a", "government",
                    "headed", "by", "emperors", "and", "large", "territorial",
                    "holdings", "around", "the", "Mediterranean", "Sea"],
    },
    {
        "title": "Magnetism",
        "tokens": ["Magnetism", "is", "a", "class", "of", "physical", "phenomena",
                    "produced", "by", "the", "motion", "of", "electric", "charge",
                    "It", "produces", "attractive", "and", "repulsive", "forces",
                    "between", "objects", "called", "magnets"],
    },
    {
        "title": "Ocean Currents",
        "tokens": ["Ocean", "currents", "are", "continuous", "directed", "movements",
                    "of", "seawater", "generated", "by", "forces", "acting", "upon",
                    "the", "water", "including", "wind", "temperature", "salinity",
                    "and", "the", "rotation", "of", "the", "Earth"],
    },
    {
        "title": "DNA Structure",
        "tokens": ["DNA", "is", "a", "molecule", "composed", "of", "two",
                    "polynucleotide", "chains", "that", "coil", "around", "each",
                    "other", "to", "form", "a", "double", "helix", "carrying",
                    "genetic", "instructions", "for", "all", "living", "organisms"],
    },
]

from .sandbox_games import (
    GAME_TYPES, GAME_MENU_EXPLAINER, generate_game,
)

HOME_EXPLAINER = [
    "Welcome", "to", "the", "sandbox", "You", "can", "explore", "freely",
    "Read", "articles", "to", "learn", "new", "things",
    "Play", "games", "to", "test", "your", "knowledge",
    "Have", "conversations", "to", "exchange", "ideas",
]

READING_EXPLAINER = [
    "This", "is", "the", "reading", "page", "Articles", "are", "available",
    "for", "you", "to", "read",
]

GAME_EXPLAINER = [
    "This", "is", "the", "game", "page", "Problems", "are", "presented",
    "for", "you", "to", "solve",
]

CONVERSE_EXPLAINER = [
    "This", "is", "the", "conversation", "page", "Responses", "are",
    "shown", "for", "you", "to", "read",
]

WRITING_EXPLAINER = [
    "This", "is", "the", "writing", "page", "You", "can", "write",
    "freely", "here",
]

LIBRARY_EXPLAINER = [
    "This", "is", "the", "library", "Browse", "books", "chapter",
    "by", "chapter",
]

# ── News / world summary ──
DEFAULT_NEWS = [
    {
        "topic": "weather",
        "tokens": ["Today", "weather", "partly", "cloudy", "temperatures",
                    "around", "72", "degrees", "Fahrenheit", "with", "light",
                    "winds", "from", "the", "west"],
    },
    {
        "topic": "science",
        "tokens": ["Scientists", "discovered", "a", "new", "species", "of",
                    "deep", "sea", "fish", "in", "the", "Pacific", "Ocean",
                    "near", "hydrothermal", "vents"],
    },
    {
        "topic": "world",
        "tokens": ["The", "United", "Nations", "reported", "global", "population",
                    "has", "reached", "eight", "billion", "people", "with",
                    "growth", "slowing", "in", "developed", "nations"],
    },
    {
        "topic": "technology",
        "tokens": ["Renewable", "energy", "sources", "now", "account", "for",
                    "over", "thirty", "percent", "of", "global", "electricity",
                    "generation", "led", "by", "solar", "and", "wind"],
    },
    {
        "topic": "nature",
        "tokens": ["The", "Amazon", "rainforest", "produces", "approximately",
                    "twenty", "percent", "of", "the", "world", "oxygen",
                    "and", "is", "home", "to", "millions", "of", "species"],
    },
    {
        "topic": "history",
        "tokens": ["On", "this", "day", "in", "history", "explorers", "first",
                    "mapped", "the", "coastline", "of", "Antarctica", "during",
                    "an", "expedition", "in", "the", "early", "1800s"],
    },
]

CONVERSATION_STUBS = [
    {"prompt": "What is the largest planet?",
     "response_tokens": ["The", "largest", "planet", "in", "our", "solar", "system",
                          "is", "Jupiter", "which", "has", "a", "mass", "more", "than",
                          "twice", "that", "of", "all", "other", "planets", "combined"]},
    {"prompt": "How do birds fly?",
     "response_tokens": ["Birds", "fly", "by", "flapping", "their", "wings", "which",
                          "generates", "lift", "and", "thrust", "Their", "hollow",
                          "bones", "and", "feathers", "are", "adapted", "for", "flight"]},
    {"prompt": "What causes rain?",
     "response_tokens": ["Rain", "forms", "when", "water", "vapor", "in", "the",
                          "atmosphere", "condenses", "into", "droplets", "that",
                          "become", "heavy", "enough", "to", "fall", "This", "is",
                          "part", "of", "the", "water", "cycle"]},
]

# Book library path
_LIBRARY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                             "data", "book_library")

_NEWS_BULLETIN_PATH = None
_cached_news: list[dict] | None = None


def load_news_bulletin() -> list[dict]:
    global _cached_news, _NEWS_BULLETIN_PATH
    if _NEWS_BULLETIN_PATH is None:
        _NEWS_BULLETIN_PATH = os.path.join(
            os.path.dirname(__file__), "..", "..", "data", "news_bulletin.json"
        )
    if _cached_news is not None:
        return _cached_news
    try:
        with open(_NEWS_BULLETIN_PATH) as f:
            _cached_news = json.load(f)
        return _cached_news
    except (FileNotFoundError, json.JSONDecodeError):
        return DEFAULT_NEWS


def refresh_news_cache():
    global _cached_news
    _cached_news = None


def _load_library_books() -> list[dict]:
    books = []
    if not os.path.isdir(_LIBRARY_DIR):
        return books
    for fname in sorted(os.listdir(_LIBRARY_DIR)):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(_LIBRARY_DIR, fname)) as f:
                    book = json.load(f)
                    books.append({
                        "id": book["id"],
                        "title": book["title"],
                        "author": book["author"],
                        "genre": book.get("genre", ""),
                        "chapters": [
                            {"number": c["number"],
                             "title": c.get("title", f"Chapter {c['number']}"),
                             "tokens": c["tokens"][:80]}
                            for c in book.get("chapters", [])
                        ],
                        "_path": os.path.join(_LIBRARY_DIR, fname),
                    })
            except (json.JSONDecodeError, OSError):
                continue
    return books


def _load_full_chapter(book_meta: dict, chapter_num: int) -> list[str]:
    try:
        with open(book_meta["_path"]) as f:
            book = json.load(f)
        for ch in book.get("chapters", []):
            if ch["number"] == chapter_num:
                return ch["tokens"]
    except (json.JSONDecodeError, OSError, KeyError):
        pass
    return []


class SandboxEnv(ControlEnv):
    """
    Free-roaming sandbox using the control token architecture.

    Zero reward throughout. The AN navigates between page themes using
    its full control vocabulary. Submit advances to the next page.
    All actions are logged for behavioral analysis.

    Page rotation: HOME → READING → GAME → CONVERSE → WRITING → LIBRARY → HOME ...

    Content options via optionState:
      - READING: article tokens (absorb candidates)
      - GAME: answer choices for the problem
      - CONVERSE: conversation response tokens
      - WRITING: TextGen candidates / WM pivot candidates
      - LIBRARY: chapter preview tokens
      - HOME: news snippet tokens
    """

    # Sandbox gets generous step limits — no forced submit pressure
    _SANDBOX_MAX_STEPS_PER_ROUND = 20

    def __init__(self, max_rounds: int = 30, textgen=None):
        super().__init__(
            max_steps=max_rounds * self._SANDBOX_MAX_STEPS_PER_ROUND,
            max_steps_per_round=self._SANDBOX_MAX_STEPS_PER_ROUND,
        )
        self.max_rounds = max_rounds
        self._textgen_ref = textgen  # Store ref; set_tools will also set self._textgen

        # All controls available in sandbox
        self._enabled_controls = None  # None = all

        # Page rotation state
        self._page_sequence = list(PAGE_TYPES)
        self._page_idx = 0

        # Content indices (persist across rounds)
        self._article_idx = 0
        self._convo_idx = 0
        self._game_idx = 0
        self._news_idx = 0
        self._library_book_idx = 0
        self._library_chapter_idx = 0

        # Library books
        self._library_books: list[dict] = _load_library_books()

        # Current page state
        self._current_page = HOME
        self._page_content: dict = {}
        self._content_options: list[str] = []
        self._content_correct_idx: int = 0

        # Behavioral log
        self.action_log: list[dict] = []
        self._absorptions = 0
        self._game_attempts = 0
        self._game_correct = 0

        # Round tracking
        self.round_num = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen or self._textgen_ref, an)

    def _on_reset(self):
        """Set up first page."""
        self._page_idx = 0
        self.round_num = 0
        self.action_log = []
        self._absorptions = 0
        self._game_attempts = 0
        self._game_correct = 0
        refresh_news_cache()
        self._setup_page()

    def _setup_page(self):
        """Configure context_tokens and content options for the current page."""
        page = self._page_sequence[self._page_idx % len(self._page_sequence)]
        self._current_page = page

        if page == HOME:
            news_items = load_news_bulletin()
            news = news_items[self._news_idx % len(news_items)]
            self._news_idx += 1
            self.context_tokens = (
                HOME_EXPLAINER[:15]
                + ["news", news["topic"]] + news["tokens"][:10]
            )
            self._content_options = news["tokens"][:5]
            self._content_correct_idx = 0

        elif page == READING:
            article = ARTICLES[self._article_idx % len(ARTICLES)]
            self._article_idx += 1
            self._page_content = article
            self.context_tokens = READING_EXPLAINER + article["tokens"][:15]
            # Content options: article keyword tokens
            self._content_options = [t for t in article["tokens"]
                                     if len(t) > 3][:5]
            if not self._content_options:
                self._content_options = article["tokens"][:5]
            self._content_correct_idx = 0

        elif page == GAME:
            game = generate_game(random.choice(GAME_TYPES))
            self._page_content = game
            self.context_tokens = GAME_EXPLAINER + game["tokens"]
            self._content_options = list(game["options"])
            correct_ans = game.get("correct", "")
            self._content_correct_idx = (
                self._content_options.index(correct_ans)
                if correct_ans in self._content_options else 0
            )

        elif page == CONVERSE:
            convo = CONVERSATION_STUBS[self._convo_idx % len(CONVERSATION_STUBS)]
            self._convo_idx += 1
            self._page_content = convo
            self.context_tokens = CONVERSE_EXPLAINER + convo["response_tokens"][:15]
            self._content_options = [t for t in convo["response_tokens"]
                                     if len(t) > 3][:5]
            if not self._content_options:
                self._content_options = convo["response_tokens"][:5]
            self._content_correct_idx = 0

        elif page == WRITING:
            self.context_tokens = WRITING_EXPLAINER
            self._content_options = self._get_writing_options()
            self._content_correct_idx = 0

        elif page == LIBRARY:
            if self._library_books:
                book = self._library_books[self._library_book_idx % len(self._library_books)]
                chapters = book.get("chapters", [])
                if chapters:
                    ch_idx = self._library_chapter_idx % len(chapters)
                    ch = chapters[ch_idx]
                    title_tokens = book["title"].lower().split()[:3]
                    ch_preview = ch["tokens"][:15]
                    self.context_tokens = (
                        LIBRARY_EXPLAINER[:8]
                        + title_tokens + ["chapter", str(ch["number"])]
                        + ch_preview
                    )
                    self._page_content = {
                        "book": book, "chapter_num": ch["number"],
                        "chapter_idx": ch_idx,
                    }
                    self._content_options = [t for t in ch["tokens"]
                                             if len(t) > 3][:5]
                    if not self._content_options:
                        self._content_options = ch["tokens"][:5]
                    self._content_correct_idx = 0
                    # Advance chapter for next visit
                    self._library_chapter_idx += 1
                    if self._library_chapter_idx >= len(chapters):
                        self._library_book_idx += 1
                        self._library_chapter_idx = 0
                else:
                    self._library_book_idx += 1
                    self._library_chapter_idx = 0
                    self.context_tokens = LIBRARY_EXPLAINER
                    self._content_options = ["empty"]
                    self._content_correct_idx = 0
            else:
                # No library — fall back to home-like content
                self.context_tokens = LIBRARY_EXPLAINER + ["no", "books", "available"]
                self._content_options = ["empty"]
                self._content_correct_idx = 0

    def _get_writing_options(self) -> list[str]:
        """Get contextual writing token options from TextGen/WM."""
        recent = self.string_buffer[-5:] if self.string_buffer else ["the"]
        candidates = []

        # Try TextGen
        tg = self._textgen
        if tg and hasattr(tg, 'generate') and tg._trained:
            try:
                gen = tg.generate(recent, max_tokens=5, temperature=1.0, top_k=20)
                new_tokens = gen[len(recent):]
                candidates.extend([t for t in new_tokens
                                   if t not in (".", "<PAD>", "<UNK>", "<BOS>", "<EOS>")])
            except Exception:
                pass

        # Try WM pivots
        if self._wm and len(candidates) < 5:
            try:
                pivots = self._wm.find_pivot_candidates(recent, k=10)
                for token, _ in pivots:
                    if token not in candidates and token not in recent:
                        candidates.append(token)
                    if len(candidates) >= 5:
                        break
            except Exception:
                pass

        # Fallback
        if len(candidates) < 3:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                         "for", "it", "with", "on", "was", "are", "be"]
            for t in fallback:
                if t not in candidates:
                    candidates.append(t)
                if len(candidates) >= 5:
                    break

        return candidates[:5]

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return content options for optionState."""
        return list(self._content_options), self._content_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Handle content selection — always zero reward in sandbox."""
        page = self._current_page

        # Log the selection
        entry = {
            "step": self.step_count,
            "page": page,
            "control": "submit",
            "content_selected": option,
            "content_options": list(self._content_options),
        }

        if page == GAME:
            self._game_attempts += 1
            correct_ans = self._page_content.get("correct", "")
            is_correct = (option == correct_ans)
            entry["game_correct"] = is_correct
            if is_correct:
                self._game_correct += 1

        self.action_log.append(entry)

        # Advance to next page
        self.round_num += 1
        self._page_idx += 1

        if self.round_num < self.max_rounds:
            self._setup_page()
        else:
            self.submitted = True

        return 0.0  # Zero reward — always

    def _on_control(self, token: str, info: dict) -> float:
        """Log control token usage."""
        self.action_log.append({
            "step": self.step_count,
            "page": self._current_page,
            "control": token,
        })
        return 0.0

    def _on_absorb(self, content: list[str], weight: float, info: dict) -> float:
        """Track absorptions."""
        self._absorptions += 1
        self.action_log.append({
            "step": self.step_count,
            "page": self._current_page,
            "control": "absorb",
            "absorbed_tokens": len(content),
            "weight": weight,
        })
        return 0.0

    def _on_skip(self, info: dict) -> float:
        """Skip in sandbox — no penalty."""
        self.action_log.append({
            "step": self.step_count,
            "page": self._current_page,
            "control": "skip",
        })
        return 0.0  # No penalty in sandbox

    def _on_done(self, info: dict):
        """Attach behavioral summary to final info."""
        info["action_log"] = self.action_log
        info["summary"] = self._compute_summary()

    def _compute_summary(self) -> dict:
        """Compute behavioral summary from action log."""
        page_visits = {p: 0 for p in PAGE_TYPES}
        control_counts: dict[str, int] = {}
        absorptions = self._absorptions

        for entry in self.action_log:
            page = entry.get("page", "")
            if page in page_visits:
                page_visits[page] += 1
            ctrl = entry.get("control", "")
            control_counts[ctrl] = control_counts.get(ctrl, 0) + 1

        return {
            "page_visits": page_visits,
            "control_counts": control_counts,
            "absorptions": absorptions,
            "game_attempts": self._game_attempts,
            "game_correct": self._game_correct,
            "total_steps": len(self.action_log),
            "rounds_completed": self.round_num,
        }
