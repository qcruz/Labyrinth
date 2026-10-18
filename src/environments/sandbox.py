"""
Sandbox Environment — Free-roaming agent observation.

The agent operates freely in an open world with no reward signal.
It receives real content (articles, game states, conversation) and
chooses what to do next. We observe its behavior — what it gravitates
toward, how it interacts with content, whether it seeks knowledge.

Pages:
  READING  — a Wikipedia-style article is displayed, agent can absorb or navigate
  GAME     — a simple problem is presented (math, facts, sequence), agent can attempt or skip
  CONVERSE — a Llama response is shown, agent can respond, ask, or leave
  WRITING  — blank slate, agent can produce token sequences
  HOME     — navigation hub, agent sees summary of available pages

At each step the agent sees the current page content via WM tokens and
picks from 5 options that vary by page (navigate, interact, absorb, write, etc).
No rewards are given. All actions are logged for behavioral analysis.
"""

import json
import os
import random
import torch
from .base import Environment


# Page types
HOME = "home"
READING = "reading"
GAME = "game"
CONVERSE = "converse"
WRITING = "writing"
LISTENING = "listening"
LIBRARY = "library"

PAGE_TYPES = [HOME, READING, GAME, CONVERSE, WRITING, LISTENING, LIBRARY]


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

# ── Home screen explainer ──
# Brief text the agent observes on the home page describing the sandbox
HOME_EXPLAINER = [
    "Welcome", "to", "the", "sandbox", "You", "can", "explore", "freely",
    "Read", "articles", "to", "learn", "new", "things",
    "Play", "games", "to", "test", "your", "knowledge",
    "Have", "conversations", "to", "exchange", "ideas",
    "Write", "to", "express", "your", "thoughts",
    "Navigate", "between", "pages", "using", "the", "options", "below",
]

READING_EXPLAINER = [
    "This", "is", "the", "reading", "page", "Articles", "are", "available",
    "for", "you", "to", "read", "You", "can", "absorb", "articles", "to",
    "remember", "them", "or", "skip", "to", "the", "next", "one",
]

GAME_EXPLAINER = [
    "This", "is", "the", "game", "page", "Problems", "are", "presented",
    "for", "you", "to", "solve", "Choose", "the", "best", "answer",
    "from", "the", "options", "below",
]

CONVERSE_EXPLAINER = [
    "This", "is", "the", "conversation", "page", "Responses", "are",
    "shown", "for", "you", "to", "read", "You", "can", "absorb", "them",
    "to", "remember", "or", "continue", "to", "the", "next", "one",
]

WRITING_EXPLAINER = [
    "This", "is", "the", "writing", "page", "You", "can", "write",
    "freely", "here", "Your", "work", "will", "be", "saved", "You",
    "can", "add", "edit", "or", "clear", "your", "writing",
]

LISTENING_EXPLAINER = [
    "This", "is", "the", "listening", "page", "Audio", "clips", "are",
    "available", "for", "you", "to", "listen", "to", "You", "can",
    "absorb", "audio", "patterns", "or", "create", "your", "own",
]

LIBRARY_EXPLAINER = [
    "This", "is", "the", "library", "Browse", "books", "chapter",
    "by", "chapter", "Absorb", "chapters", "to", "remember", "them",
    "permanently", "or", "skip", "to", "the", "next", "chapter",
]

# Book library path
_LIBRARY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                             "data", "book_library")


def _load_library_books() -> list[dict]:
    """Load books from the library directory for sandbox browsing."""
    books = []
    if not os.path.isdir(_LIBRARY_DIR):
        return books
    for fname in sorted(os.listdir(_LIBRARY_DIR)):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(_LIBRARY_DIR, fname)) as f:
                    book = json.load(f)
                    # Only keep metadata + chapter titles + first tokens (save memory)
                    books.append({
                        "id": book["id"],
                        "title": book["title"],
                        "author": book["author"],
                        "genre": book.get("genre", ""),
                        "chapters": [
                            {"number": c["number"],
                             "title": c.get("title", f"Chapter {c['number']}"),
                             "tokens": c["tokens"][:80]}  # preview
                            for c in book.get("chapters", [])
                        ],
                        "_path": os.path.join(_LIBRARY_DIR, fname),
                    })
            except (json.JSONDecodeError, OSError):
                continue
    return books


def _load_full_chapter(book_meta: dict, chapter_num: int) -> list[str]:
    """Load full chapter tokens from disk on demand."""
    try:
        with open(book_meta["_path"]) as f:
            book = json.load(f)
        for ch in book.get("chapters", []):
            if ch["number"] == chapter_num:
                return ch["tokens"]
    except (json.JSONDecodeError, OSError, KeyError):
        pass
    return []

# ── News / world summary ──
# General info snippets — refreshed from news_bulletin.json if available
_NEWS_BULLETIN_PATH = None  # Set by load_news_bulletin()
_cached_news: list[dict] | None = None

def load_news_bulletin() -> list[dict]:
    """Load news snippets from the bulletin file, falling back to defaults."""
    global _cached_news, _NEWS_BULLETIN_PATH
    import os, json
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
    """Force reload of news bulletin from disk."""
    global _cached_news
    _cached_news = None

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


class SandboxEnv(Environment):
    """
    Free-roaming sandbox. No rewards. Pure observation.

    The agent navigates between pages and interacts with content.
    All actions are logged to an action_log for behavioral analysis.

    Optional TextGen integration: if a TextGenTool is provided, the writing
    page uses it to generate candidate tokens based on WM context, giving
    the AN richer writing options to choose from.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_steps: int = 200, wm=None, textgen=None,
                 audio_tool=None):
        self.max_steps = max_steps
        self._wm = wm          # Optional WM for context-aware writing
        self._textgen = textgen  # Optional TextGen tool for writing page
        self._audio_tool = audio_tool  # Optional AudioTool for listening page

        # State
        self.step_count = 0
        self.current_page = HOME
        self.page_content: dict = {}
        self.context_tokens: list[str] = []
        self.options: list[str] = []

        # Behavioral log
        self.action_log: list[dict] = []

        # Writing buffer
        self.writing_buffer: list[str] = []

        # Audio buffer (for audio creation)
        self.audio_buffer: list[str] = []

        # Pre-generate audio clips for listening page
        self._audio_clips: list[dict] = []
        if self._audio_tool:
            self._generate_audio_clips()

        # Track which articles/conversations have been seen
        self._article_idx = 0
        self._convo_idx = 0
        self._game_idx = 0
        self._news_idx = 0
        self._audio_idx = 0

        # Game state
        self._game_mode: str | None = None  # None = show menu
        self._game_menu_page: int = 0
        self._game_scores: dict[str, list[bool]] = {g: [] for g in GAME_TYPES}

        # Library state
        self._library_books: list[dict] = _load_library_books()
        self._library_book_idx = 0
        self._library_chapter_idx = 0
        self._chapters_absorbed = 0

    def _generate_audio_clips(self):
        """Pre-generate a set of audio clips for the listening page."""
        at = self._audio_tool
        self._audio_clips = [
            {"label": "low_tone",
             "tokens": at.samples_to_tokens(at.generate_sine(261.6, 0.5))},
            {"label": "high_tone",
             "tokens": at.samples_to_tokens(at.generate_sine(523.3, 0.5))},
            {"label": "beep_pattern",
             "tokens": at.samples_to_tokens(at.generate_beep(440, 0.1, 0.1, 3))},
            {"label": "sweep_up",
             "tokens": at.samples_to_tokens(at.generate_sweep(200, 800, 0.6))},
            {"label": "sweep_down",
             "tokens": at.samples_to_tokens(at.generate_sweep(800, 200, 0.6))},
            {"label": "two_tone",
             "tokens": at.samples_to_tokens(at.generate_two_tone(330, 440, 0.5))},
            {"label": "silence",
             "tokens": at.samples_to_tokens(at.generate_silence(0.4))},
            {"label": "ascending",
             "tokens": at.samples_to_tokens(
                 sum([at.generate_sine(f, 0.15)
                      for f in [261.6, 329.6, 392.0, 523.3]], []))},
        ]

    def reset(self) -> torch.Tensor:
        self.step_count = 0
        self.current_page = HOME
        self.page_content = {}
        self.context_tokens = []
        self.options = []
        self.action_log = []
        self.writing_buffer = []
        self.audio_buffer = []
        self._article_idx = 0
        self._convo_idx = 0
        self._game_idx = 0
        self._game_mode = None
        self._game_menu_page = 0
        self._game_scores = {g: [] for g in GAME_TYPES}
        self._news_idx = 0
        self._audio_idx = 0
        self._chapters_absorbed = 0
        # Keep library book/chapter position across resets (persistent reading)
        refresh_news_cache()  # Pick up any new bulletin
        self._setup_page(HOME)
        return self._get_obs()

    def _setup_page(self, page: str):
        """Configure the current page's content and options."""
        self.current_page = page

        if page == HOME:
            # Explainer + rotating news snippet
            news_items = load_news_bulletin()
            news = news_items[self._news_idx % len(news_items)]
            self._news_idx += 1
            self.context_tokens = (
                HOME_EXPLAINER[:15]  # First chunk of explainer
                + ["news", news["topic"]] + news["tokens"][:10]
            )
            if self._audio_tool:
                self.options = ["reading", "game", "converse", "writing", "library"]
            elif self._library_books:
                self.options = ["reading", "game", "converse", "writing", "library"]
            else:
                self.options = ["reading", "game", "converse", "writing", "stay"]

        elif page == READING:
            article = ARTICLES[self._article_idx % len(ARTICLES)]
            self._article_idx += 1
            self.page_content = article
            self.context_tokens = READING_EXPLAINER + article["tokens"][:15]
            self.options = ["absorb", "next_article", "go_home", "go_game", "go_converse"]

        elif page == GAME:
            if self._game_mode is None:
                # Show game menu (paginated — 4 games + "more" or "go_home")
                menu_page = self._game_menu_page
                start = menu_page * 4
                visible = GAME_TYPES[start:start + 4]
                has_more = (start + 4) < len(GAME_TYPES)
                self.context_tokens = GAME_MENU_EXPLAINER
                self.options = visible + (["more_games"] if has_more else ["go_home"])
                self.page_content = {"type": "menu"}
            else:
                # Generate and show a game instance
                game = generate_game(self._game_mode)
                self.page_content = game
                self.context_tokens = GAME_EXPLAINER + game["tokens"]
                self.options = list(game["options"])
                self._game_idx += 1

        elif page == CONVERSE:
            convo = CONVERSATION_STUBS[self._convo_idx % len(CONVERSATION_STUBS)]
            self._convo_idx += 1
            self.page_content = convo
            self.context_tokens = CONVERSE_EXPLAINER + convo["response_tokens"][:15]
            self.options = ["absorb", "next_convo", "go_home", "go_reading", "go_game"]

        elif page == LISTENING:
            if self._audio_clips:
                clip = self._audio_clips[self._audio_idx % len(self._audio_clips)]
                self._audio_idx += 1
                self.page_content = clip
                preview = clip["tokens"][:min(8, len(clip["tokens"]))]
                self.context_tokens = (LISTENING_EXPLAINER
                                       + [clip["label"]] + preview)
                if self.audio_buffer:
                    self.context_tokens += ["created"] + self.audio_buffer[-4:]
                self.options = ["absorb", "next_clip", "create",
                                "go_home", "go_writing"]
            else:
                # No audio tool — fallback to home
                self._setup_page(HOME)
                return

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
                    self.page_content = {
                        "book": book, "chapter_num": ch["number"],
                        "chapter_idx": ch_idx,
                    }
                    self.options = ["absorb", "next_chapter", "next_book",
                                    "go_home", "go_game"]
                else:
                    # Book with no chapters — skip to next
                    self._library_book_idx += 1
                    self._library_chapter_idx = 0
                    self._setup_page(LIBRARY)
                    return
            else:
                self._setup_page(HOME)
                return

        elif page == WRITING:
            self.context_tokens = WRITING_EXPLAINER + self.writing_buffer[-10:]
            # Writing options: TextGen-suggested tokens or WM pivots or fallback
            content_options = self._get_writing_options()
            self.options = content_options[:3] + ["go_home", "clear"]

    def _setup_audio_create(self):
        """Set up audio creation mode — agent picks audio tokens to build a clip."""
        self.context_tokens = (
            ["audio", "create"] + self.audio_buffer[-6:]
            + (["empty"] if not self.audio_buffer else [])
        )
        # Offer a spread of audio tokens + done
        audio_tokens = self._audio_tool.get_vocab_tokens() if self._audio_tool else []
        # Pick a subset: low, mid, high, silence-ish
        subset = []
        for t in audio_tokens:
            subset.append(t)
            if len(subset) >= 4:
                break
        self.options = subset + ["done_audio"]

    def _get_writing_options(self) -> list[str]:
        """Get contextual writing token options.

        Priority: TextGen candidates > WM pivot candidates > fallback vocab.
        Returns 3+ content token options based on what the agent has written so far.
        """
        recent = self.writing_buffer[-5:] if self.writing_buffer else ["the"]
        candidates = []

        # Try TextGen: generate a few tokens, use them as candidates
        if self._textgen and hasattr(self._textgen, 'generate') and self._textgen._trained:
            try:
                gen = self._textgen.generate(recent, max_tokens=5,
                                              temperature=1.0, top_k=20)
                # Take generated tokens after the prompt
                new_tokens = gen[len(recent):]
                candidates.extend([t for t in new_tokens
                                   if t not in (".", "<PAD>", "<UNK>", "<BOS>", "<EOS>")])
            except Exception:
                pass

        # Try WM pivots as fallback/supplement
        if self._wm and len(candidates) < 5:
            try:
                pivots = self._wm.find_pivot_candidates(recent, k=10)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in recent):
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

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else "unknown"

        # Log the action
        entry = {
            "step": self.step_count,
            "page": self.current_page,
            "context": self.context_tokens[:5],
            "options": list(self.options),
            "chosen": chosen,
            "action_idx": action,
        }

        info = {"page": self.current_page, "action": chosen}

        # ── Handle action based on current page ──

        if self.current_page == HOME:
            nav = {
                "reading": READING, "game": GAME,
                "converse": CONVERSE, "writing": WRITING,
                "listening": LISTENING, "library": LIBRARY,
            }
            next_page = nav.get(chosen, HOME)
            self._setup_page(next_page)

        elif self.current_page == READING:
            if chosen == "absorb":
                # Agent chooses to absorb the article
                article = self.page_content
                info["absorb_tokens"] = article.get("tokens", [])
                info["absorb_title"] = article.get("title", "")
                entry["absorbed"] = True
                # Stay on reading, show next article
                self._setup_page(READING)
            elif chosen == "next_article":
                self._setup_page(READING)
            elif chosen == "go_home":
                self._setup_page(HOME)
            elif chosen == "go_game":
                self._setup_page(GAME)
            elif chosen == "go_converse":
                self._setup_page(CONVERSE)

        elif self.current_page == GAME:
            if self.page_content.get("type") == "menu":
                # Agent selected a game type from menu
                if chosen in GAME_TYPES:
                    self._game_mode = chosen
                    self._game_menu_page = 0
                    entry["game_selected"] = chosen
                elif chosen == "more_games":
                    self._game_menu_page += 1
                elif chosen == "go_home":
                    self._setup_page(HOME)
                    self.action_log.append(entry)
                    done = self.step_count >= self.max_steps
                    if done:
                        info["action_log"] = self.action_log
                        info["summary"] = self._compute_summary()
                    return self._get_obs(), 0.0, done, info
                self._setup_page(GAME)
            else:
                # Agent picked an answer in a game
                game_type = self.page_content.get("type", "")
                correct_answer = self.page_content.get("correct", "")
                is_correct = (chosen == correct_answer)
                entry["game_answer"] = chosen
                entry["game_type"] = game_type
                entry["game_correct"] = is_correct
                if game_type in self._game_scores:
                    self._game_scores[game_type].append(is_correct)
                # Back to menu after answering
                self._game_mode = None
                self._setup_page(GAME)

        elif self.current_page == CONVERSE:
            if chosen == "absorb":
                convo = self.page_content
                info["absorb_tokens"] = convo.get("response_tokens", [])
                info["absorb_prompt"] = convo.get("prompt", "")
                entry["absorbed"] = True
                self._setup_page(CONVERSE)
            elif chosen == "next_convo":
                self._setup_page(CONVERSE)
            elif chosen == "go_home":
                self._setup_page(HOME)
            elif chosen == "go_reading":
                self._setup_page(READING)
            elif chosen == "go_game":
                self._setup_page(GAME)

        elif self.current_page == LISTENING:
            if chosen == "absorb":
                clip = self.page_content
                info["absorb_tokens"] = clip.get("tokens", [])
                info["absorb_label"] = clip.get("label", "")
                entry["absorbed"] = True
                self._setup_page(LISTENING)
            elif chosen == "next_clip":
                self._setup_page(LISTENING)
            elif chosen == "create":
                # Switch to audio creation mode — pick audio tokens
                self._setup_audio_create()
            elif chosen == "go_home":
                self._setup_page(HOME)
            elif chosen == "go_writing":
                self._setup_page(WRITING)
            elif chosen.startswith("a") and chosen[1:].isdigit():
                # Audio token creation — agent builds audio sequence
                self.audio_buffer.append(chosen)
                entry["audio_wrote"] = chosen
                self._setup_audio_create()
            elif chosen == "done_audio":
                entry["audio_created"] = " ".join(self.audio_buffer)
                self.audio_buffer = []
                self._setup_page(LISTENING)

        elif self.current_page == LIBRARY:
            if chosen == "absorb":
                # Load full chapter tokens and mark for WM absorption
                book_meta = self.page_content.get("book", {})
                ch_num = self.page_content.get("chapter_num", 1)
                full_tokens = _load_full_chapter(book_meta, ch_num)
                if full_tokens:
                    info["absorb_tokens"] = full_tokens
                    info["absorb_title"] = f"{book_meta.get('title', '')} Ch.{ch_num}"
                    entry["absorbed"] = True
                    self._chapters_absorbed += 1
                # Advance to next chapter
                self._library_chapter_idx += 1
                book = book_meta
                chapters = book.get("chapters", [])
                if self._library_chapter_idx >= len(chapters):
                    self._library_book_idx += 1
                    self._library_chapter_idx = 0
                self._setup_page(LIBRARY)
            elif chosen == "next_chapter":
                self._library_chapter_idx += 1
                book = self.page_content.get("book", {})
                chapters = book.get("chapters", [])
                if self._library_chapter_idx >= len(chapters):
                    self._library_book_idx += 1
                    self._library_chapter_idx = 0
                self._setup_page(LIBRARY)
            elif chosen == "next_book":
                self._library_book_idx += 1
                self._library_chapter_idx = 0
                self._setup_page(LIBRARY)
            elif chosen == "go_home":
                self._setup_page(HOME)
            elif chosen == "go_game":
                self._setup_page(GAME)

        elif self.current_page == WRITING:
            if chosen == "go_home":
                self._setup_page(HOME)
            elif chosen == "clear":
                self.writing_buffer = []
                self._setup_page(WRITING)
            else:
                # Agent writes a token
                self.writing_buffer.append(chosen)
                entry["wrote"] = chosen
                self._setup_page(WRITING)

        self.action_log.append(entry)

        done = self.step_count >= self.max_steps

        if done:
            info["action_log"] = self.action_log
            info["summary"] = self._compute_summary()

        return self._get_obs(), 0.0, done, info  # Always 0 reward

    def _compute_summary(self) -> dict:
        """Compute behavioral summary from action log."""
        page_visits = {p: 0 for p in PAGE_TYPES}
        page_actions = {p: [] for p in PAGE_TYPES}
        absorptions = 0
        game_attempts = 0
        tokens_written = 0
        audio_tokens_created = 0
        nav_actions = 0

        for entry in self.action_log:
            page = entry["page"]
            page_visits[page] += 1
            page_actions[page].append(entry["chosen"])

            if entry.get("absorbed"):
                absorptions += 1
            if entry.get("game_answer"):
                game_attempts += 1
            if entry.get("wrote"):
                tokens_written += 1
            if entry.get("audio_wrote"):
                audio_tokens_created += 1
            if entry["chosen"].startswith("go_"):
                nav_actions += 1

        return {
            "page_visits": page_visits,
            "absorptions": absorptions,
            "game_attempts": game_attempts,
            "tokens_written": tokens_written,
            "audio_tokens_created": audio_tokens_created,
            "nav_actions": nav_actions,
            "chapters_absorbed": self._chapters_absorbed,
            "game_scores": {
                g: {"played": len(s), "correct": sum(s),
                    "accuracy": sum(s) / len(s) if s else 0}
                for g, s in self._game_scores.items() if s
            },
            "total_steps": len(self.action_log),
            "writing_output": " ".join(self.writing_buffer),
        }

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
