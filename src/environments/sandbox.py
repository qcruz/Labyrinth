"""
Sandbox Environment — Free-roaming agent observation via control tokens.

Pages provide observations. The common step cost and intrinsic feedback still apply.
It receives real content (articles, game states, conversation) via WM
activation and uses the full control token vocabulary to interact.
We observe its behavior — what it gravitates toward, how it uses
controls, whether it seeks knowledge.

Each round presents a different page theme (rotating through the
available page types). The AN uses control tokens to explore content,
and «skip» leaves a page without submission. Game scores are observations.

Pages:
  HOME     — navigation hub, news snippet in context
  READING  — Wikipedia-style article content
  GAME     — a simple problem (math, facts, sequence)
  CONVERSE — on-device Ollama conversation
  WRITING  — submit saves a text draft
  PYTHON   — bounded code editor
  LISTENING — audio frame
  WEB      — local HTML source
  LIBRARY  — book chapter content

All actions are logged for behavioral analysis.
"""

import json
from pathlib import Path
import time
import os
import random
import torch
from .control_env import (
    ControlEnv, ALL_CONTROL_TOKENS,
    CTRL_CREATE_FILE, CTRL_RUN_FILE, CTRL_RUN_PYTHON, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_ABSORB_SELECTIVE, CTRL_ABSORB_WEAK,
)


# Page types (round themes)
HOME = "home"
READING = "reading"
GAME = "game"
CONVERSE = "converse"
PYTHON = "python"
WRITING = "writing"
LISTENING = "listening"
WEB = "web"
WIKIPEDIA = "wikipedia"
GALLERY = "gallery"
LIBRARY = "library"

PAGE_TYPES = [HOME, READING, GAME, CONVERSE, WRITING, PYTHON, LIBRARY]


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
    "Skip", "to", "leave", "or", "write", "a", "page", "name", "then", "skip",
    "Play", "games", "to", "test", "your", "knowledge",
    "Have", "conversations", "to", "exchange", "ideas",
]

READING_EXPLAINER = [
    "This", "is", "the", "reading", "page", "Articles", "are", "available",
    "for", "you", "to", "read", "query_forward", "query_backward",
]

GAME_EXPLAINER = [
    "This", "is", "the", "game", "page", "Problems", "are", "presented",
    "for", "you", "to", "solve",
]

CONVERSE_EXPLAINER = [
    "This", "is", "the", "conversation", "page", "Write", "a", "message",
    "and", "submit", "to", "talk", "to", "Ollama", "Submit", "empty", "to", "leave",
]

WRITING_EXPLAINER = [
    "This", "is", "the", "writing", "page", "You", "can", "write",
    "freely", "here", "Submit", "edit", "to", "revise", "your", "last", "note", "Submit", "to", "save", "your", "text",
]

LIBRARY_EXPLAINER = [
    "This", "is", "the", "library", "Browse", "books", "chapter",
    "by", "chapter", "Submit", "a", "topic", "like", "Python", "or", "browse", "then", "submit", "a", "result", "query_forward", "query_backward",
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
        from src.tools.corpus_sources import excerpt_books
        return excerpt_books()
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
    if not books:
        from src.tools.corpus_sources import excerpt_books
        return excerpt_books()
    return books


def _load_full_chapter(book_meta: dict, chapter_num: int) -> list[str]:
    if "_path" not in book_meta:
        return next((c["tokens"] for c in book_meta["chapters"] if c["number"] == chapter_num), [])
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

    Games and search results can preload choices. Writing saves the current draft even
    when the agent has copied earlier drafts into option slots.
    """

    # Bounded visits, with voluntary navigation at every step before the cap.
    _SANDBOX_MAX_STEPS_PER_ROUND = 20
    OPTIONS_IN_CONTEXT = False  # Game choices enter the shared slots directly.

    def __init__(self, max_rounds: int = 30, textgen=None):
        super().__init__(
            max_steps=max_rounds * self._SANDBOX_MAX_STEPS_PER_ROUND,
            max_steps_per_round=self._SANDBOX_MAX_STEPS_PER_ROUND,
        )
        self.max_rounds = max_rounds
        self.notes_path = Path(__file__).resolve().parents[2] / "data" / "sandbox_notes.jsonl"
        self._textgen_ref = textgen  # Store ref; set_tools will also set self._textgen

        # All controls available in sandbox
        self._enabled_controls = None  # None = all

        # Page rotation state
        self.page_images = {}  # Optional still per page, supplied by the host.
        self._page_sequence = list(PAGE_TYPES)
        from src.tools.web_encoder import collection, ROOT
        from src.utils.run_io import read_json_retry
        self.web_pages = list(collection())
        self.audio_frames = []
        pilot = ROOT/"data/audio/pilot.json"
        if pilot.is_file():
            try:
                bank = read_json_retry(pilot)
                if bank["split"]=="train":
                    self.audio_frames = [q["audio"] for q in bank["questions"]]
            except TimeoutError:
                print("Audio sandbox deferred for this session",flush=True)
        if self.audio_frames:
            random.shuffle(self.audio_frames)
            self._page_sequence.append(LISTENING)
        if self.web_pages:
            self._page_sequence.append(WEB)
        self._audio_index = self._web_index = 0
        self._page_idx = 0

        # Content indices (persist across rounds)
        self._article_idx = 0
        self._game_idx = 0
        self._news_idx = 0
        self._library_book_idx = 0
        self._library_chapter_idx = 0

        # Library books
        self._library_books: list[dict] = _load_library_books()

        from src.tools import study_library
        self._library_books.append(study_library.book())
        self._catalog = study_library.catalog(self._library_books, ARTICLES)
        self._page_sequence.append(WIKIPEDIA)
        self._images = []
        self._image_index = 0
        try:
            bank = read_json_retry(ROOT/"data/vision/pilot.json")
            if bank.get("split")=="train":
                self._images = [q["image"] for q in bank["questions"]]
        except (OSError,ValueError,KeyError):
            pass
        if self._images:
            random.shuffle(self._images)
            self._page_sequence.append(GALLERY)
        self.online_search = True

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

    def set_tools(self, wm, textgen=None, an=None, *, teach_controls=True):
        super().set_tools(wm, textgen or self._textgen_ref, an, teach_controls=teach_controls)

    def _on_reset(self):
        """Set up first page."""
        self._page_idx = 0
        self.round_num = 0
        self.action_log = []
        self._visits = dict.fromkeys(self._page_sequence, 0)
        self._executed = {}
        self._absorptions = 0
        self._game_attempts = 0
        self._game_correct = 0
        self._receipt = []
        self._forced_submissions = self._voluntary_exits = 0
        self._absorb_stats = dict(saved=0, empty=0, capped=0, unavailable=0)
        from .study import ReadingRoom
        self._room = ReadingRoom(self._catalog,self.online_search)
        self._last_note = None
        if self.files is not None:
            self.files.reset()
        self._conversation = []
        self._board = None
        self._chat_remaining = 20.0
        self._chat_disabled = None
        refresh_news_cache()
        self._news_idx = random.randrange(len(load_news_bulletin()) or 1)
        self._article_idx = random.randrange(len(ARTICLES))
        if self.web_pages:
            self._web_index = random.randrange(len(self.web_pages))
        if self._library_books:
            self._library_book_idx = random.randrange(len(self._library_books))
            chapters = self._library_books[self._library_book_idx].get("chapters", [])
            self._library_chapter_idx = random.randrange(len(chapters) or 1)
        self._setup_page()

    def _environment_audio(self):
        return self._page_content.get("audio")

    def _load_media(self):
        super()._load_media()
        if "html" in self._page_content:
            from src.world_model.byte_test import current_tests
            self.present_web(self._page_content["html"], refresh=False,
                             activate=current_tests() is None)

    def _environment_image(self):
        return self.page_images.get(self._current_page, self._page_content.get("image"))

    def _setup_page(self):
        """Configure context_tokens and content options for the current page."""
        page = self._page_sequence[self._page_idx % len(self._page_sequence)]
        self._current_page = page
        self._document = None
        self._editing = None
        self._room.results = {}
        self._absorb_count = 0
        self._reading_tokens = []
        self._reading_offset = 0
        self._page_content = {}
        self._content_options = []
        self._content_correct_idx = -1
        self._buffer_history = []

        instructions = "Submit browse or a keyword for local results or search followed by a public query for online results then submit a title or submit empty to open a result query_forward query_backward".split()
        if page == GALLERY:
            self._page_content["image"] = self._images[self._image_index % len(self._images)]
            self._image_index += 1
            self.context_tokens = "Inspect imageState and imageRow then try drawing with imageGen".split()
        elif page == WIKIPEDIA:
            self.context_tokens = ["Wikipedia"] + instructions
        elif page in (WEB, LISTENING):
            if page == WEB:
                raw, title, url = self.web_pages[self._web_index % len(self.web_pages)]
                self._page_content.update(html=raw, title=title, url=url)
                self._web_index += 1
                self.context_tokens = ["HTML", "source", "Read", "the", "page", "with", "webState", "webNext"] + instructions
            else:
                self._page_content["audio"] = self.audio_frames[self._audio_index % len(self.audio_frames)]
                self._audio_index += 1
                self.context_tokens = ["Sound", "Listen", "with", "audioState", "audioSlice", "create", "with", "audioGen"]

        elif page == HOME:
            news_items = load_news_bulletin() or DEFAULT_NEWS
            news = news_items[self._news_idx % len(news_items)]
            self._news_idx += 1
            self.context_tokens = (
                HOME_EXPLAINER + list(self._page_sequence)
                + ["news", news["topic"]] + news["tokens"][:10]
            )

        elif page == READING:
            article = ARTICLES[self._article_idx % len(ARTICLES)]
            self._article_idx += 1
            self._reading_tokens = article["tokens"]
            self._page_content = article
            self.context_tokens = READING_EXPLAINER + article["tokens"][:15]

        elif page == GAME:
            from .sandbox_games import generate_connect4
            game = (generate_connect4(self._board) if self._board is not None
                    else generate_game(random.choice(GAME_TYPES)))
            if "board" in game:
                self._board = game["board"]
            self._page_content = game
            self.context_tokens = GAME_EXPLAINER + game["tokens"]
            self._content_options = list(game["options"])
            correct_ans = game.get("correct", "")
            self._content_correct_idx = (
                self._content_options.index(correct_ans)
                if correct_ans in self._content_options else 0
            )

        elif page == CONVERSE:
            self._page_content["history"] = self._conversation
            self.context_tokens = CONVERSE_EXPLAINER + (
                self._conversation[-1]["content"].split()[:20] if self._conversation else [])

        elif page == PYTHON:
            self._python_runs = 0
            self.context_tokens = ["Python", "editor", "submit", "to", "run", "skip", "to", "leave", "example", "print", "(", "1", ")", "\n", "    "]

        elif page == WRITING:
            self.context_tokens = WRITING_EXPLAINER

        elif page == LIBRARY:
            if self._library_books:
                book = self._library_books[self._library_book_idx % len(self._library_books)]
                chapters = book.get("chapters", [])
                if chapters:
                    ch_idx = self._library_chapter_idx % len(chapters)
                    ch = chapters[ch_idx]
                    title_tokens = book["title"].lower().split()[:3]
                    self._reading_tokens = _load_full_chapter(book, ch["number"]) or ch["tokens"]
                    ch_preview = self._reading_tokens[:15]
                    self.context_tokens = (
                        LIBRARY_EXPLAINER
                        + title_tokens + ["chapter", str(ch["number"])] + ch.get("title","").split()[:6]
                        + ch_preview
                    )
                    self._page_content = {
                        "book": book, "chapter_num": ch["number"],
                        "chapter_idx": ch_idx,
                    }

                    # Advance chapter for next visit
                    self._library_chapter_idx += 1
                    if self._library_chapter_idx >= len(chapters):
                        self._library_book_idx += 1
                        self._library_chapter_idx = 0
                else:
                    self._library_book_idx += 1
                    self._library_chapter_idx = 0
                    self.context_tokens = LIBRARY_EXPLAINER
            else:
                # No library — fall back to home-like content
                self.context_tokens = LIBRARY_EXPLAINER + ["no", "books", "available"]

        if self._reading_tokens:
            from src.tools.study_library import identity
            self._document = identity(page,self._reading_tokens)

    def activate_frame(self, *, learn=False):
        super().activate_frame(learn=learn)
        # Runners clear the previous page before presenting the next one.
        if self._receipt:
            self._activate_tool_output(self._receipt)
            self._receipt = []

    def _navigate(self, direction, info):
        if not self._reading_tokens:
            return super()._navigate(direction, info)
        end = (len(self._reading_tokens) - 1) // 15 * 15
        self._reading_offset = max(0, min(end, self._reading_offset + 15 * direction))
        tokens = self._reading_tokens[self._reading_offset:self._reading_offset+15]
        self._visit_io.update(document=self._document, passage_start=self._reading_offset, response=" ".join(tokens))
        if self._wm is not None:
            from src.world_model.byte_test import learn_input
            learn_input(self._wm, tokens)
        return self._activate_tool_output(tokens)

    def resolve_control(self, action):
        # An explicit exit on the final permitted step must not commit a draft.
        requested, chosen, count, flags = super().resolve_control(action)
        if requested == CTRL_SKIP:
            flags.pop("round_cap_forced", None)
            chosen = requested
        return requested, chosen, count, flags

    def _on_skip(self, info, *, destination=None):
        # A named destination is optional. Never execute or save the draft.
        self._voluntary_exits += 1
        target = destination if destination is not None else " ".join(self._tool_input()).strip().casefold()
        if destination is not None and destination not in self._page_sequence:
            raise ValueError('Unknown sandbox destination')
        self._visit_io["route"] = "named" if target in self._page_sequence else "next"
        self.action_log.append(dict(step=self.step_count, page=self._current_page, control="skip"))
        self._page_idx = (self._page_sequence.index(target) if target in self._page_sequence
                          else (self._page_idx + 1) % len(self._page_sequence))
        self.round_num += 1
        self._clear_media()
        self._pending_answers = self._pending_selection = None
        self._pending_content = []
        self._pending_confidences = []
        self._pending_correct_idx = -1
        self._has_retrieved = self._queried_this_round = False
        self._enrichment_count = 0
        self._steps_this_round = self._controls_before_submit = 0
        self._per_control_cost = {}
        self._buffer_history = []
        self.string_buffer = []
        self.token_buffer = ""
        if self.round_num >= self.max_rounds:
            self.submitted = True
        else:
            self._setup_page()
            self._initial_context = list(self.string_buffer)
            self.string_buffer = []
            self._load_environment_options()
            info["new_question"] = True
            self._visit_io["destination"] = self._current_page
        return 0.0

    files = None

    def _file_available(self, token):
        if self.files is None:
            return False
        if token == CTRL_CREATE_FILE:
            return (self._current_page in (WRITING, PYTHON)
                    and self.files.eligible("create", self._python_source()))
        return (self._current_page == PYTHON
                and self.files.eligible("run", self._python_source()))

    def _python_source(self):
        if self._current_page == PYTHON:
            return "".join(self._tool_input())
        return super()._python_source()

    def step(self, action):
        """Keep the pre-action page even when submit advances immediately."""
        page, number = self._current_page, self.round_num
        draft = self._python_source()
        token = self.token_buffer
        io = {}
        if not self._steps_this_round:
            if page == GAME:
                io["game_type"] = self._page_content.get("type","unknown")
            if self._document:
                io.update(document=self._document,passage_start=0)
            io["context"] = " ".join(self.get_initial_context())[:4096]
            io["options"] = list(self._content_options)
            if self.web_buffer is not None:
                from src.tools.web_encoder import WINDOW
                io["page_title"] = self._page_content.get("title")
                io["page_url"] = self._page_content.get("url")
                io["source"] = self.web_buffer[:WINDOW].decode("utf8", "replace")
            if self.image_buffer is not None:
                io["image_rows"] = list(self.image_buffer)
            if self.audio_buffer is not None:
                io["audio"] = bytes(self.audio_buffer).hex()
        self._visit_io = io
        try:
            obs, reward, done, info = super().step(action)
        finally:
            self._visit_io = None
        if self.token_buffer != token:
            io["token"] = self.token_buffer
        after = self._python_source()
        if after != draft or number != self.round_num or info.get("tool_status"):
            io["before"] = draft[:4096]
            if number == self.round_num:
                io["after"] = after[:4096]
        if "note_status" in info:
            io["note"] = info["note_status"]
        elif info.get("empty_submit") and not info.get("tool_status"):
            io["empty"] = True
        receipt = []
        if "game_result" in info:
            io["game_result"] = info["game_result"]
            receipt = ["game", info["game_result"]]
        elif "note_status" in info:
            receipt = ["writing", info["note_status"]]
        elif io.get("absorption"):
            receipt = ["absorb", io["absorption"]]
        elif info.get("tool_status", "").startswith("ollama_") and info["tool_status"] != "ollama_ok":
            receipt = ["conversation", info["tool_status"]]
        self._receipt = receipt if info.get("new_question") else []
        if receipt:
            self._activate_tool_output(receipt)
        if "option_saved" in info:
            io["slot"] = info["option_slot"]
            io["copied"] = info["option_saved"]
        if info.get("round_cap_forced"):
            self._forced_submissions += 1
            io["forced"] = True
        info["visit"] = dict(page=page, round=number, io=io,
                             executed=info["control"].strip("«»"))
        return obs, reward, done, info

    def _record_control(self, chosen):
        if self._current_page not in (PYTHON, WRITING, CONVERSE):
            super()._record_control(chosen)

    def _chat_submit(self, info):
        from src.tools import local_chat
        history = self._page_content["history"]
        prompt = " ".join(self._tool_input()).strip()[:local_chat.MAX_PROMPT]
        self._pending_answers = None
        if not prompt or info.get("round_cap_forced") or self.step_count >= self.max_steps:
            return super()._do_submit(info)
        if self._page_content.get("turns",0) >= 2 or self._chat_remaining <= 0 or self._chat_disabled:
            info["tool_status"] = self._chat_disabled or "chat_limit"
            return super()._do_submit(info)
        start = time.monotonic()
        status, answer = local_chat.reply(history, prompt, min(10.0, self._chat_remaining))
        self._chat_remaining -= time.monotonic() - start
        info["tool_status"] = "ollama_" + status
        self._visit_io.update(request=prompt, model=local_chat.MODEL)
        if status != "ok":
            self._chat_disabled = info["tool_status"]
            return super()._do_submit(info)

        history.extend([{"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer}])
        del history[:-4]
        self._page_content["turns"] = self._page_content.get("turns",0)+1
        self._visit_io.update(response=answer,follow_up=len(history)>2)
        self.string_buffer = []
        self._buffer_history = []
        if getattr(self._wm, "byte_shutter", None):
            self._wm.activate_bytes(answer.encode("utf8"))
        else:
            self._activate_tool_output(answer.split())
        return 0.0

    def _do_submit(self, info):
        if self._current_page == CONVERSE:
            return self._chat_submit(info)
        if self._current_page != WRITING:
            return super()._do_submit(info)

        # The pad saves committed text, independent of comparison slots.
        text = " ".join(self._tool_input())
        status = "empty"
        if info.get("round_cap_forced"):
            status = "limit"
        elif text.strip().casefold()=="edit" and self._last_note is not None:
            self._editing, tokens = self._last_note
            self._editing_text = " ".join(tokens)
            self.string_buffer = list(tokens)
            self._buffer_history = []
            self._pending_answers = None
            self._visit_io.update(note="opened",note_id=self._editing)
            return self._activate_tool_output(tokens)
        elif text.strip():
            note = dict(timestamp=time.time(), step=self.step_count,
                        round=self.round_num, text=text)
            import uuid
            note.update(id=uuid.uuid4().hex, parent=self._editing)
            try:
                self.notes_path.parent.mkdir(parents=True, exist_ok=True)
                with self.notes_path.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(note) + "\n")
            except OSError as exc:
                info["note_status"] = "failed"
                info["note_error"] = str(exc)
                return 0.0  # Keep the draft available for retry.
            self._last_note = (note["id"],list(self._tool_input()))
            self._visit_io.update(note_id=note["id"],parent=self._editing,
                                  changed=bool(self._editing and self._editing_text != text))
            status = "saved"

        info["note_status"] = status
        self._pending_answers = None
        reward = super()._do_submit(info)
        info["content_selected"] = text if status == "saved" else ""
        if status == "saved":
            info.pop("empty_submit", None)
            info.pop("bare_submit", None)
        return reward

    def _dispatch_control(self, chosen, info):
        if self._steps_this_round == 1:
            self._visits[self._current_page] += 1
        name = chosen.strip("«»")
        self._executed[name] = self._executed.get(name, 0) + 1
        if chosen in (CTRL_CREATE_FILE, CTRL_RUN_FILE):
            if not self._file_available(chosen):
                return 0.0
            action = "create" if chosen == CTRL_CREATE_FILE else "run"
            status, output = self.files.action(action, self._python_source())
            info["tool_status"] = "file_" + status
            self._visit_io.update(file_action=action, file_status=status, response=output)
            if status == "created" or self.files.used:
                self.string_buffer = []
                self.token_buffer = ""
                self._pending_answers = None
                self._buffer_history.clear()
            receipt = [info["tool_status"]]
            if action == "run":
                receipt.extend(output.split())
            self._activate_tool_output(receipt)
            return 0.0
        if chosen == CTRL_SKIP:
            return self._on_skip(info)
        # Search replaces the current slots. Ordinary submit clears them.
        if chosen == CTRL_SUBMIT and self._current_page in (LIBRARY,WEB,WIKIPEDIA) and not info.get("round_cap_forced"):
            query = " ".join(self._tool_input()).strip()
            if query or self._room.results:
                self.token_buffer = ""
                return self._room.submit(self,info,query)
        if chosen in (CTRL_ABSORB, CTRL_ABSORB_SELECTIVE, CTRL_ABSORB_WEAK):
            before = self._absorb_count
            if before >= self._MAX_ABSORB_PER_EPISODE:
                outcome = "capped"
            elif not self._tool_input():
                outcome = "empty"
            else:
                previous = self._absorptions
                super()._dispatch_control(chosen, info)
                outcome = "saved" if self._absorptions > previous else "unavailable"
            self._absorb_count = before + int(outcome == "saved")
            self._absorb_stats[outcome] += 1
            self._visit_io["absorption"] = outcome
            return 0.0
        if self._current_page != PYTHON:
            return super()._dispatch_control(chosen, info)
        if chosen not in (CTRL_RUN_PYTHON, CTRL_SUBMIT):
            return super()._dispatch_control(chosen, info)
        if chosen == CTRL_SUBMIT:
            self._clear_media()
            self._pending_answers = None
            self.token_buffer = ""
        if (not info.get("round_cap_forced")
                and self.step_count < self.max_steps and self._python_runs < 4):
            self._python_runs += 1
            return self._do_run_python(info)
        self.string_buffer = []
        self.token_buffer = ""
        self._buffer_history = []
        self._steps_this_round = self._controls_before_submit = 0
        self._pending_answers = None
        self._on_content_selected(-1, "", info)
        if not self.submitted:
            self._initial_context = list(self.context_tokens)
            self.string_buffer = []
            self._load_environment_options()
            info["new_question"] = True
        return 0.0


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
            "content_options": list(info.get("content_options", self._content_options)),
        }

        if page == WRITING:
            entry["note_status"] = info["note_status"]
            if info["note_status"] == "saved":
                entry["content_selected"] = " ".join(self._tool_input())

        if page == GAME:
            if self._board is not None and not info.get("round_cap_forced"):
                from .sandbox_games import continue_connect4
                self._board, result = continue_connect4(self._board,option)
                self._visit_io["match"] = result
            self._game_attempts += 1
            correct_ans = self._page_content.get("correct", "")
            is_correct = option in self._page_content.get("accepted", [correct_ans])
            entry["game_correct"] = is_correct
            info["game_result"] = "correct" if is_correct else "incorrect"
            if is_correct:
                self._game_correct += 1

        self.action_log.append(entry)

        # Advance to next page
        self.string_buffer = []
        self._buffer_history = []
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

    def _on_done(self, info: dict):
        """Attach behavioral summary to final info."""
        info["action_log"] = self.action_log
        info["summary"] = self._compute_summary()

    def _compute_summary(self) -> dict:
        """Count actual decisions and visits, including a partial final page."""
        return {
            "page_visits": dict(self._visits),
            "control_counts": dict(self._executed),
            "absorptions": self._absorptions,
            "forced_submissions": self._forced_submissions,
            "voluntary_exits": self._voluntary_exits,
            "absorb_outcomes": dict(self._absorb_stats),
            "game_attempts": self._game_attempts,
            "game_correct": self._game_correct,
            "total_steps": self.step_count,
            "rounds_completed": self.round_num,
        }
