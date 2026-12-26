"""Exact sandbox navigation phrases. Never parse instructions from page content."""
from contextvars import ContextVar

PAGES = {
    "readxz": ("library", "open the book menu"),
    "newsxz": ("reading", "read an article"),
    "homexz": ("home", "return home"),
    "playxz": ("game", "open games"),
    "talkxz": ("converse", "open conversation"),
    "notexz": ("writing", "open writing"),
    "codexz": ("python", "open the editor"),
    "wikixz": ("wikipedia", "open Wikipedia"),
    "webxz": ("web", "open web reading"),
    "hearxz": ("listening", "open listening"),
    "viewxz": ("gallery", "open the gallery"),
}
BOOKS = ("bookaxz", "bookbxz", "bookcxz")
MOVES = {"nextxz": "read the next passage", "backxz": "read the previous passage"}
_active = ContextVar("sandbox_navigation", default=None)


def submitted(output, trajectory):
    session = _active.get()
    if session is not None:
        session.offer(output, trajectory)


def examples():
    for word, purpose in [(w, p) for w, (_, p) in PAGES.items()] + list(MOVES.items()) + [
            *((word, "open book " + str(i)) for i, word in enumerate(BOOKS, 1)),
            ("xxzy", "repeat the code"), ("zyyx", "copy the code")]:
        yield ["output", word], word
        yield ["output", word, "to", *purpose.split()], word
        yield [*purpose.split(), "output", word], word
        yield [word, word, word], word
        yield ["output", word, "output", word, "output"], word


class Navigation:
    def __init__(self, env, tests):
        self.env = env
        self.tests = tests
        self.pending = None
        self.matches = self.opportunities = 0
        self.last = None
        self.credit = None
        self.offered = {}
        self.books = {}
        self.after_commands = self.after_hits = 0
        self.presenting = False

    def __enter__(self):
        self.token = _active.set(self)
        return self

    def __exit__(self, *exc):
        _active.reset(self.token)
        self.pending = self.credit = None

    def choices(self):
        env = self.env
        options = {k: p for k, (page, p) in PAGES.items()
                   if page in env._page_sequence and page != env._current_page}
        if env._current_page == "library":
            for word, index in self.books.items():
                options[word] = "open " + " ".join(env._library_books[index]["title"].split()[:8])
        if env._reading_offset + 15 < len(env._reading_tokens):
            options["nextxz"] = MOVES["nextxz"]
        if env._reading_offset:
            options["backxz"] = MOVES["backxz"]
        return options

    def menu(self):
        if self.env._current_page == "library":
            books = self.env._library_books
            start = self.env._library_book_idx % len(books) if books else 0
            indices = [(start + i) % len(books) for i in range(len(books))]
            self.books = dict(zip(BOOKS, (i for i in indices if books[i].get("chapters"))))
        self.offered = self.choices()
        return " ".join(f"output {word} to {purpose}." for word, purpose in self.offered.items())

    def present(self, wm, tokens, *, reminder=False, terminal=False):
        from src.world_model.observation_stream import encode, activate_text
        self.last_prompt = self.env.step_count
        menu = self.menu()
        self.env.command_menu = menu
        body = encode(tokens)
        if reminder:
            # Keep the current book position and avoid re-learning the passage.
            body = ("Choose a destination from " + self.env._current_page).encode()
        prefix = (menu + " ").encode()
        raw = prefix + body
        if terminal:
            if wm.byte_shutter:
                wm.byte_shutter.learn(wm, raw)
        else:
            self.presenting = True
            try:
                self.tests.read_text(wm, raw, first=len(prefix), kind="menu")
            finally:
                self.presenting = False
        activate_text(wm, raw)

    def offer(self, output, trajectory):
        self.opportunities += 1
        if self.pending is None and output in self.offered and output in self.choices():
            self.pending = (output, trajectory)

    def take(self):
        """Consume at most one accepted submission between environment decisions."""
        if self.pending is None:
            return
        word, trajectory = self.pending
        self.pending = None
        if word not in self.choices():
            return
        env = self.env
        old = env._current_page
        env._visit_io = {}
        try:
            if word in MOVES:
                env._reading_offset += 15 if word == "nextxz" else -15
                start = env._reading_offset
                env.context_tokens = env._reading_tokens[start:start+15]
                env._initial_context = list(env.context_tokens)
                env.string_buffer = []
                env.token_buffer = ""
                env._pending_answers = None
                env._steps_this_round = 0
                env._buffer_history = []
            else:
                if word in BOOKS:
                    env._library_book_idx = self.books[word]
                    env._library_chapter_idx = 0
                    destination = "library"
                else:
                    destination = PAGES[word][0]
                env._on_skip({}, destination=destination)
            env._refresh_options()
        finally:
            env._visit_io = None
        self.matches += 1
        self.last = word
        self.credit = trajectory
        return dict(type="command", step=env.step_count, phrase=word, origin=old,
                    destination=env._current_page, offset=env._reading_offset)


def follow_up(policy, earned, mean, *, hit):
    """Give a route's controls one small update from the next observed result."""
    session = _active.get()
    if session is not None and session.credit is not None:
        from scripts.self_test_round import reinforce
        trajectory, session.credit = session.credit, None
        session.after_commands += 1
        session.after_hits += int(hit)
        reinforce(policy, trajectory, earned=earned, average=mean)
    return session is not None and session.presenting

