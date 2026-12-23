"""Byte-only adapters. Environment outcomes never enter the target formula."""
import json
from pathlib import Path
from random import Random

from src.world_model.potential import CONTROLS, SCAN, SUBMIT, WRITERS
from .graph_controls import BufferControls
from src.data_generators.replay_labels import answer, media

from scripts.graph_stages import STAGES, INSTRUCTIONS, COPY, HIDDEN, CONTAINS, WORDS, accepts

ROOT = Path(__file__).resolve().parents[2]

# Stages where the answer doesn't affect acceptance — any text works as prompt.
_EARLY_STAGES = frozenset(('control', 'submit', 'write', 'nonempty', 'byte',
                           'multibyte', 'digit', 'letter', 'upper', 'containsUpper'))


def _load_passages():
    """Load diverse text passages from all available data sources."""
    passages = []
    for name in ('gentrain_db', 'wikicomp_db', 'math_db'):
        path = ROOT / 'data' / f'{name}.json'
        if not path.exists():
            continue
        with path.open() as f:
            rows = json.load(f).get('questions', [])
        for q in rows:
            ctx = q.get('context_tokens')
            if ctx and len(ctx) >= 4:
                passages.append(' '.join(ctx))
    return passages


class Factoids:
    _passages = None  # class-level cache

    def __init__(self, state, path=ROOT/'data/textprod_db.json'):
        self.state = state
        self.rng = Random()
        with path.open() as f:
            rows = json.load(f)['questions']
        self.questions = {q['id']: (' '.join(q['context_tokens']), str(answer(q)))
                          for q in rows if not q.get('retired') and not media(q)
                          and q.get('context_tokens') and answer(q)}
        if not self.questions:
            raise ValueError('No active text questions')
        self.ids = list(self.questions)
        if Factoids._passages is None:
            Factoids._passages = _load_passages()
        state['passed'] = [k for k in state.get('passed', []) if k in self.questions]
        state.pop('history', None)  # Legacy manual back stack.
        if state.get('current') not in self.questions:
            state['current'] = self.rng.choice(self.ids)

        # Older checkpoints stored IDs without the task that earned the pass.
        saved = state.get('passed_tasks', {})
        state['passed_tasks'] = {k: saved.get(k, 'byte') for k in state['passed']}
        if state.get('retry') not in self.questions or state['current'] not in state['passed_tasks']:
            state.pop('retry', None)

    @property
    def page(self):
        if 'retry' in self.state:
            return self.state['passed_tasks'][self.state['current']]
        return self.state['stage']

    def review(self, key):
        self.state.setdefault('retry', self.state['current'])
        self.state['current'] = key

    def read(self):
        prompt, target = self.questions[self.state['current']]
        # Early stages: use a random diverse passage instead of repeating
        # the same factoid format.  The answer doesn't affect acceptance.
        if self.page in _EARLY_STAGES and self._passages:
            prompt = self.rng.choice(self._passages)
            target = ''
        if self.page == 'answer':
            return (prompt + ' ').encode()
        instruction = INSTRUCTIONS[self.page]
        if self.page in HIDDEN:
            return f"{instruction}\n{prompt} ".encode()
        if self.page in COPY:
            return f"{instruction}\n{prompt} {target}".encode()
        if target:
            return f"{prompt} {target}\n{instruction}".encode()
        return f"{prompt}\n{instruction}".encode()

    def move(self, control, output):
        s = self.state
        wrote = control in WRITERS and bool(output)
        if control != SUBMIT and self.page != 'control' and not (self.page == 'write' and wrote):
            return None
        current = s['current']
        target = self.questions[current][1].encode()
        ok = accepts(self.page, output, target, wrote)
        if not ok:
            if not s['passed']:
                return None
            # Keep the original challenge across any number of review misses.
            pool = s['passed']
            if len(pool) > 1 and current in s['passed_tasks']:
                pool = [k for k in pool if k != current]
            self.review(self.rng.choice(pool))
            return 'review'
        if 'retry' in s:
            s['current'] = s.pop('retry')
            return 'review_passes'
        s['passed_tasks'].setdefault(current, self.page)
        if current not in s['passed']:
            s['passed'].append(current)
        s['wins'] = s.get('wins', 0) + 1
        if s['wins'] >= 10 and self.page != STAGES[-1]:
            s['stage'] = STAGES[STAGES.index(self.page)+1]
            s['wins'] = 0
        if len(s['passed']) < len(self.ids):
            if len(s['passed']) < len(self.ids)//2:
                while s['current'] in s['passed']:
                    s['current'] = self.rng.choice(self.ids)
            else:
                s['current'] = self.rng.choice(sorted(self.questions.keys()-set(s['passed'])))
        else:
            s['current'] = self.rng.choice(self.ids)
        return 'passes'


class SandboxReader:
    def __init__(self):
        from .sandbox import SandboxEnv
        from .reading_commands import Navigation
        self.env = SandboxEnv()
        self.env.online_search = False
        self.env.command_mode = True
        self.env.reset()
        self.nav = Navigation(self.env, None)

    @property
    def page(self):
        return self.env._current_page

    def read(self):
        text = ' '.join(self.env.context_tokens)
        return (text + '\n' + self.nav.menu()).encode()

    def move(self, control, output):
        self.env.step_count += 1
        if control == SUBMIT:
            self.nav.offer(output.decode('utf8', 'replace'), ())
            if self.nav.take():
                return 'commands'
        return None


class Reader(BufferControls):
    def __init__(self, graph, environment):
        self.graph = graph
        self.env = environment
        self.buffer = bytearray()
        self.last = ''
        self.last_submit = None
        graph.boundary()
        self.observe()

    def observe(self):
        self.raw = self.env.read()
        self.graph.previous_input = None
        for byte in self.raw:
            self.graph.activate(byte, external=True)
        self.buffer.clear()
        self.options = b' '.join(k.encode() for k in self.env.nav.offered) if hasattr(self.env,'nav') else b''
        self.reset_controls()

    def step(self):
        g = self.graph
        i = g.select(self.blocked())
        self.last = g.label(i)
        emitted = self.apply(i) if i in CONTROLS else b''
        g.fire(i)
        if i == SCAN:
            g.focus.clear()
            for byte in self.raw:
                g.activate(byte)
        if emitted:
            g.focus.clear()
            self.buffer.extend(emitted)
            g.stats['writes'] += 1
            g.stats['written_bytes'] += len(emitted)
            for byte in emitted:
                g.activate(byte)
        if i == SUBMIT:
            self.last_submit = repr(bytes(self.buffer[:80]))
            g.stats['nonempty'] += int(bool(self.buffer))
        page = self.env.page
        if page in CONTAINS or page in WORDS:
            prefix = page.lower()
            word = CONTAINS[page][0] if page in CONTAINS else page
            target = word.encode()
            g.stats[prefix+'_written'] += emitted.count(target)
            if i == SUBMIT:
                g.stats[prefix+'_submitted'] += 1
                g.stats[prefix+'_contains'] += int(target in self.buffer)
                g.stats[prefix+'_correct'] += int(self.buffer == target)
                g.stats[prefix+'_accepted'] += int(accepts(page, self.buffer, b''))
        if self.env.page == 'N':
            g.stats['n_outputs'] += emitted.count(b'N')
            if i == SUBMIT:
                g.stats['n_attempts'] += 1
                g.stats['n_exact'] += int(self.buffer == b'N')
        if i not in CONTROLS:
            return
        # An empty append or unavailable lookup cannot pass the write stage.
        if self.env.page == 'write' and i in WRITERS and not emitted:
            return
        transition = self.env.move(i, bytes(self.buffer))
        if i == SUBMIT:
            self.buffer.clear()
            self.reset_controls()
        if transition:
            g.stats[transition] += 1
            self.observe()
