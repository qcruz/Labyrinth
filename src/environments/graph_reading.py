"""Byte-only adapters. Environment outcomes never enter the target formula."""
import json
from pathlib import Path
from random import Random

from src.world_model.potential import CONTROLS, SCAN, SUBMIT, WRITERS
from .graph_controls import BufferControls
from src.data_generators.replay_labels import answer, media

from scripts.graph_stages import (STAGES, INSTRUCTIONS, COPY, HIDDEN, CONTAINS,
                                  WORDS, CONTROL_STAGES, FILL_STAGES, accepts)

ROOT = Path(__file__).resolve().parents[2]


class Factoids:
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
        self.ids = sorted(self.questions)

        # Assign each question a fixed control stage type. First 10 per stage
        # are served in order (easy→hard), the rest cycle round-robin.
        pool = state.get('pool_tasks', {})
        if not pool or not all(k in self.questions for k in pool):
            n = len(CONTROL_STAGES)
            block = 10  # examples per stage in the ordered intro
            ordered = block * n  # first 150 questions in stage order
            pool = {}
            for i, qid in enumerate(self.ids):
                if i < ordered:
                    pool[qid] = CONTROL_STAGES[i // block]
                else:
                    pool[qid] = CONTROL_STAGES[i % n]
        state['pool_tasks'] = pool

        # Migrate old linear stages to pool system.
        stage = state.get('stage', 'pool')
        if stage not in ('pool', *FILL_STAGES):
            state['stage'] = 'pool'
        state.setdefault('stage', 'pool')

        state['passed'] = [k for k in state.get('passed', []) if k in self.questions]
        state.pop('history', None)
        state.pop('passed_tasks', None)
        if state.get('current') not in self.questions:
            unseen = [k for k in self.ids if k not in set(state['passed'])]
            state['current'] = self.rng.choice(unseen if unseen else self.ids)
        if state.get('retry') not in self.questions:
            state.pop('retry', None)

    @property
    def page(self):
        s = self.state
        if s['stage'] == 'pool':
            if 'retry' not in s and len(s['passed']) >= len(self.ids):
                return 'NEXT'
            return s['pool_tasks'][s['current']]
        return s['stage']

    def review(self, key):
        self.state.setdefault('retry', self.state['current'])
        self.state['current'] = key

    def read(self):
        prompt, target = self.questions[self.state['current']]
        page = self.page
        if page == 'answer':
            return (prompt + ' ').encode()
        instruction = INSTRUCTIONS[page]
        if page in HIDDEN:
            return f"{instruction}\n{prompt} ".encode()
        if page in COPY:
            return f"{instruction}\n{prompt} {target}".encode()
        if target:
            return f"{prompt} {target}\n{instruction}".encode()
        return f"{prompt}\n{instruction}".encode()

    def move(self, control, output):
        s = self.state
        page = self.page
        wrote = control in WRITERS and bool(output)
        if control != SUBMIT and page != 'control' and not (page == 'write' and wrote):
            return None
        current = s['current']
        target = self.questions[current][1].encode()
        ok = accepts(page, output, target, wrote)
        if not ok:
            if not s['passed']:
                # No passed questions to review — skip to next unseen question.
                unseen = [k for k in self.ids if k != current and k not in set(s.get('passed', []))]
                if unseen:
                    s['current'] = unseen[0]
                    return 'skip'
                return None
            pool = s['passed']
            if len(pool) > 1 and current in pool:
                pool = [k for k in pool if k != current]
            self.review(self.rng.choice(pool))
            return 'review'
        if 'retry' in s:
            s['current'] = s.pop('retry')
            return 'review_passes'
        if current not in s['passed']:
            s['passed'].append(current)
        if s['stage'] == 'pool':
            # Graduate when all pool questions passed AND model submits NEXT.
            if len(s['passed']) >= len(self.ids) and page == 'NEXT':
                s['stage'] = FILL_STAGES[0]
                s['wins'] = 0
                s['passed'] = []
                s['current'] = self.rng.choice(self.ids)
            else:
                unseen = [k for k in self.ids if k not in set(s['passed'])]
                if unseen:
                    s['current'] = unseen[0]
                else:
                    s['current'] = self.rng.choice(self.ids)
        else:
            # Fill-in phase: wins-based advancement.
            s['wins'] = s.get('wins', 0) + 1
            if s['wins'] >= 10 and s['stage'] != FILL_STAGES[-1]:
                idx = FILL_STAGES.index(s['stage'])
                s['stage'] = FILL_STAGES[idx + 1]
                s['wins'] = 0
            passed_set = set(s['passed'])
            unseen = [k for k in self.ids if k not in passed_set]
            if unseen:
                s['current'] = self.rng.choice(unseen)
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
        self.activation_log = []  # rolling log of activated tokens, capped
        graph.boundary()
        self.observe()

    def observe(self):
        self.raw = self.env.read()
        self.graph.previous_input = None
        self._log('|read|')
        for byte in self.raw:
            self.graph.activate(byte, external=True)
            self._log(byte)
        self.buffer.clear()
        self.options = b' '.join(k.encode() for k in self.env.nav.offered) if hasattr(self.env,'nav') else b''
        self.reset_controls()

    def _log(self, token):
        self.activation_log.append(token)
        if len(self.activation_log) > 5000:
            del self.activation_log[:2500]

    def step(self):
        g = self.graph
        i = g.select(self.blocked())
        self.last = g.label(i)
        emitted = self.apply(i) if i in CONTROLS else b''
        g.fire(i)
        if i in CONTROLS:
            self._log(CONTROLS[i])
        elif 0 <= i < 256:
            self._log(i)
        if i == SCAN:
            g.focus.clear()
            self._log('|read|')
            for byte in self.raw:
                g.activate(byte)
                self._log(byte)
        if emitted:
            g.focus.clear()
            self.buffer.extend(emitted)
            g.stats['writes'] += 1
            g.stats['written_bytes'] += len(emitted)
            for byte in emitted:
                g.activate(byte)
                self._log(byte)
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
            g.stats['submit_attempts'] += 1
            if transition == 'passes':
                g.stats['submit_correct'] += 1
            self.buffer.clear()
            self.reset_controls()
        if transition:
            g.stats[transition] += 1
            self.observe()
