"""Byte-only adapters. Environment outcomes never enter the target formula."""
import json
from pathlib import Path
from random import Random

from src.world_model.potential import (CONTROLS, SCAN, SUBMIT, BUFFER_EMPTY,
    BUFFER_NONEMPTY, STAGED_EMPTY, STAGED_NONEMPTY)
from .graph_controls import BufferControls
from src.data_generators.replay_labels import answer, media

from scripts.graph_stages import (TIERS, SLOTS_PER_TIER, INSTRUCTIONS, COPY, HIDDEN,
                                  CONTAINS, WORDS, accepts, curriculum)

ROOT = Path(__file__).resolve().parents[2]


class Factoids:
    """Tiered curriculum. Correct → new question, 10 correct → advance tier.

    Wrong answers return to a random previously-seen question for review.
    """

    def __init__(self, state, path=ROOT/'data/textprod_db.json'):
        self.state = state
        self.rng = Random()
        with path.open() as f:
            rows = json.load(f)['questions']
        self.text_pool = [(' '.join(q['context_tokens']), str(answer(q)), str(q.get('id', f'row-{idx}')))
                          for idx, q in enumerate(rows) if not q.get('retired') and not media(q)
                          and q.get('context_tokens') and answer(q)]
        if not self.text_pool:
            raise ValueError('No active text questions')
        # Review indices must survive a restart with the same question database.
        seed = state.setdefault('pool_seed', self.rng.getrandbits(53))
        Random(seed).shuffle(self.text_pool)

        self.passed_ids = set(state.setdefault('passed_ids', []))
        state.setdefault('stage', TIERS[0])
        if state['stage'] not in TIERS:
            state['stage'] = TIERS[0]
        state.setdefault('wins', 0)
        state.setdefault('cursor', 0)
        # seen: list of (tier, text_idx) for review on wrong answers.
        state.setdefault('seen', [])
        # current: (tier, text_idx) of the active question.
        if not state.get('current'):
            state['current'] = self._next_text(state)
            state['seen'].append(tuple(state['current']))

    def _next_text(self, state):
        """Return (tier, text_idx) for a new question at current stage."""
        idx = state['cursor'] % len(self.text_pool)
        state['cursor'] = (state['cursor'] + 1) % len(self.text_pool)
        return [state['stage'], idx]

    @property
    def page(self):
        return self.state['current'][0]

    def _text(self, entry):
        return self.text_pool[entry[1] % len(self.text_pool)][:2]

    def read(self):
        prompt, target = self._text(self.state['current'])
        page = self.state['current'][0]  # tier of this question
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

    def skip(self):
        s = self.state
        current = tuple(s['current'])
        others = [q for q in s['seen'] if tuple(q) != current]
        if others:
            s['current'] = list(self.rng.choice(others))

    def move(self, control, output):
        s = self.state
        current = s['current']
        _, target = self._text(current)
        ok = accepts(current[0], output, target.encode())
        if not ok:
            self.skip()
            return 'skip'
        question_id = self.text_pool[current[1] % len(self.text_pool)][2]
        if question_id not in self.passed_ids:
            self.passed_ids.add(question_id)
            s['passed_ids'].append(question_id)
        # Correct answer. Only current-tier questions count toward advancement.
        if current[0] == s['stage']:
            s['wins'] = s.get('wins', 0) + 1
        if s['wins'] >= SLOTS_PER_TIER:
            tiers = curriculum(s)
            tier_idx = tiers.index(s['stage'])
            if tier_idx < len(tiers) - 1:
                s['stage'] = tiers[tier_idx + 1]
                s['wins'] = 0
            else:
                s['wins'] = SLOTS_PER_TIER
        s['current'] = self._next_text(s)
        s['seen'].append(tuple(s['current']))
        return 'passes'


class SandboxReader:
    def __init__(self):
        from .sandbox import SandboxEnv
        from .reading_commands import Navigation
        # Graph sessions are bounded by the runner (at most 10M actions).
        self.env = SandboxEnv(max_rounds=10_000_001)
        self.env.online_search = False
        self.env.reset()
        self.nav = Navigation(self.env, None)

    @property
    def page(self):
        return self.env._current_page

    def read(self):
        # ControlEnv captures observations here, then clears context_tokens
        # (an alias of the legacy draft). Present only graph navigation hints.
        from .sandbox import HOME_EXPLAINER, READING_EXPLAINER, LIBRARY_EXPLAINER
        tokens = self.env._initial_context
        for prefix in (HOME_EXPLAINER, READING_EXPLAINER, LIBRARY_EXPLAINER):
            if tokens[:len(prefix)] == prefix:
                tokens = tokens[len(prefix):]
                break
        if self.page == 'web':
            return self.env._page_content['html'] + b'\n' + self.nav.menu().encode()
        if self.page in ('writing', 'converse', 'python', 'wikipedia', 'gallery', 'listening'):
            tokens = [self.page]
        text = ' '.join(tokens)
        return (text + '\n' + self.nav.menu()).encode()

    def skip(self):
        # A byte ends the draft. Only an exact offered command changes the page.
        self.env.step_count += 1

    def move(self, control, output):
        self.env.step_count += 1
        if control == SUBMIT:
            self.nav.offer(output.decode('utf8', 'replace'), ())
            if self.nav.take():
                return 'commands'
        return None


STEP_CAP = 30  # max control steps per question before forced submit


class Reader(BufferControls):
    def __init__(self, graph, environment, telemetry=None):
        self.telemetry = telemetry
        self.decisions = []
        self.graph = graph
        self.env = environment
        self.buffer = bytearray()
        self.last = ''
        self.last_submit = None
        self.last_result = None
        self.question_steps = 0
        self.activation_log = []  # rolling log of activated tokens, capped
        graph.boundary()
        self.observe()

    def state_nodes(self):
        return (BUFFER_NONEMPTY if self.buffer else BUFFER_EMPTY,
                STAGED_NONEMPTY if self.staged else STAGED_EMPTY)

    def feed(self, data, *, external=False, log=True):
        for index, byte in enumerate(data):
            state = self.state_nodes() if index == len(data)-1 else ()
            self.graph.activate(byte, external=external, state=state)
            if log:
                self._log(byte)

    def observe(self):
        self.raw = self.env.read()
        self.graph.previous_input = None
        self._log('|read|')
        self.buffer.clear()
        self.options = b' '.join(k.encode() for k in self.env.nav.offered) if hasattr(self.env,'nav') else b''
        self.reset_controls()
        self.feed(self.raw, external=True)
        self.question_steps = 0

    def _log(self, token):
        self.activation_log.append(token)
        if len(self.activation_log) > 5000:
            del self.activation_log[:2500]

    def _next_question(self, transition):
        """Advance to next question and re-observe."""
        g = self.graph
        g.stats[transition] += 1
        self.buffer.clear()
        self.reset_controls()
        self.observe()

    def finish_round(self, outcome, forced=False):
        if self.telemetry is None:
            return
        self.telemetry.finish(self.decisions, outcome, forced)
        self.decisions.clear()

    def step(self):
        g = self.graph
        if self.telemetry is not None and not self.decisions:
            self.telemetry.start(self.env.page)
        i = g.select(self.blocked())
        self.last = g.label(i)
        if self.telemetry is not None and g.before_noise is not None:
            g.stats['paired'] += 1
            g.stats['flips'] += int(g.before_noise != i)
        if self.telemetry is not None:
            self.decisions.append((g.before_noise, i))

        # Non-control = wrong answer. Fire it, skip to a seen question.
        if i not in CONTROLS:
            g.fire(i)
            if 0 <= i < 256:
                self._log(i)
            g.stats['byte_answers'] += 1
            self._log(f'{self.env.page} · byte exit · no submission')
            self.env.skip()
            self.finish_round('byte')
            self._next_question('skip')
            return

        # Control step — execute the program.
        emitted = self.apply(i)
        # A write or scan ends on its last byte. No extra state ticks.
        state = () if emitted or (i == SCAN and self.raw) else self.state_nodes()
        g.fire(i, state=state, recall=self.recall)
        self._log(CONTROLS[i])
        self.question_steps += 1

        if i == SCAN:
            g.focus.clear()
            self._log('|scan|')
            self.feed(self.raw)
        if emitted:
            g.focus.clear()
            self.buffer.extend(emitted)
            g.stats['writes'] += 1
            g.stats['written_bytes'] += len(emitted)
            self.feed(emitted)

        if self.telemetry is not None:
            self.telemetry.record(g, i, self.staged, self.buffer)

        # Check for submit or step cap.
        force = self.question_steps >= STEP_CAP and i != SUBMIT
        if i == SUBMIT or force:
            if force:
                g.stats['forced_submits'] += 1
            self.last_submit = repr(bytes(self.buffer[:80]))
            g.stats['nonempty'] += int(bool(self.buffer))
            g.stats['submit_attempts'] += 1
            page = self.env.page
            frontier = self.env.state['stage'] if isinstance(self.env, Factoids) else None
            transition = self.env.move(SUBMIT, bytes(self.buffer))
            if transition == 'passes':
                result = 'tier win' if page == frontier else 'review pass'
            elif transition == 'commands':
                result = 'command accepted'
            else:
                result = 'miss'
            preview = self.last_submit + ('…' if len(self.buffer) > 80 else '')
            kind = 'forced submit' if force else 'submit'
            self.last_result = f'#{g.stats["actions"]} · {page} · {kind} {preview} · {result}'
            self._log(self.last_result)
            if transition == 'passes':
                g.stats['submit_correct'] += 1
            self.finish_round(transition or 'skip', force)
            self._next_question(transition or 'skip')
            return
