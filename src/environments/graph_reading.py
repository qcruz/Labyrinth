"""Byte-only adapters. Environment outcomes never enter the target formula."""
import json
from pathlib import Path
from random import Random

from src.world_model.potential import CONTROLS, SCAN, SUBMIT, WRITERS
from .graph_controls import BufferControls
from src.data_generators.replay_labels import answer, media

from scripts.graph_stages import (TIERS, SLOTS_PER_TIER, INSTRUCTIONS, COPY, HIDDEN,
                                  CONTAINS, WORDS, accepts)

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
        self.text_pool = [(' '.join(q['context_tokens']), str(answer(q)))
                          for q in rows if not q.get('retired') and not media(q)
                          and q.get('context_tokens') and answer(q)]
        if not self.text_pool:
            raise ValueError('No active text questions')
        self.rng.shuffle(self.text_pool)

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
        return self.state['stage']

    def _text(self, entry):
        return self.text_pool[entry[1] % len(self.text_pool)]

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

    def move(self, control, output):
        s = self.state
        current = s['current']
        _, target = self._text(current)
        ok = accepts(current[0], output, target.encode())
        if not ok:
            # Wrong answer — random previously-seen question (any tier).
            if len(s['seen']) > 1:
                others = [q for q in s['seen'] if q != current]
                s['current'] = list(self.rng.choice(others))
            return 'skip'
        # Correct answer. Only current-tier questions count toward advancement.
        if current[0] == s['stage']:
            s['wins'] = s.get('wins', 0) + 1
        if s['wins'] >= SLOTS_PER_TIER:
            tier_idx = TIERS.index(s['stage'])
            if tier_idx < len(TIERS) - 1:
                s['stage'] = TIERS[tier_idx + 1]
            s['wins'] = 0
        s['current'] = self._next_text(s)
        s['seen'].append(tuple(s['current']))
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


STEP_CAP = 30  # max control steps per question before forced submit


class Reader(BufferControls):
    def __init__(self, graph, environment):
        self.graph = graph
        self.env = environment
        self.buffer = bytearray()
        self.last = ''
        self.last_submit = None
        self.question_steps = 0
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

    def step(self):
        g = self.graph
        i = g.select(self.blocked())
        self.last = g.label(i)

        # Non-control = wrong answer. Fire it, skip to a seen question.
        if i not in CONTROLS:
            g.fire(i)
            if 0 <= i < 256:
                self._log(i)
            g.stats['byte_answers'] += 1
            # Skip without calling move() — byte escape is not a real attempt.
            s = self.env.state
            seen = s.get('seen', [])
            current = tuple(s.get('current', []))
            others = [q for q in seen if q != current]
            if others:
                s['current'] = list(self.env.rng.choice(others))
            self._next_question('skip')
            return

        # Control step — execute the program.
        emitted = self.apply(i)
        g.fire(i)
        self._log(CONTROLS[i])
        self.question_steps += 1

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

        # Check for submit or step cap.
        force = self.question_steps >= STEP_CAP and i != SUBMIT
        if i == SUBMIT or force:
            if force:
                g.stats['forced_submits'] += 1
            self.last_submit = repr(bytes(self.buffer[:80]))
            g.stats['nonempty'] += int(bool(self.buffer))
            g.stats['submit_attempts'] += 1
            transition = self.env.move(SUBMIT, bytes(self.buffer))
            if transition == 'passes':
                g.stats['submit_correct'] += 1
            self._next_question(transition or 'skip')
            return
