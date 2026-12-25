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
    """Tiered curriculum. 10 question slots per difficulty tier.

    Each slot gets random feed text from the question bank. The text is fixed
    once assigned. Correct answers on new slots count toward tier advancement.
    Correct answers on review slots earn new content but don't advance.
    Wrong answers return to a random seen slot.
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

        # State: stage (current tier), slots, seen, passed, wins, text_cursor.
        state.setdefault('stage', TIERS[0])
        if state['stage'] not in TIERS:
            state['stage'] = TIERS[0]
        state.setdefault('wins', 0)
        state.setdefault('text_cursor', 0)

        # Slots: list of {id, text_idx, tier} dicts. Each is a question.
        # Seen: slot ids the model has been exposed to.
        # Passed: slot ids answered correctly.
        self.slot_map = {}
        slots = state.get('slots', [])
        if not slots:
            # Seed tier 1 with 10 slots, all marked seen.
            slots = self._make_tier(state)
            state['seen'] = [s['id'] for s in slots]
            state['passed'] = []
        else:
            for s in slots:
                self.slot_map[s['id']] = s
        state['slots'] = slots
        state.setdefault('seen', [])
        state.setdefault('passed', [])

        if state.get('current') not in self.slot_map:
            state['current'] = self.rng.choice(state['seen'])

    def _make_tier(self, state):
        """Create SLOTS_PER_TIER required slots at the current stage."""
        slots = state.get('slots', [])
        next_id = max((s['id'] for s in slots), default=0) + 1
        cursor = state.get('text_cursor', 0)
        tier = state['stage']
        new = []
        for i in range(SLOTS_PER_TIER):
            idx = (cursor + i) % len(self.text_pool)
            new.append(dict(id=next_id + i, text_idx=idx, tier=tier, required=True))
        state['text_cursor'] = (cursor + SLOTS_PER_TIER) % len(self.text_pool)
        slots.extend(new)
        state['slots'] = slots
        for s in new:
            self.slot_map[s['id']] = s
        return new

    @property
    def page(self):
        return self.state['stage']

    def _slot_text(self, slot):
        return self.text_pool[slot['text_idx'] % len(self.text_pool)]

    def read(self):
        slot = self.slot_map[self.state['current']]
        prompt, target = self._slot_text(slot)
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
        current = s['current']
        slot = self.slot_map[current]
        _, target = self._slot_text(slot)
        ok = accepts(s['stage'], output, target.encode())
        seen = s['seen']
        passed = s['passed']
        if not ok:
            # Wrong answer — jump to a random seen slot.
            others = [sid for sid in seen if sid != current]
            s['current'] = self.rng.choice(others) if others else current
            return 'skip'
        # Correct answer.
        is_new = current not in passed
        if is_new:
            passed.append(current)
            s['wins'] = s.get('wins', 0) + 1
            # Tier advancement: all required slots for current tier passed.
            required = [sl['id'] for sl in s['slots']
                        if sl['tier'] == s['stage'] and sl.get('required')]
            passed_set = set(passed)
            if required and all(sid in passed_set for sid in required):
                tier_idx = TIERS.index(s['stage'])
                if tier_idx < len(TIERS) - 1:
                    s['stage'] = TIERS[tier_idx + 1]
                    s['wins'] = 0
                    new_slots = self._make_tier(s)
                    for sl in new_slots:
                        seen.append(sl['id'])
        # Next question: if unpassed required slots remain, go to one of those.
        # Otherwise create a bonus review slot with fresh text.
        unpassed_required = [sl['id'] for sl in s['slots']
                             if sl['tier'] == s['stage'] and sl.get('required')
                             and sl['id'] not in set(passed)]
        if unpassed_required:
            s['current'] = self.rng.choice(unpassed_required)
        else:
            cursor = s.get('text_cursor', 0)
            next_id = max((sl['id'] for sl in s['slots']), default=0) + 1
            idx = cursor % len(self.text_pool)
            new_slot = dict(id=next_id, text_idx=idx, tier=s['stage'])
            s['text_cursor'] = (cursor + 1) % len(self.text_pool)
            s['slots'].append(new_slot)
            self.slot_map[new_slot['id']] = new_slot
            seen.append(new_slot['id'])
            s['current'] = new_slot['id']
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
            others = [sid for sid in seen if sid != s.get('current')]
            if others:
                s['current'] = self.env.rng.choice(others)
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
