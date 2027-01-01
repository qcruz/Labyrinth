"""Byte-only adapters. Environment outcomes never enter the target formula."""
import json
from pathlib import Path
from random import Random
from math import sqrt

from src.world_model.potential import CONTROLS, ACTIVE_CONTROLS, SUBMIT
from .graph_controls import BufferControls
from src.data_generators.replay_labels import answer, media

from scripts.graph_stages import (control_tiers, TIERS, SLOTS_PER_TIER, INSTRUCTIONS, COPY, HIDDEN,
                                  accepts, curriculum)

ROOT = Path(__file__).resolve().parents[2]


SHORT_CONTEXT = {'control': 1, 'submit': 2, 'write': 3, 'nonempty': 4}
REVIEW_INTERVAL = 5


class Factoids:
    """Tiered curriculum. Correct → new question, 10 correct → advance tier.

    Repeat misses. Occasionally review a passed example from a completed tier.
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

        # Older checkpoints recorded one seen entry per new frontier question.
        # A direct jump to a later stage is not proof of control mastery.
        if 'completed_controls' not in state:
            from collections import Counter
            counts = Counter(tier for tier, _ in state.get('seen', ()))
            state['completed_controls'] = [tier for tier in control_tiers(state)
                if counts[tier] >= SLOTS_PER_TIER and tier != state.get('stage')
                and state.get('selection', {}).get('training', {}).get('pages', {}).get(
                    tier, {}).get('success', 0) >= SLOTS_PER_TIER]
        self.passed_ids = set(state.setdefault('passed_ids', []))
        state.setdefault('stage', TIERS[0])
        if state['stage'] not in curriculum(state):
            state['stage'] = TIERS[0]
        state.setdefault('wins', 0)
        state.setdefault('cursor', 0)
        # seen: list of (tier, text_idx) for review on wrong answers.
        state.setdefault('seen', [])
        # current: (tier, text_idx) of the active question.
        if not state.get('current'):
            # A manual stage change abandons the old pending challenge.
            state.pop('review_return', None)
            state.pop('miss_streak', None)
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
        if page in SHORT_CONTEXT:
            words = SHORT_CONTEXT[page]
            # Keep variation between examples without exposing the answer.
            context = ' '.join(prompt.split()[:words])[:12 * words]
            return f"{context}\n{instruction}".encode()
        if page in HIDDEN:
            return f"{instruction}\n{prompt} ".encode()
        if page in COPY:
            return f"{instruction}\n{prompt} {target}".encode()
        if target:
            return f"{prompt} {target}\n{instruction}".encode()
        return f"{prompt}\n{instruction}".encode()

    def skip(self):
        s = self.state
        if self.page != s['stage']:
            return  # Keep a failed review in place. Never nest reviews.
        s['miss_streak'] = s.get('miss_streak', 0) + 1
        if s['miss_streak'] % REVIEW_INTERVAL:
            return
        completed = set(s['completed_controls']) - {s['stage']}
        reviews = [entry for entry in s['seen'] if entry[0] in completed
                   and self.text_pool[entry[1] % len(self.text_pool)][2] in self.passed_ids]
        if reviews:
            s['review_return'] = list(s['current'])
            s['current'] = list(self.rng.choice(reviews))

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
        if current[0] != s['stage']:
            resume = s.pop('review_return', None)
            if resume is None:
                # Legacy reviews had no return pointer.
                resume = next((entry for entry in reversed(s['seen'])
                               if entry[0] == s['stage']), None)
            if resume is not None:
                s['current'] = list(resume)
            else:
                s['current'] = self._next_text(s)
                s['seen'].append(tuple(s['current']))
            return 'passes'
        s['miss_streak'] = 0
        # Correct answer. Only current-tier questions count toward advancement.
        s['wins'] = s.get('wins', 0) + 1
        if s['wins'] >= SLOTS_PER_TIER:
            tiers = curriculum(s)
            tier_idx = tiers.index(s['stage'])
            if s['stage'] in control_tiers(s) and s['stage'] not in s['completed_controls']:
                s['completed_controls'].append(s['stage'])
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

    def move(self, control, output):
        self.env.step_count += 1
        if control == SUBMIT:
            self.nav.offer(output.decode('utf8', 'replace'), ())
            if self.nav.take():
                return 'commands'
        return None


SANDBOX_STEP_CAP = 30
STEP_CAP = 64
END_RESERVE = STEP_CAP - 27  # preserve the existing mid-stream action allowance
IDLE_LIMIT = 8
SANDBOX_IDLE_LIMIT = 3


# Positive half-life graph workers check for interrupts during external reads.
THRESHOLD_SIGMAS = 3.0


def control_thresholds(graph):
    """Use prior scores only. Each executable control has its own history."""
    memory = graph.memory
    scores = memory.base_scores(graph, (), ACTIVE_CONTROLS)
    thresholds = {}
    for node in ACTIVE_CONTROLS:
        score = float(scores[memory.slot[node]])
        count, mean, m2 = graph.threshold_history.get(node, (0, 0., 0.))
        sd = sqrt(max(0., m2 / (count - 1))) if count > 1 else 1.
        thresholds[node] = min(1.-1e-8, mean + THRESHOLD_SIGMAS * sd)
        delta = score - mean
        mean += delta / (count + 1)
        graph.threshold_history[node] = (count + 1, mean, m2 + delta * (score - mean))
    return thresholds


class Reader(BufferControls):
    def __init__(self, graph, environment, telemetry=None, *, streaming=False, capacity_check=None):
        self.capacity_check = capacity_check
        self.streaming = streaming and bool(graph.memory.half_life)
        training = isinstance(environment, Factoids)
        self.step_cap = STEP_CAP if training else SANDBOX_STEP_CAP
        self.idle_limit = IDLE_LIMIT if training else SANDBOX_IDLE_LIMIT
        self.telemetry = telemetry
        self._discovery = None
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

    def feed(self, data, *, external=False, log=True):
        for index, byte in enumerate(data):
            self.graph.activate(byte, external=external,
                                score_next=index == len(data)-1)
            if log:
                self._log(byte)

    def observe(self):
        self._input = self.env.read()
        # Telemetry only. Minimum symbols for each prefix in this input frame.
        self._symbol_costs = [0]
        self.raw = b'' if self.streaming else self._input
        self.graph.previous_input = None
        self._log('|read|')
        self.buffer.clear()
        self.options = b''
        self.reset_controls()
        self.question_steps = 0
        self.end_idle = 0
        self._read_next = self.streaming
        if not self.streaming:
            self._reveal_options()
            self.feed(self.raw, external=True)

    def _reveal_options(self):
        if hasattr(self.env, 'nav'):
            self.options = b' '.join(k.encode() for k in self.env.nav.offered)

    def _stream_action(self):
        """Read as needed and sample a single action, or wait for another byte."""
        g = self.graph
        if self._read_next and len(self.raw) < len(self._input):
            byte = self._input[len(self.raw)]
            formed = g.stats['formed']
            prefix = self.raw + bytes([byte])
            g.activate(byte, external=True, prefix=prefix, symbol_costs=self._symbol_costs)
            self.raw = prefix
            if self._discovery is not None:
                self._discovery[3] += g.stats['formed'] - formed
            self._log(byte)
            self._read_next = False
            if len(self.raw) == len(self._input):
                self._reveal_options()

        reading = len(self.raw) < len(self._input)
        training = isinstance(self.env, Factoids)
        if training and reading and self.question_steps >= STEP_CAP - END_RESERVE:
            # Finish streaming without spending the last controls mid-prompt.
            self._read_next = True
            return None
        blocked = self.blocked()
        if g.memory.experiment is not None:
            g.memory.experiment.blocked = blocked
        # Observe timing only after scoring. The policy receives no end marker.
        wins = g.stats['predictable_wins']
        spikes = g.stats['predictable_spikes']
        chosen = g.select(blocked, thresholds=control_thresholds(g), allow_wait=reading or training)
        if not reading:
            g.stats['post_input_checks'] += 1
            g.stats['post_input_spikes'] += g.stats['predictable_spikes'] - spikes
            g.stats['post_input_spike_wins'] += g.stats['predictable_wins'] - wins
        if chosen is None:
            self._read_next = True
            g.stats['observation_waits' if reading else 'end_idle_decisions'] += 1
            return None
        if reading:
            g.stats['interrupt_actions'] += 1
        # An intervening action breaks adjacency between external bytes.
        g.previous_input = None
        return chosen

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

    def _miss_without_submit(self, reason):
        g = self.graph
        page = self.env.page
        if self.telemetry is not None and not self.decisions:
            self.telemetry.start(page)
        self.last_submit = None
        self.last_result = f'#{g.stats["actions"]} · {page} · miss · {reason}'
        self._log(self.last_result)
        g.stats['no_submit_misses'] += 1
        if isinstance(self.env, Factoids):
            self.env.skip()
        self.finish_round('no_submit')
        self._next_question('skip')

    def step(self):
        g = self.graph
        if isinstance(self.env, Factoids) and not self._input:
            self._miss_without_submit('empty input')
            return
        i = self._stream_action() if self.streaming else g.select(self.blocked())
        if i is None:
            if len(self.raw) == len(self._input):
                self.end_idle += 1
                if self.end_idle >= self.idle_limit:
                    self._miss_without_submit('idle after input')
            return
        self.end_idle = 0
        if self.telemetry is not None and not self.decisions:
            self.telemetry.start(self.env.page)
        # Only external input advances this cursor. Scans and buffer writes
        # may add graph ticks but cannot complete the question.
        unread = len(self._input) - len(self.raw)
        self.last = g.label(i)
        if self.telemetry is not None and g.before_noise is not None:
            g.stats['paired'] += 1
            g.stats['flips'] += int(g.before_noise != i)
        if self.telemetry is not None:
            self.decisions.append((g.before_noise, i))

        # Only count external reads after this decision. Internal writes,
        # rescans and sleep promotions never contribute to the outcome.
        if self.streaming and self.telemetry is not None:
            if self._discovery is not None:
                self.telemetry.discovery(*self._discovery)
            paths = g.novelty_paths
            self._discovery = ([self.env.page, i, paths.reachable.get(i, 0.), 0]
                               if paths is not None else None)

        # Control step — execute the program.
        emitted = self.apply(i)
        # A writer fires once. Its literal then enters the same graph in order.
        if emitted:
            self.buffer.extend(emitted)
            g.stats['writes'] += 1
            g.stats['written_bytes'] += len(emitted)
        g.fire(i, recall=self.recall, emitted=emitted, capacity_check=self.capacity_check)
        self._log(CONTROLS[i])
        if emitted:
            self._log(f'write #{next(iter(self.recall))} {emitted!r}')
        elif self.recall:
            self._log('recall ' + ' '.join(f'#{n}' for n in self.recall))
        self.question_steps += 1

        if self.telemetry is not None:
            self.telemetry.record(g, i, emitted, self.buffer)

        # A qualifying action completes its tier at any point in the stream.
        # Actual submits still take the ordinary path for submission KPIs.
        page = self.env.page if isinstance(self.env, Factoids) else None
        if i != SUBMIT and (page == 'control' or (page == 'write' and emitted)):
            result = 'tier win' if self.env.state['stage'] == page else 'review pass'
            transition = self.env.move(i, bytes(self.buffer))
            self.last_result = f'#{g.stats["actions"]} · {page} · {self.last} · {result}'
            self._log(self.last_result)
            g.stats[page + '_passes'] += 1
            self.finish_round(page + '_pass')
            self._next_question(transition)
            return

        if i != SUBMIT:
            if self.question_steps >= self.step_cap:
                self._miss_without_submit('action limit without submit')
            return

        self.last_submit = repr(bytes(self.buffer[:80]))
        g.stats['nonempty'] += int(bool(self.buffer))
        g.stats['submit_attempts'] += 1
        page = self.env.page
        frontier = self.env.state['stage'] if isinstance(self.env, Factoids) else None
        if unread:
            g.stats['early_submits'] += 1
        transition = self.env.move(SUBMIT, bytes(self.buffer))
        if transition == 'passes':
            result = 'tier win' if page == frontier else 'review pass'
        elif transition == 'commands':
            result = 'command accepted'
        else:
            result = 'miss'
        if unread and isinstance(self.env, Factoids):
            g.stats['training_early_attempts'] += 1
            g.stats['training_early_passes'] += int(transition == 'passes')
            result += f' ({len(self.raw)}/{len(self._input)} bytes read)'
        preview = self.last_submit + ('…' if len(self.buffer) > 80 else '')
        self.last_result = f'#{g.stats["actions"]} · {page} · submit {preview} · {result}'
        self._log(self.last_result)
        if transition == 'passes':
            g.stats['submit_correct'] += 1
        self.finish_round(transition or 'skip')
        self._next_question(transition or 'skip')
        return
