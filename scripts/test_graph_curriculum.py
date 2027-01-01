"""Scripted control checks for the tiered curriculum system."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.environments.graph_reading import Factoids, Reader
from src.world_model.potential import CONTROL_ID, PotentialGraph, SUBMIT
from scripts.graph_stages import TIERS, SLOTS_PER_TIER, accepts


class Walkthrough(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'tiny.json'
        self.path.write_text(json.dumps({'questions':[
            dict(id=str(i),context_tokens='what is 14 times 9'.split(),answer='126')
            for i in range(50)]}))

    def make(self, stage='control'):
        e = Factoids(dict(stage=stage), self.path)
        e.rng.seed(5)
        return Reader(PotentialGraph(seed=7), e)

    def steps(self, r, *names):
        for name in names:
            i = CONTROL_ID[name]
            with patch.object(r.graph, 'select', return_value=i):
                r.step()

    def test_any_control_pass_is_not_a_submission(self):
        from scripts.graph_metrics import SelectionMetrics
        r = self.make()
        r.telemetry = SelectionMetrics({}, 'training')
        self.steps(r, 'appendActive')
        self.assertEqual(r.env.state['wins'], 1)
        self.assertEqual(r.graph.stats['control_passes'], 1)
        self.assertEqual(r.graph.stats['passes'], 1)
        self.assertEqual(r.graph.stats['submit_attempts'], 0)
        self.assertEqual(r.graph.stats['submit_correct'], 0)
        self.assertEqual(r.telemetry.data['total']['control_passes'], 1)
        self.assertEqual(r.telemetry.data['total']['success'], 1)
        r.env.state.update(stage='submit', wins=0)
        self.steps(r, 'appendActive')
        self.assertIn('review pass', r.last_result)
        self.assertEqual(r.env.state['wins'], 0)
        self.assertEqual(r.env.page, 'submit')
        self.steps(r, 'appendActive')
        self.assertEqual(r.graph.stats['passes'], 2)
        self.steps(r, 'submit')
        self.assertEqual(r.env.state['wins'], 1)
        self.assertEqual(r.graph.stats['submit_attempts'], 1)
        self.assertEqual(r.graph.stats['submit_correct'], 1)

    def test_write_requires_emission_nonempty_requires_submission(self):
        from scripts.graph_metrics import SelectionMetrics
        r = self.make('write')
        r.telemetry = SelectionMetrics({}, 'training')
        self.steps(r, 'scan')
        self.assertEqual(r.env.state['wins'], 0)
        self.steps(r, 'appendActive')
        self.assertEqual(r.env.state['wins'], 1)
        self.assertEqual(r.graph.stats['submit_attempts'], 0)
        self.assertEqual(r.telemetry.data['total']['write_passes'], 1)
        r = self.make('nonempty')
        self.steps(r, 'appendActive')
        self.assertEqual(r.env.state['wins'], 0)
        self.steps(r, 'submit')
        self.assertEqual(r.env.state['wins'], 1)
        self.assertEqual(r.graph.stats['submit_attempts'], 1)

    def test_stream_accepts_valid_actions_before_last_byte(self):
        for stage, action in [('control', 'scan'), ('write', 'appendActive'),
                              ('submit', 'submit'), ('nonempty', 'submit'), ('answer', 'submit')]:
            with self.subTest(stage=stage):
                r = self.make(stage)
                r.streaming = True
                r.observe()
                if stage in ('nonempty','answer'):
                    r.buffer.extend(b'126')
                self.steps(r, action)
                self.assertEqual(r.env.state['wins'], 1)
                self.assertEqual(r.graph.stats['training_early_passes'], int(action == 'submit'))

    def test_early_wrong_submission_repeats_without_reading_remainder(self):
        r = self.make('answer')
        r.streaming = True
        r.observe()
        before = r.graph.stats['external_bytes']
        prompt = r._input
        r.buffer.extend(b'12')
        self.steps(r, 'submit')
        self.assertEqual(r.graph.stats['external_bytes'] - before, 1)
        self.assertEqual(r.env.state['wins'], 0)
        self.assertEqual(r._input, prompt)
        self.assertFalse(r.buffer)
        self.assertEqual(r.graph.stats['training_early_attempts'], 1)

    def test_early_context_and_budgets(self):
        for stage, prefix in zip(TIERS, [b'what', b'what is', b'what is 14', b'what is 14 times']):
            r = self.make(stage)
            self.assertEqual(r._input.splitlines()[0], prefix)
            self.assertEqual((r.step_cap, r.idle_limit), (64, 8))
        self.assertTrue(self.make('copyAnswer')._input.endswith(b'what is 14 times 9 126'))
        class Page:
            def read(self):
                return b'page'
        sandbox = Reader(PotentialGraph(seed=2), Page())
        self.assertEqual((sandbox.step_cap, sandbox.idle_limit), (30, 3))

    def test_tier_init(self):
        env = self.make().env
        self.assertEqual(env.page, 'control')
        self.assertEqual(env.state['seen'], [('control', 0)])
        self.assertEqual(env.state['wins'], 0)

    def test_correct_answer_new_question(self):
        r = self.make()
        self.steps(r, 'submit')
        self.assertEqual(r.env.state['current'], ['control', 1])
        self.assertEqual(r.env.state['wins'], 1)

    def test_wrong_answer_repeats_current(self):
        r = self.make('NEXT')
        r.env.move(SUBMIT, b'NEXT')
        self.steps(r, 'submit')
        self.assertEqual(r.env.state['current'], ['NEXT', 1])
        # A JSON round trip turns tuple entries into lists.
        restored = Factoids(json.loads(json.dumps(r.env.state)), self.path)
        restored.skip()
        self.assertEqual(restored.state['current'], ['NEXT', 1])

    def test_unique_passes_survive_resume_and_reviews(self):
        env = self.make().env
        first = env.state['current']
        env.move(SUBMIT, b'')
        restored = Factoids(json.loads(json.dumps(env.state)), self.path)
        second = restored.state['current']
        restored.state['current'] = first
        restored.move(SUBMIT, b'')
        self.assertEqual(len(restored.state['passed_ids']), 1)
        restored.state['current'] = second
        restored.move(SUBMIT, b'')
        self.assertEqual(len(restored.state['passed_ids']), 2)

    def test_tier_advancement(self):
        env = self.make().env
        for _ in range(SLOTS_PER_TIER):
            env.move(SUBMIT, b'x')
        self.assertEqual(env.page, 'submit')
        self.assertEqual(env.state['wins'], 0)

    def test_review_correct_no_advance(self):
        env = self.make().env
        for _ in range(SLOTS_PER_TIER):
            env.move(SUBMIT, b'x')
        challenge = env.state['current'][:]
        cursor = env.state['cursor']
        for _ in range(4):
            env.skip()
            self.assertEqual(env.state['current'], challenge)
        env.skip()
        self.assertEqual(env.page, 'control')
        env = Factoids(json.loads(json.dumps(env.state)), self.path)
        env.skip()
        self.assertEqual(env.page, 'control')
        self.assertEqual(env.move(SUBMIT, b'x'), 'passes')
        self.assertEqual(env.state['wins'], 0)
        self.assertEqual(env.page, 'submit')
        self.assertEqual(env.state['current'], challenge)
        self.assertEqual(env.state['cursor'], cursor)
        self.assertEqual(len(env.state['seen']), 11)

    def test_byte_prediction_cannot_interrupt_reading(self):
        from src.environments.graph_reading import control_thresholds
        r = self.make()
        g = r.graph
        g.potentials()
        base = g.memory._base.copy()
        base.fill(0)
        base[g.memory.slot[r.raw[0]]] = 1000.
        with patch.object(g.memory, 'base_scores', return_value=base):
            self.assertNotIn(r.raw[0], control_thresholds(g))
            self.assertNotIn(r.raw[0], g.threshold_history)

    def test_step_cap_discards_even_a_correct_buffer(self):
        from src.environments.graph_reading import STEP_CAP
        r = self.make(stage='N')
        r.env.move(SUBMIT, b'N')
        r.observe()
        s = r.env.state
        old_current = s['current']
        r.buffer.extend(b'N')
        wins = s['wins']
        for _ in range(STEP_CAP):
            with patch.object(r.graph, 'select', return_value=CONTROL_ID['scan']):
                r.step()
        self.assertEqual(s['current'], old_current)
        self.assertEqual(s['wins'], wins)
        self.assertEqual(r.graph.stats['no_submit_misses'], 1)
        self.assertEqual(r.graph.stats['submit_attempts'], 0)
        self.assertFalse(r.buffer)

    def test_post_input_idle_resets_on_control(self):
        from src.environments.graph_reading import IDLE_LIMIT
        r = self.make(stage='N')
        r.streaming = True
        r.buffer.extend(b'N')
        with patch.object(r.graph, 'select', side_effect=(
                [None]*(IDLE_LIMIT-1) + [CONTROL_ID['dampen']] +
                [None]*(IDLE_LIMIT-1) + [SUBMIT])):
            for _ in range(2*IDLE_LIMIT):
                r.step()
        self.assertEqual(r.graph.stats['submit_correct'], 1)
        self.assertEqual(r.graph.stats['no_submit_misses'], 0)

    def test_idle_miss_without_a_selection(self):
        from scripts.graph_metrics import SelectionMetrics
        from src.environments.graph_reading import IDLE_LIMIT
        r = self.make(stage='N')
        r.streaming = True
        r.telemetry = SelectionMetrics({}, 'training')
        with patch.object(r.graph, 'select', return_value=None):
            for _ in range(IDLE_LIMIT):
                r.step()
        row = r.telemetry.data['pages']['N']
        self.assertEqual((row['rounds'], row['no_submit']), (1, 1))
        self.assertEqual(r.graph.stats['submit_attempts'], 0)

    def test_prerequisites_do_not_inspect_answers(self):
        r = self.make()
        for name in ('appendConnected','keepFirst','keepLast','backspace','clear','boostOutput'):
            self.assertIn(CONTROL_ID[name], r.blocked())
        self.assertNotIn(SUBMIT, r.blocked())
        r.buffer.extend(b'??')
        self.assertNotIn(CONTROL_ID['appendConnected'], r.blocked())

    def test_accepts(self):
        """Acceptance logic for each stage type."""
        self.assertTrue(accepts('control', b'', b''))
        self.assertTrue(accepts('submit', b'', b''))
        self.assertTrue(accepts('write', b'x', b''))
        self.assertFalse(accepts('write', b'', b''))
        self.assertTrue(accepts('nonempty', b'x', b''))
        self.assertFalse(accepts('nonempty', b'', b''))
        self.assertTrue(accepts('byte', b'x', b''))
        self.assertFalse(accepts('byte', b'xx', b''))
        self.assertTrue(accepts('multibyte', b'xx', b''))
        self.assertFalse(accepts('multibyte', b'x', b''))
        self.assertTrue(accepts('digit', b'5', b''))
        self.assertFalse(accepts('digit', b'a', b''))
        self.assertTrue(accepts('letter', b'a', b''))
        self.assertFalse(accepts('letter', b'5', b''))
        self.assertTrue(accepts('upper', b'A', b''))
        self.assertFalse(accepts('upper', b'a', b''))
        self.assertTrue(accepts('containsUpper', b'xAy', b''))
        self.assertFalse(accepts('containsUpper', b'xy', b''))
        self.assertTrue(accepts('containsN', b'xNy', b''))
        self.assertFalse(accepts('containsN', b'xy', b''))
        self.assertTrue(accepts('N', b'N', b''))
        self.assertTrue(accepts('NE', b'NE', b''))
        self.assertTrue(accepts('NEX', b'NEX', b''))
        self.assertTrue(accepts('NEXT', b'NEXT', b''))
        self.assertFalse(accepts('NEXT', b'NEX', b''))
        # Copy and hidden stages.
        self.assertTrue(accepts('copy1', b'1', b'126'))
        self.assertTrue(accepts('copy2', b'12', b'126'))
        self.assertTrue(accepts('copyAnswer', b'126', b'126'))
        self.assertTrue(accepts('predict1', b'1', b'126'))
        self.assertFalse(accepts('answer', b'\xc3', 'é'.encode()))

    def test_short_and_binary_prefix(self):
        for stage in ('copy2', 'predict2', 'answer'):
            self.assertTrue(accepts(stage, b'B', b'B'))
        self.assertTrue(accepts('predict1', b'\xc3', 'é'.encode()))
        self.assertFalse(accepts('answer', b'\xc3', 'é'.encode()))

    def test_seen_pool_grows(self):
        """Seen pool grows as new slots are created."""
        r = self.make()
        s = r.env.state
        initial_seen = len(s['seen'])
        # Pass a slot — creates a new one which enters seen.
        self.steps(r, 'submit')
        self.assertEqual(len(s['seen']), initial_seen + 1)

    def test_full_tier_progression(self):
        """Can advance through multiple tiers."""
        r = self.make()
        s = r.env.state
        for stage in TIERS[:3]:
            self.assertEqual(r.env.page, stage)
            for _ in range(SLOTS_PER_TIER):
                r.env.move(SUBMIT, b'x')
        self.assertEqual(s['stage'], 'nonempty')

    def test_verified_control_completion_arms_sandbox(self):
        from scripts.graph_schedule import Schedule
        from scripts.graph_stages import CONTROL_STAGES
        env = self.make().env
        schedule = Schedule(self.path.parent, env.state)
        for stage in CONTROL_STAGES:
            self.assertEqual(env.page, stage)
            data = {'containsDigit':b'a9','NE':b'NE',
                    'NEX':b'NEX','NEXT':b'NEXT'}.get(stage,b'N')
            for _ in range(SLOTS_PER_TIER):
                self.assertIsNone(schedule.left())
                schedule.tick()
                self.assertEqual(env.move(SUBMIT,data),'passes')
        self.assertEqual(env.page,'copyAnswer')
        self.assertEqual(schedule.left(),10000)
        schedule.tick()
        self.assertEqual(schedule.left(),9999)

    def test_ten_wins_per_skill(self):
        self.assertEqual(TIERS, ('control','submit','write','nonempty',
            'containsLetter','containsDigit','A-N','M-Z','M-O','containsN',
            'N','NE','NEX','NEXT','copyAnswer','answer'))
        env = self.make().env
        for stage in TIERS:
            data = {'containsDigit':b'x7', 'copyAnswer':b'126', 'answer':b'126',
                    'NE':b'NE','NEX':b'NEX','NEXT':b'NEXT'}.get(stage,b'N')
            for win in range(10):
                self.assertEqual((env.page,env.state['wins']), (stage,win))
                self.assertEqual(env.move(SUBMIT,data),'passes')
        self.assertEqual((env.page,env.state['wins']), ('answer',10))
        self.assertTrue(accepts('containsLetter',b'1z2',b''))
        self.assertFalse(accepts('containsLetter',b'123',b''))

    def test_digit_progression(self):
        for value in (b'0', b'9', b'a7', b'23'):
            self.assertTrue(accepts('containsDigit', value, b''))
            self.assertEqual(accepts('digit', value, b''), len(value)==1)
        for value in (b'', b'abc', bytes([0]), b'/:'):
            self.assertFalse(accepts('containsDigit', value, b''))
        env = self.make('containsDigit').env
        self.assertTrue(env.read().endswith(b'0 1 2 3 4 5 6 7 8 9'))
        for _ in range(SLOTS_PER_TIER):
            env.move(SUBMIT,b'x7')
        self.assertEqual(env.page,'A-N')
        self.assertEqual(env.state['wins'],0)

    def test_previous_digit_checkpoint_keeps_progress(self):
        from scripts.graph_stages import curriculum
        s = dict(stage='digit', wins=9, legacy_ranges=False, curriculum_version=1)
        env = Factoids(s, self.path)
        self.assertEqual(curriculum(s).index('digit'),4)
        self.assertNotIn('containsDigit',curriculum(s))
        env.move(SUBMIT,b'4')
        self.assertEqual(env.page,'letter')

    def test_ranges(self):
        env = self.make('A-N').env
        for stage, first, last, bad, following in [
                ('A-N', b'A', b'N', b'O', 'M-Z'),
                ('M-Z', b'M', b'Z', b'L', 'M-O'),
                ('M-O', b'M', b'O', b'P', 'containsN')]:
            self.assertEqual(env.page, stage)
            self.assertTrue(accepts(stage, first, b''))
            self.assertTrue(accepts(stage, last, b''))
            self.assertTrue(accepts(stage, b'abc ' + first + b' xyz', b''))
            for invalid in (b'', bad, b'n', b'abc ' + bad):
                self.assertFalse(accepts(stage, invalid, b''))
            for _ in range(SLOTS_PER_TIER):
                self.assertEqual(env.move(SUBMIT, b'abc N xyz'), 'passes')
            self.assertEqual(env.page, following)

    def test_exact_n_and_review_results(self):
        r = self.make('N')
        self.steps(r, 'scan')
        self.assertIsNone(r.last_submit)
        self.assertEqual(r.env.state['wins'], 0)
        r.buffer.extend(b'N ')
        self.steps(r, 'submit')
        self.assertIn('miss', r.last_result)
        self.assertEqual(r.env.state['wins'], 0)
        r.buffer.extend(b'N')
        self.steps(r, 'submit')
        self.assertIn('tier win', r.last_result)
        r.env.state['current'] = ['upper', 2]
        r.observe()
        r.buffer.extend(b'N')
        self.steps(r, 'submit')
        self.assertIn('review pass', r.last_result)
        self.assertEqual(r.graph.stats['submit_correct'], 2)
        self.assertEqual(r.env.state['wins'], 1)

    def test_resume_past_ranges(self):
        from scripts.graph_stages import curriculum
        s = dict(stage='N', wins=2, legacy_ranges=True)
        env = Factoids(s, self.path)
        self.assertEqual(curriculum(s).index(s['stage'])*10+s['wins'], 72)
        for _ in range(8):
            env.move(SUBMIT, b'N')
        self.assertEqual(env.page, 'NE')
