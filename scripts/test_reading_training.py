import unittest
from unittest.mock import patch
from scripts.reading_training import read_questions, question_stream
from scripts.self_test_round import ObservationRound
from scripts.train_focused import build_an
from scripts.start_examples import begin
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, watching
from src.environments.text_production import TextProductionEnv
from src.data_generators.textprod_db import TextProdDB, question_rate, pool_scores


class ReadingTests(unittest.TestCase):
    def run_question(self, answer, outputs):
        graph = TokenGraphWorldModel()
        graph.input_mode = "encoded_v1"
        graph.command_navigation = graph.sequence_tests = True
        graph.stream_rounds = graph.round_tests = graph.sparse_reward = True
        graph.enable_shutter()
        model = build_an(graph)
        env = TextProductionEnv(max_rounds=1)
        env.set_tools(graph, an=model)
        env._db = TextProdDB()
        q = dict(id="test",context_tokens=["red","car"],answer=answer)
        env._db.questions = [q]
        begin(dict(exact_only=True), env)
        tests = ByteTests(reading=True)
        seen = []
        score = ObservationRound._score_text
        def submit(round_env, info):
            seen.append((round_env.raw_prefix,graph.byte_shutter.counts["bytes"]))
            round_env._pending_answers = None
            output = outputs[len(seen)-1]
            round_env.string_buffer = [output] if output else []
            return score(round_env,info)
        with watching(tests,model,"training"), patch.object(ObservationRound,"_score_text",submit), \
                patch.object(tests.stop_rng,"randrange",return_value=3), \
                patch.object(env,"step",side_effect=AssertionError("whole-answer step")), \
                patch("scripts.reading_training._maybe_save_db"), patch("scripts.start_examples.save",return_value=1), \
                patch("scripts.self_test_round.reinforce") as credit:
            batch = read_questions(graph,env,tests,1)
            self.assertEqual(credit.call_count,len(outputs))
        self.assertEqual(q["attempts"],1)
        self.assertEqual(graph.byte_shutter.counts["bytes"],len(("red car "+answer).encode()))
        self.assertIsNone(tests.observer)
        self.assertEqual(batch[0],[])
        self.assertTrue(ByteTests(tests.state_dict()).reading)
        return q, seen, batch, tests

    def test_continuous(self):
        q, seen, batch, tests = self.run_question("blue",[" car","blXe","e"])
        self.assertEqual(seen,[(b"red",3),(b"red car ",8),(b"red car blu",11)])
        self.assertEqual(question_rate(q),8/9)
        self.assertEqual(batch[1],8/9)
        self.assertEqual(batch[8]["n_correct"],0)
        self.assertEqual(tests.metrics["training_bytes"],9)
        self.assertEqual(set(tests.stops),{"answer","random","final"})

    def test_one_byte_target(self):
        q, seen, batch, tests = self.run_question("x",[" ","x"])
        self.assertEqual(seen,[(b"red",3),(b"red car ",8)])
        self.assertEqual(batch[8]["n_first_correct"],1)
        self.assertEqual(question_rate(q),1)
        self.assertEqual(tests.totals["tests"],2)

    def test_skipped_stop(self):
        q,_,batch,_ = self.run_question("x",["","x"])
        self.assertEqual(batch[8]["n_correct"],0)
        self.assertEqual(q["byte_total"],2)
        self.assertEqual(batch[1], .5)
        self.assertEqual(question_rate(q), .5)

    def test_db(self):
        db=TextProdDB()
        q=dict(id="new", answer="a", attempts=100,correct_count=0)
        db.questions=[q,dict(id="second",answer="b",attempts=10,correct_count=8)]
        with patch("src.data_generators.textprod_db.random.random",return_value=0):
            db.record_attempt("new",False,byte_score=(9,10))
            db.record_attempt("new",False,byte_score=(9,10))
            db.rerank_questions()
            self.assertEqual(q["difficulty_tier"],1)
            self.assertFalse(q.get("retired"))
            db.record_attempt("new",True,byte_score=(1,1))
        self.assertEqual(q["retire_reason"],"mastered")
        self.assertAlmostEqual(question_rate(q),19/21)
        self.assertAlmostEqual(pool_scores([q])["pool_lifetime"],100*19/21,places=5)

    def test_media(self):
        frame = bytes([0, 255])
        self.assertEqual(question_stream(dict(context_tokens=["x"], image=list(frame), answer="y")),
                         (b"x " + frame + b" y", 5))
        self.assertEqual(question_stream(dict(context_tokens=["draw"], generate="image",
                         media_target=list(frame), answer="PNG")), (b"draw " + frame, 5))
