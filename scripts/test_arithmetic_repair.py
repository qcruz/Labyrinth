import ast
from copy import deepcopy
import itertools
import json
import operator
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from scripts import repair_arithmetic as migration, db_checkpoint
from src.data_generators import math_db, textprod_db
from src.data_generators.arithmetic import solve
from src.environments.advanced_math import _three_step_problems


def reference(tokens):
    """Use Python's arithmetic grammar independently of the production solver."""
    def result(node):
        if isinstance(node, ast.Constant):
            return node.value
        op = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul}[type(node.op)]
        return op(result(node.left), result(node.right))
    return result(ast.parse(' '.join(tokens), mode='eval').body)


class PrecedenceTests(unittest.TestCase):
    def test_all_operator_orders(self):
        for ops in itertools.product('+-*', repeat=3):
            tokens = ['13',ops[0],'10',ops[1],'8',ops[2],'2']
            self.assertEqual(solve(tokens), reference(tokens))
        self.assertEqual(solve('3 - 12 + 6 * 5'.split()), 21)
        self.assertEqual(solve('10 * 14 + 6 * 2'.split()), 152)

    def test_generation(self):
        rng = random.getstate()
        self.addCleanup(random.setstate, rng)
        random.seed(61)
        questions = math_db._gen_two_step(200) + math_db._gen_three_step(1000)
        problems = [(q['context_tokens'][:-2], q['correct_int'], list(map(int,q['distractors'])))
                    for q in questions]
        for tokens, answer, options in problems + _three_step_problems():
            self.assertEqual(reference(tokens),answer)
            self.assertNotIn(answer,options)
            self.assertEqual(len(set(options)),4)

    def test_refuse_invalid(self):
        tokens = '13 + 10 + 8 * 2 = ?'.split()
        with self.assertRaises(ValueError):
            math_db._build_question(tokens,62,[1,2,3,4],'three_step')
        with self.assertRaises(ValueError):
            math_db._build_question(tokens,39,[1,2,3,39],'three_step')

    def test_restore_import_and_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'data').mkdir()
            (root/'checkpoints').mkdir()
            source = root/'data/math_db.json'
            target = root/'data/textprod_db.json'
            bad = math_db._build_question('13 + 10 + 8 * 2 = ?'.split(),39,[1,2,3,4],'three_step')
            bad.update(correct='62',correct_int=62,id='old',distractors=['1','2','3','39'])
            good = math_db._build_question('1 + 2 - 3 = ?'.split(),0,[1,2,3,4],'two_step')
            good.update(attempts=5,correct_count=2)
            stale = deepcopy(bad)
            stale.update(id='stale',source='math',answer='62',correct=1,attempts=5,correct_count=1,
                         retired=True,retire_reason='hopeless')
            stale.pop('correct_int')
            stale['context_tokens'].pop()
            source.write_text(json.dumps(dict(stats={'total_attempts':5},questions=[bad,good])))
            target.write_text(json.dumps(dict(stats={'total_attempts':5},questions=[stale])))
            with patch.object(migration,'ROOT',root),patch.object(db_checkpoint,'ROOT',root),patch.object(textprod_db,'MATH_DB_PATH',str(source)):
                db = textprod_db.TextProdDB(str(target))
                db._import_from_math_db()
                self.assertEqual(len(db.questions),1)
                before = [p.read_bytes() for p in [source,target]]
                def fail_second(path,raw):
                    if path==target:
                        raise IOError('test')
                    db_checkpoint.atomic_write(path,raw)
                with patch.object(migration,'atomic_write',fail_second),self.assertRaises(IOError):
                    migration.run(True)
                self.assertEqual(before,[p.read_bytes() for p in [source,target]])
                migration.run(True)
                data = json.loads(source.read_text())
                self.assertEqual(data['questions'][1],good)
                self.assertEqual(data['questions'][0]['correct_int'],39)
                self.assertEqual(data['questions'][0]['correct'],'39')
                fixed = json.loads(target.read_text())['questions'][0]
                self.assertEqual(fixed['previous_id'],'stale')
                self.assertFalse(fixed['retired'])
                self.assertEqual((fixed['attempts'],fixed['correct_count'],fixed['correct']),(0,0,0))
                self.assertEqual(fixed['answer'],'39')
                self.assertNotIn('39',fixed['distractors'])
                db.questions=[fixed]
                db._import_from_math_db()
                self.assertEqual(len(db.questions),2)
                after=[p.read_bytes() for p in [source,target]]
                migration.run(True)
                self.assertEqual(after,[p.read_bytes() for p in [source,target]])
