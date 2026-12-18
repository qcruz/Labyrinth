"""Build a local pilot from original exercises and Austin et al. MBPP (CC BY 4.0)."""
import ast
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "data"
SOURCE = ROOT / "coding"
CREDIT = ("Austin et al., Mostly Basic Python Problems, training IDs 601–974. "
          "https://github.com/google-research/google-research/tree/master/mbpp "
          "https://creativecommons.org/licenses/by/4.0/ "
          "Extracted descriptions and literal assertion pairs. Solutions omitted.")


def pairs():
    for line in (SOURCE / "mbpp_train.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not 601 <= row["task_id"] <= 974:
            continue
        for test in row["tests"]:
            try:
                stmt, = ast.parse(test.strip()).body
                if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
                    continue
                op, = stmt.test.ops
                call = stmt.test.left
                if not isinstance(op, ast.Eq) or not isinstance(call, ast.Call):
                    continue
                if not isinstance(call.func, ast.Name) or call.keywords:
                    continue
                if any(not isinstance(x, (ast.Constant, ast.List, ast.Tuple, ast.Load,
                                          ast.UnaryOp, ast.USub))
                       for arg in call.args for x in ast.walk(arg)):
                    continue
                target = stmt.test.comparators[0]
                if not isinstance(target, ast.Constant) or type(target.value) not in (int, bool, str):
                    continue
                ans = str(target.value)
                if not re.fullmatch(r'[A-Za-z0-9]{1,12}', ans):
                    continue
                code = ast.unparse(call)
                if len(code) <= 90:
                    yield row, code, ans
                    break
            except (ValueError, SyntaxError):
                continue


def build():
    train, held = [], []
    counts = Counter()

    def add(key, prompt, code, answer, family, hold=False):
        tokens = re.findall(r"""'[^']*'|"[^"]*"|\w+|//|==|<=|>=|\*\*|\n| {4}|[^\s]""", code)
        ctx = ["Python", *prompt.split(), ">>>", *tokens, "Output:"]
        (held if hold else train).append(dict(id="python_v1_"+str(key), context_tokens=ctx,
            answer=answer, q_type=family, source="mbpp_train" if prompt else "original_python",
            difficulty_tier=2 if prompt else 1, distractors=[], attempts=0,
            correct_count=0, retired=False, last_used=None))

    for q in json.loads((ROOT / 'previews/python_expressions_v1.json').read_text())['questions']:
        add(q['id'], '', ' '.join(q['context_tokens'][2:-1]), q['answer'], q['q_type'], True)
    for n in range(1, 13):
        add(f'add{n}', '', f'print({n} + {n+2})', str(2*n+2), 'python_add')
        add(f'loop{n}', '', f's = 0\nfor i in range({n}):\n    s = s + i\nprint(s)',
            str(n*(n-1)//2), 'python_loop')
        add(f'mul{n}', '', f'print({n} * {n+1})', str(n*(n+1)), 'python_multiply', True)
    for n in range(2, 6):
        examples = {
            "assign": (f"x = {n}\nprint(x * 3)", n*3),
            "index": (f"a = [{n}, {n+3}, {n+5}]\nprint(a[1])", n+3),
            "sum": (f"print(sum([{n}, {n+1}, {n+2}]))", 3*n+3),
            "compare": (f"print({n} > 3)", n > 3),
            "branch": (f"x = {n}\nif x > 3:\n    print(8)\nelse:\n    print(9)", 8 if n>3 else 9),
            "mod": (f"print({n+9} % 4)", (n+9)%4),
        }
        for name, (code, answer) in examples.items():
            add(f"{name}{n}", "", code, str(answer), "python_"+name)
    for row, code, ans in pairs():
        if counts[ans] < 5:
            counts[ans] += 1
            add(row['task_id'], row['text'], code, ans, 'mbpp_literal')
    for name, rows in [('pilot', train), ('holdout', held)]:
        (SOURCE / (name+'.json')).write_text(json.dumps(dict(attribution=CREDIT, questions=rows)))
        print(name, len(rows))


if __name__ == "__main__":
    build()
