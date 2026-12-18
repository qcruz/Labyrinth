"""Interpret a small Python subset. Source never runs as Python bytecode."""
import ast
import json
import operator
import resource
import sys

MEM = 64 << 20
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge}
FUNCS = dict(abs=abs, len=len, sum=sum, min=min, max=max, range=range)
ALLOWED = {ast.Module, ast.Expr, ast.Assign, ast.Name, ast.Load, ast.Store,
           ast.Constant, ast.List, ast.Tuple, ast.BinOp, ast.UnaryOp, ast.USub,
           ast.Compare, ast.If, ast.For, ast.Call, ast.Subscript, *OPS}


class Limit(Exception):
    pass


def check(ok):
    if not ok:
        raise Limit


def budget():
    global remaining
    remaining -= 1
    check(remaining >= 0)
    if sys.platform == 'darwin':
        check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < MEM)


def validate(node, depth=1):
    global nodes
    nodes += 1
    check(nodes <= 256 and depth <= 16)
    if type(node) not in ALLOWED:
        raise PermissionError
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in (*FUNCS, 'print') or node.keywords:
            raise PermissionError
    if isinstance(node, (ast.For, ast.Assign)):
        targets = [node.target] if isinstance(node, ast.For) else node.targets
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            raise PermissionError
    for child in ast.iter_child_nodes(node):
        validate(child, depth+1)


def value(node):
    budget()
    result = expression(node)
    if type(result) in (int, bool):
        check(result.bit_length() <= 256)
    elif type(result) is str:
        check(len(result.encode()) <= 1024)
    elif type(result) in (list, tuple, range):
        check(len(result) <= 256)
        check(all(type(x) in (int, bool, str) for x in result))
        check(sum(len(x.encode()) for x in result if type(x) is str) <= 1024)
    else:
        raise PermissionError
    return result


def emit(items):
    global output
    for i, item in enumerate(items):
        output += (' ' if i else '') + str(item)
        check(len(output.encode()) <= 1024)
    output += '\n'
    check(len(output.encode()) <= 1024)


def expression(n):
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        return variables[n.id]
    if isinstance(n, (ast.List, ast.Tuple)):
        items = [value(e) for e in n.elts]
        return items if isinstance(n, ast.List) else tuple(items)
    if isinstance(n, ast.Subscript):
        return value(n.value)[value(n.slice)]
    if isinstance(n, ast.UnaryOp):
        return -value(n.operand)
    if isinstance(n, ast.Compare):
        left = value(n.left)
        for op, rhs in zip(n.ops, n.comparators):
            right = value(rhs)
            if not OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(n, ast.BinOp):
        a, b = value(n.left), value(n.right)
        if isinstance(n.op, (ast.Pow, ast.Mod)):
            check(isinstance(a, int) and isinstance(b, int))
            if isinstance(n.op, ast.Pow):
                check(0 <= b <= 256)
        if isinstance(n.op, ast.Mult):
            for obj, count in ((a, b), (b, a)):
                if isinstance(obj, (list, tuple, str)):
                    check(isinstance(count, int) and len(obj)*count <= (1024 if isinstance(obj, str) else 256))
        return OPS[type(n.op)](a, b)
    if isinstance(n, ast.Call) and n.func.id in FUNCS:
        return FUNCS[n.func.id](*(value(arg) for arg in n.args))
    raise PermissionError


def block(body, top=False):
    global iterations, line
    for n in body:
        line = n.lineno
        budget()
        if isinstance(n, ast.Assign):
            variables[n.targets[0].id] = value(n.value)
        elif isinstance(n, ast.If):
            block(n.body if value(n.test) else n.orelse)
        elif isinstance(n, ast.For):
            for item in value(n.iter):
                iterations += 1
                check(iterations <= 256)
                variables[n.target.id] = item
                block(n.body)
            block(n.orelse)
        elif isinstance(n, ast.Expr):
            e = n.value
            if isinstance(e, ast.Call) and e.func.id == 'print':
                emit([value(arg) for arg in e.args])
            else:
                result = value(e)
                if top and n is body[-1]:
                    emit([result])
        else:
            raise PermissionError


def run():
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform != 'darwin':
        resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, 3))
    source = sys.stdin.buffer.read(1025)
    try:
        check(len(source) <= 1024)
        budget()
        tree = ast.parse(source.decode('utf8'))
        validate(tree)
        budget()
        block(tree.body, True)
        return 'ok', output.rstrip('\n')
    except (Limit, MemoryError, RecursionError, OverflowError):
        return 'limit', ''
    except PermissionError:
        return 'denied', ''
    except Exception as exc:
        return 'error', f'{type(exc).__name__} line {getattr(exc, "lineno", line)}'


if __name__ == '__main__':
    remaining, iterations, nodes, line = 10000, 0, 0, 1
    variables, output = {}, ''
    print(json.dumps(run()))
