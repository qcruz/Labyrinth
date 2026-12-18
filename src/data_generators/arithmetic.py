"""Exact integer arithmetic for the two- and three-operation question formats."""

def solve(tokens):
    """Accumulate signed products, closing each term at + or -."""
    if len(tokens) not in (5, 7) or not all(t.isdecimal() for t in tokens[::2]):
        raise ValueError(f"Invalid arithmetic operands: {tokens}")
    total, term = 0, int(tokens[0])
    for op, right in zip(tokens[1::2], tokens[2::2]):
        n = int(right)
        if op == '*':
            term *= n
        elif op in ('+', '-'):
            total += term
            term = n if op == '+' else -n
        else:
            raise ValueError(f"Unsupported operator: {op}")
    return total + term


def validate(context, answer, distractors, kind):
    if kind not in ('two_step', 'three_step'):
        return
    if context[-2:] != ['=', '?'] or len(context) != (7 if kind == 'two_step' else 9):
        raise ValueError(f"Invalid {kind} format: {context}")
    expected = str(solve(context[:-2]))
    choices = set(map(str, distractors))
    if str(answer) != expected or expected in choices or len(choices) != 4 or len(distractors) != 4:
        raise ValueError(f"Invalid answer or distractors for {context}, expected {expected}")
