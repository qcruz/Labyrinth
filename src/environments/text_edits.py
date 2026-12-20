"""Literal draft edits. Only a selected control can change the output."""
from src.world_model.shutter import raw_bytes

JOIN = "«joinText»"
JOIN_TOP = "«joinTop»"
PREPEND = "«prependText»"
BACKSPACE = "«backspace»"
UPPER = "«upperText»"
LOWER = "«lowerText»"
CAPITALIZE = "«capitalizeText»"
SPACE = "«space»"
LINE_BREAK = "«lineBreak»"

# Append-only registry. These correspond to stable transition channels in the WM.
EDITS = {
    JOIN: ("join", "staged", "suffix"),
    JOIN_TOP: ("join", "activated", "piece"),
    PREPEND: ("prefix", "staged", "before"),
    BACKSPACE: ("erase", "last", "character"),
    UPPER: ("uppercase", "letters"),
    LOWER: ("lowercase", "letters"),
    CAPITALIZE: ("capitalize", "initial"),
    SPACE: ("insert", "space"),
    LINE_BREAK: ("new", "line"),
}


def combine(left, right):
    """Keep partial UTF-8 as a shutter label until a full character is assembled."""
    data = raw_bytes(left) + raw_bytes(right)
    try:
        text = data.decode('utf8')
        if not text.startswith('\ue000'):
            return text
    except UnicodeDecodeError:
        pass
    return '\ue000' + data.hex()


def available(action, last, staged):
    if not last:
        return False
    if action in (JOIN, PREPEND):
        return bool(staged)
    if action in (UPPER, LOWER, CAPITALIZE):
        return not last.startswith('\ue000') and edit(action, last) != last
    return True


def edit(action, last, piece=''):
    if action == PREPEND:
        return combine(piece, last)
    if action in (JOIN, JOIN_TOP):
        return combine(last, piece)
    if action == BACKSPACE:
        if last.startswith('\ue000'):
            data = raw_bytes(last)[:-1]
            return combine('', '\ue000'+data.hex()) if data else ''
        return last[:-1]
    if action == UPPER:
        return last.upper()
    if action == LOWER:
        return last.lower()
    if action == CAPITALIZE:
        return last[:1].upper() + last[1:]
    if action == SPACE:
        return combine(last, ' ')
    if action == LINE_BREAK:
        return combine(last, '\n')
    raise ValueError(action)
