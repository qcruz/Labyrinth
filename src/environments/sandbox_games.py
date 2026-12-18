"""
Sandbox Games — Specific game types the agent can select and play.

Each game is a self-contained mini-game that generates fresh instances.
Games present as token sequences with 5-option choices, fitting the
sandbox's existing interface.

Game types:
  - math: arithmetic problems (existing)
  - facts: factual knowledge (existing)
  - sudoku: 4x4 mini-sudoku, fill one cell
  - scramble: unscramble a word
  - pattern: complete a number/letter pattern
  - oddoneout: which item doesn't belong
  - connect4: play a column in Connect 4 vs simple opponent

Each game function returns:
  {"tokens": [...], "options": [...], "correct": str, "type": str}
"""

import random

# ── Math (existing, now generated) ──

def generate_math() -> dict:
    """Generate a random arithmetic problem."""
    ops = [
        ("+", lambda a, b: a + b),
        ("-", lambda a, b: a - b),
        ("*", lambda a, b: a * b),
    ]
    op_sym, op_fn = random.choice(ops)
    if op_sym == "*":
        a, b = random.randint(2, 12), random.randint(2, 12)
    elif op_sym == "-":
        a = random.randint(5, 30)
        b = random.randint(1, a)
    else:
        a, b = random.randint(1, 50), random.randint(1, 50)
    answer = op_fn(a, b)
    # Generate 4 nearby distractors
    distractors = set()
    while len(distractors) < 4:
        d = answer + random.choice([-3, -2, -1, 1, 2, 3, 4, -4])
        if d != answer:
            distractors.add(d)
    options = list(distractors)
    random.shuffle(options)
    correct_pos = random.randint(0, 4)
    options.insert(correct_pos, answer)
    options = options[:5]
    return {
        "tokens": ["What", "is", str(a), op_sym, str(b), "?"],
        "options": [str(o) for o in options],
        "correct": str(answer),
        "type": "math",
    }


# ── Facts (existing, now generated from pool) ──

FACT_DB = {
    "has_capital": {
        "France": "Paris", "Japan": "Tokyo", "Germany": "Berlin",
        "Spain": "Madrid", "Italy": "Rome", "Brazil": "Brasilia",
        "Canada": "Ottawa", "Australia": "Canberra", "Egypt": "Cairo",
        "India": "Delhi", "Mexico": "Mexico City", "China": "Beijing",
        "Russia": "Moscow", "Argentina": "Buenos Aires", "Kenya": "Nairobi",
    },
    "has_symbol": {
        "oxygen": "O", "hydrogen": "H", "gold": "Au", "iron": "Fe",
        "silver": "Ag", "carbon": "C", "nitrogen": "N", "helium": "He",
        "sodium": "Na", "potassium": "K",
    },
    "is_a": {
        "cat": "mammal", "eagle": "bird", "salmon": "fish",
        "cobra": "reptile", "frog": "amphibian", "ant": "insect",
        "whale": "mammal", "sparrow": "bird", "shark": "fish",
        "turtle": "reptile", "bee": "insect", "dolphin": "mammal",
    },
    "followed_by": {
        "Monday": "Tuesday", "Tuesday": "Wednesday", "Wednesday": "Thursday",
        "Thursday": "Friday", "Friday": "Saturday", "Saturday": "Sunday",
        "Sunday": "Monday", "January": "February", "March": "April",
        "June": "July", "September": "October", "November": "December",
    },
}


def generate_facts() -> dict:
    """Generate a random factual question."""
    relation = random.choice(list(FACT_DB.keys()))
    pairs = FACT_DB[relation]
    entity = random.choice(list(pairs.keys()))
    answer = pairs[entity]
    all_answers = list(set(pairs.values()))
    distractors = [a for a in all_answers if a != answer]
    random.shuffle(distractors)
    distractors = distractors[:4]
    while len(distractors) < 4:
        distractors.append(f"unknown{len(distractors)}")
    options = list(distractors)
    correct_pos = random.randint(0, 4)
    options.insert(correct_pos, answer)
    options = options[:5]
    return {
        "tokens": [entity, relation],
        "options": options,
        "correct": answer,
        "type": "facts",
    }


# ── Mini Sudoku (4x4) ──

def _generate_4x4_sudoku() -> list[list[int]]:
    """Generate a valid 4x4 sudoku grid."""
    # Start with a known valid grid and shuffle
    base = [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
    ]
    # Shuffle rows within bands, columns within bands, and permute digits
    perm = list(range(1, 5))
    random.shuffle(perm)
    grid = [[perm[base[r][c] - 1] for c in range(4)] for r in range(4)]

    # Swap row pairs within bands
    if random.random() > 0.5:
        grid[0], grid[1] = grid[1], grid[0]
    if random.random() > 0.5:
        grid[2], grid[3] = grid[3], grid[2]

    # Swap column pairs within bands
    if random.random() > 0.5:
        for row in grid:
            row[0], row[1] = row[1], row[0]
    if random.random() > 0.5:
        for row in grid:
            row[2], row[3] = row[3], row[2]

    return grid


def generate_sudoku() -> dict:
    """Generate a 4x4 sudoku puzzle — fill one missing cell."""
    grid = _generate_4x4_sudoku()
    # Pick a cell to blank out
    r, c = random.randint(0, 3), random.randint(0, 3)
    answer = grid[r][c]
    grid[r][c] = 0

    # Present grid as tokens
    tokens = ["sudoku", "4x4"]
    for row_idx, row in enumerate(grid):
        tokens.append(f"r{row_idx + 1}:")
        for val in row:
            tokens.append(str(val) if val != 0 else "_")

    tokens += ["fill", f"r{r + 1}", f"c{c + 1}"]

    # Options: 1-4 plus one distractor (5 options)
    options = ["1", "2", "3", "4"]
    random.shuffle(options)
    # Add a 5th wrong option
    options.append("0")
    # Ensure correct answer is present
    correct_str = str(answer)

    return {
        "tokens": tokens,
        "options": options,
        "correct": correct_str,
        "type": "sudoku",
    }


# ── Word Scramble ──

SCRAMBLE_WORDS = [
    "house", "river", "light", "music", "dream", "stone", "water", "flame",
    "cloud", "storm", "earth", "ocean", "night", "sword", "tower", "crown",
    "horse", "bread", "queen", "heart", "world", "child", "blood", "field",
    "green", "black", "white", "south", "north", "table", "chair", "glass",
    "dance", "smile", "sleep", "watch", "think", "speak", "write", "plant",
    "train", "brain", "chain", "grain", "plain", "saint", "paint", "faint",
    "mount", "count", "found", "sound", "round", "bound", "ground", "hound",
    "garden", "window", "forest", "planet", "bridge",
]


def generate_scramble() -> dict:
    """Generate a word scramble puzzle."""
    word = random.choice(SCRAMBLE_WORDS)
    letters = list(word)
    # Shuffle until different from original
    for _ in range(20):
        random.shuffle(letters)
        if "".join(letters) != word:
            break
    scrambled = "".join(letters)

    # Distractors: other words of same length
    same_len = [w for w in SCRAMBLE_WORDS if len(w) == len(word) and w != word]
    random.shuffle(same_len)
    distractors = same_len[:4]
    if len(distractors) < 4:
        others = [w for w in SCRAMBLE_WORDS if w != word and w not in distractors]
        distractors.extend(random.sample(others, 4 - len(distractors)))

    options = list(distractors)
    correct_pos = random.randint(0, 4)
    options.insert(correct_pos, word)
    options = options[:5]

    return {
        "tokens": ["unscramble", ":", scrambled],
        "options": options,
        "correct": word,
        "type": "scramble",
    }


# ── Pattern Completion ──

def generate_pattern() -> dict:
    """Generate a number or letter pattern completion puzzle."""
    pattern_type = random.choice(["arithmetic", "geometric", "letter"])

    if pattern_type == "arithmetic":
        start = random.randint(1, 20)
        step = random.choice([2, 3, 4, 5, -2, -3])
        seq = [start + step * i for i in range(5)]
        answer = seq[-1]
        seq[-1] = "?"
        tokens = ["pattern", ":"] + [str(x) for x in seq]
        distractors = set()
        while len(distractors) < 4:
            d = answer + random.choice([-3, -2, -1, 1, 2, 3])
            if d != answer:
                distractors.add(d)
        options = [str(d) for d in distractors]
        correct_pos = random.randint(0, 4)
        options.insert(correct_pos, str(answer))
        options = options[:5]
        return {"tokens": tokens, "options": options,
                "correct": str(answer), "type": "pattern"}

    elif pattern_type == "geometric":
        start = random.choice([1, 2, 3])
        ratio = random.choice([2, 3])
        seq = [start * (ratio ** i) for i in range(5)]
        answer = seq[-1]
        seq[-1] = "?"
        tokens = ["pattern", ":"] + [str(x) for x in seq]
        distractors = set()
        while len(distractors) < 4:
            d = answer + random.choice([-5, -3, -1, 1, 3, 5, answer // 2])
            if d != answer and d > 0:
                distractors.add(d)
        options = [str(d) for d in list(distractors)[:4]]
        while len(options) < 4:
            options.append(str(answer + random.randint(1, 10)))
        correct_pos = random.randint(0, 4)
        options.insert(correct_pos, str(answer))
        options = options[:5]
        return {"tokens": tokens, "options": options,
                "correct": str(answer), "type": "pattern"}

    else:  # letter
        start = random.randint(0, 20)  # starting letter index
        step = random.choice([1, 2])
        seq = [chr(ord('a') + (start + step * i) % 26) for i in range(5)]
        answer = seq[-1]
        seq[-1] = "?"
        tokens = ["pattern", ":"] + seq
        # Distractors: nearby letters
        nearby = [chr(ord('a') + (ord(answer) - ord('a') + d) % 26)
                  for d in [-2, -1, 1, 2]]
        nearby = [c for c in nearby if c != answer]
        options = nearby[:4]
        correct_pos = random.randint(0, 4)
        options.insert(correct_pos, answer)
        options = options[:5]
        return {"tokens": tokens, "options": options,
                "correct": answer, "type": "pattern"}


# ── Odd One Out ──

ODD_ONE_OUT_CATEGORIES = {
    "colors": ["red", "blue", "green", "yellow", "purple", "orange", "pink"],
    "animals": ["dog", "cat", "horse", "elephant", "lion", "tiger", "bear"],
    "fruits": ["apple", "banana", "orange", "grape", "mango", "peach", "plum"],
    "metals": ["gold", "silver", "iron", "copper", "bronze", "steel", "tin"],
    "planets": ["mercury", "venus", "mars", "jupiter", "saturn", "neptune"],
    "instruments": ["piano", "guitar", "violin", "drums", "flute", "trumpet"],
    "trees": ["oak", "pine", "maple", "birch", "elm", "willow", "cedar"],
    "weather": ["rain", "snow", "wind", "fog", "hail", "thunder", "frost"],
    "tools": ["hammer", "wrench", "drill", "saw", "pliers", "screwdriver"],
    "furniture": ["chair", "table", "desk", "couch", "bed", "shelf", "lamp"],
}


def generate_odd_one_out() -> dict:
    """Generate an odd-one-out puzzle."""
    categories = list(ODD_ONE_OUT_CATEGORIES.keys())
    main_cat = random.choice(categories)
    odd_cat = random.choice([c for c in categories if c != main_cat])

    main_items = list(ODD_ONE_OUT_CATEGORIES[main_cat])
    odd_items = [word for word in ODD_ONE_OUT_CATEGORIES[odd_cat] if word not in main_items]

    random.shuffle(main_items)
    group = main_items[:4]
    odd_item = random.choice(odd_items)

    # Present 4 from same category + 1 odd
    all_items = list(group) + [odd_item]
    random.shuffle(all_items)

    tokens = ["odd", "one", "out", ":"] + all_items
    options = list(all_items)  # agent picks which is odd

    return {
        "tokens": tokens,
        "options": options,
        "correct": odd_item,
        "type": "oddoneout",
    }


# ── Connect 4 (simplified — agent picks column, board shown) ──

def _c4_check_win(board: list[list[int]], player: int) -> bool:
    """Check if player has 4 in a row on a 6x7 board."""
    rows, cols = len(board), len(board[0])
    for r in range(rows):
        for c in range(cols):
            if board[r][c] != player:
                continue
            # Horizontal
            if c + 3 < cols and all(board[r][c + i] == player for i in range(4)):
                return True
            # Vertical
            if r + 3 < rows and all(board[r + i][c] == player for i in range(4)):
                return True
            # Diagonal down-right
            if r + 3 < rows and c + 3 < cols and all(board[r + i][c + i] == player for i in range(4)):
                return True
            # Diagonal down-left
            if r + 3 < rows and c - 3 >= 0 and all(board[r + i][c - i] == player for i in range(4)):
                return True
    return False


def _c4_drop(board: list[list[int]], col: int, player: int) -> int:
    """Drop a piece in column. Returns row placed, or -1 if full."""
    for r in range(len(board) - 1, -1, -1):
        if board[r][col] == 0:
            board[r][col] = player
            return r
    return -1


def generate_connect4(position=None) -> dict:
    """Generate a Connect 4 position and ask for best move.

    Creates a mid-game board (few random moves played), then identifies
    columns where player can win or block opponent.
    """
    board = [[0] * 7 for _ in range(6)]

    # Keep X to move. Skip a pair that would end the game.
    for _ in range(random.randint(2, 4) if position is None else 0):
        trial = [row[:] for row in board]
        for player in (1, 2):
            col = random.choice([c for c in range(7) if not trial[0][c]])
            _c4_drop(trial, col, player)
            if _c4_check_win(trial, player):
                break
        else:
            board = trial

    if position is not None:
        board = [row[:] for row in position]

    valid_cols = [c for c in range(7) if not board[0][c]]

    def winning_moves(player):
        wins = []
        for col in valid_cols:
            trial = [row[:] for row in board]
            _c4_drop(trial, col, player)
            if _c4_check_win(trial, player):
                wins.append(col)
        return wins

    best = winning_moves(1) or winning_moves(2)
    if not best:
        distance = min(abs(c-3) for c in valid_cols)
        best = [c for c in valid_cols if abs(c-3) == distance]
    best_col = best[0]

    # Present board as tokens
    sym = {0: ".", 1: "X", 2: "O"}
    tokens = ["connect4"]
    for r_idx, row in enumerate(board):
        tokens.append(f"r{r_idx + 1}:")
        for val in row:
            tokens.append(sym[val])

    tokens += ["X", "play", "column", "win", "or", "block", "else", "center", "?"]

    # Options: 5 valid columns (or fewer if board is mostly full)
    if len(valid_cols) >= 5:
        # Include best_col and 4 others
        others = [c for c in valid_cols if c != best_col]
        random.shuffle(others)
        option_cols = others[:4]
        correct_pos = random.randint(0, 4)
        option_cols.insert(correct_pos, best_col)
    else:
        option_cols = list(valid_cols)
        correct_pos = option_cols.index(best_col)

    options = [str(c + 1) for c in option_cols]  # 1-indexed for display
    correct = str(best_col + 1)

    return {
        "tokens": tokens,
        "options": options,
        "correct": correct,
        "accepted": [str(c + 1) for c in best if c in option_cols],
        "type": "connect4", "board": board,
    }


# ── Snake (grid-based, pick direction to eat food / avoid walls) ──

def generate_snake() -> dict:
    """Generate a snake game position — pick the best direction.

    Simple 6x6 grid. Snake head at a position, food nearby, walls/tail
    to avoid. Agent picks direction: up/down/left/right + stay.
    """
    grid_size = 6
    # Place snake head
    hx, hy = random.randint(1, grid_size - 2), random.randint(1, grid_size - 2)

    # Place 1-2 tail segments behind the head
    tail = []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    td = random.choice(dirs)
    tx, ty = hx + td[0], hy + td[1]
    if 0 <= tx < grid_size and 0 <= ty < grid_size:
        tail.append((tx, ty))

    # Place food
    occupied = {(hx, hy)} | set(tail)
    food = None
    for _ in range(50):
        fx, fy = random.randint(0, grid_size - 1), random.randint(0, grid_size - 1)
        if (fx, fy) not in occupied:
            food = (fx, fy)
            break
    if food is None:
        food = (0, 0)

    # Determine best move (toward food, avoiding walls/tail)
    move_map = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
    distances = {}
    blocked = set(tail)

    for move_name, (dx, dy) in move_map.items():
        nx, ny = hx + dx, hy + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in blocked:
            dist = abs(nx - food[0]) + abs(ny - food[1])
            distances[move_name] = dist

    shortest = min(distances.values())
    best_moves = [move for move, distance in distances.items() if distance == shortest]

    # Present board as tokens
    tokens = ["snake", f"{grid_size}x{grid_size}"]
    sym_map = {}
    sym_map[(hx, hy)] = "H"
    for t in tail:
        sym_map[t] = "T"
    sym_map[food] = "F"

    for r in range(grid_size):
        tokens.append(f"r{r + 1}:")
        for c in range(grid_size):
            tokens.append(sym_map.get((r, c), "."))

    tokens += ["move", "?"]

    options = ["up", "down", "left", "right", "stay"]

    return {
        "tokens": tokens,
        "options": options,
        "correct": best_moves[0],
        "accepted": best_moves,
        "type": "snake",
    }


# ── Tamagotchi (virtual pet — pick the best action for pet's needs) ──

TAMA_NEEDS = ["hunger", "happiness", "energy", "health", "hygiene"]
TAMA_ACTIONS = ["feed", "play", "sleep", "heal", "clean"]
# Each action addresses the corresponding need
TAMA_ACTION_MAP = {
    "hunger": "feed",
    "happiness": "play",
    "energy": "sleep",
    "health": "heal",
    "hygiene": "clean",
}


def generate_tamagotchi() -> dict:
    """Generate a tamagotchi state — pick the best care action.

    Pet has 5 needs with levels 0-10. The correct action addresses
    the lowest (most urgent) need.
    """
    # Generate need levels (lower = more urgent)
    needs = {}
    for need in TAMA_NEEDS:
        needs[need] = random.randint(0, 10)

    # Find most urgent need
    urgent_need = min(needs, key=needs.get)
    correct_action = TAMA_ACTION_MAP[urgent_need]

    # Build status display
    tokens = ["pet", "status"]
    for need, level in needs.items():
        bar = "#" * level + "." * (10 - level)
        tokens += [need, str(level)]

    tokens += ["what", "should", "you", "do", "?"]

    options = list(TAMA_ACTIONS)
    random.shuffle(options)

    return {
        "tokens": tokens,
        "options": options,
        "correct": correct_action,
        "accepted": [TAMA_ACTION_MAP[k] for k, v in needs.items() if v == needs[urgent_need]],
        "type": "tamagotchi",
    }


# ── Game Menu ──

GAME_TYPES = [
    "math", "facts", "sudoku", "scramble", "pattern",
    "oddoneout", "connect4", "snake", "tamagotchi",
]

GAME_GENERATORS = {
    "math": generate_math,
    "facts": generate_facts,
    "sudoku": generate_sudoku,
    "scramble": generate_scramble,
    "pattern": generate_pattern,
    "oddoneout": generate_odd_one_out,
    "connect4": generate_connect4,
    "snake": generate_snake,
    "tamagotchi": generate_tamagotchi,
}

GAME_MENU_EXPLAINER = [
    "Game", "menu", "Choose", "a", "game", "to", "play",
]


def generate_game(game_type: str | None = None) -> dict:
    """Generate a game instance. If game_type is None, pick randomly."""
    if game_type is None or game_type not in GAME_GENERATORS:
        game_type = random.choice(GAME_TYPES)
    return GAME_GENERATORS[game_type]()


def continue_connect4(board, move):
    board = [row[:] for row in board]
    if move not in list("1234567") or _c4_drop(board, int(move)-1, 1)<0:
        return board,"invalid"
    if _c4_check_win(board,1):
        return None,"win"
    legal = [i for i in range(7) if not board[0][i]]
    if not legal:
        return None,"draw"
    _c4_drop(board,random.choice(legal),2)
    if _c4_check_win(board,2):
        return None,"loss"
    return (board,"playing") if 0 in board[0] else (None,"draw")
