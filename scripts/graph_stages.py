"""Tiered graph curriculum shared by the dashboard and training environment."""

# Find a symbol anywhere before requiring exact output.
TIERS = ('control', 'submit', 'write', 'nonempty',
         'containsLetter', 'containsDigit', 'A-N', 'M-Z', 'M-O', 'containsN',
         'N', 'NE', 'NEX', 'NEXT', 'copyAnswer', 'answer')

V2_TIERS = ('control', 'submit', 'write', 'nonempty', 'byte', 'letter',
            'containsUpper', 'upper', 'A-N', 'M-Z', 'containsDigit', 'digit',
            'containsN', 'N', 'multibyte', 'NE', 'NEX', 'NEXT',
            'copy1', 'copy2', 'copyAnswer', 'predict1', 'predict2', 'answer')

# Saved tier indices and completed-control requirements belong to the run.
PREVIOUS_TIERS = ('control', 'submit', 'write', 'nonempty',
         'digit', 'letter', 'upper',
         'A-N', 'M-Z', 'N', 'NE', 'NEX', 'NEXT',
         'byte', 'multibyte',
         'containsUpper', 'containsN',
         'copy1', 'copy2', 'copyAnswer',
         'predict1', 'predict2', 'answer')

RANGES = {'A-N': b'ABCDEFGHIJKLMN', 'M-Z': b'MNOPQRSTUVWXYZ', 'M-O': b'MNO'}
LEGACY_TIERS = tuple(t for t in PREVIOUS_TIERS if t not in RANGES)
SLOTS_PER_TIER = 10


def curriculum(state):
    if state.get('legacy_ranges'):
        return LEGACY_TIERS
    if state.get('curriculum_version') == 2:
        return V2_TIERS
    return PREVIOUS_TIERS if state.get('curriculum_version') == 1 else TIERS


WORDS = ('NE', 'NEX', 'NEXT')

# Fill-in-the-blank stages — answer-dependent.
COPY = {'copy1': 1, 'copy2': 2, 'copyAnswer': None}
HIDDEN = {'predict1': 1, 'predict2': 2, 'answer': None}

# Legacy aliases for imports that reference old names.
CONTROL_STAGES = TIERS[:TIERS.index('copyAnswer')]
FILL_STAGES = tuple(COPY) + tuple(HIDDEN)


def control_tiers(state):
    return tuple(t for t in curriculum(state) if t not in FILL_STAGES)


STAGES = TIERS

# Each family uses the same examples as the response length narrows.
CHARACTERS = {
    'Letter': ('letter', 'a letter', 'one letter', 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'),
    'Upper': ('upper', 'an uppercase letter', 'one uppercase letter', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
    'Digit': ('digit', 'a digit', 'one digit', '0123456789'),
    'N': ('N', 'N', 'N', 'N'),
}
CHARACTER_RULES = {}
INSTRUCTIONS = {
    'pool': 'Control training pool.',
    'control': 'Use any control.', 'submit': 'Submit.',
    'write': 'Write something into the buffer.', 'nonempty': 'Submit any nonempty text.',
    'byte': 'Submit one byte.',
    'multibyte': 'Submit two or more bytes.',
    **{name: f"Submit text containing an uppercase letter from {name[0]} to {name[-1]}.\n" +
       " ".join(options.decode("ascii")) for name, options in RANGES.items()},
    **{word: f'Submit {word}.\n{word}' for word in WORDS},
    'copy1': 'Copy the first answer byte.', 'copy2': 'Copy the first two answer bytes or the shorter answer.',
    'copyAnswer': 'Copy the full answer.',
    'predict1': 'Predict the first answer byte.',
    'predict2': 'Predict the first two answer bytes or the shorter answer.',
    'answer': 'Submit the full answer.',
}


for family, (exact, description, requirement, allowed) in CHARACTERS.items():
    examples = " ".join(allowed)
    for stage, limit, prompt in (
        ('contains' + family, None, f'Submit text containing {description}.'),
        (exact, 1, f'Submit {requirement}.'),
    ):
        CHARACTER_RULES[stage] = (allowed.encode('ascii'), limit)
        INSTRUCTIONS[stage] = f'{prompt}\n{examples}'


def accepts(stage, output, target):
    if stage in RANGES:
        return any(b in RANGES[stage] for b in output)
    if stage in CHARACTER_RULES:
        allowed, limit = CHARACTER_RULES[stage]
        return (limit is None or len(output) <= limit) and any(b in allowed for b in output)
    if stage in WORDS:
        return output == stage.encode()
    if stage in COPY or stage in HIDDEN:
        length = COPY[stage] if stage in COPY else HIDDEN[stage]
        return output == target[:length]
    if stage == 'multibyte':
        return len(output) >= 2
    return {'control': True, 'submit': True, 'write': bool(output),
            'nonempty': bool(output), 'byte': len(output) == 1}[stage]
