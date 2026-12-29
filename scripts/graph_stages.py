"""Tiered graph curriculum shared by the dashboard and training environment."""

# New runs narrow the accepted output before asking for exact sequences.
TIERS = ('control', 'submit', 'write', 'nonempty',
         'byte', 'letter', 'containsUpper', 'upper', 'A-N', 'M-Z',
         'containsDigit', 'digit', 'containsN', 'N',
         'multibyte', 'NE', 'NEX', 'NEXT',
         'copy1', 'copy2', 'copyAnswer',
         'predict1', 'predict2', 'answer')

# Saved tier indices and completed-control requirements belong to the run.
PREVIOUS_TIERS = ('control', 'submit', 'write', 'nonempty',
         'digit', 'letter', 'upper',
         'A-N', 'M-Z', 'N', 'NE', 'NEX', 'NEXT',
         'byte', 'multibyte',
         'containsUpper', 'containsN',
         'copy1', 'copy2', 'copyAnswer',
         'predict1', 'predict2', 'answer')

RANGES = {'A-N': b'ABCDEFGHIJKLMN', 'M-Z': b'MNOPQRSTUVWXYZ'}
LEGACY_TIERS = tuple(t for t in PREVIOUS_TIERS if t not in RANGES)
SLOTS_PER_TIER = 10


def curriculum(state):
    if state.get('legacy_ranges'):
        return LEGACY_TIERS
    return PREVIOUS_TIERS if state.get('curriculum_version') == 1 else TIERS


# Stages that require text to contain a specific word.
CONTAINS = {'containsN': ('N', None)}
WORDS = ('N', 'NE', 'NEX', 'NEXT')

# Fill-in-the-blank stages — answer-dependent.
COPY = {'copy1': 1, 'copy2': 2, 'copyAnswer': None}
HIDDEN = {'predict1': 1, 'predict2': 2, 'answer': None}

# Legacy aliases for imports that reference old names.
CONTROL_STAGES = TIERS[:TIERS.index('copy1')]
FILL_STAGES = TIERS[TIERS.index('copy1'):]
STAGES = TIERS

INSTRUCTIONS = {
    'pool': 'Control training pool.',
    'control': 'Use any control.', 'submit': 'Submit.',
    'write': 'Write something into the buffer.', 'nonempty': 'Submit any nonempty text.',
    'byte': 'Submit one byte.',
    'multibyte': 'Submit two or more bytes.',
    'containsDigit': 'Submit text containing a digit.\n0 1 2 3 4 5 6 7 8 9',
    'digit': 'Submit one digit.\n0 1 2 3 4 5 6 7 8 9',
    'letter': 'Submit one letter.\na b c d e f g h i j k l m n o p q r s t u v w x y z',
    'upper': 'Submit one uppercase letter.\nA B C D E F G H I J K L M N O P Q R S T U V W X Y Z',
    'containsUpper': 'Submit text containing an uppercase letter.\nA B C D E F G H I J K L M N O P Q R S T U V W X Y Z',
    **{name: f"Submit one uppercase letter from {name[0]} to {name[-1]}.\n" +
       " ".join(options.decode("ascii")) for name, options in RANGES.items()},
    **{word: f'Submit {word}.\n{word}' for word in WORDS},
    'containsN': 'Submit text containing N.\nN',
    'copy1': 'Copy the first answer byte.', 'copy2': 'Copy the first two answer bytes or the shorter answer.',
    'copyAnswer': 'Copy the full answer.',
    'predict1': 'Predict the first answer byte.',
    'predict2': 'Predict the first two answer bytes or the shorter answer.',
    'answer': 'Submit the full answer.',
}


def accepts(stage, output, target):
    if stage in RANGES:
        return len(output) == 1 and output in RANGES[stage]
    if stage in CONTAINS:
        word, limit = CONTAINS[stage]
        return word.encode() in output and (limit is None or len(output) <= limit)
    if stage in WORDS:
        return output == stage.encode()
    if stage in COPY or stage in HIDDEN:
        length = COPY[stage] if stage in COPY else HIDDEN[stage]
        return output == target[:length]
    if stage == 'multibyte':
        return len(output) >= 2
    if stage == 'containsDigit':
        return any(48 <= b <= 57 for b in output)
    if stage == 'digit':
        return len(output) == 1 and 48 <= output[0] <= 57
    if stage == 'letter':
        return len(output) == 1 and output[0:1].isalpha()
    if stage == 'upper':
        return len(output) == 1 and output[0:1].isalpha() and output[0:1].isupper()
    if stage == 'containsUpper':
        return any(bytes([b]).isalpha() and bytes([b]).isupper() for b in output)
    return {'control': True, 'submit': True, 'write': bool(output),
            'nonempty': bool(output), 'byte': len(output) == 1}[stage]
