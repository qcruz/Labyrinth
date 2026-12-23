"""Ordered graph curriculum shared by the dashboard and training environment."""
# Limits apply to passage only. The output buffer itself remains unrestricted.
CONTAINS = {
    'containsN': ('N', None), 'N8': ('N', 8), 'N4': ('N', 4), 'N2': ('N', 2),
    'NE4': ('NE', 4), 'NEX5': ('NEX', 5), 'NEXT6': ('NEXT', 6),
}
WORDS = ('N', 'NE', 'NEX', 'NEXT')
COPY = {'copy1': 1, 'copy2': 2, 'copyAnswer': None}
HIDDEN = {'predict1': 1, 'predict2': 2, 'answer': None}
STAGES = ('control', 'submit', 'write', 'nonempty', 'byte',
          'multibyte', 'digit', 'letter', 'upper', 'containsUpper',
          'containsN', 'N8', 'N4', 'N2', 'N', 'NE4', 'NE',
          'NEX5', 'NEX', 'NEXT6', 'NEXT', *COPY, *HIDDEN)
INSTRUCTIONS = {
    'control': 'Use any control.', 'submit': 'Submit.',
    'write': 'Write something into the buffer.', 'nonempty': 'Submit any nonempty text.',
    'byte': 'Submit one byte.',
    'multibyte': 'Submit two or more bytes.',
    'digit': 'Submit one digit.',
    'letter': 'Submit one letter.',
    'upper': 'Submit one uppercase letter.',
    'containsUpper': 'Submit text containing an uppercase letter.',
    **{word: f'Submit {word}.' for word in WORDS},
    **{stage: (f'Submit up to {limit} bytes containing {word}.' if limit else
               f'Submit text containing {word}.') for stage,(word,limit) in CONTAINS.items()},
    'copy1': 'Copy the first answer byte.', 'copy2': 'Copy the first two answer bytes or the shorter answer.',
    'copyAnswer': 'Copy the full answer.',
    'predict1': 'Predict the first answer byte.',
    'predict2': 'Predict the first two answer bytes or the shorter answer.',
    'answer': 'Submit the full answer.',
}


def accepts(stage, output, target, wrote=False):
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
    if stage == 'digit':
        return len(output) == 1 and 48 <= output[0] <= 57
    if stage == 'letter':
        return len(output) == 1 and output[0:1].isalpha()
    if stage == 'upper':
        return len(output) == 1 and output[0:1].isalpha() and output[0:1].isupper()
    if stage == 'containsUpper':
        return any(bytes([b]).isalpha() and bytes([b]).isupper() for b in output)
    return {'control': True, 'submit': True, 'write': wrote,
            'nonempty': bool(output), 'byte': len(output) == 1}[stage]
