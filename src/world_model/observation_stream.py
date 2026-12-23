"""Common UTF-8 presentation for TextProd and automatic sandbox observations."""
from collections import ChainMap
from copy import copy

READER = 'textprod_stream_v1'


def encode(tokens):
    if isinstance(tokens, bytes):
        return tokens
    if isinstance(tokens, str):
        return tokens.encode('utf8')
    return ' '.join(tokens).encode('utf8')


def activate_text(wm, raw):
    # Lexical context supplements the exact bytes. Even an incomplete UTF-8
    # sequence remains visible through the byte channel.
    words = raw.decode('utf8', 'ignore').split()
    wm.register_prompt_tokens(words)
    wm.activate_context(words)
    wm.activate_bytes(raw)


def present_text(wm, tokens, *, question=False, final_prompt=False):
    """Predict before exposure. Commit one copy of each revealed text stream."""
    from .byte_test import learn_input, current_tests
    raw = encode(tokens)
    stream = current_tests()
    if question and stream is None:
        activate_text(wm,raw)
        return
    if question and stream is not None and stream.structured:
        if getattr(wm, "command_navigation", False) and stream.read_text(wm, raw, final_prompt=final_prompt):
            activate_text(wm, raw)
            return
        stream.question_prompt(wm, raw, final_prompt)
    learn_input(wm, raw, sampled=question, text=True)
    activate_text(wm, raw)


class _Edges(ChainMap):
    # Context activation only replaces existing edges. Avoid enumerating a
    # million links to compute a growth statistic in a read-only view.
    def __len__(self):
        return len(self.maps[1])


def prediction_view(wm):
    """Fresh activation state over registered nodes, no speculative graph growth."""
    view = copy(wm)
    view._ctx_activation, view._ctx_activation_count = {}, {}
    view._channel_overrides, view._disabled_channels = {}, set(wm._disabled_channels)
    view._edges = _Edges({}, wm._edges)
    view._growth_snapshots = list(wm._growth_snapshots)
    view.pack_nodes, view.pack_links = {}, {}
    if hasattr(wm, "pack_counts"):
        view.pack_counts = wm.pack_counts.copy()
    view.register_control_tokens = lambda tokens: None
    view.register_prompt_tokens = lambda tokens: None
    view.observe_sequence = lambda *args, **kwargs: None
    view.reset_memory()
    return view
