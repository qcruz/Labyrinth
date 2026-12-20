"""Explicit, additive dashboard feed. Only the active checkpoint graph changes."""
import json
from pathlib import Path
import random
import sys

import torch

from src.environments.control_env import ALL_CONTROL_TOKENS
from src.tools.corpus_sources import sequences
from src.tools.web_encoder import collection
from src.utils.run_io import atomic_output, check_model_space, exclusive_run, read_json_retry
from src.world_model.capacity import budgets
from src.world_model.token_graph_world_model import TokenGraphWorldModel

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'kinship', 'equivalence', 'word_relations', 'causal', 'sequential', 'taxonomy'}
SOURCES = GROUPS | {'math_starter', 'facts_starter', 'corpus', 'web_pages'}


def corpus_sample(root):
    rows = sequences(read_json_retry(root / 'data/text_corpus/corpus.json'))
    if not rows:
        raise ValueError('No local corpus sequences available')
    return random.sample(rows, min(len(rows), 500))


def observe(wm, row, *, raw=False):
    if not raw:
        wm.observe_sequence(row)
    if wm.byte_shutter:
        wm.byte_shutter.learn(wm, row)


def batches(selected, root):
    from scripts import train_focused as starter
    if 'math_starter' in selected:
        rows = list(starter.starter_library('standard'))
        rows += starter.generate_equivalence_chains(500, difficulty=2, max_val=20)
        rows += starter.generate_proof_sequences(500, max_val=20, ops=['+', '-', '*'])
        rows += starter.generate_property_sequences(max_val=20, count=100)
        yield 'math_starter', rows
    if 'facts_starter' in selected:
        yield 'facts_starter', list(starter.facts_starter_library('standard'))
    if selected & GROUPS:
        from scripts.train_incremental import teaching_groups
        for name, rows in teaching_groups('taxonomy' in selected).items():
            if name in selected:
                yield name, rows
    if 'corpus' in selected:
        yield 'corpus', corpus_sample(root)
    if 'web_pages' in selected:
        yield 'web_pages', [raw for raw, _, _ in collection(root, archive='web_archive' in selected)]


def apply_sources(wm, selected, root, progress=None):
    """Use the same observations for initialization and manual feeds."""
    if not selected & SOURCES:
        return {}, 0
    wm.register_control_tokens(ALL_CONTROL_TOKENS)
    counts = {}
    web_bytes = 0
    for name, rows in batches(selected, root):
        if not rows:
            raise ValueError(f'No data available for {name}')
        for i, row in enumerate(rows):
            if progress and i % 100 == 0:
                progress(source=name, done=i, total=len(rows), nodes=len(wm.vocab), edges=len(wm._edges) + wm.split_count)
            if name == 'web_pages':
                web_bytes += len(row)
            observe(wm, row, raw=name == 'web_pages')
        counts[name] = len(rows)
    if set(counts) != selected & SOURCES:
        raise ValueError('Missing selected source')
    return counts, web_bytes


def feed(model, selected, root=ROOT, progress=lambda **kw: None):
    selected = set(selected)
    if not selected & SOURCES or selected - SOURCES - {'web_archive'}:
        raise ValueError('Select at least one valid teaching source')
    with exclusive_run(model.parent / '.auto_train.lock'), exclusive_run(model.parent / '.trainer.lock'):
        if not model.is_file():
            raise ValueError('Create a checkpoint first')
        check_model_space(model)
        state = torch.load(model, weights_only=False, map_location='cpu')
        wm = TokenGraphWorldModel()
        wm.load_state_dict(state.pop('wm_state'))
        wm.node_limit, wm.edge_limit = budgets(read_json_retry(root / 'dashboard/config.json'))
        if 'web_pages' in selected and not wm.byte_shutter:
            raise ValueError('Webpage bytes require a byte-enabled checkpoint. Uncheck webpage bytes to continue.')

        def size():
            return dict(nodes=len(wm.vocab), edges=len(wm._edges) + wm.split_count)

        before = size()
        if ((wm.node_limit and len(set(wm.vocab) | set(ALL_CONTROL_TOKENS) |
                                  (wm.byte_shutter.alphabet if wm.byte_shutter else set())) > wm.node_limit)
                or (wm.edge_limit and before['edges'] > wm.edge_limit)):
            raise ValueError('Current graph exceeds the configured capacity. Raise limits or run Sleepstate first.')
        counts, _ = apply_sources(wm, selected, root, progress)
        progress(source='Saving', **size())
        state['wm_state'] = wm.state_dict()
        with atomic_output(model, 'wb') as out:
            torch.save(state, out)
        return dict(before=before, counts=counts, epoch=state['epoch'], mode=wm.input_mode, **size())


if __name__ == '__main__':
    from scripts.new_checkpoint import MODEL
    status = ROOT / 'logs/world_feed.json'

    def report(**data):
        with atomic_output(status) as out:
            json.dump(data, out)

    try:
        result = feed(MODEL, sys.argv[1:], progress=report)
        report(ok=True, **result)
    except Exception as exc:
        report(ok=False, error=str(exc) or type(exc).__name__)
        raise
