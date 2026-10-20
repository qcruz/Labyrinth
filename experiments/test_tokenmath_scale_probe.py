"""
Probe: at what WM size does TokenMath break?

Known: 100% at 2K nodes, 0% at 45K nodes.
Tests intermediate sizes: 2K, 5K, 10K, 20K, 45K.

Uses the trained checkpoint AN — no training, just eval.
Also dumps channel diagnostics at each scale.

~5-10 min runtime (large WM eval is slow).
"""

import os
import random
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.token_math import TokenMathEnv
from src.tools.text_corpus import load_corpus
from src.training.checkpoint import load_checkpoint


def log(msg):
    print(msg, flush=True)


def build_wm_at_size(target_nodes, corpus_seqs):
    """Build WM with approximately target_nodes nodes."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)

    base_nodes = len(wm.vocab)
    if base_nodes >= target_nodes:
        return wm

    # Absorb corpus sequences until we hit target
    for seq in corpus_seqs:
        wm.observe_sequence(seq[:30])
        if len(wm.vocab) >= target_nodes:
            break

    return wm


def eval_tokenmath(wm, an, eval_eps=30):
    env = TokenMathEnv()
    env.set_tools(wm, an=an)
    env._enabled_controls = {"optionState", "retrieve"}
    correct = total = 0
    for _ in range(eval_eps):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()
            obs, reward, done, info = env.step(action)
            if done:
                if info.get("correct", False):
                    correct += 1
                total += 1
    return correct / max(total, 1)


def channel_diagnostic(wm, an):
    """Get channel values for a sample TokenMath problem."""
    ch_names = ["blended", "outside", "match_cnt", "affinity", "unpos",
                "nb_ovlp", "edge_rec", "mhop_rec", "pivot_aff",
                "opt_cov", "abs_aff", "familiar", "seq_cooc"]
    env = TokenMathEnv()
    env.set_tools(wm, an=an)
    random.seed(99); env.reset(); wm.reset_memory()
    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)
    # Step to optionState
    opts = env.get_option_tokens()
    for i, o in enumerate(opts):
        if o and o[0] == "optionState":
            env.step(i); wm.reset_memory()
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            break

    ctx_t, opt_t = wm.get_compact_state_structured(
        env.get_option_tokens(), context_tokens=env.get_context_tokens())
    opts = env.get_option_tokens()
    correct_idx = env.correct_idx

    log(f"    Problem: {env.get_context_tokens()}")
    log(f"    Options: {[o[0] if o else '?' for o in opts]}  correct={correct_idx}")
    # Show correct answer vs best distractor for key channels
    if opt_t.shape[1] >= 13:
        correct_vals = [opt_t[correct_idx, c].item() for c in range(13)]
        # Find best distractor
        for c_idx, name in enumerate(ch_names):
            cv = correct_vals[c_idx]
            best_d = max(opt_t[i, c_idx].item() for i in range(len(opts)) if i != correct_idx)
            sep = cv - best_d
            marker = "OK" if sep > 0.05 else "WEAK" if sep > 0 else "BAD"
            log(f"      {name:>9}: correct={cv:.3f}  best_dist={best_d:.3f}  sep={sep:+.3f} {marker}")


def main():
    log("=" * 60)
    log("  TokenMath Scale Probe")
    log("  Find breakpoint between 2K and 45K nodes")
    log("=" * 60)

    # Load checkpoint
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "checkpoints", "leading_model.pt")
    result = load_checkpoint(ckpt_path)
    an = result["an"]
    an.eval()
    log(f"AN loaded from checkpoint")

    # Load corpus
    log("Loading corpus...")
    corpus = load_corpus()
    corpus_seqs = [s for s in corpus.get("sequences", []) if len(s) >= 5]
    random.seed(42)
    random.shuffle(corpus_seqs)
    log(f"  {len(corpus_seqs)} sequences available")

    # Test at various scales
    targets = [350, 1000, 2000, 5000, 10000, 20000, 45000]

    for target in targets:
        random.seed(42)
        t0 = time.time()
        wm = build_wm_at_size(target, corpus_seqs)
        diag = wm.get_diagnostics()
        build_time = time.time() - t0

        t0 = time.time()
        acc = eval_tokenmath(wm, an, eval_eps=30)
        eval_time = time.time() - t0

        log(f"\n  {diag['total_nodes']:>6} nodes, {diag['total_edges']:>8} edges: "
            f"TokenMath={acc:.0%}  (build={build_time:.1f}s eval={eval_time:.1f}s)")

        # Channel diagnostic at each scale
        channel_diagnostic(wm, an)

    log(f"\n{'='*60}")
    log("  DONE")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
