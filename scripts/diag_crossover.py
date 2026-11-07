#!/usr/bin/env python3
"""Diagnostic: WordRel / Logic / Equiv crossover analysis.

For each domain, runs episodes and dumps:
  1. Per-round channel discrimination (which channels pick the correct answer)
  2. MLP scoring breakdown
  3. Control token sequences
  4. Crossover signals: shared WM vocabulary across domains

Usage: python3 -u scripts/diag_crossover.py
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from collections import Counter

from scripts.train_focused import build_an
from src.environments.word_relations import WordRelationsEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.world_model.token_graph_world_model import TokenGraphWorldModel

CKPT_PATH = "checkpoints/incremental_v18.pt"
ENABLED_CONTROLS = {"optionState", "submit", "decompose", "review", "evaluate", "absorb", "retrieve", "generate"}

CHANNEL_NAMES = [
    "blended(0)", "outside(1)", "match_ct(2)", "affinity(3)",
    "unpos(4)", "nb_overlap(5)", "edge_rec(6)", "multihop(7)", "pivot(8)",
    "opt_cov(9)", "abs_aff(10)", "familiar(11)", "seq_cooc(12)",
    "seq_fwd(13)", "seq_bwd(14)", "edge_dist[A]", "edge_cnt[B]",
    "node_freq[C]", "node_rec[D]", "node_stab[E]", "wt_per_ct[F]",
    "emb_cos[G]", "rec_wt_aff[H]", "dist_filt[I]", "nbr_ratio[J]",
    "candidate(25)",
]


def load_model():
    """Load WM + AN from v18 checkpoint."""
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ckpt["wm_state"])
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges (epoch {ckpt.get('epoch', '?')})")
    an = build_an(wm)
    an.load_state_dict(ckpt["an_state"])
    print(f"AN loaded from epoch {ckpt.get('epoch', '?')}")
    return wm, an


def run_episode_trace(env, wm, an):
    """Run one episode using structured (ctx_t, opt_t) format. Trace controls + submits."""
    env.set_tools(wm, an=an)
    env._enabled_controls = set(ENABLED_CONTROLS)
    env.reset()
    wm.reset_memory()

    controls_used = []
    done = False
    total_reward = 0
    correct = None
    submit_analysis = None
    max_steps = 30
    steps = 0

    while not done and steps < max_steps:
        # Build structured state (same as collect_episodes)
        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)
        ctx_t, opt_t = wm.get_compact_state_structured(
            env.get_option_tokens(), context_tokens=env.get_context_tokens())
        if hasattr(env, '_pending_answers') and env._pending_answers:
            ctx_t[-1] = 1.0

        with torch.no_grad():
            logits, value = an((ctx_t, opt_t))
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            action = dist.sample().item()  # stochastic (matches training)

        obs, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1

        ctrl_name = info.get("control", f"action_{action}")
        controls_used.append(ctrl_name)

        if ctrl_name == "submit" and "correct" in info:
            correct = info["correct"]
            if "submit_data" in info:
                sd = info["submit_data"]
                submit_analysis = {
                    "candidates": info.get("content_options", []),
                    "correct_idx": sd["correct_idx"],
                    "selected": info.get("content_selected", "?"),
                    "opt_t": sd["opt_t"],
                    "ctx_t": sd["ctx_t"],
                    "context": list(env.context_tokens)[:15],
                }

    return {
        "controls": controls_used,
        "correct": correct,
        "reward": total_reward,
        "submit_analysis": submit_analysis,
    }


def print_channel_breakdown(analysis, an, round_num):
    """Print detailed channel analysis for one submit."""
    if analysis is None:
        print(f"  Round {round_num}: No submit analysis available")
        return

    cands = analysis["candidates"]
    correct_idx = analysis["correct_idx"]
    opt_t = analysis["opt_t"]

    if opt_t is None or opt_t.numel() == 0:
        print(f"  Round {round_num}: No WM signal")
        return

    n_data_ch = opt_t.shape[1] - 1
    wm_channels = opt_t[:, :n_data_ch]

    # Normalize
    ch_min = wm_channels.min(dim=0, keepdim=True).values
    ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
    norm_ch = (wm_channels - ch_min) / ch_range

    with torch.no_grad():
        scores = an.scoring_head(norm_ch).squeeze(-1)

    selected_idx = scores.argmax().item()
    mlp_correct = (selected_idx == correct_idx)

    print(f"\n  Round {round_num}: ctx=[{' '.join(analysis['context'][:10])}...]")
    print(f"    Options: {cands}")
    print(f"    Correct: [{correct_idx}] '{cands[correct_idx] if 0 <= correct_idx < len(cands) else '?'}'")
    print(f"    MLP picked: [{selected_idx}] '{cands[selected_idx]}'  {'OK' if mlp_correct else 'WRONG'}")
    print(f"    Scores: {[f'{s:.3f}' for s in scores.tolist()]}")

    # Channel discrimination
    if 0 <= correct_idx < norm_ch.shape[0]:
        n_ch = min(norm_ch.shape[1], len(CHANNEL_NAMES))
        deltas = []
        for ch in range(n_ch):
            nc = norm_ch[correct_idx, ch].item()
            others = [norm_ch[i, ch].item() for i in range(len(cands)) if i != correct_idx]
            avg_other = sum(others) / max(len(others), 1)
            delta = nc - avg_other
            deltas.append((ch, delta, nc, avg_other))

        deltas.sort(key=lambda x: abs(x[1]), reverse=True)
        print(f"    Top discriminating channels (correct vs avg others):")
        for ch, delta, nc, avg_o in deltas[:8]:
            name = CHANNEL_NAMES[ch] if ch < len(CHANNEL_NAMES) else f"ch{ch}"
            flag = "HELPS" if delta > 0.2 else ("HURTS" if delta < -0.2 else "~")
            print(f"      {name:<18} correct={nc:.3f}  others={avg_o:.3f}  delta={delta:+.3f}  {flag}")


def get_neighbors_by_token(wm, token, n=8):
    """Get top neighbors for a token string, returning token strings."""
    if token not in wm.vocab:
        return None
    nid = wm.vocab[token]
    raw = wm._get_top_neighbors(nid)
    # Reverse vocab lookup
    id_to_token = {v: k for k, v in wm.vocab.items()}
    result = [(id_to_token.get(nid2, f"?{nid2}"), w) for nid2, w in raw[:n]]
    return result


def check_crossover(wm):
    """Check WM vocabulary crossover between domains."""
    print(f"\n{'=' * 70}")
    print("CROSSOVER ANALYSIS — Shared vocabulary in WM")
    print(f"{'=' * 70}")

    groups = {
        "WordRel meta": ["synonym", "opposite", "antonym", "means", "defined_as",
                         "same_as", "is", "not", "similar", "different"],
        "Logic premises": ["all", "if", "then", "therefore", "not", "some",
                           "mortal", "biggest", "smallest", "true", "false"],
        "Equiv operators": ["=", "+", "-", "*", "equals", "plus", "minus", "is"],
    }

    for group_name, tokens in groups.items():
        print(f"\n  {group_name} tokens in WM:")
        for token in tokens:
            nbrs = get_neighbors_by_token(wm, token, n=8)
            if nbrs is not None:
                nbr_str = ", ".join(f"{n}({w:.2f})" for n, w in nbrs)
                print(f"    '{token}' → [{nbr_str}]")
            else:
                print(f"    '{token}' → NOT IN WM")

    # Shared neighbor analysis
    print(f"\n  Shared neighbor analysis (cross-domain pairs):")
    pairs = [("synonym", "equals"), ("opposite", "not"), ("is", "="),
             ("same_as", "equals"), ("similar", "+"), ("antonym", "minus"),
             ("all", "every"), ("if", "then")]
    id_to_token = {v: k for k, v in wm.vocab.items()}
    for a, b in pairs:
        if a in wm.vocab and b in wm.vocab:
            na = set(n for n, _ in wm._get_top_neighbors(wm.vocab[a]))
            nb = set(n for n, _ in wm._get_top_neighbors(wm.vocab[b]))
            shared = na & nb
            shared_names = [id_to_token.get(n, f"?{n}") for n in list(shared)[:8]]
            if shared:
                print(f"    '{a}' ∩ '{b}': {len(shared)} shared — {shared_names}")
            else:
                print(f"    '{a}' ∩ '{b}': 0 shared")
        else:
            missing = [t for t in (a, b) if t not in wm.vocab]
            print(f"    '{a}' ∩ '{b}': skipped ({missing} not in WM)")


def main():
    print("Loading model...")
    wm, an = load_model()

    domains = [
        ("WordRel D7", WordRelationsEnv(difficulty=7)),
        ("Logic D1", LogicPuzzleEnv(difficulty=1)),
        ("Equiv D1", EquivalenceProofEnv(difficulty=1)),
    ]

    N_ROUNDS = 10
    domain_results = {}

    for domain_name, env in domains:
        print(f"\n{'=' * 70}")
        print(f"DOMAIN: {domain_name}")
        print(f"{'=' * 70}")

        correct_count = 0
        total_count = 0
        all_controls = Counter()
        combo_counts = Counter()
        current_combo = []
        channel_help_counts = Counter()  # which channels help most across rounds
        channel_hurt_counts = Counter()

        for r in range(N_ROUNDS):
            result = run_episode_trace(env, wm, an)

            # Track controls
            controls = result["controls"]
            for c in controls:
                all_controls[c] += 1
            combo_str = "→".join(controls)
            combo_counts[combo_str] += 1

            if result["correct"] is not None:
                total_count += 1
                if result["correct"]:
                    correct_count += 1

            # Channel analysis
            sa = result["submit_analysis"]
            if sa and sa["opt_t"] is not None:
                opt_t = sa["opt_t"]
                ci = sa["correct_idx"]
                n_data_ch = opt_t.shape[1] - 1
                wm_ch = opt_t[:, :n_data_ch]
                ch_min = wm_ch.min(dim=0, keepdim=True).values
                ch_range = wm_ch.max(dim=0, keepdim=True).values - ch_min + 1e-8
                norm = (wm_ch - ch_min) / ch_range
                if 0 <= ci < norm.shape[0]:
                    for ch in range(min(norm.shape[1], len(CHANNEL_NAMES))):
                        nc = norm[ci, ch].item()
                        others = [norm[i, ch].item() for i in range(norm.shape[0]) if i != ci]
                        delta = nc - sum(others) / max(len(others), 1)
                        if delta > 0.2:
                            channel_help_counts[CHANNEL_NAMES[ch]] += 1
                        elif delta < -0.2:
                            channel_hurt_counts[CHANNEL_NAMES[ch]] += 1

            print_channel_breakdown(result["submit_analysis"], an, r + 1)
            print(f"    Controls: {' → '.join(controls)}")
            print(f"    Correct: {result['correct']}  Reward: {result['reward']:.2f}")

        acc = correct_count / max(total_count, 1)
        domain_results[domain_name] = acc
        print(f"\n  === {domain_name} SUMMARY ===")
        print(f"    Accuracy: {correct_count}/{total_count} = {acc:.0%}")
        print(f"    Control usage: {dict(all_controls.most_common())}")
        print(f"    Top combos: {dict(combo_counts.most_common(5))}")
        print(f"    Channels that HELP (>0.2 delta, across rounds): {dict(channel_help_counts.most_common(8))}")
        print(f"    Channels that HURT (<-0.2 delta, across rounds): {dict(channel_hurt_counts.most_common(8))}")

    # Crossover
    check_crossover(wm)

    # Final summary
    print(f"\n{'=' * 70}")
    print("FINAL SUMMARY")
    print(f"{'=' * 70}")
    for name, acc in domain_results.items():
        print(f"  {name:<15} {acc:.0%}")


if __name__ == "__main__":
    main()
