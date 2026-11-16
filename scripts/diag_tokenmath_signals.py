#!/usr/bin/env python3
"""Diagnostic: dump WM channel values for TokenMath D2 questions.

Shows what the scoring AN actually sees — per-option channel values,
which channels discriminate correct vs wrong, and scoring AN output.
"""
import sys, os, torch, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.token_math import TokenMathEnv

CHANNEL_NAMES = [
    "act_edge_sum", "act_overlap", "act_edge_rec", "pairwise_cooc",
    "emb_cosine", "seq_cooc", "opt_activation", "max_nb_act",
    "node_freq", "node_rec", "node_stab", "familiarity",
    "act_count", "opt_coverage", "nb_ratio", "act_edge_cnt",
    "seq_cooc_fwd", "seq_cooc_bwd", "seq_chain_match", "harmonic_ovlp",
    "edge_distance", "pivot_aff", "wt_per_ct", "pair_converge",
    "act_exclusion", "peak_fwd", "peak_bwd", "signed_dir", "ctx_member",
    "act_sum0", "act_sum1", "act_sum2", "act_sum3",
    "act_sum4", "act_sum5", "act_sum6", "act_sum7",
    "ctrl_id",
]

def load_checkpoint():
    ckpt_path = "checkpoints/incremental_v35_actmanip.pt"
    if not os.path.exists(ckpt_path):
        print(f"No checkpoint at {ckpt_path}")
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    wm = TokenGraphWorldModel(node_dim=32)
    wm.load_state_dict(ckpt["wm_state"])
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Build scoring AN
    scoring_an = None
    if "scoring_an_state" in ckpt:
        state = ckpt["scoring_an_state"]
        opt_dim = state["option_proj.weight"].shape[1]
        ctx_dim = state["context_proj.weight"].shape[1]
        d_model = state["context_proj.weight"].shape[0]
        scoring_an = TransformerActionNetwork(
            input_size=129, num_actions=14, context_size=ctx_dim,
            num_signals=opt_dim, hidden_size=d_model,
            num_heads=4, num_layers=2
        )
        scoring_an.load_state_dict(state, strict=False)
        scoring_an.eval()
        print(f"Scoring AN loaded: ctx_dim={ctx_dim}, opt_dim={opt_dim}, d_model={d_model}")

    return wm, scoring_an

def run_diagnostic(n_questions=10):
    wm, scoring_an = load_checkpoint()
    env = TokenMathEnv(difficulty=2)

    correct_channels = []  # list of 38-d vectors for correct options
    wrong_channels = []    # list of 38-d vectors for wrong options
    scoring_correct = 0
    scoring_total = 0

    for q in range(n_questions):
        env._on_reset()
        context = env.context_tokens  # e.g. ['7', '+', '3', '=', '?']
        options, correct_idx = env._get_content_options()

        # Activate WM with context
        wm.clear_context_activation()
        wm.activate_context(context)

        # Get WM state
        opt_tokens = [[t] for t in options]
        ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

        print(f"\n{'='*70}")
        print(f"Q{q+1}: {' '.join(context)}  Options: {options}  Correct: {options[correct_idx]} (idx={correct_idx})")
        print(f"Activated nodes: {len(wm._ctx_activation)}")

        # Show per-option channels
        n_opts = opt_t.shape[0]
        data_channels = 29  # channels 0-28 are data

        print(f"\n  {'Channel':<18s}", end="")
        for i in range(n_opts):
            marker = " *" if i == correct_idx else "  "
            print(f"  {options[i]:>6s}{marker}", end="")
        print("   | corr_rank  discrim")
        print(f"  {'-'*18}", end="")
        for i in range(n_opts):
            print(f"  {'-'*8}", end="")
        print(f"   | {'-'*22}")

        for ch in range(data_channels):
            vals = [opt_t[i, ch].item() for i in range(n_opts)]
            correct_val = vals[correct_idx]

            # Rank of correct answer (1=highest)
            sorted_vals = sorted(vals, reverse=True)
            rank = sorted_vals.index(correct_val) + 1

            # Discrimination: correct - mean(wrong)
            wrong_vals = [v for i, v in enumerate(vals) if i != correct_idx]
            discrim = correct_val - (sum(wrong_vals) / len(wrong_vals)) if wrong_vals else 0

            name = CHANNEL_NAMES[ch] if ch < len(CHANNEL_NAMES) else f"ch{ch}"
            print(f"  {name:<18s}", end="")
            for i in range(n_opts):
                v = vals[i]
                highlight = ">" if i == correct_idx else " "
                print(f" {highlight}{v:7.4f}", end="")

            rank_str = f"#{rank}" if rank <= 2 else f" {rank}"
            disc_str = f"{discrim:+.4f}"
            print(f"   | {rank_str:>4s}  {disc_str}")

            correct_channels.append((ch, correct_val))
            for i, v in enumerate(vals):
                if i != correct_idx:
                    wrong_channels.append((ch, v))

        # Scoring AN output
        if scoring_an is not None:
            with torch.no_grad():
                logits, _ = scoring_an.forward((ctx_t.unsqueeze(0), opt_t.unsqueeze(0)))
                probs = torch.softmax(logits.squeeze(0), dim=-1)
                selected = logits.squeeze(0).argmax().item()

            is_correct = selected == correct_idx
            scoring_correct += int(is_correct)
            scoring_total += 1

            print(f"\n  Scoring AN logits: {logits.squeeze(0).tolist()}")
            print(f"  Scoring AN probs:  {[f'{p:.3f}' for p in probs.tolist()]}")
            print(f"  Selected: {options[selected]} ({'CORRECT' if is_correct else 'WRONG'})")

    # Summary: which channels discriminate?
    print(f"\n\n{'='*70}")
    print("CHANNEL DISCRIMINATION SUMMARY (across all questions)")
    print(f"{'='*70}")

    # Aggregate per-channel: mean correct value vs mean wrong value
    from collections import defaultdict
    corr_by_ch = defaultdict(list)
    wrong_by_ch = defaultdict(list)
    for ch, v in correct_channels:
        corr_by_ch[ch].append(v)
    for ch, v in wrong_channels:
        wrong_by_ch[ch].append(v)

    print(f"\n  {'Channel':<18s}  {'Corr Mean':>9s}  {'Wrong Mean':>10s}  {'Delta':>8s}  {'Direction':>9s}")
    print(f"  {'-'*18}  {'-'*9}  {'-'*10}  {'-'*8}  {'-'*9}")

    ranked = []
    for ch in range(data_channels):
        c_mean = sum(corr_by_ch[ch]) / len(corr_by_ch[ch]) if corr_by_ch[ch] else 0
        w_mean = sum(wrong_by_ch[ch]) / len(wrong_by_ch[ch]) if wrong_by_ch[ch] else 0
        delta = c_mean - w_mean
        ranked.append((ch, c_mean, w_mean, delta))

    ranked.sort(key=lambda x: abs(x[3]), reverse=True)
    for ch, c_mean, w_mean, delta in ranked:
        name = CHANNEL_NAMES[ch] if ch < len(CHANNEL_NAMES) else f"ch{ch}"
        direction = "PRO" if delta > 0.001 else ("ANTI" if delta < -0.001 else "FLAT")
        print(f"  {name:<18s}  {c_mean:9.4f}  {w_mean:10.4f}  {delta:+8.4f}  {direction:>9s}")

    if scoring_total > 0:
        print(f"\n  Scoring AN accuracy: {scoring_correct}/{scoring_total} = {scoring_correct/scoring_total:.0%}")
        print(f"  Random baseline: {1/n_opts:.0%}")


if __name__ == "__main__":
    run_diagnostic(50)
