#!/usr/bin/env python3
"""Diagnostic: per-question success rate for Sequence and Equiv.

For each domain, generates N questions, runs the scoring AN on each,
and reports per-question detail + summary statistics.
"""
import sys, os, torch, random
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from scripts.train_focused import build_an

CKPT_PATH = "checkpoints/incremental_v43_ctx_only.pt"
N_QUESTIONS = 50


def load_checkpoint():
    if not os.path.exists(CKPT_PATH):
        print(f"No checkpoint at {CKPT_PATH}")
        sys.exit(1)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    wm = TokenGraphWorldModel(node_dim=32)
    wm.load_state_dict(ckpt["wm_state"])
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Build scoring AN from checkpoint
    scoring_an = build_an(wm)
    if "scoring_an_state" in ckpt:
        scoring_an.load_state_dict(ckpt["scoring_an_state"], strict=False)
    scoring_an.eval()
    print(f"Scoring AN loaded (epoch {ckpt.get('epoch', '?')})")

    return wm, scoring_an


def run_domain(wm, scoring_an, env, domain_name, n_questions):
    """Run n_questions, return list of result dicts."""
    results = []
    for q in range(n_questions):
        env._on_reset()
        context = env.context_tokens
        options, correct_idx = env._get_content_options()

        # Activate WM
        wm.clear_context_activation()
        wm.activate_context(context)

        # Get WM signals
        opt_tokens = [[t] for t in options]
        ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

        # Scoring AN forward pass
        with torch.no_grad():
            logits, _ = scoring_an.forward((ctx_t.unsqueeze(0), opt_t.unsqueeze(0)))
            probs = torch.softmax(logits.squeeze(0), dim=-1)
            selected = logits.squeeze(0).argmax().item()

        is_correct = selected == correct_idx
        correct_opt = options[correct_idx]
        selected_opt = options[selected] if selected < len(options) else "?"

        # Compute signal strength: mean absolute diff between correct and wrong options
        n_opts = opt_t.shape[0]
        correct_vec = opt_t[correct_idx]
        wrong_vecs = [opt_t[i] for i in range(n_opts) if i != correct_idx]
        if wrong_vecs:
            wrong_mean = torch.stack(wrong_vecs).mean(dim=0)
            signal_diff = (correct_vec - wrong_mean).abs().mean().item()
        else:
            signal_diff = 0.0

        results.append({
            "q": q + 1,
            "context": " ".join(context),
            "options": options,
            "correct": correct_opt,
            "correct_idx": correct_idx,
            "selected": selected_opt,
            "selected_idx": selected,
            "is_correct": is_correct,
            "probs": probs.tolist(),
            "confidence": probs[selected].item(),
            "correct_prob": probs[correct_idx].item(),
            "signal_diff": signal_diff,
        })

    return results


def print_results(domain_name, results, n_opts):
    print(f"\n{'='*80}")
    print(f"  {domain_name} — {len(results)} questions, {n_opts} options (random={1/n_opts:.0%})")
    print(f"{'='*80}")

    correct_count = sum(1 for r in results if r["is_correct"])
    accuracy = correct_count / len(results) if results else 0

    # Per-question detail
    print(f"\n  {'Q':>3s}  {'Context':<45s}  {'Correct':>8s}  {'Selected':>8s}  {'OK?':>4s}  {'P(corr)':>7s}  {'Signal':>7s}")
    print(f"  {'-'*3}  {'-'*45}  {'-'*8}  {'-'*8}  {'-'*4}  {'-'*7}  {'-'*7}")

    for r in results:
        ctx_short = r["context"][:45]
        ok = "YES" if r["is_correct"] else "no"
        print(f"  {r['q']:3d}  {ctx_short:<45s}  {r['correct']:>8s}  {r['selected']:>8s}  {ok:>4s}  {r['correct_prob']:7.3f}  {r['signal_diff']:7.4f}")

    # Summary
    print(f"\n  ACCURACY: {correct_count}/{len(results)} = {accuracy:.0%}  (random = {1/n_opts:.0%})")

    # Confidence analysis
    correct_confs = [r["confidence"] for r in results if r["is_correct"]]
    wrong_confs = [r["confidence"] for r in results if not r["is_correct"]]
    if correct_confs:
        print(f"  Confidence when correct:  mean={sum(correct_confs)/len(correct_confs):.3f}")
    if wrong_confs:
        print(f"  Confidence when wrong:    mean={sum(wrong_confs)/len(wrong_confs):.3f}")

    # Signal analysis
    correct_signals = [r["signal_diff"] for r in results if r["is_correct"]]
    wrong_signals = [r["signal_diff"] for r in results if not r["is_correct"]]
    if correct_signals:
        print(f"  Signal diff when correct: mean={sum(correct_signals)/len(correct_signals):.4f}")
    if wrong_signals:
        print(f"  Signal diff when wrong:   mean={sum(wrong_signals)/len(wrong_signals):.4f}")

    # Group by context pattern (first few tokens)
    patterns = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        # Use first 3 context tokens as pattern key
        key = " ".join(r["context"].split()[:3])
        patterns[key]["total"] += 1
        if r["is_correct"]:
            patterns[key]["correct"] += 1

    if len(patterns) > 1:
        print(f"\n  By context pattern:")
        for pat, stats in sorted(patterns.items(), key=lambda x: -x[1]["total"]):
            acc = stats["correct"] / stats["total"] if stats["total"] else 0
            print(f"    {pat:<30s}  {stats['correct']}/{stats['total']} = {acc:.0%}")

    return accuracy


def main():
    random.seed(None)  # No seed — real behavior
    wm, scoring_an = load_checkpoint()

    # Sequence D1 (2 options)
    seq_env = SequenceCompletionEnv(difficulty=1)
    seq_results = run_domain(wm, scoring_an, seq_env, "Sequence", N_QUESTIONS)
    seq_acc = print_results("Sequence D1", seq_results, n_opts=2)

    # Equiv D1 (2 options)
    equiv_env = EquivalenceProofEnv(difficulty=1)
    equiv_results = run_domain(wm, scoring_an, equiv_env, "Equiv", N_QUESTIONS)
    equiv_acc = print_results("Equiv D1", equiv_results, n_opts=2)

    # Final comparison
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"  Sequence D1:  {seq_acc:.0%}  (random 50%)")
    print(f"  Equiv D1:     {equiv_acc:.0%}  (random 50%)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
