#!/usr/bin/env python3
"""Cross-domain signal audit — per-channel discrimination across all domains.

For each domain: generate 30 questions, compute per-channel correct vs wrong
delta, rank-1 accuracy, and identify top discriminative channels.
"""

import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.token_math import TokenMathEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.wiki_completion import WikiCompletionEnv
from src.environments.word_relations import WordRelationsEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.general_train import GeneralTrainEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.reading_comprehension import ReadingComprehensionEnv
from src.environments.analogy import AnalogyEnv

N_QUESTIONS = 30

def audit_domain(name, env, wm):
    correct_sums, wrong_sums = None, None
    n_correct = n_wrong = 0
    rank1 = 0
    n_valid = 0

    for q in range(N_QUESTIONS):
        env.reset()
        wm.reset_memory()
        ctx_tokens = env.get_context_tokens()
        wm.activate_context(ctx_tokens)

        opts, cidx = env._get_content_options()
        if not opts or cidx < 0 or cidx >= len(opts):
            continue

        opt_tokens = [t.split() if ' ' in t else [t] for t in opts]
        ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

        if opt_t is None or opt_t.numel() == 0:
            continue

        n_valid += 1
        n_ch = opt_t.shape[1]
        if correct_sums is None:
            correct_sums = torch.zeros(n_ch)
            wrong_sums = torch.zeros(n_ch)

        for i in range(opt_t.shape[0]):
            if i == cidx:
                correct_sums += opt_t[i]
                n_correct += 1
            else:
                wrong_sums += opt_t[i]
                n_wrong += 1

        sums = opt_t.sum(dim=-1)
        if sums.argmax().item() == cidx:
            rank1 += 1

    if n_correct == 0 or n_wrong == 0:
        return None

    ca = correct_sums / n_correct
    wa = wrong_sums / n_wrong
    delta = ca - wa

    # Find discriminative channels
    disc_channels = []
    for ch in range(len(delta)):
        d = delta[ch].item()
        if abs(d) > 0.05:
            disc_channels.append((ch, d))
    disc_channels.sort(key=lambda x: -abs(x[1]))

    return {
        "name": name,
        "rank1": rank1,
        "n_valid": n_valid,
        "n_disc": len(disc_channels),
        "top5": disc_channels[:5],
        "correct_sum": ca.sum().item(),
        "wrong_sum": wa.sum().item(),
        "delta": delta,
    }


def main():
    # Load fresh checkpoint WM
    ckpt = torch.load("checkpoints/incremental_v41_wikifix.pt", weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ckpt["wm_state"])
    print(f"WM: {len(wm.vocab)} nodes, {len(wm._edges)} edges\n")

    domains = [
        ("FactsQA", FactsQAEnv(difficulty=1, max_rounds=20)),
        ("Category", CategoryMembershipEnv(difficulty=1, max_rounds=20)),
        ("Sequence", SequenceCompletionEnv(difficulty=1, max_rounds=20)),
        ("TokenMath", TokenMathEnv(difficulty=1, max_rounds=20)),
        ("Equiv", EquivalenceProofEnv(difficulty=1, max_rounds=20)),
        ("WikiComp", WikiCompletionEnv(difficulty=1, max_rounds=20)),
        ("WordRel", WordRelationsEnv(difficulty=1, max_rounds=20)),
        ("AdvMath", AdvancedMathEnv(difficulty=1, max_rounds=20)),
        ("Logic", LogicPuzzleEnv(difficulty=1, max_rounds=20)),
        ("GenTrain", GeneralTrainEnv(difficulty=1, max_rounds=20)),
        ("GapDetect", GapDetectionEnv(difficulty=1, max_rounds=20)),
        ("ReadComp", ReadingComprehensionEnv(difficulty=1, max_rounds=20)),
        ("Analogy", AnalogyEnv(difficulty=1, max_rounds=20)),
    ]

    for _, env in domains:
        env.set_tools(wm)

    results = []
    for name, env in domains:
        r = audit_domain(name, env, wm)
        if r:
            results.append(r)
            top_str = ", ".join(f"ch{c}={d:+.3f}" for c, d in r["top5"])
            print(f"{name:12s}  rank1={r['rank1']:2d}/{r['n_valid']:<2d} ({r['rank1']/max(r['n_valid'],1)*100:3.0f}%)  "
                  f"disc={r['n_disc']:2d}  cSum={r['correct_sum']:6.1f} wSum={r['wrong_sum']:6.1f}  "
                  f"top: {top_str}")
        else:
            print(f"{name:12s}  (no valid questions)")

    # Cross-domain channel summary: which channels are useful across domains?
    if not results:
        return

    n_ch = len(results[0]["delta"])
    print(f"\n{'='*80}")
    print(f"Cross-domain channel summary (49 channels)")
    print(f"{'='*80}")
    print(f"{'Ch':>4} {'#Disc':>5} {'Domains':>50} {'AvgDelta':>9}")
    print(f"{'─'*4} {'─'*5} {'─'*50} {'─'*9}")

    ch_stats = []
    for ch in range(n_ch):
        disc_in = []
        deltas = []
        for r in results:
            d = r["delta"][ch].item()
            if abs(d) > 0.05:
                disc_in.append(r["name"])
                deltas.append(d)
        if disc_in:
            avg_d = sum(deltas) / len(deltas)
            ch_stats.append((ch, len(disc_in), disc_in, avg_d))

    ch_stats.sort(key=lambda x: -x[1])
    for ch, count, doms, avg_d in ch_stats:
        dom_str = ", ".join(doms)
        if len(dom_str) > 50:
            dom_str = dom_str[:47] + "..."
        print(f"{ch:4d} {count:5d} {dom_str:>50} {avg_d:+9.4f}")

    # Channels with zero discrimination anywhere
    zero_chs = [ch for ch in range(n_ch) if not any(abs(r["delta"][ch].item()) > 0.05 for r in results)]
    print(f"\nZero-discrimination channels ({len(zero_chs)}): {zero_chs}")

if __name__ == "__main__":
    main()
