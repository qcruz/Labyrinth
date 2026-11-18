#!/usr/bin/env python3
"""Diagnostic: Inspect WM signals for WikiComp vs FactsQA questions.

Shows per-channel values for correct vs incorrect options to identify
which channels discriminate and which don't.
"""

import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_incremental import build_wm_enriched
from scripts.train_focused import build_wm, build_an
from src.environments.wiki_completion import WikiCompletionEnv
from src.environments.facts_qa import FactsQAEnv

USE_ACTIVATED = True

def inspect_env(name, env, wm, n_questions=30):
    print(f"\n{'='*70}")
    print(f"Signal Inspection: {name}")
    print(f"{'='*70}")

    correct_sums = None
    wrong_sums = None
    n_correct = 0
    n_wrong = 0
    correct_rank1 = 0

    for q in range(n_questions):
        env.reset()
        wm.reset_memory()

        ctx_tokens = env.get_context_tokens()
        wm.activate_context(ctx_tokens)

        opts, cidx = env._get_content_options()
        if not opts or cidx < 0:
            continue

        opt_tokens = [t.split() if ' ' in t else [t] for t in opts]
        ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

        if opt_t is None or opt_t.numel() == 0:
            continue

        n_opts = opt_t.shape[0]
        n_ch = opt_t.shape[1]

        if correct_sums is None:
            correct_sums = torch.zeros(n_ch)
            wrong_sums = torch.zeros(n_ch)

        for i in range(n_opts):
            vals = opt_t[i]
            if i == cidx:
                correct_sums[:len(vals)] += vals
                n_correct += 1
            else:
                wrong_sums[:len(vals)] += vals
                n_wrong += 1

        opt_scores = opt_t.sum(dim=-1)
        if opt_scores.argmax().item() == cidx:
            correct_rank1 += 1

        if q < 5:
            print(f"\nQ{q+1}: context={' '.join(ctx_tokens[:12])}{'...' if len(ctx_tokens)>12 else ''}")
            print(f"     options={opts}, correct={cidx} ({opts[cidx]})")
            for i, opt in enumerate(opts):
                marker = " <-- CORRECT" if i == cidx else ""
                vals = opt_t[i]
                top_chs = torch.argsort(vals, descending=True)[:5]
                top_str = ", ".join(f"ch{c.item()}={vals[c].item():.3f}" for c in top_chs)
                print(f"     opt{i} '{opt}': sum={vals.sum():.3f} top=[{top_str}]{marker}")

    if n_correct > 0 and n_wrong > 0:
        correct_avg = correct_sums / n_correct
        wrong_avg = wrong_sums / n_wrong
        delta = correct_avg - wrong_avg

        print(f"\n--- Per-channel averages (n_correct={n_correct}, n_wrong={n_wrong}) ---")
        print(f"{'Ch':>4} {'Correct':>8} {'Wrong':>8} {'Delta':>8} {'Discriminative':>14}")
        for ch in range(len(correct_avg)):
            c = correct_avg[ch].item()
            w = wrong_avg[ch].item()
            d = delta[ch].item()
            disc = "YES" if abs(d) > 0.05 else "weak" if abs(d) > 0.01 else "no"
            print(f"{ch:4d} {c:8.4f} {w:8.4f} {d:+8.4f} {disc:>14}")

        print(f"\nRank-1 accuracy (correct has highest sum): {correct_rank1}/{n_questions} = {correct_rank1/n_questions:.0%}")


def main():
    wm = build_wm_enriched()
    print(f"WM: {len(wm.vocab)} nodes, {len(wm._edges)} edges")

    wiki_env = WikiCompletionEnv(difficulty=1, max_rounds=20)
    wiki_env.set_tools(wm)

    facts_env = FactsQAEnv(difficulty=1, max_rounds=20)
    facts_env.set_tools(wm)

    inspect_env("WikiComp D1", wiki_env, wm, n_questions=30)
    inspect_env("FactsQA D1", facts_env, wm, n_questions=30)

if __name__ == "__main__":
    main()
