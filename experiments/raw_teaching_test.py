"""
Raw Teaching Test — Format Independence

Tests whether the AN can learn to extract knowledge from a WM that was
taught with raw natural-language sentences instead of structured relation
triples.

The WM will have noisy edges (France→the, France→is, etc.) alongside
signal edges (France→Paris). The AN must learn to ignore noise and find
the real associations — no WM-level filtering, pure AN discrimination.

Conditions:
  A) Structured teaching (relation triples) — baseline
  B) Raw sentences (natural language) — same facts, noisy format
  C) Raw sentences, 3x volume — more repetition to strengthen signal edges
  D) Raw sentences, 5x volume — test if volume alone closes the gap

Each condition tested at 200 and 1000 training episodes to measure
how training budget affects the AN's ability to handle noise.

Usage:
    python3 -m experiments.raw_teaching_test
    python3 -m experiments.raw_teaching_test --budgets 200,500,1000
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import (
    _geography_sequences, _science_sequences,
    _taxonomy_sequences, _temporal_sequences,
    CAPITALS, CONTINENTS, ELEMENTS, UNITS, CATEGORIES,
)
from src.environments.facts_qa import FactsQAEnv


def _raw_geography_sentences() -> list[list[str]]:
    """Natural language sentences about geography."""
    seqs = []
    for country, capital in CAPITALS.items():
        seqs.append(["the", "capital", "of", country, "is", capital])
        seqs.append([capital, "is", "the", "capital", "of", country])
        seqs.append([capital, "is", "a", "city", "in", country])
    for continent, countries in CONTINENTS.items():
        for country in countries:
            seqs.append([country, "is", "located", "in", continent])
            seqs.append([country, "is", "a", "country", "in", continent])
            if country in CAPITALS:
                seqs.append([CAPITALS[country], "is", "in", continent])
    return seqs


def _raw_science_sentences() -> list[list[str]]:
    """Natural language sentences about science."""
    seqs = []
    for element, props in ELEMENTS.items():
        seqs.append(["the", "symbol", "for", element, "is", props["symbol"]])
        seqs.append([element, "has", "the", "symbol", props["symbol"]])
        seqs.append([element, "has", "atomic", "number", props["number"]])
        seqs.append([element, "is", "a", props["state"]])
    for unit, props in UNITS.items():
        seqs.append([unit, "measures", props["measures"]])
        seqs.append(["the", "symbol", "for", unit, "is", props["symbol"]])
    return seqs


def _raw_taxonomy_sentences() -> list[list[str]]:
    """Natural language sentences about taxonomy."""
    seqs = []
    for category, members in CATEGORIES.items():
        for member in members:
            seqs.append(["a", member, "is", "a", category])
            seqs.append([member, "is", "a", "type", "of", category])
    animals = ["mammal", "bird", "fish", "reptile", "insect"]
    plants = ["fruit", "vegetable"]
    for cat in animals:
        seqs.append(["a", cat, "is", "an", "animal"])
    for cat in plants:
        seqs.append([cat, "is", "a", "plant", "food"])
    return seqs


def make_wm(mode: str, volume: int = 1) -> TokenGraphWorldModel:
    """Create a pre-taught WM.

    mode: 'structured' or 'raw'
    volume: repetition multiplier for raw sentences
    """
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    if mode == "structured":
        wm.pre_teach(_geography_sequences(), verbose=False)
        wm.pre_teach(_science_sequences(), verbose=False)
        wm.pre_teach(_taxonomy_sequences(), verbose=False)
        wm.pre_teach(_temporal_sequences(), verbose=False)
    elif mode == "raw":
        raw = (_raw_geography_sentences()
               + _raw_science_sentences()
               + _raw_taxonomy_sentences())
        # Temporal stays structured (it IS sequential, raw makes sense there)
        temporal = _temporal_sequences()
        all_seqs = raw * volume + temporal
        random.shuffle(all_seqs)
        wm.pre_teach(all_seqs, verbose=False)

    return wm


def train_and_evaluate(wm, train_episodes, eval_episodes=50):
    """Train AN on FactsQA and return accuracy."""
    env = FactsQAEnv()
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    opt = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            env.reset(); wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False
            while not done:
                tk = env.get_problem_tokens()
                wm.observe_tokens(tk, read_only=True)
                s = wm.get_compact_state_tensor(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    lo, v = an(s)
                    p = F.softmax(lo, -1)
                    d = torch.distributions.Categorical(p)
                    a = d.sample()
                states.append(s.clone())
                actions.append(a.item())
                lps.append(d.log_prob(a).item())
                vals.append(v.item())
                _, r, done, _ = env.step(a.item())
                rews.append(r)
            if not rews:
                continue
            gae, nv = 0.0, 0.0
            advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae)
                rets.insert(0, gae + vals[t])
                nv = vals[t]
            all_s.extend(states)
            all_a.extend(actions)
            all_lp.extend(lps)
            all_adv.extend(advs)
            all_ret.extend(rets)

        if not all_s:
            continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            lo, v = an(st)
            p = F.softmax(lo, -1)
            d = torch.distributions.Categorical(p)
            nlp = d.log_prob(at)
            ent = d.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(v, rt)
                    - 0.05 * ent)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            opt.step()

    # Evaluate
    correct = total = 0
    for _ in range(eval_episodes):
        env.reset(); wm.reset_memory()
        done = False
        while not done:
            tk = env.get_problem_tokens()
            wm.observe_tokens(tk, read_only=True)
            s = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                lo, _ = an(s)
                a = lo.argmax().item()
            _, _, done, info = env.step(a)
            total += 1
            if info.get("correct"):
                correct += 1

    return correct / max(total, 1)


def run_test(budgets: list[int], seed: int):
    print(f"\n{'=' * 70}")
    print(f"  RAW TEACHING TEST — Format Independence")
    print(f"  Can the AN learn to ignore noise from raw sentences?")
    print(f"{'=' * 70}")

    conditions = [
        ("structured", 1, "Structured (relation triples)"),
        ("raw", 1, "Raw sentences (1x)"),
        ("raw", 3, "Raw sentences (3x volume)"),
        ("raw", 5, "Raw sentences (5x volume)"),
        ("raw", 10, "Raw sentences (10x volume)"),
    ]

    # Show WM stats
    print(f"\n  WM stats:")
    for mode, vol, label in conditions:
        random.seed(seed)
        wm = make_wm(mode, vol)
        seq_count = len(_geography_sequences() + _science_sequences()
                       + _taxonomy_sequences() + _temporal_sequences()) if mode == "structured" else \
            len((_raw_geography_sentences() + _raw_science_sentences()
                 + _raw_taxonomy_sentences()) * vol + _temporal_sequences())
        print(f"    {label:<35} {seq_count:>5} sequences")
    print()

    results = {}

    for budget in budgets:
        print(f"  --- {budget} training episodes ---")
        for mode, vol, label in conditions:
            random.seed(seed); torch.manual_seed(seed)
            wm = make_wm(mode, vol)
            acc = train_and_evaluate(wm, budget)
            key = (label, budget)
            results[key] = acc
            print(f"    {label:<35} {acc:.1%}")
        print()

    # Summary table
    print(f"  {'=' * 70}")
    print(f"  RESULTS")
    print(f"  {'=' * 70}")
    header = f"  {'Condition':<35}"
    for b in budgets:
        header += f" {b:>8} eps"
    print(header)
    print(f"  {'─' * 70}")

    for _, _, label in conditions:
        row = f"  {label:<35}"
        for b in budgets:
            acc = results.get((label, b), 0)
            row += f" {acc:>9.1%}"
        print(row)

    # Analysis
    print(f"\n  Analysis:")
    for b in budgets:
        structured = results.get(("Structured (relation triples)", b), 0)
        raw_1x = results.get(("Raw sentences (1x)", b), 0)
        raw_5x = results.get(("Raw sentences (5x volume)", b), 0)
        raw_10x = results.get(("Raw sentences (10x volume)", b), 0)
        gap_1x = structured - raw_1x
        gap_5x = structured - raw_5x
        gap_10x = structured - raw_10x
        print(f"  {b} eps: structured {structured:.1%}, "
              f"raw 1x {raw_1x:.1%} (gap {gap_1x:+.1%}), "
              f"raw 5x {raw_5x:.1%} (gap {gap_5x:+.1%}), "
              f"raw 10x {raw_10x:.1%} (gap {gap_10x:+.1%})")

    best_raw = max((results.get((label, b), 0), label, b)
                   for _, _, label in conditions if "Raw" in label
                   for b in budgets)
    print(f"\n  Best raw result: {best_raw[0]:.1%} ({best_raw[1]}, {best_raw[2]} eps)")

    print(f"  {'=' * 70}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raw Teaching Test")
    parser.add_argument("--budgets", type=str, default="200,1000",
                        help="Comma-separated training budgets")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]
    run_test(budgets, args.seed)
