"""
Raw MSI Test — P1 Format Independence at Scale.

Tests whether raw natural-language teaching degrades any MSI domain
when all domains coexist in a unified WM. The raw_teaching_test (Session 21)
proved raw sentences work on FactsQA alone (100%), but FactsQA is too easy.

This experiment replaces structured fact triples with raw sentences in the
unified WM, then runs all 6 MSI domains + Calibration + GapDetection.

Conditions:
  A) Structured baseline — standard relation triples (current default)
  B) Raw 1x — facts as natural sentences, same volume
  C) Raw 3x — facts as natural sentences, 3x repetition

Math, text, and topic continuation data are already natural-language format
and stay unchanged across all conditions.

Usage:
    python3 -m experiments.raw_msi_test
    python3 -m experiments.raw_msi_test --train 200 --eval 15
"""

import argparse
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import (
    facts_starter_library, _geography_sequences, _science_sequences,
    _taxonomy_sequences, _temporal_sequences,
    CAPITALS, CONTINENTS, ELEMENTS, UNITS, CATEGORIES,
)
from src.data_generators.text_generator import text_starter_library
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.topic_continuation import (
    TopicContinuationEnv, topic_continuation_starter_library,
)


# ── Raw sentence generators (same facts, natural language format) ──

def _raw_geography_sentences() -> list[list[str]]:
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


# ── WM builders ──

def build_structured_wm():
    """Standard unified WM with structured fact triples."""
    math_data = starter_library("standard")
    facts_data = facts_starter_library("standard")
    text_data = text_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")
    all_data = list(math_data) + list(facts_data) + list(text_data) + list(topic_data)
    random.shuffle(all_data)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    return wm, len(all_data)


def build_raw_wm(volume: int = 1):
    """Unified WM with raw natural-language facts (math/text/topic unchanged)."""
    math_data = starter_library("standard")
    text_data = text_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")

    # Raw facts instead of structured triples
    raw_facts = (_raw_geography_sentences()
                 + _raw_science_sentences()
                 + _raw_taxonomy_sentences())
    # Temporal stays structured (it IS sequential)
    temporal = _temporal_sequences()
    facts_data = raw_facts * volume + temporal

    all_data = list(math_data) + list(facts_data) + list(text_data) + list(topic_data)
    random.shuffle(all_data)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    return wm, len(all_data)


# ── Training and evaluation ──

def train_and_eval(wm, env, train_eps, eval_eps):
    """Train fresh Transformer AN on env, return accuracy."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=env.num_actions(),
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_eps // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False
            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)
                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()
                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                _, reward, done, info = env.step(action.item())
                rews.append(reward)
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
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Evaluate
    correct = total = 0
    for _ in range(eval_eps):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=context)
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            _, _, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct += 1

    return correct / max(total, 1)


def run_msi_suite(wm, train_eps, eval_eps, log):
    """Run all MSI domains on a given WM, return results dict."""
    benchmarks = [
        ("Math", lambda: TokenMathEnv(difficulty=1)),
        ("FactsQA", lambda: FactsQAEnv(difficulty=1)),
        ("Category", lambda: CategoryMembershipEnv(difficulty=1)),
        ("Sequence", lambda: SequenceCompletionEnv(difficulty=1)),
        ("TextPred", lambda: TextPredictionEnv(difficulty=1)),
        ("TopicCont", lambda: TopicContinuationEnv(difficulty=1)),
    ]

    results = {}
    for name, make_env in benchmarks:
        env = make_env()
        acc = train_and_eval(wm, env, train_eps, eval_eps)
        results[name] = acc
        log(f"    {name:<12} {acc:>7.1%}")

    # Calibration needs more training
    cal_eps = max(train_eps, 1000)
    cal_env = ConfidenceCalibrationEnv(difficulty=1)
    cal_acc = train_and_eval(wm, cal_env, cal_eps, eval_eps)
    results["Calibration"] = cal_acc
    log(f"    {'Calibration':<12} {cal_acc:>7.1%} ({cal_eps} eps)")

    # Gap Detection
    gap_env = GapDetectionEnv(difficulty=1)
    gap_acc = train_and_eval(wm, gap_env, train_eps, eval_eps)
    results["GapDetect"] = gap_acc
    log(f"    {'GapDetect':<12} {gap_acc:>7.1%}")

    # Compute MSI
    K = sum(results[d] for d in ["Math", "FactsQA", "Category", "Sequence"]) / 4
    E = sum(results[d] for d in ["TextPred", "TopicCont"]) / 2
    # Efficiency uses log scale: E_factor = 1 + log2(1 + E_raw)
    import math
    E_factor = 1 + math.log2(1 + E)
    A = sum(results[d] for d in ["Calibration", "GapDetect"]) / 2
    # Alignment uses 1 + 2*A_raw for strong weighting
    A_factor = 1 + 2 * A
    msi = K * E_factor * A_factor

    results["K"] = K
    results["E_factor"] = E_factor
    results["A_factor"] = A_factor
    results["MSI"] = msi

    return results


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg)
        transcript.append(msg)

    log("=" * 65)
    log("  RAW MSI TEST — P1 Format Independence at Scale")
    log("=" * 65)

    conditions = [
        ("Structured", build_structured_wm, {}),
        ("Raw 1x", build_raw_wm, {"volume": 1}),
        ("Raw 3x", build_raw_wm, {"volume": 3}),
    ]

    all_results = {}

    for cond_name, builder, kwargs in conditions:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

        log(f"\n{'─' * 65}")
        log(f"  Condition: {cond_name}")
        log(f"{'─' * 65}")

        wm, seq_count = builder(**kwargs)
        diag = wm.get_diagnostics()
        log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges, "
            f"{seq_count} sequences")

        log(f"  Training {args.train} eps per domain ({args.eval} eval)...")
        results = run_msi_suite(wm, args.train, args.eval, log)
        all_results[cond_name] = results

        log(f"\n  MSI: {results['MSI']:.3f} "
            f"(K={results['K']:.3f}, E={results['E_factor']:.3f}, "
            f"A={results['A_factor']:.3f})")

    # ── Comparison table ──
    log(f"\n{'=' * 65}")
    log("  COMPARISON")
    log(f"{'=' * 65}")

    domains = ["Math", "FactsQA", "Category", "Sequence",
               "TextPred", "TopicCont", "Calibration", "GapDetect"]

    header = f"  {'Domain':<14}"
    for cond_name, _, _ in conditions:
        header += f" {cond_name:>12}"
    header += f" {'Delta(1x)':>10} {'Delta(3x)':>10}"
    log(header)
    log(f"  {'─' * 72}")

    baseline = all_results["Structured"]
    for domain in domains:
        row = f"  {domain:<14}"
        for cond_name, _, _ in conditions:
            row += f" {all_results[cond_name][domain]:>11.1%}"
        d1 = all_results["Raw 1x"][domain] - baseline[domain]
        d3 = all_results["Raw 3x"][domain] - baseline[domain]
        row += f" {d1:>+9.1%} {d3:>+9.1%}"
        log(row)

    log(f"  {'─' * 72}")
    row = f"  {'MSI':<14}"
    for cond_name, _, _ in conditions:
        row += f" {all_results[cond_name]['MSI']:>11.3f}"
    d1 = all_results["Raw 1x"]["MSI"] - baseline["MSI"]
    d3 = all_results["Raw 3x"]["MSI"] - baseline["MSI"]
    row += f" {d1:>+9.3f} {d3:>+9.3f}"
    log(row)

    # ── Analysis ──
    log(f"\n  Analysis:")

    # Check for regressions
    regression_threshold = 0.05
    regressions = []
    for domain in domains:
        for cond in ["Raw 1x", "Raw 3x"]:
            delta = all_results[cond][domain] - baseline[domain]
            if delta < -regression_threshold:
                regressions.append((cond, domain, delta))

    if regressions:
        log(f"  REGRESSIONS (>{regression_threshold:.0%} drop):")
        for cond, domain, delta in regressions:
            log(f"    {cond} {domain}: {delta:+.1%}")
    else:
        log(f"  No regressions >{regression_threshold:.0%} detected")

    # Check for improvements
    improvements = []
    for domain in domains:
        for cond in ["Raw 1x", "Raw 3x"]:
            delta = all_results[cond][domain] - baseline[domain]
            if delta > regression_threshold:
                improvements.append((cond, domain, delta))

    if improvements:
        log(f"  Improvements:")
        for cond, domain, delta in improvements:
            log(f"    {cond} {domain}: {delta:+.1%}")

    # Function word impact
    struct_nodes = all_results["Structured"]
    raw1_nodes = all_results["Raw 1x"]
    log(f"\n  MSI impact: Structured {baseline['MSI']:.3f} → "
        f"Raw 1x {all_results['Raw 1x']['MSI']:.3f} → "
        f"Raw 3x {all_results['Raw 3x']['MSI']:.3f}")

    msi_delta = all_results["Raw 3x"]["MSI"] - baseline["MSI"]
    if abs(msi_delta) < 0.1:
        log(f"  Raw teaching is MSI-neutral — format independence confirmed at scale")
    elif msi_delta < -0.1:
        log(f"  Raw teaching degrades MSI by {msi_delta:.3f} — function word noise matters")
    else:
        log(f"  Raw teaching improves MSI by {msi_delta:+.3f}")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_raw_msi.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"raw_msi_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_raw_msi.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
