"""
Raw Teaching at Higher Difficulty — P1 Format Independence Stress Test.

The raw_msi_test (Session 24) showed raw teaching is MSI-neutral at
difficulty 1 — but difficulty 1 is mostly saturated (100%). This test
pushes difficulty to 2 and 3 where there are more relation types,
more distractors, and harder math.

Key question: Does raw (natural language) teaching keep pace with
structured triples as problems get harder? Or does the function-word
noise from raw sentences start hurting discrimination?

Conditions (crossed):
  Teaching format:  Structured triples vs Raw natural sentences
  Difficulty:       1, 2, 3

Usage:
    python3 -m experiments.raw_difficulty_test
    python3 -m experiments.raw_difficulty_test --train 200 --eval 15
"""

import argparse
import json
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
    facts_starter_library, _temporal_sequences,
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


# ── Raw sentence generators ──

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

def build_wm(raw: bool = False, volume: int = 1):
    """Build unified WM with either structured or raw facts."""
    math_data = starter_library("standard")
    text_data = text_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")

    if raw:
        facts_data = (_raw_geography_sentences()
                      + _raw_science_sentences()
                      + _raw_taxonomy_sentences())
        facts_data = facts_data * volume
        # Temporal stays structured (positional ordering)
        facts_data += _temporal_sequences()
    else:
        facts_data = facts_starter_library("standard")
        if volume > 1:
            facts_data = facts_data * volume

    all_data = list(math_data) + list(facts_data) + list(text_data) + list(topic_data)
    random.shuffle(all_data)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    return wm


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


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  RAW TEACHING AT HIGHER DIFFICULTY — P1 Stress Test")
    log(f"  {args.train} train eps, {args.eval} eval eps")
    log("=" * 70)

    # Domains to test at each difficulty
    domains = [
        ("Math", TokenMathEnv),
        ("FactsQA", FactsQAEnv),
        ("Category", CategoryMembershipEnv),
        ("Sequence", SequenceCompletionEnv),
        ("TextPred", TextPredictionEnv),
        ("TopicCont", TopicContinuationEnv),
        ("Calibration", ConfidenceCalibrationEnv),
        ("GapDetect", GapDetectionEnv),
    ]

    difficulties = [1, 2, 3]
    formats = [
        ("Structured", False),
        ("Raw 1x", True),
    ]

    all_results = {}

    for diff in difficulties:
        log(f"\n{'═' * 70}")
        log(f"  DIFFICULTY {diff}")
        log(f"{'═' * 70}")

        for fmt_name, is_raw in formats:
            random.seed(args.seed)
            torch.manual_seed(args.seed)

            key = f"{fmt_name}_d{diff}"
            log(f"\n{'─' * 70}")
            log(f"  {fmt_name} @ Difficulty {diff}")
            log(f"{'─' * 70}")

            wm = build_wm(raw=is_raw)
            diag = wm.get_diagnostics()
            log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

            results = {}
            for name, EnvClass in domains:
                env = EnvClass(difficulty=diff)
                eps = max(args.train, 1000) if name == "Calibration" else args.train
                acc = train_and_eval(wm, env, eps, args.eval)
                results[name] = acc
                extra = f" ({eps} eps)" if name == "Calibration" else ""
                log(f"    {name:<14} {acc:>7.1%}{extra}")

            all_results[key] = results

    # ── Comparison tables ──
    log(f"\n{'═' * 70}")
    log("  RESULTS BY DIFFICULTY")
    log(f"{'═' * 70}")

    domain_names = [name for name, _ in domains]

    for diff in difficulties:
        log(f"\n  Difficulty {diff}:")
        struct_key = f"Structured_d{diff}"
        raw_key = f"Raw 1x_d{diff}"
        log(f"  {'Domain':<14} {'Structured':>12} {'Raw 1x':>12} {'Delta':>10}")
        log(f"  {'─' * 50}")
        for name in domain_names:
            s = all_results[struct_key][name]
            r = all_results[raw_key][name]
            d = r - s
            flag = " !!!" if d < -0.05 else ""
            log(f"  {name:<14} {s:>11.1%} {r:>11.1%} {d:>+9.1%}{flag}")

    # ── Cross-difficulty summary ──
    log(f"\n{'═' * 70}")
    log("  CROSS-DIFFICULTY SUMMARY")
    log(f"{'═' * 70}")
    header = f"  {'Domain':<14}"
    for diff in difficulties:
        header += f" {'S-d'+str(diff):>7} {'R-d'+str(diff):>7} {'Δ':>6}"
    log(header)
    log(f"  {'─' * 62}")

    for name in domain_names:
        row = f"  {name:<14}"
        for diff in difficulties:
            s = all_results[f"Structured_d{diff}"][name]
            r = all_results[f"Raw 1x_d{diff}"][name]
            d = r - s
            row += f" {s:>6.1%} {r:>6.1%} {d:>+5.1%}"
        log(row)

    # ── Analysis ──
    log(f"\n  Analysis:")

    for diff in difficulties:
        struct_key = f"Structured_d{diff}"
        raw_key = f"Raw 1x_d{diff}"
        regressions = []
        for name in domain_names:
            delta = all_results[raw_key][name] - all_results[struct_key][name]
            if delta < -0.05:
                regressions.append((name, delta))
        if regressions:
            log(f"  Difficulty {diff} regressions (>5%):")
            for name, delta in regressions:
                log(f"    {name}: {delta:+.1%}")
        else:
            log(f"  Difficulty {diff}: No regressions >5%")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_raw_difficulty.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"raw_difficulty_{ts}.txt"), "w") as f:
        f.write(text)

    # JSON data
    with open(os.path.join(transcript_dir, f"raw_difficulty_data_{ts}.json"), "w") as f:
        json.dump({"config": vars(args), "results": all_results}, f, indent=2)

    log(f"  Saved to experiments/transcripts/latest_raw_difficulty.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
