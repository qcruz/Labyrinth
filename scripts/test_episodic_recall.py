#!/usr/bin/env python3
"""Smoke test for EpisodicRecallEnv across difficulty levels.

Runs a few episodes at each difficulty, prints question types,
WM recency signals, and random baseline accuracy.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.episodic_recall import EpisodicRecallEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def run_episodes(wm, an, env, num_eps=5, verbose=True):
    """Run episodes with random actions, track accuracy."""
    total_correct = 0
    total_questions = 0
    question_types = {"replay": 0, "ordering": 0}
    type_correct = {"replay": 0, "ordering": 0}

    for ep in range(num_eps):
        env.reset()
        wm.reset_memory()
        done = False
        ep_steps = 0

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)

            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())

            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                action = logits.argmax().item()

            # Print first episode details
            if verbose and ep == 0 and ep_steps < 15:
                opts = env.options if hasattr(env, 'options') else []
                ctx = env.context_tokens if hasattr(env, 'context_tokens') else []
                print(f"  step {ep_steps}: ctx={ctx[:8]}  opts={opts[:6]}  "
                      f"action={action}")

                # Show recency signals for options
                if opt_t is not None and opt_t.shape[-1] >= 8:
                    rec = opt_t[:, 6].tolist()  # edge recency channel
                    mh_rec = opt_t[:, 7].tolist()  # multihop recency
                    print(f"         recency={[f'{r:.3f}' for r in rec]}")
                    print(f"         mh_rec ={[f'{r:.3f}' for r in mh_rec]}")

            obs, reward, done, info = env.step(action)
            ep_steps += 1

            if info.get("question_type"):
                qtype = info["question_type"]
                question_types[qtype] = question_types.get(qtype, 0) + 1
                total_questions += 1
                if info.get("correct"):
                    total_correct += 1
                    type_correct[qtype] = type_correct.get(qtype, 0) + 1

        if verbose and ep == 0:
            print(f"  Episode done: {info.get('correct_count', 0)}/{info.get('total_count', 0)} correct")

    overall_acc = total_correct / max(total_questions, 1)
    return overall_acc, question_types, type_correct


def main():
    random.seed(42); torch.manual_seed(42)
    print("Building WM...")
    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    for d in [1, 2, 3]:
        print(f"\n{'='*50}")
        print(f"Difficulty {d}")
        print(f"{'='*50}")

        env = EpisodicRecallEnv(difficulty=d, max_rounds=10, max_steps_per_round=6)
        env.set_tools(wm, an=an)

        acc, qtypes, qcorrect = run_episodes(wm, an, env, num_eps=5, verbose=(d == 1))

        print(f"\n  Overall accuracy: {acc:.1%}")
        print(f"  Question types: {qtypes}")
        for qtype, count in qtypes.items():
            if count > 0:
                qacc = qcorrect.get(qtype, 0) / count
                print(f"    {qtype}: {qcorrect.get(qtype, 0)}/{count} = {qacc:.1%}")

    # Check WM recency discrimination
    print(f"\n{'='*50}")
    print("WM Recency Discrimination Test")
    print(f"{'='*50}")
    random.seed(99); torch.manual_seed(99)
    wm2 = build_wm()

    # Observe two sequences at different times
    seq_old = ["amber", "drift", "arch"]
    seq_new = ["jade", "hover", "coil"]
    wm2.observe_sequence(seq_old)
    # Filler
    wm2.observe_sequence(["step", "mark", "link"])
    wm2.observe_sequence(["zone", "shift", "span"])
    wm2.observe_sequence(seq_new)

    # Check node recency
    for tok in seq_old + seq_new:
        if tok in wm2.vocab:
            nid = wm2.vocab[tok]
            rec = wm2._node_recency[nid]
            freq = wm2._node_frequency[nid]
            print(f"  {tok:>10}: recency={rec:.4f}  frequency={freq:.0f}")
        else:
            print(f"  {tok:>10}: NOT IN VOCAB")

    # Check edge recency between tokens
    print("\n  Edge recency (context=[amber] → options):")
    options = [["jade"], ["drift"], ["hover"], ["arch"], ["coil"]]
    edge_rec = wm2.compute_edge_recency(["amber"], options)
    for opt, rec in zip(options, edge_rec):
        print(f"    {opt[0]:>10}: {rec:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
