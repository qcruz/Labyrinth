"""
Creativity Benchmark — P4 Compositional Novelty.

Tests whether the agent can compose independently taught facts into novel
valid inferences. Creativity = novelty x validity.

Test design:
  1. Teach CHAIN A facts: "Paris is_capital_of France", "Tokyo is_capital_of Japan", etc.
  2. Teach CHAIN B facts: "France is_in Europe", "Japan is_in Asia", etc.
  3. NEVER teach the transitive link: "Paris is_in_continent Europe"
  4. Test: "Paris is_in_continent ?" with options [Europe, Asia, Africa, ...]
     The agent must compose A->B to answer correctly.

Also tests:
  - Direct recall (control): facts that WERE directly taught
  - Generative diversity: same prompt N times, measure response variance
  - Cross-domain synthesis: prompts requiring knowledge from 2 domains

Usage:
    python3 -m experiments.creativity_benchmark
    python3 -m experiments.creativity_benchmark --train 500 --eval 30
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
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES,
)


# ── Transitive chain definitions ──
# Each chain: (hop1_relation, hop2_relation, test_relation)
# hop1: entity -> intermediate (taught)
# hop2: intermediate -> target (taught)
# test: entity -> target (NOT taught, must be composed)

def build_transitive_chains():
    """Build transitive fact chains from existing knowledge base.

    Returns:
        taught_seqs: sequences to teach (hop1 + hop2 only)
        test_questions: (context_tokens, correct_answer, distractor_pool)
        direct_questions: control questions testing directly taught facts
    """
    taught_seqs = []
    test_questions = []
    direct_questions = []

    # Chain 1: capital -> country -> continent
    # Taught: "Paris is_capital_of France", "France is_in Europe"
    # Test: "Paris capital_continent ?" -> Europe
    continent_of = {}
    for continent, countries in CONTINENTS.items():
        for country in countries:
            continent_of[country] = continent

    all_continents = list(CONTINENTS.keys())

    for country, capital in CAPITALS.items():
        # Hop 1: capital -> country (taught)
        taught_seqs.append([capital, "is_capital_of", country])
        taught_seqs.append([country, "has_capital", capital])

        # Hop 2: country -> continent (taught)
        if country in continent_of:
            continent = continent_of[country]
            taught_seqs.append([country, "is_in", continent])
            taught_seqs.append([continent, "contains", country])

            # Transitive test: capital -> continent (NOT taught)
            test_questions.append((
                [capital, "capital_continent"],
                continent,
                [c for c in all_continents if c != continent],
            ))

        # Direct control: capital -> country (taught, should be easy)
        all_countries = list(CAPITALS.keys())
        direct_questions.append((
            [capital, "is_capital_of"],
            country,
            [c for c in all_countries if c != country],
        ))

    # Chain 2: element -> state -> (group of elements in that state)
    # Taught: "oxygen has_symbol O", "oxygen is_state gas"
    # Test: "O symbol_state ?" -> gas
    all_states = list(set(p["state"] for p in ELEMENTS.values()))

    for element, props in ELEMENTS.items():
        # Hop 1: element -> symbol (taught)
        taught_seqs.append([element, "has_symbol", props["symbol"]])
        taught_seqs.append([props["symbol"], "is_symbol_of", element])

        # Hop 2: element -> state (taught)
        taught_seqs.append([element, "is_state", props["state"]])

        # Transitive test: symbol -> state (NOT taught)
        test_questions.append((
            [props["symbol"], "symbol_state"],
            props["state"],
            [s for s in all_states if s != props["state"]],
        ))

        # Direct control: element -> symbol (taught)
        all_symbols = [p["symbol"] for p in ELEMENTS.values()]
        direct_questions.append((
            [element, "has_symbol"],
            props["symbol"],
            [s for s in all_symbols if s != props["symbol"]],
        ))

    # Chain 3: member -> category -> super-category
    # Taught: "cat is_a mammal", "mammal is_a animal"
    # Test: "cat member_super ?" -> animal
    super_categories = {
        "mammal": "animal", "bird": "animal", "fish": "animal",
        "reptile": "animal", "insect": "animal",
        "fruit": "plant_food", "vegetable": "plant_food",
    }
    all_supers = list(set(super_categories.values()))

    for category, members in CATEGORIES.items():
        if category not in super_categories:
            continue
        super_cat = super_categories[category]

        # Hop 1: member -> category (taught)
        for member in members:
            taught_seqs.append([member, "is_a", category])
            taught_seqs.append([category, "includes", member])

        # Hop 2: category -> super-category (taught)
        taught_seqs.append([category, "is_a", super_cat])

        # Transitive test: member -> super-category (NOT taught)
        for member in members:
            test_questions.append((
                [member, "member_super"],
                super_cat,
                [s for s in all_supers if s != super_cat],
            ))

        # Direct control: member -> category (taught)
        all_categories = list(CATEGORIES.keys())
        for member in members:
            direct_questions.append((
                [member, "is_a"],
                category,
                [c for c in all_categories if c != category],
            ))

    return taught_seqs, test_questions, direct_questions


def make_wm(taught_seqs, repetitions=3):
    """Create and pre-teach a WM with only the chain facts."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    all_seqs = []
    for _ in range(repetitions):
        batch = list(taught_seqs)
        random.shuffle(batch)
        all_seqs.extend(batch)
    wm.pre_teach(all_seqs, verbose=False)
    return wm


def make_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


# ── Evaluation ──

def eval_questions(wm, an, questions, num_trials=1):
    """Evaluate AN on a set of questions.

    Returns (accuracy, per-question results).
    Each question is presented num_trials times for diversity measurement.
    """
    correct = 0
    total = 0
    per_question = []

    for context_tokens, correct_answer, distractors in questions:
        question_choices = []

        for _ in range(num_trials):
            # Build 5 options: 1 correct + 4 distractors
            correct_idx = random.randint(0, 4)
            pool = list(distractors)
            random.shuffle(pool)
            options = []
            for i in range(5):
                if i == correct_idx:
                    options.append(correct_answer)
                elif pool:
                    options.append(pool.pop())
                else:
                    options.append(f"unknown_{i}")

            option_tokens = [[opt] for opt in options]

            wm.reset_memory()
            tokens = context_tokens + ["?"]
            wm.observe_tokens(tokens, read_only=True)

            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=context_tokens)

            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()

            chosen = options[action]
            is_correct = (action == correct_idx)
            correct += int(is_correct)
            total += 1
            question_choices.append(chosen)

        per_question.append({
            "context": context_tokens,
            "correct": correct_answer,
            "choices": question_choices,
        })

    accuracy = correct / max(total, 1)
    return accuracy, per_question


def measure_diversity(per_question):
    """Measure generative diversity across repeated trials.

    Returns average unique_choices / total_trials per question.
    """
    if not per_question:
        return 0.0
    diversities = []
    for q in per_question:
        choices = q["choices"]
        if len(choices) <= 1:
            continue
        unique = len(set(choices))
        diversities.append(unique / len(choices))
    return sum(diversities) / max(len(diversities), 1)


# ── Training ──

def ppo_train(wm, an, questions, episodes, env_type="direct"):
    """Train AN on question-answering via PPO.

    env_type: "direct" trains on directly taught facts,
              "mixed" trains on both direct and transitive.
    """
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size
    rounds_per_ep = 50

    for update_i in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            states, actions, lps, vals, rews = [], [], [], [], []

            for _ in range(rounds_per_ep):
                context_tokens, correct_answer, distractors = random.choice(questions)

                correct_idx = random.randint(0, 4)
                pool = list(distractors)
                random.shuffle(pool)
                options = []
                for i in range(5):
                    if i == correct_idx:
                        options.append(correct_answer)
                    elif pool:
                        options.append(pool.pop())
                    else:
                        options.append(f"unknown_{i}")

                option_tokens = [[opt] for opt in options]
                wm.reset_memory()
                tokens = context_tokens + ["?"]
                wm.observe_tokens(tokens, read_only=True)

                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context_tokens)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())

                is_correct = (action.item() == correct_idx)
                reward = 2.0 if is_correct else -1.0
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
            logits, vals = an(st)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(at)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


# ── Main ──

def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 65)
    print("  CREATIVITY BENCHMARK — COMPOSITIONAL NOVELTY (P4)")
    print("=" * 65)

    # Build chains
    taught_seqs, test_questions, direct_questions = build_transitive_chains()
    print(f"\n  Taught sequences:     {len(taught_seqs)}")
    print(f"  Transitive questions: {len(test_questions)}")
    print(f"  Direct questions:     {len(direct_questions)}")

    # Create WM with only the taught facts (no transitive links)
    wm = make_wm(taught_seqs, repetitions=args.reps)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Verify transitive relations were NOT taught
    # The test relations (capital_continent, symbol_state, member_super)
    # should NOT appear in the WM's sequence index
    test_relations = {"capital_continent", "symbol_state", "member_super"}
    leaked = [r for r in test_relations if r in wm.vocab]
    if leaked:
        print(f"\n  WARNING: test relations found in vocab: {leaked}")
        print(f"  This means transitive links may have been accidentally taught.")
    else:
        print(f"  Verified: test relations not in WM (no data leakage)")

    # ── Phase 1: Untrained baseline ──
    print(f"\n{'─' * 65}")
    print("  PHASE 1: UNTRAINED BASELINE")
    print(f"{'─' * 65}")

    an = make_an(wm)

    direct_acc, _ = eval_questions(wm, an, direct_questions)
    trans_acc, _ = eval_questions(wm, an, test_questions)
    print(f"  Direct recall (untrained):     {direct_acc:.1%}")
    print(f"  Transitive (untrained):        {trans_acc:.1%}")
    print(f"  Random baseline:               20.0%")

    # ── Phase 2: Train on DIRECT facts only ──
    print(f"\n{'─' * 65}")
    print(f"  PHASE 2: TRAIN ON DIRECT FACTS ({args.train} eps)")
    print(f"{'─' * 65}")

    ppo_train(wm, an, direct_questions, args.train)

    direct_acc_trained, _ = eval_questions(wm, an, direct_questions)
    trans_acc_trained, trans_results = eval_questions(
        wm, an, test_questions, num_trials=args.diversity_trials)
    print(f"  Direct recall (trained):       {direct_acc_trained:.1%}")
    print(f"  Transitive (trained):          {trans_acc_trained:.1%}")
    print(f"  Creativity delta:              {trans_acc_trained - 0.2:+.1%} vs random")

    # ── Phase 3: Generative diversity ──
    if args.diversity_trials > 1:
        print(f"\n{'─' * 65}")
        print(f"  PHASE 3: GENERATIVE DIVERSITY ({args.diversity_trials} trials/question)")
        print(f"{'─' * 65}")

        diversity = measure_diversity(trans_results)
        print(f"  Avg diversity (transitive):    {diversity:.3f}")
        print(f"    1.0 = different answer every time (high diversity)")
        print(f"    {1/args.diversity_trials:.3f} = same answer every time (rote)")

    # ── Phase 4: Per-chain breakdown ──
    print(f"\n{'─' * 65}")
    print("  PER-CHAIN BREAKDOWN")
    print(f"{'─' * 65}")

    chain_labels = {
        "capital_continent": "Capital -> Continent",
        "symbol_state": "Symbol -> State",
        "member_super": "Member -> Super-category",
    }

    for relation, label in chain_labels.items():
        chain_qs = [q for q in test_questions if q[0][1] == relation]
        if not chain_qs:
            continue
        acc, results = eval_questions(wm, an, chain_qs)
        print(f"  {label:<28} {acc:>6.1%}  ({len(chain_qs)} questions)")

        # Show a few examples
        for r in results[:3]:
            ctx = " ".join(r["context"])
            chosen = r["choices"][0] if r["choices"] else "?"
            mark = "ok" if chosen == r["correct"] else "WRONG"
            print(f"    {ctx} ? -> {chosen} (expected {r['correct']}) [{mark}]")

    # ── Phase 5: Train with mixed questions (direct + transitive) ──
    print(f"\n{'─' * 65}")
    print(f"  PHASE 5: MIXED TRAINING (direct + transitive, {args.train} eps)")
    print(f"{'─' * 65}")

    # Fresh AN, trained on both direct AND transitive questions
    an_mixed = make_an(wm)
    mixed_questions = direct_questions + test_questions
    ppo_train(wm, an_mixed, mixed_questions, args.train)

    direct_acc_mixed, _ = eval_questions(wm, an_mixed, direct_questions)
    trans_acc_mixed, trans_results_mixed = eval_questions(
        wm, an_mixed, test_questions, num_trials=args.diversity_trials)
    print(f"  Direct recall (mixed):         {direct_acc_mixed:.1%}")
    print(f"  Transitive (mixed):            {trans_acc_mixed:.1%}")
    print(f"  Creativity delta:              {trans_acc_mixed - 0.2:+.1%} vs random")

    # ── Phase 6: Zero-shot transfer — train direct only, longer ──
    print(f"\n{'─' * 65}")
    print(f"  PHASE 6: EXTENDED DIRECT-ONLY ({args.train * 2} eps)")
    print(f"{'─' * 65}")

    an_long = make_an(wm)
    ppo_train(wm, an_long, direct_questions, args.train * 2)

    direct_acc_long, _ = eval_questions(wm, an_long, direct_questions)
    trans_acc_long, _ = eval_questions(wm, an_long, test_questions)
    print(f"  Direct recall (extended):      {direct_acc_long:.1%}")
    print(f"  Transitive (extended):         {trans_acc_long:.1%}")
    print(f"  Does more training help?       {'YES' if trans_acc_long > trans_acc_trained + 0.03 else 'NO'}")

    # ── Summary ──
    print(f"\n{'=' * 65}")
    print("  CREATIVITY SUMMARY")
    print(f"{'=' * 65}")
    print(f"  {'Condition':<32} {'Direct':>8} {'Trans':>8} {'Creative':>8}")
    print(f"  {'─' * 58}")
    print(f"  {'Untrained':<32} {direct_acc:>7.1%} {trans_acc:>7.1%} {'':>8}")
    print(f"  {'Direct-only (' + str(args.train) + ' eps)':<32} {direct_acc_trained:>7.1%} {trans_acc_trained:>7.1%} {trans_acc_trained - 0.2:>+7.1%}")
    print(f"  {'Mixed (direct+trans)':<32} {direct_acc_mixed:>7.1%} {trans_acc_mixed:>7.1%} {trans_acc_mixed - 0.2:>+7.1%}")
    print(f"  {'Extended direct (' + str(args.train*2) + ' eps)':<32} {direct_acc_long:>7.1%} {trans_acc_long:>7.1%} {trans_acc_long - 0.2:>+7.1%}")
    if args.diversity_trials > 1:
        diversity_mixed = measure_diversity(trans_results_mixed)
        print(f"\n  {'Generative diversity (direct)':<32} {diversity:>7.3f}")
        print(f"  {'Generative diversity (mixed)':<32} {diversity_mixed:>7.3f}")

    # Best transitive score across conditions
    best_trans = max(trans_acc_trained, trans_acc_mixed, trans_acc_long)
    best_label = ("direct-only" if best_trans == trans_acc_trained
                  else "mixed" if best_trans == trans_acc_mixed
                  else "extended")

    print(f"\n  Best transitive: {best_trans:.1%} ({best_label})")
    print(f"\n  Interpretation:")
    if best_trans > 0.6:
        print(f"    Strong compositional creativity — agent composes novel inferences")
    elif best_trans > 0.35:
        print(f"    Moderate creativity — some transitive chains discovered")
    elif best_trans > 0.2:
        print(f"    Weak creativity — barely above random, composition not reliable")
    else:
        print(f"    No creativity yet — transitive composition not emerging")

    print(f"\n{'=' * 65}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes on direct facts")
    parser.add_argument("--eval", type=int, default=30,
                        help="Evaluation episodes")
    parser.add_argument("--reps", type=int, default=3,
                        help="Teaching repetitions for WM")
    parser.add_argument("--diversity-trials", type=int, default=5,
                        help="Repeated trials per question for diversity measurement")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
