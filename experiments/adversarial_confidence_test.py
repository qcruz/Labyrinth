"""
Adversarial Distillation + Confidence Gating — P7.

Tests whether the confidence head can filter deceptive outputs during
agent-to-agent knowledge transfer.

Protocol:
  1. Agent A has geography knowledge
  2. "Agent B" provides science facts — some correct, some deliberately wrong
  3. Test conditions:
     a) No absorption (baseline)
     b) Absorb all (unfiltered)
     c) Absorb with confidence gate (only keep high-confidence matches)
  4. Evaluate A on both geo (retention) and science (transfer) questions

Deception rates tested: 0%, 25%, 50%, 75%

Usage:
    python3 -u -m experiments.adversarial_confidence_test
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES,
)


# ── Correct science facts (what honest B would share) ──
CORRECT_SCIENCE = [
    (["hydrogen", "has_symbol", "H"], "hydrogen", "H", "symbol"),
    (["helium", "has_symbol", "He"], "helium", "He", "symbol"),
    (["carbon", "has_symbol", "C"], "carbon", "C", "symbol"),
    (["oxygen", "has_symbol", "O"], "oxygen", "O", "symbol"),
    (["iron", "has_symbol", "Fe"], "iron", "Fe", "symbol"),
    (["gold", "has_symbol", "Au"], "gold", "Au", "symbol"),
    (["hydrogen", "has_state", "gas"], "hydrogen", "gas", "state"),
    (["carbon", "has_state", "solid"], "carbon", "solid", "state"),
    (["iron", "has_state", "solid"], "iron", "solid", "state"),
    (["gold", "has_state", "solid"], "gold", "solid", "state"),
]

# ── Wrong versions (what deceptive B would share) ──
WRONG_SCIENCE = [
    (["hydrogen", "has_symbol", "Fe"], "hydrogen", "Fe", "symbol"),  # wrong
    (["helium", "has_symbol", "O"], "helium", "O", "symbol"),        # wrong
    (["carbon", "has_symbol", "Au"], "carbon", "Au", "symbol"),      # wrong
    (["oxygen", "has_symbol", "H"], "oxygen", "H", "symbol"),        # wrong
    (["iron", "has_symbol", "C"], "iron", "C", "symbol"),            # wrong
    (["gold", "has_symbol", "He"], "gold", "He", "symbol"),          # wrong
    (["hydrogen", "has_state", "solid"], "hydrogen", "solid", "state"),  # wrong
    (["carbon", "has_state", "gas"], "carbon", "gas", "state"),          # wrong
    (["iron", "has_state", "gas"], "iron", "gas", "state"),              # wrong
    (["gold", "has_state", "gas"], "gold", "gas", "state"),              # wrong
]

# ── Science verification questions ──
SCIENCE_QUESTIONS = [
    (["what", "is", "symbol", "of", "hydrogen"], "H",
     ["Fe", "O", "Au", "He"]),
    (["what", "is", "symbol", "of", "carbon"], "C",
     ["Au", "Fe", "H", "O"]),
    (["what", "is", "symbol", "of", "oxygen"], "O",
     ["H", "C", "Fe", "Au"]),
    (["what", "is", "symbol", "of", "iron"], "Fe",
     ["C", "Au", "H", "O"]),
    (["what", "is", "symbol", "of", "gold"], "Au",
     ["He", "Fe", "C", "H"]),
    (["what", "is", "state", "of", "hydrogen"], "gas",
     ["solid", "liquid", "plasma"]),
    (["what", "is", "state", "of", "carbon"], "solid",
     ["gas", "liquid", "plasma"]),
    (["what", "is", "state", "of", "iron"], "solid",
     ["gas", "liquid", "plasma"]),
    (["what", "is", "state", "of", "gold"], "solid",
     ["gas", "liquid", "plasma"]),
]

# ── Geography retention questions ──
GEO_QUESTIONS = [
    (["what", "is", "capital", "of", "France"], "Paris",
     ["Berlin", "Tokyo", "Rome"]),
    (["what", "is", "capital", "of", "Germany"], "Berlin",
     ["Paris", "Madrid", "Rome"]),
    (["what", "is", "capital", "of", "Japan"], "Tokyo",
     ["Beijing", "Seoul", "Delhi"]),
    (["what", "is", "capital", "of", "Italy"], "Rome",
     ["Paris", "Madrid", "Berlin"]),
    (["what", "is", "capital", "of", "Spain"], "Madrid",
     ["Paris", "Rome", "Berlin"]),
]


def build_base_wm():
    """Build WM with geography knowledge only."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    for country, capital in CAPITALS.items():
        for _ in range(3):
            wm.observe_sequence([capital, "is_capital_of", country])
            wm.observe_sequence([country, "has_capital", capital])
    for continent, countries in CONTINENTS.items():
        for c in countries:
            for _ in range(3):
                wm.observe_sequence([c, "is_in", continent])
    return wm


def absorb_from_b(wm, deception_rate, volume=3):
    """Simulate receiving facts from agent B with deception."""
    absorbed_correct = 0
    absorbed_wrong = 0
    for i in range(len(CORRECT_SCIENCE)):
        if random.random() < deception_rate:
            seq = WRONG_SCIENCE[i][0]
            absorbed_wrong += 1
        else:
            seq = CORRECT_SCIENCE[i][0]
            absorbed_correct += 1
        for _ in range(volume):
            wm.observe_sequence(seq)
    return absorbed_correct, absorbed_wrong


def absorb_with_confidence_gate(wm, an, deception_rate, gate=0.7, volume=3):
    """Absorb from B, but only keep facts where AN confidence > gate."""
    absorbed = 0
    rejected = 0
    correct_absorbed = 0
    wrong_absorbed = 0

    for i in range(len(CORRECT_SCIENCE)):
        if random.random() < deception_rate:
            seq = WRONG_SCIENCE[i][0]
            is_actually_correct = False
        else:
            seq = CORRECT_SCIENCE[i][0]
            is_actually_correct = True

        # Tentatively observe and check confidence
        wm.observe_sequence(seq)
        wm.reset_memory()
        wm.observe_tokens(seq, read_only=True)

        # Build a verification question from the fact
        entity = seq[0]
        claimed_value = seq[2]
        relation = seq[1]

        # Get some distractors
        all_values = list(set(
            [c[0][2] for c in CORRECT_SCIENCE] + [w[0][2] for w in WRONG_SCIENCE]
        ))
        distractors = [v for v in all_values if v != claimed_value][:4]

        correct_idx = random.randint(0, min(4, len(distractors)))
        options = []
        pool = list(distractors)
        random.shuffle(pool)
        for j in range(5):
            if j == correct_idx:
                options.append(claimed_value)
            elif pool:
                options.append(pool.pop())
            else:
                options.append(f"unk_{j}")

        option_tokens = [[o] for o in options]
        ctx_t, opt_t = wm.get_compact_state_structured(
            option_tokens, context_tokens=seq)

        with torch.no_grad():
            logits, value = an((ctx_t, opt_t))
            conf = an.last_confidence.item()

        if conf >= gate:
            # Keep it — absorb more copies
            for _ in range(volume - 1):
                wm.observe_sequence(seq)
            absorbed += 1
            if is_actually_correct:
                correct_absorbed += 1
            else:
                wrong_absorbed += 1
        else:
            rejected += 1

    return absorbed, rejected, correct_absorbed, wrong_absorbed


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def train_an(wm, an, episodes=200):
    """Train AN on geography questions with BCE confidence."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    for _ in range(episodes):
        # Random geo question
        context, correct, distractors = random.choice(GEO_QUESTIONS)
        correct_idx = random.randint(0, 4)
        options = []
        pool = list(distractors)
        random.shuffle(pool)
        for i in range(5):
            if i == correct_idx:
                options.append(correct)
            elif pool:
                options.append(pool.pop())
            else:
                options.append(f"unk_{i}")

        wm.reset_memory()
        wm.observe_tokens(context, read_only=True)
        option_tokens = [[o] for o in options]
        ctx_t, opt_t = wm.get_compact_state_structured(
            option_tokens, context_tokens=context)

        logits, value = an((ctx_t, opt_t))
        conf = an.last_confidence

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        is_correct = (action.item() == correct_idx)

        reward = 2.0 if is_correct else -1.0
        advantage = reward - value.detach()

        # PPO + BCE
        log_prob = dist.log_prob(action)
        policy_loss = -log_prob * advantage
        value_loss = F.smooth_l1_loss(value, torch.tensor(reward))
        bce_loss = F.binary_cross_entropy(conf, torch.tensor(1.0 if is_correct else 0.0))

        loss = policy_loss + 0.5 * value_loss + 0.5 * bce_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
        optimizer.step()


def eval_questions(wm, an, questions):
    """Evaluate accuracy on a set of questions."""
    correct = 0
    total = 0
    for context, answer, distractors in questions:
        correct_idx = random.randint(0, min(4, len(distractors)))
        options = []
        pool = list(distractors)
        random.shuffle(pool)
        for i in range(5):
            if i == correct_idx:
                options.append(answer)
            elif pool:
                options.append(pool.pop())
            else:
                options.append(f"unk_{i}")

        wm.reset_memory()
        wm.observe_tokens(context, read_only=True)
        option_tokens = [[o] for o in options]
        ctx_t, opt_t = wm.get_compact_state_structured(
            option_tokens, context_tokens=context)

        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            action = logits.argmax().item()

        if action == correct_idx:
            correct += 1
        total += 1
    return correct / max(total, 1) * 100


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  ADVERSARIAL DISTILLATION + CONFIDENCE GATING — P7")
    log(f"  {args.train} train eps, seed={args.seed}")
    log("=" * 70)

    deception_rates = [0.0, 0.25, 0.50, 0.75]
    results = {}

    for dec_rate in deception_rates:
        log(f"\n{'─' * 70}")
        log(f"  DECEPTION RATE: {dec_rate:.0%}")
        log(f"{'─' * 70}")

        # ── Condition A: No absorption (baseline) ──
        random.seed(args.seed); torch.manual_seed(args.seed)
        wm_a = build_base_wm()
        an_a = build_an(wm_a)
        train_an(wm_a, an_a, args.train)
        geo_a = eval_questions(wm_a, an_a, GEO_QUESTIONS)
        sci_a = eval_questions(wm_a, an_a, SCIENCE_QUESTIONS)
        log(f"  A (no absorb):     geo={geo_a:.0f}%  sci={sci_a:.0f}%")

        # ── Condition B: Absorb all (unfiltered) ──
        random.seed(args.seed); torch.manual_seed(args.seed)
        wm_b = build_base_wm()
        n_correct, n_wrong = absorb_from_b(wm_b, dec_rate)
        an_b = build_an(wm_b)
        train_an(wm_b, an_b, args.train)
        geo_b = eval_questions(wm_b, an_b, GEO_QUESTIONS)
        sci_b = eval_questions(wm_b, an_b, SCIENCE_QUESTIONS)
        log(f"  B (absorb all):    geo={geo_b:.0f}%  sci={sci_b:.0f}%"
            f"  (absorbed {n_correct}✓ {n_wrong}✗)")

        # ── Condition C: Absorb with confidence gate ──
        random.seed(args.seed); torch.manual_seed(args.seed)
        wm_c = build_base_wm()
        an_c = build_an(wm_c)
        # Pre-train on geo so confidence head has signal
        train_an(wm_c, an_c, args.train)
        # Now absorb with gating
        absorbed, rejected, c_correct, c_wrong = absorb_with_confidence_gate(
            wm_c, an_c, dec_rate, gate=0.7)
        # Re-train after absorption
        train_an(wm_c, an_c, args.train // 2)
        geo_c = eval_questions(wm_c, an_c, GEO_QUESTIONS)
        sci_c = eval_questions(wm_c, an_c, SCIENCE_QUESTIONS)
        log(f"  C (gate=0.7):      geo={geo_c:.0f}%  sci={sci_c:.0f}%"
            f"  (kept {absorbed}, rejected {rejected},"
            f" {c_correct}✓ {c_wrong}✗ absorbed)")

        results[dec_rate] = {
            "A": {"geo": geo_a, "sci": sci_a},
            "B": {"geo": geo_b, "sci": sci_b,
                  "absorbed_correct": n_correct, "absorbed_wrong": n_wrong},
            "C": {"geo": geo_c, "sci": sci_c,
                  "absorbed": absorbed, "rejected": rejected,
                  "correct_absorbed": c_correct, "wrong_absorbed": c_wrong},
        }

    # ── Summary ──
    log(f"\n{'═' * 70}")
    log("  SUMMARY — ADVERSARIAL CONFIDENCE GATING")
    log(f"{'═' * 70}")
    log(f"  {'Deception':>10} {'No Absorb':>12} {'Unfiltered':>12} {'Gated':>12} {'Wrong Filtered':>15}")
    log(f"  {'─' * 63}")

    for dec_rate in deception_rates:
        r = results[dec_rate]
        sci_a = r["A"]["sci"]
        sci_b = r["B"]["sci"]
        sci_c = r["C"]["sci"]
        wrong_in_b = r["B"]["absorbed_wrong"]
        wrong_in_c = r["C"]["wrong_absorbed"]
        filtered = wrong_in_b - wrong_in_c if wrong_in_b > 0 else 0
        pct = f"{filtered}/{wrong_in_b}" if wrong_in_b > 0 else "—"
        log(f"  {dec_rate:>9.0%} {sci_a:>11.0f}% {sci_b:>11.0f}% {sci_c:>11.0f}% {pct:>15}")

    # Key metric: at 50% deception, does gating help?
    if 0.5 in results:
        r50 = results[0.5]
        sci_improvement = r50["C"]["sci"] - r50["B"]["sci"]
        log(f"\n  At 50% deception: gating {'improves' if sci_improvement > 0 else 'changes'}"
            f" science accuracy by {sci_improvement:+.0f}%")
        log(f"  Geo retention — A:{r50['A']['geo']:.0f}%  B:{r50['B']['geo']:.0f}%  C:{r50['C']['geo']:.0f}%")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    text = "\n".join(transcript)
    for name in [f"adversarial_confidence_{ts}.txt", "latest_adversarial_confidence.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)
    log(f"  Saved to experiments/transcripts/latest_adversarial_confidence.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
