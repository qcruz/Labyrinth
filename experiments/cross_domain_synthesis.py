"""
Cross-Domain Synthesis Benchmark — P4 Creativity Proxy.

Tests whether the agent combines knowledge from 2+ distinct WM domains
to answer questions that span domain boundaries.

Domain pairs tested:
  Geography x Science: "What element is named after a country?"
    → requires geo (country names) + science (element origins)
  Geography x Taxonomy: "What animal lives in [continent]?"
    → requires geo (continents) + taxonomy (animal habitats)
  Science x Taxonomy: "What element shares a name with an animal?"
    → requires science (element names) + taxonomy (animal names)

Protocol:
  1. Teach Domain A only → test cross-domain questions
  2. Teach Domain B only → test cross-domain questions
  3. Teach A + B → test cross-domain questions
  4. Teach A + B + train on cross-domain → final score

Creativity metric: cross-domain score in condition 3 (no cross-domain training)
vs condition 4 (with training). The gap shows emergent vs trained composition.

Usage:
    python3 -u -m experiments.cross_domain_synthesis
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


# ── Cross-domain question sets ──

# Geography x Taxonomy: "What kind of animal is found in [continent]?"
# Requires knowing continent → countries AND country → associated animals
GEO_TAXO_FACTS = {
    # Continent → associated animals (bridged through geography)
    "Africa": {
        "correct": "elephant",
        "taught_geo": [
            ["Kenya", "is_in", "Africa"],
            ["Egypt", "is_in", "Africa"],
            ["Africa", "has", "savanna"],
        ],
        "taught_taxo": [
            ["elephant", "lives_in", "Africa"],
            ["lion", "lives_in", "Africa"],
        ],
    },
    "Asia": {
        "correct": "tiger",
        "taught_geo": [
            ["Japan", "is_in", "Asia"],
            ["India", "is_in", "Asia"],
            ["China", "is_in", "Asia"],
        ],
        "taught_taxo": [
            ["tiger", "lives_in", "Asia"],
            ["panda", "lives_in", "Asia"],
        ],
    },
    "South_America": {
        "correct": "jaguar",
        "taught_geo": [
            ["Brazil", "is_in", "South_America"],
            ["Argentina", "is_in", "South_America"],
        ],
        "taught_taxo": [
            ["jaguar", "lives_in", "South_America"],
            ["toucan", "lives_in", "South_America"],
        ],
    },
    "Oceania": {
        "correct": "kangaroo",
        "taught_geo": [
            ["Australia", "is_in", "Oceania"],
        ],
        "taught_taxo": [
            ["kangaroo", "lives_in", "Oceania"],
            ["koala", "lives_in", "Oceania"],
        ],
    },
}

# Science x Taxonomy: element properties x animal categories
# "What state of matter is the element that shares a group with [animal]?"
SCI_TAXO_FACTS = {
    "gold_fish": {
        "context": ["gold", "is", "also", "a", "fish"],
        "correct": "solid",
        "taught_sci": [
            ["gold", "has_state", "solid"],
            ["gold", "has_symbol", "Au"],
        ],
        "taught_taxo": [
            ["goldfish", "is_a", "fish"],
            ["fish", "lives_in", "water"],
        ],
    },
    "copper_head": {
        "context": ["copper", "is", "also", "a", "snake"],
        "correct": "solid",
        "taught_sci": [
            ["copper", "has_state", "solid"],
            ["copper", "has_symbol", "Cu"],
        ],
        "taught_taxo": [
            ["copperhead", "is_a", "snake"],
            ["snake", "is_a", "reptile"],
        ],
    },
    "iron_butterfly": {
        "context": ["iron", "is", "also", "a", "band"],
        "correct": "solid",
        "taught_sci": [
            ["iron", "has_state", "solid"],
            ["iron", "has_symbol", "Fe"],
        ],
        "taught_taxo": [
            ["butterfly", "is_a", "insect"],
            ["iron", "is", "strong"],
        ],
    },
}

# Geography x Science: countries and their scientific contributions
GEO_SCI_FACTS = {
    "France_unit": {
        "context": ["what", "unit", "is", "named", "after", "France"],
        "correct": "meter",
        "taught_geo": [
            ["France", "has_capital", "Paris"],
            ["France", "is_in", "Europe"],
        ],
        "taught_sci": [
            ["meter", "was_defined_in", "France"],
            ["meter", "measures", "length"],
        ],
    },
    "Sweden_prize": {
        "context": ["what", "prize", "is", "from", "Sweden"],
        "correct": "Nobel",
        "taught_geo": [
            ["Sweden", "has_capital", "Stockholm"],
            ["Sweden", "is_in", "Europe"],
        ],
        "taught_sci": [
            ["Nobel", "prize_from", "Sweden"],
            ["Nobel", "named_after", "Alfred_Nobel"],
        ],
    },
    "Germany_physics": {
        "context": ["what", "theory", "came", "from", "Germany"],
        "correct": "relativity",
        "taught_geo": [
            ["Germany", "has_capital", "Berlin"],
            ["Germany", "is_in", "Europe"],
        ],
        "taught_sci": [
            ["relativity", "developed_in", "Germany"],
            ["Einstein", "born_in", "Germany"],
        ],
    },
}


def build_wm_with_domains(teach_geo=True, teach_taxo=True, teach_sci=True,
                           teach_cross=False, volume=3):
    """Build WM with selective domain teaching."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    geo_seqs = []
    taxo_seqs = []
    sci_seqs = []
    cross_seqs = []

    # Geo x Taxo
    for continent, data in GEO_TAXO_FACTS.items():
        geo_seqs.extend(data["taught_geo"])
        taxo_seqs.extend(data["taught_taxo"])
        if teach_cross:
            cross_seqs.append([data["correct"], "is", "iconic", "animal", "of", continent])

    # Sci x Taxo
    for key, data in SCI_TAXO_FACTS.items():
        sci_seqs.extend(data["taught_sci"])
        taxo_seqs.extend(data["taught_taxo"])

    # Geo x Sci
    for key, data in GEO_SCI_FACTS.items():
        geo_seqs.extend(data["taught_geo"])
        sci_seqs.extend(data["taught_sci"])

    # Add standard knowledge base
    for country, capital in CAPITALS.items():
        geo_seqs.append([capital, "is_capital_of", country])
    for continent, countries in CONTINENTS.items():
        for c in countries:
            geo_seqs.append([c, "is_in", continent])
    for elem, props in ELEMENTS.items():
        sci_seqs.append([elem, "has_symbol", props["symbol"]])
        sci_seqs.append([elem, "has_state", props["state"]])
    for cat, members in CATEGORIES.items():
        for m in members:
            taxo_seqs.append([m, "is_a", cat])

    # Teach selected domains
    if teach_geo:
        for seq in geo_seqs * volume:
            wm.observe_sequence(seq)
    if teach_taxo:
        for seq in taxo_seqs * volume:
            wm.observe_sequence(seq)
    if teach_sci:
        for seq in sci_seqs * volume:
            wm.observe_sequence(seq)
    if teach_cross:
        for seq in cross_seqs * volume:
            wm.observe_sequence(seq)

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5),
        num_actions=5, hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def make_cross_domain_questions():
    """Build cross-domain questions with 5 options each."""
    questions = []

    # Geo x Taxo: "What animal is iconic to [continent]?"
    all_animals = ["elephant", "tiger", "jaguar", "kangaroo",
                   "penguin", "wolf", "bear", "dolphin"]
    for continent, data in GEO_TAXO_FACTS.items():
        correct = data["correct"]
        distractors = [a for a in all_animals if a != correct]
        random.shuffle(distractors)
        context = ["what", "animal", "lives_in", continent]
        questions.append((context, correct, distractors[:4], "geo_taxo"))

    # Geo x Sci
    all_sci = ["meter", "Nobel", "relativity", "gravity", "quantum",
               "evolution", "DNA", "atom"]
    for key, data in GEO_SCI_FACTS.items():
        correct = data["correct"]
        distractors = [s for s in all_sci if s != correct]
        random.shuffle(distractors)
        context = data["context"]
        questions.append((context, correct, distractors[:4], "geo_sci"))

    # Sci x Taxo
    all_states = ["solid", "liquid", "gas", "plasma", "unknown"]
    for key, data in SCI_TAXO_FACTS.items():
        correct = data["correct"]
        distractors = [s for s in all_states if s != correct]
        random.shuffle(distractors)
        context = data["context"]
        questions.append((context, correct, distractors[:4], "sci_taxo"))

    return questions


def make_direct_questions():
    """Build single-domain control questions."""
    questions = []

    # Direct geo
    for country, capital in list(CAPITALS.items())[:6]:
        distractors = [c for c in CAPITALS.values() if c != capital]
        random.shuffle(distractors)
        context = ["what", "is", "capital", "of", country]
        questions.append((context, capital, distractors[:4], "direct_geo"))

    # Direct sci
    for elem, props in list(ELEMENTS.items())[:6]:
        correct = props["symbol"]
        distractors = [p["symbol"] for e, p in ELEMENTS.items() if e != elem]
        random.shuffle(distractors)
        context = ["what", "is", "symbol", "of", elem]
        questions.append((context, correct, distractors[:4], "direct_sci"))

    # Direct taxo
    for cat, members in list(CATEGORIES.items())[:4]:
        correct = members[0]
        distractors = []
        for c, ms in CATEGORIES.items():
            if c != cat:
                distractors.extend(ms[:1])
        random.shuffle(distractors)
        context = ["what", "is_a", cat]
        questions.append((context, correct, distractors[:4], "direct_taxo"))

    return questions


def eval_questions(wm, an, questions, use_structured=True):
    """Evaluate on a set of questions."""
    by_type = {}
    for context, correct, distractors, qtype in questions:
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
                options.append(f"unknown_{i}")

        wm.reset_memory()
        wm.observe_tokens(context, read_only=True)
        option_tokens = [[o] for o in options]

        if use_structured:
            ctx_t, opt_t = wm.get_compact_state_structured(
                option_tokens, context_tokens=context)
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = logits.argmax().item()
        else:
            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=context)
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()

        is_correct = (action == correct_idx)
        by_type.setdefault(qtype, []).append(is_correct)

    return by_type


def train_on_questions(wm, an, questions, episodes=200):
    """Train AN on a set of questions using structured format."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5

    for _ in range(episodes // batch_size):
        all_steps = []

        for _ in range(batch_size):
            # Sample a question, run one step
            context, correct, distractors, qtype = random.choice(questions)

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
                    options.append(f"unknown_{i}")

            wm.reset_memory()
            wm.observe_tokens(context, read_only=True)
            option_tokens = [[o] for o in options]

            ctx_t, opt_t = wm.get_compact_state_structured(
                option_tokens, context_tokens=context)

            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()

            reward = 2.0 if action.item() == correct_idx else -1.0

            all_steps.append((ctx_t.clone(), opt_t.clone(), action.item(),
                              dist.log_prob(action).item(), value.item(), reward))

        if not all_steps:
            continue

        # All same width (5), batch directly
        ctx_b = torch.stack([s[0] for s in all_steps])
        opt_b = torch.stack([s[1] for s in all_steps])
        act_b = torch.tensor([s[2] for s in all_steps], dtype=torch.long)
        olp_b = torch.tensor([s[3] for s in all_steps])
        val_b = torch.tensor([s[4] for s in all_steps])
        rew_b = torch.tensor([s[5] for s in all_steps])

        # Simple advantage: reward - value
        adv_b = rew_b - val_b
        ret_b = rew_b
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

        for _ in range(4):
            logits, v = an((ctx_b, opt_b))
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(act_b)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp_b)
            loss = (-torch.min(ratio * adv_b,
                              torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                    + 0.5 * F.smooth_l1_loss(v, ret_b)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  CROSS-DOMAIN SYNTHESIS BENCHMARK — P4 Creativity")
    log(f"  {args.train} train eps, seed={args.seed}")
    log("=" * 70)

    cross_qs = make_cross_domain_questions()
    direct_qs = make_direct_questions()
    log(f"  Cross-domain questions: {len(cross_qs)}")
    log(f"  Direct questions: {len(direct_qs)}")

    results = {}

    # ── Condition 1: Geo only ──
    log(f"\n{'─' * 70}")
    log("  CONDITION 1: Geography only")
    log(f"{'─' * 70}")
    wm1 = build_wm_with_domains(teach_geo=True, teach_taxo=False, teach_sci=False)
    an1 = build_an(wm1)
    train_on_questions(wm1, an1, direct_qs, args.train)
    r1 = eval_questions(wm1, an1, cross_qs + direct_qs)
    for qtype, hits in sorted(r1.items()):
        acc = sum(hits) / len(hits) * 100
        log(f"  {qtype:<15} {acc:5.1f}% ({sum(hits)}/{len(hits)})")
    results["geo_only"] = {k: sum(v)/len(v)*100 for k, v in r1.items()}

    # ── Condition 2: Taxo only ──
    log(f"\n{'─' * 70}")
    log("  CONDITION 2: Taxonomy only")
    log(f"{'─' * 70}")
    wm2 = build_wm_with_domains(teach_geo=False, teach_taxo=True, teach_sci=False)
    an2 = build_an(wm2)
    train_on_questions(wm2, an2, direct_qs, args.train)
    r2 = eval_questions(wm2, an2, cross_qs + direct_qs)
    for qtype, hits in sorted(r2.items()):
        acc = sum(hits) / len(hits) * 100
        log(f"  {qtype:<15} {acc:5.1f}% ({sum(hits)}/{len(hits)})")
    results["taxo_only"] = {k: sum(v)/len(v)*100 for k, v in r2.items()}

    # ── Condition 3: All domains, no cross training ──
    log(f"\n{'─' * 70}")
    log("  CONDITION 3: All domains, direct training only")
    log(f"{'─' * 70}")
    wm3 = build_wm_with_domains(teach_geo=True, teach_taxo=True, teach_sci=True)
    an3 = build_an(wm3)
    diag3 = wm3.get_diagnostics()
    log(f"  WM: {diag3['total_nodes']} nodes, {diag3['total_edges']} edges")
    train_on_questions(wm3, an3, direct_qs, args.train)
    r3_direct = eval_questions(wm3, an3, direct_qs)
    r3_cross = eval_questions(wm3, an3, cross_qs)
    r3 = {**r3_direct, **r3_cross}
    for qtype, hits in sorted(r3.items()):
        acc = sum(hits) / len(hits) * 100
        log(f"  {qtype:<15} {acc:5.1f}% ({sum(hits)}/{len(hits)})")
    results["all_direct"] = {k: sum(v)/len(v)*100 for k, v in r3.items()}

    # ── Condition 4: All domains + cross-domain training ──
    log(f"\n{'─' * 70}")
    log("  CONDITION 4: All domains + cross-domain training")
    log(f"{'─' * 70}")
    wm4 = build_wm_with_domains(teach_geo=True, teach_taxo=True, teach_sci=True,
                                 teach_cross=True)
    an4 = build_an(wm4)
    all_qs = direct_qs + cross_qs
    train_on_questions(wm4, an4, all_qs, args.train)
    r4_direct = eval_questions(wm4, an4, direct_qs)
    r4_cross = eval_questions(wm4, an4, cross_qs)
    r4 = {**r4_direct, **r4_cross}
    for qtype, hits in sorted(r4.items()):
        acc = sum(hits) / len(hits) * 100
        log(f"  {qtype:<15} {acc:5.1f}% ({sum(hits)}/{len(hits)})")
    results["all_cross"] = {k: sum(v)/len(v)*100 for k, v in r4.items()}

    # ── Condition 5: All domains + cross training + cross WM bridges ──
    log(f"\n{'─' * 70}")
    log("  CONDITION 5: All domains + cross WM bridges + cross training")
    log(f"{'─' * 70}")
    wm5 = build_wm_with_domains(teach_geo=True, teach_taxo=True, teach_sci=True,
                                 teach_cross=True)
    an5 = build_an(wm5)
    train_on_questions(wm5, an5, all_qs, args.train * 2)
    r5_direct = eval_questions(wm5, an5, direct_qs)
    r5_cross = eval_questions(wm5, an5, cross_qs)
    r5 = {**r5_direct, **r5_cross}
    for qtype, hits in sorted(r5.items()):
        acc = sum(hits) / len(hits) * 100
        log(f"  {qtype:<15} {acc:5.1f}% ({sum(hits)}/{len(hits)})")
    results["extended"] = {k: sum(v)/len(v)*100 for k, v in r5.items()}

    # ── Summary ──
    log(f"\n{'═' * 70}")
    log("  SUMMARY — CROSS-DOMAIN SYNTHESIS")
    log(f"{'═' * 70}")

    cross_types = ["geo_taxo", "geo_sci", "sci_taxo"]
    direct_types = ["direct_geo", "direct_sci", "direct_taxo"]

    def avg_score(result_dict, types):
        vals = [result_dict.get(t, 0) for t in types if t in result_dict]
        return sum(vals) / max(len(vals), 1)

    log(f"  {'Condition':<30} {'Direct':>8} {'Cross':>8} {'Δ':>8}")
    log(f"  {'─' * 56}")
    for label, key in [("Geo only", "geo_only"), ("Taxo only", "taxo_only"),
                        ("All domains (direct train)", "all_direct"),
                        ("All domains (cross train)", "all_cross"),
                        ("Extended (2x train)", "extended")]:
        d = avg_score(results[key], direct_types)
        c = avg_score(results[key], cross_types)
        log(f"  {label:<30} {d:>7.1f}% {c:>7.1f}% {c-20:>+7.1f}%")

    # Key metrics
    emergent = avg_score(results["all_direct"], cross_types)
    trained = avg_score(results["all_cross"], cross_types)
    extended = avg_score(results["extended"], cross_types)

    log(f"\n  Emergent cross-domain (no cross training): {emergent:.1f}%")
    log(f"  Trained cross-domain: {trained:.1f}%")
    log(f"  Extended cross-domain: {extended:.1f}%")
    log(f"  Random baseline: 20.0%")
    log(f"  Emergent creativity delta: {emergent - 20:+.1f}%")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    text = "\n".join(transcript)
    for name in [f"cross_domain_{ts}.txt", "latest_cross_domain.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)
    log(f"  Saved to experiments/transcripts/latest_cross_domain.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
