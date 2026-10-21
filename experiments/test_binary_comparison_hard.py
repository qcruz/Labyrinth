"""
Binary Comparison — HARD tasks where direct lookup fails.

Difficulty levels:
  d1: Standard (direct lookup works) — baseline ceiling check
  d2: Compound math (e.g. "3+3+3=?" — WM has "3+3=6" and "6+3=9" but not "3+3+3=9")
  d3: Transitive facts (e.g. "France is_in ?" — WM has "France has_capital Paris"
      and "Paris is_in Europe" but not "France is_in Europe")
  d4: Reverse/commutative (e.g. "?+3=9" — WM has "6+3=9" but question format differs)

These tasks require multi-hop reasoning or format adaptation that simple
direct lookup can't solve. Comparison signals should help.

~5-8 min runtime.
"""

import os
import random
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.tools.text_corpus import load_corpus


def log(msg):
    print(msg, flush=True)


# ── Reuse comparison functions from test_binary_comparison ──

def compare_tokens(wm, tokens_a, tokens_b):
    ids_a = [wm.vocab[t] for t in tokens_a if t in wm.vocab]
    ids_b = [wm.vocab[t] for t in tokens_b if t in wm.vocab]
    if not ids_a or not ids_b:
        return [0.0] * 6

    seqs_a = set()
    for tid in ids_a:
        seqs_a |= wm._token_sequences.get(tid, set())
    seqs_b = set()
    for tid in ids_b:
        seqs_b |= wm._token_sequences.get(tid, set())
    shared_frac = len(seqs_a & seqs_b) / max(len(seqs_a | seqs_b), 1)

    nb_a = set()
    for tid in ids_a:
        nb_a |= wm._neighbors.get(tid, set())
    nb_b = set()
    for tid in ids_b:
        nb_b |= wm._neighbors.get(tid, set())
    nb_overlap = len(nb_a & nb_b) / max(len(nb_a | nb_b), 1)

    max_edge = 0.0
    for a_id in ids_a:
        for b_id in ids_b:
            e1 = wm._edges.get((a_id, b_id))
            e2 = wm._edges.get((b_id, a_id))
            w = max((e1["weight"] if e1 else 0.0), (e2["weight"] if e2 else 0.0))
            max_edge = max(max_edge, w)
    # Normalize edge weight to [0,1] range
    max_edge = min(max_edge / 300.0, 1.0)

    pos_match = 0.0
    if seqs_a:
        target_pos = len(tokens_a)
        for b_id in ids_b:
            pos_seqs = wm._token_pos_sequences.get((b_id, target_pos), set())
            hits = len(pos_seqs & seqs_a)
            pos_match = max(pos_match, hits / len(seqs_a))

    cooc = wm.compute_sequence_cooccurrence(tokens_a, [[t] for t in tokens_b])
    cooc_score = max(cooc) if cooc else 0.0

    pivots = wm.find_pivot_candidates(tokens_a, k=5)
    pivot_reach = 0.0
    for p_token, p_conf in pivots:
        if p_token in tokens_b:
            pivot_reach = max(pivot_reach, p_conf)

    return [shared_frac, nb_overlap, max_edge, pos_match, cooc_score, pivot_reach]


def get_reference_channels(wm, reference_tokens, option_tokens):
    if not reference_tokens:
        return torch.zeros(len(option_tokens), 3)

    rich = wm.query_token_relevance_rich(
        [o[0] if o else "" for o in option_tokens],
        context_tokens=reference_tokens)
    ref_blended = torch.tensor(rich["blended"], dtype=torch.float32)
    ref_match = torch.tensor(rich["match_count"], dtype=torch.float32)

    ref_cooc = wm.compute_sequence_cooccurrence(reference_tokens, option_tokens)
    ref_cooc_t = torch.tensor(ref_cooc, dtype=torch.float32)

    if ref_blended.max() > 0:
        ref_blended = ref_blended / (ref_blended.max() + 1e-8)
    if ref_match.max() > 0:
        ref_match = ref_match / (ref_match.max() + 1e-8)

    return torch.stack([ref_blended, ref_match, ref_cooc_t], dim=-1)


# ── Hard task environments ──

class HardEquivalenceEnv:
    """Harder equivalence tasks that require multi-hop reasoning."""

    def __init__(self, wm, difficulty=1):
        self.wm = wm
        self.difficulty = difficulty
        self.context = []
        self.options = []
        self.correct_idx = 0

    def reset(self):
        self.wm.reset_memory()
        d = self.difficulty

        if d == 1:
            # Standard: direct lookup
            a = random.randint(0, 10)
            b = random.randint(0, 10)
            answer = a + b
            self.context = [str(a), "+", str(b), "=", "?"]
            self._make_options(answer)

        elif d == 2:
            # Compound math: "a+b+c=?" where WM has a+b=x and x+c=y
            a = random.randint(1, 5)
            b = random.randint(1, 5)
            c = random.randint(1, 5)
            answer = a + b + c
            self.context = [str(a), "+", str(b), "+", str(c), "=", "?"]
            self._make_options(answer)

        elif d == 3:
            # Transitive facts: "X is_in ?" where WM has "X has_capital Y"
            # and "Y is_in Z" but not "X is_in Z"
            chains = [
                (["France", "has_capital", "Paris"], ["Paris", "is_in", "Europe"], "Europe"),
                (["Japan", "has_capital", "Tokyo"], ["Tokyo", "is_in", "Asia"], "Asia"),
                (["Brazil", "has_capital", "Brasilia"], ["Brasilia", "is_in", "South_America"], "South_America"),
                (["Egypt", "has_capital", "Cairo"], ["Cairo", "is_in", "Africa"], "Africa"),
                (["Australia", "has_capital", "Canberra"], ["Canberra", "is_in", "Oceania"], "Oceania"),
            ]
            chain = random.choice(chains)
            entity = chain[0][0]
            answer_token = chain[2]
            all_answers = [c[2] for c in chains]
            self.context = [entity, "is_in", "?"]
            self.correct_idx = random.randint(0, 4)
            self.options = []
            used = {answer_token}
            for i in range(5):
                if i == self.correct_idx:
                    self.options.append([answer_token])
                else:
                    candidates = [a for a in all_answers if a not in used]
                    if candidates:
                        pick = random.choice(candidates)
                        used.add(pick)
                        self.options.append([pick])
                    else:
                        self.options.append(["unknown"])

        elif d == 4:
            # Reverse/commutative: "? + b = answer" (WM has "a + b = answer")
            a = random.randint(0, 10)
            b = random.randint(0, 10)
            answer = a + b
            self.context = ["?", "+", str(b), "=", str(answer)]
            self._make_options(a)

        # Feed context to WM
        self.wm.observe_tokens(self.context, read_only=True)

    def _make_options(self, answer):
        self.correct_idx = random.randint(0, 4)
        self.options = []
        used = {answer}
        for i in range(5):
            if i == self.correct_idx:
                self.options.append([str(answer)])
            else:
                w = answer
                for _ in range(50):
                    w = answer + random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                    if w not in used:
                        break
                used.add(w)
                self.options.append([str(w)])

    def get_state(self):
        return self.wm.get_compact_state_structured(
            self.options, context_tokens=self.context)


# ── WM building with transitive teaching data ──

def build_wm(scale, corpus_seqs=None):
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))

    # Add transitive chain data for d3 tasks
    transitive_data = [
        ["France", "has_capital", "Paris"],
        ["Paris", "is_in", "Europe"],
        ["Japan", "has_capital", "Tokyo"],
        ["Tokyo", "is_in", "Asia"],
        ["Brazil", "has_capital", "Brasilia"],
        ["Brasilia", "is_in", "South_America"],
        ["Egypt", "has_capital", "Cairo"],
        ["Cairo", "is_in", "Africa"],
        ["Australia", "has_capital", "Canberra"],
        ["Canberra", "is_in", "Oceania"],
    ]
    data.extend(transitive_data * 10)  # repeat for stronger edges

    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    wm.register_control_tokens(["retrieve", "optionState", "generate",
                                 "review", "submit", "absorb", "skip", "compare"])

    if scale != "small" and corpus_seqs:
        n = 200 if scale == "large" else 800
        for seq in corpus_seqs[:n]:
            wm.observe_sequence(seq[:30])
    return wm


def build_an(num_signals, context_size):
    return TransformerActionNetwork(
        input_size=0, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=context_size,
        num_signals=num_signals,
        component_splits=None)


# ── Training/eval loop ──

def collect_and_train(condition, wm, an, optimizer, difficulties, eps_per_diff=5):
    all_steps = []
    for d in difficulties:
        env = HardEquivalenceEnv(wm, difficulty=d)
        for _ in range(eps_per_diff):
            env.reset()
            ctx_t, opt_t = env.get_state()

            if condition == "option_a":
                compare_vecs = []
                for opt in env.options:
                    cv = compare_tokens(wm, env.context, opt)
                    compare_vecs.append(cv)
                compare_t = torch.tensor(compare_vecs, dtype=torch.float32)
                opt_t = torch.cat([opt_t, compare_t], dim=-1)

            elif condition == "option_c":
                # Reference = content tokens from context (excluding ?, =)
                ref_tokens = [t for t in env.context
                             if t not in ("?", "=", "+", "-", "*") and t in wm.vocab][:3]
                ref_channels = get_reference_channels(wm, ref_tokens, env.options)
                opt_t = torch.cat([opt_t, ref_channels], dim=-1)

            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()

            correct = (action.item() == env.correct_idx)
            reward = 2.0 if correct else -1.0

            all_steps.append((
                ctx_t.clone(), opt_t.clone(), action.item(),
                dist.log_prob(action).item(), reward, value.item(),
                1.0 if correct else 0.0
            ))

    # PPO update
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)
    all_rewards = torch.tensor([s[4] for s in all_steps])
    rew_mean, rew_std = all_rewards.mean(), all_rewards.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_n = 0
        for width, steps in by_width.items():
            ctx_b = torch.stack([s[0] for s in steps])
            opt_b = torch.stack([s[1] for s in steps])
            act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_b = torch.tensor([s[3] for s in steps])
            adv_b = (torch.tensor([s[4] for s in steps]) - rew_mean) / rew_std
            ret_b = torch.tensor([s[4] for s in steps])
            corr_b = torch.tensor([s[6] for s in steps])
            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            d = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = d.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)
            ppo = (-torch.min(ratio * adv_b,
                              torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                   + 0.5 * F.smooth_l1_loss(v, ret_b)
                   - 0.05 * d.entropy().mean())
            bce = F.binary_cross_entropy(conf, corr_b)
            batch_loss = ppo + 0.5 * bce
            total_loss = total_loss + batch_loss * len(steps)
            total_n += len(steps)
        if total_n > 0:
            avg_loss = total_loss / total_n
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def evaluate(condition, wm, an, difficulty, eval_eps=30):
    correct = 0
    env = HardEquivalenceEnv(wm, difficulty=difficulty)
    for _ in range(eval_eps):
        env.reset()
        ctx_t, opt_t = env.get_state()

        if condition == "option_a":
            compare_vecs = []
            for opt in env.options:
                cv = compare_tokens(wm, env.context, opt)
                compare_vecs.append(cv)
            compare_t = torch.tensor(compare_vecs, dtype=torch.float32)
            opt_t = torch.cat([opt_t, compare_t], dim=-1)
        elif condition == "option_c":
            ref_tokens = [t for t in env.context
                         if t not in ("?", "=", "+", "-", "*") and t in wm.vocab][:3]
            ref_channels = get_reference_channels(wm, ref_tokens, env.options)
            opt_t = torch.cat([opt_t, ref_channels], dim=-1)

        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            action = F.softmax(logits, dim=-1).argmax().item()
        if action == env.correct_idx:
            correct += 1
    return correct / eval_eps


def main():
    log("=" * 70)
    log("  BINARY COMPARISON — HARD TASKS")
    log("  d1=direct  d2=compound  d3=transitive  d4=reverse")
    log("  Baseline vs Option A (compare) vs Option C (reference)")
    log("=" * 70)

    random.seed(42); torch.manual_seed(42)

    log("\nLoading corpus...")
    corpus = load_corpus()
    corpus_seqs = [s for s in corpus.get("sequences", []) if len(s) >= 10]
    random.shuffle(corpus_seqs)

    log("Building WMs...")
    wm_small = build_wm("small")
    wm_large = build_wm("large", corpus_seqs)
    diag_s = wm_small.get_diagnostics()
    diag_l = wm_large.get_diagnostics()
    log(f"  small: {diag_s['total_nodes']} nodes")
    log(f"  large: {diag_l['total_nodes']} nodes")

    # Signal quality check on hard tasks
    log("\n── Signal check: compound math 3+3+3=? at small WM ──")
    ctx = ["3", "+", "3", "+", "3", "=", "?"]
    opts = [["9"], ["6"], ["12"], ["8"], ["10"]]
    for i, opt in enumerate(opts):
        cv = compare_tokens(wm_small, ctx, opt)
        tag = " << correct" if opt[0] == "9" else ""
        log(f"  A: compare vs {opt[0]:>3}: shared={cv[0]:.3f} nb={cv[1]:.3f} "
            f"edge={cv[2]:.3f} pos={cv[3]:.3f} cooc={cv[4]:.3f} pivot={cv[5]:.3f}{tag}")

    log(f"  C: reference=['3','+','3']:")
    ref_ch = get_reference_channels(wm_small, ["3", "+", "3"], opts)
    for i, opt in enumerate(opts):
        tag = " << correct" if opt[0] == "9" else ""
        log(f"    {opt[0]:>3}: ref_blend={ref_ch[i,0]:.3f} ref_match={ref_ch[i,1]:.3f} "
            f"ref_cooc={ref_ch[i,2]:.3f}{tag}")

    log("\n── Signal check: transitive 'France is_in ?' at small WM ──")
    ctx2 = ["France", "is_in", "?"]
    opts2 = [["Europe"], ["Asia"], ["Africa"], ["Oceania"], ["South_America"]]
    for i, opt in enumerate(opts2):
        cv = compare_tokens(wm_small, ctx2, opt)
        tag = " << correct" if opt[0] == "Europe" else ""
        log(f"  A: compare vs {opt[0]:>14}: shared={cv[0]:.3f} nb={cv[1]:.3f} "
            f"edge={cv[2]:.3f} pos={cv[3]:.3f} cooc={cv[4]:.3f} pivot={cv[5]:.3f}{tag}")

    log(f"  C: reference=['France']:")
    ref_ch2 = get_reference_channels(wm_small, ["France"], opts2)
    for i, opt in enumerate(opts2):
        tag = " << correct" if opt[0] == "Europe" else ""
        log(f"    {opt[0]:>14}: ref_blend={ref_ch2[i,0]:.3f} ref_match={ref_ch2[i,1]:.3f} "
            f"ref_cooc={ref_ch2[i,2]:.3f}{tag}")

    log("\n── Signal check: reverse '?+3=9' at small WM ──")
    ctx3 = ["?", "+", "3", "=", "9"]
    opts3 = [["6"], ["5"], ["7"], ["4"], ["8"]]
    for i, opt in enumerate(opts3):
        cv = compare_tokens(wm_small, ctx3, opt)
        tag = " << correct" if opt[0] == "6" else ""
        log(f"  A: compare vs {opt[0]:>3}: shared={cv[0]:.3f} nb={cv[1]:.3f} "
            f"edge={cv[2]:.3f} pos={cv[3]:.3f} cooc={cv[4]:.3f} pivot={cv[5]:.3f}{tag}")

    log(f"  C: reference=['3','9']:")
    ref_ch3 = get_reference_channels(wm_small, ["3", "9"], opts3)
    for i, opt in enumerate(opts3):
        tag = " << correct" if opt[0] == "6" else ""
        log(f"    {opt[0]:>3}: ref_blend={ref_ch3[i,0]:.3f} ref_match={ref_ch3[i,1]:.3f} "
            f"ref_cooc={ref_ch3[i,2]:.3f}{tag}")

    # Train and eval all conditions
    difficulties = [1, 2, 3, 4]
    diff_names = {1: "d1_direct", 2: "d2_compound", 3: "d3_transitive", 4: "d4_reverse"}
    conditions = ["baseline", "option_a", "option_c"]
    all_results = {}

    for cond in conditions:
        log(f"\n── Training: {cond.upper()} ──")
        random.seed(42); torch.manual_seed(42)
        t0 = time.time()

        num_signals = wm_small.compact_num_signals()
        if cond == "option_a":
            num_signals += 6
        elif cond == "option_c":
            num_signals += 3

        ctx_size = wm_small.compact_context_size()
        an = build_an(num_signals, ctx_size)
        optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

        # Train 30 rounds, interleaved scales and difficulties
        for round_i in range(30):
            for wm in [wm_small, wm_large]:
                collect_and_train(cond, wm, an, optimizer, difficulties, eps_per_diff=3)
            if (round_i + 1) % 10 == 0:
                log(f"  Round {round_i+1}/30 ({time.time()-t0:.0f}s)")

        # Eval
        results = {}
        for scale, wm in [("small", wm_small), ("large", wm_large)]:
            for d in difficulties:
                acc = evaluate(cond, wm, an, d, eval_eps=30)
                key = f"{scale}_{diff_names[d]}"
                results[key] = acc
        all_results[cond] = results
        log(f"  Time: {time.time()-t0:.1f}s")

    # Summary
    log(f"\n{'=' * 70}")
    log("  SUMMARY")
    log(f"{'=' * 70}")
    log(f"  {'':>25} {'Baseline':>10} {'Option A':>10} {'Option C':>10}  Best")
    for key in sorted(all_results["baseline"].keys()):
        b = all_results["baseline"][key]
        a = all_results["option_a"][key]
        c = all_results["option_c"][key]
        best = max(b, a, c)
        winner = ""
        if a == best and a > b + 0.05:
            winner = "A"
        if c == best and c > b + 0.05:
            winner = "C" if not winner else "A+C"
        log(f"  {key:>25} {b:>9.0%} {a:>9.0%} {c:>9.0%}  {winner}")

    log(f"\n{'=' * 70}")
    log("  DONE")
    log(f"{'=' * 70}")


if __name__ == "__main__":
    main()
