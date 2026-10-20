"""
Quick test: does channel 13 (seq_cooc) help TokenMath at large WM scales?

Trains AN with 13-channel WM at small and large scales, evaluates TokenMath.
Compares against the known failure mode: TokenMath collapses at >2K nodes.

~2-3 min runtime.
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
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.tools.text_corpus import load_corpus


def log(msg):
    print(msg, flush=True)


def build_wm(scale, corpus_seqs=None):
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)

    if scale == "small":
        return wm

    if corpus_seqs:
        n = 200 if scale == "large" else 800
        for seq in corpus_seqs[:n]:
            wm.observe_sequence(seq[:30])

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def collect_episodes(wm, an, env, batch_size=5):
    all_steps = []
    for _ in range(batch_size):
        env.reset(); wm.reset_memory(); done = False
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone())
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)
        if not rews:
            continue
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
    return all_steps


def ppo_update(an, all_steps, optimizer):
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)
    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8
    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0
        for width, steps in by_width.items():
            ctx_b = torch.stack([s[0] for s in steps])
            opt_b = torch.stack([s[1] for s in steps])
            act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_b = torch.tensor([s[3] for s in steps])
            adv_b = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_b = torch.tensor([s[5] for s in steps])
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
            total_steps += len(steps)
        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def eval_domain(wm, an, env_cls, env_kw, eval_eps=30):
    env = env_cls(**env_kw)
    env.set_tools(wm, an=an)
    env._enabled_controls = {"optionState", "retrieve"}
    correct = total = 0
    for _ in range(eval_eps):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()
            obs, reward, done, info = env.step(action)
            if done:
                if info.get("correct", False):
                    correct += 1
                total += 1
    return correct / max(total, 1)


def main():
    log("=" * 60)
    log("  CHANNEL 13 (seq_cooc) — TokenMath Scale Test")
    log("  Train at small+large, eval at both scales")
    log("=" * 60)

    random.seed(42); torch.manual_seed(42)

    log("\nLoading corpus...")
    corpus = load_corpus()
    corpus_seqs = [s for s in corpus.get("sequences", []) if len(s) >= 10]
    random.shuffle(corpus_seqs)

    # Build WMs
    log("\nBuilding WMs...")
    wm_small = build_wm("small")
    wm_large = build_wm("large", corpus_seqs)
    diag_s = wm_small.get_diagnostics()
    diag_l = wm_large.get_diagnostics()
    log(f"  small: {diag_s['total_nodes']} nodes, {diag_s['total_edges']} edges")
    log(f"  large: {diag_l['total_nodes']} nodes, {diag_l['total_edges']} edges")
    log(f"  num_signals: {wm_small.compact_num_signals()} channels")

    # Build AN with 13 channels
    an = build_an(wm_small)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    # Train interleaved across both scales, multiple domains
    log("\nTraining: 20 rounds, interleaved small+large, 3 domains...")
    t0 = time.time()
    domains = [
        (TokenMathEnv, {}),
        (CategoryMembershipEnv, {}),
        (SequenceCompletionEnv, {}),
    ]

    for round_i in range(20):
        all_steps = []
        for wm in [wm_small, wm_large]:
            for cls, kw in domains:
                env = cls(**kw)
                env.set_tools(wm, an=an)
                env._enabled_controls = {"optionState", "retrieve"}
                steps = collect_episodes(wm, an, env, batch_size=3)
                all_steps.extend(steps)
        ppo_update(an, all_steps, optimizer)
        if (round_i + 1) % 5 == 0:
            log(f"  Round {round_i+1}/20 ({time.time()-t0:.0f}s)")

    log(f"  Training complete: {time.time()-t0:.1f}s")

    # Eval
    log("\nEvaluation (30 eps each):")
    for scale, wm in [("small", wm_small), ("large", wm_large)]:
        diag = wm.get_diagnostics()
        results = {}
        for name, cls, kw in [
            ("TokenMath", TokenMathEnv, {}),
            ("Category", CategoryMembershipEnv, {}),
            ("Sequence", SequenceCompletionEnv, {}),
        ]:
            acc = eval_domain(wm, an, cls, kw, eval_eps=30)
            results[name] = acc
        accs = [f"{k}={v:.0%}" for k, v in results.items()]
        mean = sum(results.values()) / len(results)
        log(f"  {scale:<6} ({diag['total_nodes']:>5} nodes): {', '.join(accs)}  avg={mean:.0%}")

    # Channel diagnostics: compare all 13 channels at small vs large for TokenMath
    ch_names = ["blended", "outside", "match_cnt", "affinity", "unpos",
                "nb_ovlp", "edge_rec", "mhop_rec", "pivot_aff",
                "opt_cov", "abs_aff", "familiar", "seq_cooc"]
    log("\nChannel diagnostics — same TokenMath problem at both scales:")
    for scale, wm in [("small", wm_small), ("large", wm_large)]:
        env = TokenMathEnv()
        env.set_tools(wm, an=an)
        # Force a specific problem for comparison
        random.seed(99); env.reset(); wm.reset_memory()
        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)
        # Step to optionState to get content options
        ctx_t, opt_t = wm.get_compact_state_structured(
            env.get_option_tokens(), context_tokens=env.get_context_tokens())
        opts = env.get_option_tokens()
        # Check if we're at control or content step
        if len(opts) <= 3:  # control tokens, step to optionState
            for i, o in enumerate(opts):
                if o and o[0] == "optionState":
                    env.step(i); wm.reset_memory()
                    tokens = env.get_problem_tokens()
                    if tokens:
                        wm.observe_tokens(tokens, read_only=True)
                    ctx_t, opt_t = wm.get_compact_state_structured(
                        env.get_option_tokens(), context_tokens=env.get_context_tokens())
                    opts = env.get_option_tokens()
                    break
        diag = wm.get_diagnostics()
        log(f"\n  {scale} ({diag['total_nodes']} nodes): {env.get_context_tokens()}")
        log(f"  Options: {[o[0] if o else '?' for o in opts]}  correct_idx={env.correct_idx}")
        log(f"  {'':>6} " + " ".join(f"{n:>9}" for n in ch_names))
        for i, opt in enumerate(opts):
            tag = " <<" if i == env.correct_idx else ""
            vals = [opt_t[i, c].item() for c in range(opt_t.shape[1])]
            log(f"  {opt[0] if opt else '?':>6} " + " ".join(f"{v:>9.3f}" for v in vals) + tag)

    log(f"\n{'='*60}")
    log("  DONE")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
