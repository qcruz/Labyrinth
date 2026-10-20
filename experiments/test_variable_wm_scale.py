"""
Quick test: does training at variable WM scales help the AN generalize?

Builds 4 WM sizes (small/medium/large/xlarge) and trains interleaved
across all of them. Then evaluates at each scale.

Hypothesis: AN trained only at 242 nodes can't handle 45K because it
never learned to extract signal from noise. Training across scales
should teach it to be robust.

Core MC domains only. ~5 min runtime.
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
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.tools.text_corpus import load_corpus


def log(msg):
    print(msg, flush=True)


def build_wm_at_scale(scale, corpus_seqs=None):
    """Build WM at different scales by absorbing more data.

    Scales:
      small:   teaching data only (~242 nodes, ~3K edges)
      medium:  + extra vocab (~500 nodes)
      large:   + corpus subset (~2K nodes)
      xlarge:  + more corpus (~5K nodes)
    """
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)

    if scale == "small":
        return wm

    # Medium: add some general vocab sequences
    extra_vocab = [
        ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog"],
        ["to", "be", "or", "not", "to", "be", "that", "is", "the", "question"],
        ["all", "that", "glitters", "is", "not", "gold"],
        ["a", "journey", "of", "thousand", "miles", "begins", "with", "single", "step"],
        ["knowledge", "is", "power", "and", "power", "is", "responsibility"],
        ["time", "flies", "like", "arrow", "fruit", "flies", "like", "banana"],
        ["every", "action", "has", "equal", "and", "opposite", "reaction"],
        ["water", "boils", "at", "hundred", "degrees", "celsius"],
        ["earth", "revolves", "around", "sun", "in", "one", "year"],
        ["music", "is", "universal", "language", "of", "mankind"],
    ]
    for seq in extra_vocab * 3:
        wm.observe_sequence(seq)

    if scale == "medium":
        return wm

    # Large/xlarge: absorb corpus sequences
    if corpus_seqs:
        n = 200 if scale == "large" else 800
        for seq in corpus_seqs[:n]:
            wm.observe_sequence(seq[:30])  # cap length for speed

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def make_envs(wm, an):
    """Create core MC envs attached to given WM."""
    envs = []
    for name, cls, kw in [
        ("FactsQA", FactsQAEnv, dict(difficulty=1)),
        ("TokenMath", TokenMathEnv, {}),
        ("Category", CategoryMembershipEnv, {}),
        ("Sequence", SequenceCompletionEnv, {}),
    ]:
        env = cls(**kw)
        env.set_tools(wm, an=an)
        envs.append((name, env))
    return envs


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


def eval_at_scale(wm, an, eval_eps=20):
    """Evaluate on core MC domains at a given WM scale."""
    envs = make_envs(wm, an)
    results = {}
    for name, env in envs:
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
        results[name] = correct / max(total, 1)
    return results


def main():
    log("=" * 65)
    log("  VARIABLE WM SCALE TRAINING TEST")
    log("  Train across 4 WM sizes, eval at each")
    log("  Core MC: FactsQA, TokenMath, Category, Sequence")
    log("=" * 65)

    random.seed(42); torch.manual_seed(42)

    # Load corpus for large/xlarge WMs
    log("\nLoading corpus subset...")
    corpus = load_corpus()
    corpus_seqs = [s for s in corpus.get("sequences", []) if len(s) >= 10]
    random.shuffle(corpus_seqs)
    log(f"  {len(corpus_seqs)} eligible sequences")

    # Build WMs at each scale
    log("\nBuilding WMs...")
    scales = ["small", "medium", "large", "xlarge"]
    wms = {}
    for scale in scales:
        wm = build_wm_at_scale(scale, corpus_seqs)
        diag = wm.get_diagnostics()
        wms[scale] = wm
        log(f"  {scale:<8}: {diag['total_nodes']:>5} nodes, {diag['total_edges']:>7} edges")

    # Build AN from small WM (same as training script)
    an = build_an(wms["small"])
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    # ── Condition A: Train on small only (baseline) ──
    log("\n── CONDITION A: Train on SMALL WM only (baseline) ──")
    an_a = build_an(wms["small"])
    opt_a = torch.optim.Adam(an_a.parameters(), lr=3e-4)
    t0 = time.time()

    for round_i in range(20):
        wm = wms["small"]
        envs = make_envs(wm, an_a)
        # Enable optionState + retrieve (matching progressive scaffold phase 1-2)
        for _, env in envs:
            env._enabled_controls = {"optionState", "retrieve"}
        all_steps = []
        for name, env in envs:
            steps = collect_episodes(wm, an_a, env, batch_size=5)
            all_steps.extend(steps)
        ppo_update(an_a, all_steps, opt_a)

    log(f"  Training: {time.time() - t0:.1f}s")

    log("  Eval across scales:")
    for scale in scales:
        wm = wms[scale]
        envs_for_eval = make_envs(wm, an_a)
        for _, env in envs_for_eval:
            env._enabled_controls = {"optionState", "retrieve"}
        results = eval_at_scale(wm, an_a, eval_eps=20)
        accs = [f"{k}={v:.0%}" for k, v in results.items()]
        mean = sum(results.values()) / len(results)
        diag = wm.get_diagnostics()
        log(f"    {scale:<8} ({diag['total_nodes']:>5} nodes): {', '.join(accs)}  "
            f"avg={mean:.1%}")

    # ── Condition B: Train across ALL WM scales ──
    log("\n── CONDITION B: Train across ALL WM scales ──")
    an_b = build_an(wms["small"])
    opt_b = torch.optim.Adam(an_b.parameters(), lr=3e-4)
    t0 = time.time()

    for round_i in range(20):
        all_steps = []
        for scale in scales:
            wm = wms[scale]
            envs = make_envs(wm, an_b)
            for _, env in envs:
                env._enabled_controls = {"optionState", "retrieve"}
            for name, env in envs:
                steps = collect_episodes(wm, an_b, env, batch_size=3)
                all_steps.extend(steps)
        ppo_update(an_b, all_steps, opt_b)

    log(f"  Training: {time.time() - t0:.1f}s")

    log("  Eval across scales:")
    for scale in scales:
        wm = wms[scale]
        envs_for_eval = make_envs(wm, an_b)
        for _, env in envs_for_eval:
            env._enabled_controls = {"optionState", "retrieve"}
        results = eval_at_scale(wm, an_b, eval_eps=20)
        accs = [f"{k}={v:.0%}" for k, v in results.items()]
        mean = sum(results.values()) / len(results)
        diag = wm.get_diagnostics()
        log(f"    {scale:<8} ({diag['total_nodes']:>5} nodes): {', '.join(accs)}  "
            f"avg={mean:.1%}")

    # ── Condition C: Train on medium+large only (skip small) ──
    log("\n── CONDITION C: Train on MEDIUM+LARGE only (no small) ──")
    an_c = build_an(wms["small"])
    opt_c = torch.optim.Adam(an_c.parameters(), lr=3e-4)
    t0 = time.time()

    for round_i in range(20):
        all_steps = []
        for scale in ["medium", "large"]:
            wm = wms[scale]
            envs = make_envs(wm, an_c)
            for _, env in envs:
                env._enabled_controls = {"optionState", "retrieve"}
            for name, env in envs:
                steps = collect_episodes(wm, an_c, env, batch_size=5)
                all_steps.extend(steps)
        ppo_update(an_c, all_steps, opt_c)

    log(f"  Training: {time.time() - t0:.1f}s")

    log("  Eval across scales:")
    for scale in scales:
        wm = wms[scale]
        envs_for_eval = make_envs(wm, an_c)
        for _, env in envs_for_eval:
            env._enabled_controls = {"optionState", "retrieve"}
        results = eval_at_scale(wm, an_c, eval_eps=20)
        accs = [f"{k}={v:.0%}" for k, v in results.items()]
        mean = sum(results.values()) / len(results)
        diag = wm.get_diagnostics()
        log(f"    {scale:<8} ({diag['total_nodes']:>5} nodes): {', '.join(accs)}  "
            f"avg={mean:.1%}")

    log(f"\n{'=' * 65}")
    log("  DONE")
    log(f"{'=' * 65}")


if __name__ == "__main__":
    main()
