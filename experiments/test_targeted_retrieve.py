"""
Test whether the AN learns to use targeted retrieve when it helps.

Creates a scenario with a sparse WM where:
- Context tokens alone don't give enough signal to pick the right answer
- Retrieving the entity token surfaces the answer as a WM neighbor
- The AN should learn: retrieve(entity) → optionState → pick answer

3 seeds × 150 train × 20 eval.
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
from src.environments.facts_qa import FactsQAEnv
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.data_generators.facts_generator import facts_starter_library


def log(msg):
    print(msg, flush=True)


def build_facts_only_wm():
    """Sparse WM with only facts data — no extra vocab or domain data.
    Context tokens will have weak signal; retrieve needed to surface answers."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(facts_starter_library("standard"))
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


def train_and_eval(wm, an, env, train_eps=150, eval_eps=20):
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    an._optimizer = optimizer

    for ep in range(train_eps):
        env.reset()
        wm.reset_memory()
        done = False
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

        gae, nv = 0.0, 0.0
        advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae)
            rets.insert(0, gae + vals[t])
            nv = vals[t]

        by_width = {}
        for t in range(len(actions)):
            n = opts_list[t].shape[0]
            by_width.setdefault(n, []).append(t)
        all_advs = torch.tensor(advs)
        adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

        for _ in range(4):
            total_loss = torch.tensor(0.0)
            total_steps = 0
            for width, indices in by_width.items():
                ctx_b = torch.stack([ctxs[i] for i in indices])
                opt_b = torch.stack([opts_list[i] for i in indices])
                act_b = torch.tensor([actions[i] for i in indices], dtype=torch.long)
                olp_b = torch.tensor([lps[i] for i in indices])
                adv_b = (torch.tensor([advs[i] for i in indices]) - adv_mean) / adv_std
                ret_b = torch.tensor([rets[i] for i in indices])
                corr_b = torch.tensor([corrects[i] for i in indices])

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
                total_loss = total_loss + batch_loss * len(indices)
                total_steps += len(indices)

            if total_steps > 0:
                avg_loss = total_loss / total_steps
                optimizer.zero_grad()
                avg_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

    # Eval
    correct_count = total_count = 0
    control_usage = {}
    retrieve_queries = {}

    for ep in range(eval_eps):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()

            opts = env.options
            if action < len(opts):
                chosen = opts[action]
                if chosen in ALL_CONTROL_TOKENS:
                    control_usage[chosen] = control_usage.get(chosen, 0) + 1
                # Track retrieve query choices
                if env._in_retrieve_query:
                    retrieve_queries[chosen] = retrieve_queries.get(chosen, 0) + 1

            obs, reward, done, info = env.step(action)
            if done and info.get("accuracy") is not None:
                correct_count += int(info["accuracy"] * max(info.get("total_count", 1), 1))
                total_count += max(info.get("total_count", 1), 1)

    accuracy = correct_count / max(total_count, 1)
    return {
        "accuracy": round(accuracy * 100, 1),
        "control_usage": control_usage,
        "retrieve_queries": retrieve_queries,
    }


def main():
    log("=" * 60)
    log("  TARGETED RETRIEVE TEST")
    log("  FactsQA @ Sparse WM (facts-only, ~180 nodes)")
    log("  3 seeds × 150 train × 20 eval")
    log("=" * 60)

    seeds = [42, 123, 999]

    # Test: sparse WM where retrieve should help
    log("\n  Sparse WM — does the AN learn to retrieve?")
    accs = []
    all_ctrl = {}
    all_queries = {}
    t0 = time.time()

    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        wm = build_facts_only_wm()
        log(f"    Seed {seed}: WM {len(wm.vocab)} nodes")
        an = build_an(wm)
        env = FactsQAEnv(difficulty=1)
        env.set_tools(wm, an=an)

        result = train_and_eval(wm, an, env)
        accs.append(result["accuracy"])
        for k, v in result["control_usage"].items():
            all_ctrl[k] = all_ctrl.get(k, 0) + v
        for k, v in result["retrieve_queries"].items():
            all_queries[k] = all_queries.get(k, 0) + v

    elapsed = time.time() - t0
    ctrl_str = "  ".join(f"{k}:{v}" for k, v in sorted(all_ctrl.items()))
    log(f"\n    Accuracy: {accs}  avg={sum(accs)/len(accs):.1f}%")
    log(f"    Controls: {ctrl_str}")
    if all_queries:
        top_queries = sorted(all_queries.items(), key=lambda x: -x[1])[:10]
        q_str = "  ".join(f"{k}:{v}" for k, v in top_queries)
        log(f"    Top retrieve queries: {q_str}")
    else:
        log(f"    No retrieve queries (AN skipped retrieve)")
    log(f"    Time: {elapsed:.1f}s")

    log(f"\n{'=' * 60}")
    log("  DONE")
    log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
