"""
Write-Back Decomposition Test

Isolates what part of write-back is driving the improvement:
  A) Baseline (no write-back)
  B) Context-only rehearsal (re-observe context, no answer token)
  C) Option-only write-back (only write chosen answer token)
  D) Full write-back (context + answer, current behavior)
  E) Correct-only write-back (full write-back, but only when correct)

If B matches D, the improvement comes from context rehearsal, not the
answer token. This would mean write-back isn't actually teaching the WM
new knowledge — it's just re-reading the test article.

Usage:
    python3 -m experiments.writeback_decomposition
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
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)
from src.environments.base import Environment


class ContextOnlyWrapper(Environment):
    """Re-observes context tokens after each answer (no answer token)."""

    def __init__(self, base_env: Environment, wm, write_weight: float = 0.1):
        self.base_env = base_env
        self.wm = wm
        self.write_weight = write_weight
        self.writes_made = 0

    def reset(self) -> torch.Tensor:
        self.writes_made = 0
        return self.base_env.reset()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        context = self.base_env.get_context_tokens()
        obs, reward, done, info = self.base_env.step(action)
        if context and len(context) >= 2:
            self.wm.observe_sequence(context, weight_multiplier=self.write_weight)
            self.writes_made += 1
        info["writes_made"] = self.writes_made
        return obs, reward, done, info

    def get_problem_tokens(self): return self.base_env.get_problem_tokens()
    def get_option_tokens(self): return self.base_env.get_option_tokens()
    def get_context_tokens(self): return self.base_env.get_context_tokens()
    def obs_size(self): return self.base_env.obs_size()
    def num_actions(self): return self.base_env.num_actions()
    def render(self, screen=None): self.base_env.render(screen)


class OptionOnlyWrapper(Environment):
    """Writes only the chosen option token (no context)."""

    def __init__(self, base_env: Environment, wm, write_weight: float = 0.1):
        self.base_env = base_env
        self.wm = wm
        self.write_weight = write_weight
        self.writes_made = 0

    def reset(self) -> torch.Tensor:
        self.writes_made = 0
        return self.base_env.reset()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        options = self.base_env.get_option_tokens()
        obs, reward, done, info = self.base_env.step(action)
        if action < len(options) and options[action]:
            self.wm.observe_sequence(options[action],
                                     weight_multiplier=self.write_weight)
            self.writes_made += 1
        info["writes_made"] = self.writes_made
        return obs, reward, done, info

    def get_problem_tokens(self): return self.base_env.get_problem_tokens()
    def get_option_tokens(self): return self.base_env.get_option_tokens()
    def get_context_tokens(self): return self.base_env.get_context_tokens()
    def obs_size(self): return self.base_env.obs_size()
    def num_actions(self): return self.base_env.num_actions()
    def render(self, screen=None): self.base_env.render(screen)


def train_and_evaluate(wm, env, train_episodes=500, eval_episodes=5):
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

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
                obs, reward, done, info = env.step(action.item())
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

    # Evaluate
    correct = total = 0
    for _ in range(eval_episodes):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct += 1
    return correct / max(total, 1)


def run_test(topic: str, blank_fraction: float, train_eps: int,
             eval_eps: int, seed: int):
    random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n{'=' * 65}")
    print(f"  WRITE-BACK DECOMPOSITION — {topic}")
    print(f"  Training: {train_eps} eps")
    print(f"{'=' * 65}")

    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
            print(f"    {title}: {len(text)} chars")

    if len(articles) < 3:
        print("  Not enough articles")
        return

    titles_list = list(articles.keys())
    test_title = titles_list[-1]
    data = prepare_extrapolation_data(
        articles, test_title, blank_fraction=blank_fraction)

    if len(data["test_problems"]) < 5:
        print(f"  Too few problems ({len(data['test_problems'])})")
        return

    print(f"  Test: {test_title}, {len(data['test_problems'])} problems")

    from src.environments.self_teaching import WriteBackWrapper

    conditions = {}

    # A) Baseline
    print(f"\n  [A] Baseline (no write-back)...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    env = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    conditions["A"] = train_and_evaluate(wm, env, train_eps, eval_eps)
    print(f"      {conditions['A']:.1%}")

    # B) Context-only rehearsal
    print(f"  [B] Context-only rehearsal...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    env = ContextOnlyWrapper(
        LogicalExtrapolationEnv(data["test_problems"], max_rounds=30),
        wm, write_weight=0.1)
    conditions["B"] = train_and_evaluate(wm, env, train_eps, eval_eps)
    print(f"      {conditions['B']:.1%}")

    # C) Option-only write-back
    print(f"  [C] Option-only write-back...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    env = OptionOnlyWrapper(
        LogicalExtrapolationEnv(data["test_problems"], max_rounds=30),
        wm, write_weight=0.1)
    conditions["C"] = train_and_evaluate(wm, env, train_eps, eval_eps)
    print(f"      {conditions['C']:.1%}")

    # D) Full write-back (context + option)
    print(f"  [D] Full write-back (context + option)...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    env = WriteBackWrapper(
        LogicalExtrapolationEnv(data["test_problems"], max_rounds=30),
        wm, write_weight=0.1)
    conditions["D"] = train_and_evaluate(wm, env, train_eps, eval_eps)
    print(f"      {conditions['D']:.1%}")

    # E) Correct-only write-back
    print(f"  [E] Correct-only write-back...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    env = WriteBackWrapper(
        LogicalExtrapolationEnv(data["test_problems"], max_rounds=30),
        wm, write_on_correct_only=True, write_weight=0.1)
    conditions["E"] = train_and_evaluate(wm, env, train_eps, eval_eps)
    print(f"      {conditions['E']:.1%}")

    # Summary
    print(f"\n  {'=' * 60}")
    print(f"  DECOMPOSITION RESULTS — {topic}")
    print(f"  {'=' * 60}")
    labels = [
        ("A", "Baseline (no write-back)"),
        ("B", "Context-only rehearsal"),
        ("C", "Option-only write-back"),
        ("D", "Full write-back (ctx + opt)"),
        ("E", "Correct-only write-back"),
    ]
    for key, desc in labels:
        delta = conditions[key] - conditions["A"]
        marker = " ***" if abs(delta) > 0.1 else ""
        print(f"  [{key}] {desc:<35} {conditions[key]:>8.1%} "
              f"({delta:+.1%}){marker}")

    print(f"\n  If B ~ D: improvement = context rehearsal (re-reading)")
    print(f"  If C ~ D: improvement = answer token association")
    print(f"  If B ~ A and D > A: improvement = context+answer combination")
    print(f"  {'=' * 60}")
    return conditions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", type=str, default="solar_system")
    parser.add_argument("--blank", type=float, default=0.1)
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--eval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.topic, args.blank, args.train, args.eval, args.seed)
