"""
Edge Recency Signal — Internal validation test.

Three-stage validation:
  1. Signal isolation: Does the recency channel differentiate recent vs old
     associations? Does it decay correctly over time?
  2. Regression check: Do existing benchmarks (FactsQA, Category, Sequence)
     maintain accuracy with the 7th signal channel?
  3. Episodic task: Can the AN use recency to solve a task that requires
     knowing WHEN something was observed, not just WHETHER it was observed?

Usage:
    python3 -m experiments.edge_recency_test
"""

import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv


# ═══════════════════════════════════════════════════════════════════
#  Stage 1: Signal Isolation
# ═══════════════════════════════════════════════════════════════════

def test_signal_isolation():
    """Verify edge recency signal differentiates recent vs old associations."""
    print("\n  STAGE 1: Signal Isolation")
    print("  " + "─" * 55)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    # Pre-teach some geography — these become "old" associations
    old_seqs = [
        ["france", "has_capital", "paris"],
        ["germany", "has_capital", "berlin"],
        ["japan", "has_capital", "tokyo"],
        ["brazil", "has_capital", "brasilia"],
        ["egypt", "has_capital", "cairo"],
    ]
    wm.pre_teach(old_seqs, verbose=False)
    diag = wm.get_diagnostics()
    print(f"    Pre-taught: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Check recency of old edges — should be decayed
    options = [["paris"], ["berlin"], ["tokyo"], ["brasilia"], ["cairo"]]
    context = ["france", "has_capital"]

    old_recency = wm.compute_edge_recency(context, options)
    old_affinity = wm.compute_edge_affinity(context, options)
    print(f"\n    After pre-teaching (old):")
    print(f"      Recency:  {[f'{r:.3f}' for r in old_recency]}")
    print(f"      Affinity: {[f'{a:.3f}' for a in old_affinity]}")

    # Now observe a NEW sequence in the "episode" — france→paris again
    wm.observe_sequence(["france", "has_capital", "paris"])

    fresh_recency = wm.compute_edge_recency(context, options)
    fresh_affinity = wm.compute_edge_affinity(context, options)
    print(f"\n    After re-observing france→paris (fresh):")
    print(f"      Recency:  {[f'{r:.3f}' for r in fresh_recency]}")
    print(f"      Affinity: {[f'{a:.3f}' for a in fresh_affinity]}")

    # paris should have higher recency than the others now
    paris_recency = fresh_recency[0]
    others_max = max(fresh_recency[1:])
    print(f"\n    Paris recency: {paris_recency:.4f}")
    print(f"    Max other recency: {others_max:.4f}")
    print(f"    Recency separates recent from old: {'YES' if paris_recency > others_max else 'NO'}")

    # Test decay over time — observe many unrelated sequences
    print(f"\n    Decay test:")
    for step in [10, 50, 100, 500]:
        wm2 = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm2.pre_teach(old_seqs, verbose=False)
        wm2.observe_sequence(["france", "has_capital", "paris"])
        for _ in range(step):
            wm2.observe_sequence(["unrelated", "token", "sequence"])
        rec = wm2.compute_edge_recency(context, options)
        print(f"      After {step:>3} intervening observations: "
              f"paris={rec[0]:.4f}, others_max={max(rec[1:]):.4f}")

    # Test episodic scenario: two entities, one updated recently
    print(f"\n    Episodic scenario:")
    wm3 = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm3.pre_teach([
        ["mary", "location", "bathroom"],
        ["john", "location", "hallway"],
        ["mary", "location", "garden"],
        ["john", "location", "kitchen"],
    ], verbose=False)

    # "mary moved to office" — new episode observation
    wm3.observe_sequence(["mary", "location", "office"])

    # Now query: where is mary? Options: bathroom, garden, office, hallway, kitchen
    ep_options = [["bathroom"], ["garden"], ["office"], ["hallway"], ["kitchen"]]
    ep_context = ["mary", "location"]
    ep_recency = wm3.compute_edge_recency(ep_context, ep_options)
    ep_affinity = wm3.compute_edge_affinity(ep_context, ep_options)
    labels = ["bathroom", "garden", "office", "hallway", "kitchen"]
    print(f"    Context: mary location -> ?")
    print(f"    {'Option':>10}  {'Recency':>8}  {'Affinity':>8}")
    for lbl, r, a in zip(labels, ep_recency, ep_affinity):
        marker = " <-- RECENT" if lbl == "office" else ""
        print(f"    {lbl:>10}  {r:>8.3f}  {a:>8.3f}{marker}")
    correct = ep_recency[2] > max(ep_recency[0], ep_recency[1],
                                   ep_recency[3], ep_recency[4])
    print(f"    Recency correctly identifies most recent: {'YES' if correct else 'NO'}")

    return correct


# ═══════════════════════════════════════════════════════════════════
#  Stage 2: Regression Check
# ═══════════════════════════════════════════════════════════════════

def ppo_train(wm, an, env, episodes: int):
    """Standard PPO training loop."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            obs = env.reset()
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
                obs, reward, done, info = env.step(action)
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


def evaluate(wm, an, env, episodes: int = 10) -> float:
    """Evaluate accuracy."""
    correct = total = 0
    for _ in range(episodes):
        obs = env.reset()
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


def test_regression(train_eps: int = 200, eval_eps: int = 10):
    """Verify existing benchmarks don't regress with 7th signal channel."""
    print("\n  STAGE 2: Regression Check")
    print("  " + "─" * 55)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library("standard"), verbose=False)
    diag = wm.get_diagnostics()
    print(f"    WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    print(f"    State size: {input_size} (was 99 with 6 channels, now {input_size} with 7)")
    print(f"    Splits: {splits}")

    results = {}

    # FactsQA
    print(f"\n    Training FactsQA ({train_eps} eps)...")
    an_facts = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    env_facts = FactsQAEnv(difficulty=1)
    ppo_train(wm, an_facts, env_facts, train_eps)
    acc_facts = evaluate(wm, an_facts, env_facts, eval_eps)
    results["FactsQA"] = acc_facts
    print(f"    FactsQA: {acc_facts:.1%}")

    # CategoryMembership
    print(f"    Training CategoryMembership ({train_eps} eps)...")
    an_cat = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    env_cat = CategoryMembershipEnv(difficulty=1)
    ppo_train(wm, an_cat, env_cat, train_eps)
    acc_cat = evaluate(wm, an_cat, env_cat, eval_eps)
    results["Category"] = acc_cat
    print(f"    Category: {acc_cat:.1%}")

    # SequenceCompletion
    print(f"    Training SequenceCompletion ({train_eps} eps)...")
    an_seq = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    env_seq = SequenceCompletionEnv(difficulty=1)
    ppo_train(wm, an_seq, env_seq, train_eps)
    acc_seq = evaluate(wm, an_seq, env_seq, eval_eps)
    results["Sequence"] = acc_seq
    print(f"    Sequence: {acc_seq:.1%}")

    # Expected baselines (from roadmap)
    baselines = {"FactsQA": 0.80, "Category": 0.80, "Sequence": 0.58}
    print(f"\n    {'Task':<20} {'Result':>8} {'Baseline':>9} {'Status':>8}")
    print(f"    {'─' * 48}")
    all_pass = True
    for task, acc in results.items():
        bl = baselines.get(task, 0.20)
        status = "PASS" if acc >= bl * 0.9 else "REGRESSED"
        if status == "REGRESSED":
            all_pass = False
        print(f"    {task:<20} {acc:>7.1%} {bl:>8.0%} {status:>8}")

    return all_pass, results


# ═══════════════════════════════════════════════════════════════════
#  Stage 3: Episodic Task
# ═══════════════════════════════════════════════════════════════════

class EpisodicLocationEnv:
    """
    Minimal episodic task: track entity locations through a story.

    Each round:
      1. Observe 2-4 statements like "mary moved to bathroom"
      2. Answer "where is mary?" from 5 location options
      3. The correct answer is the MOST RECENT location for that entity

    This directly tests whether the AN can use the edge recency signal
    to distinguish recent from old associations.
    """

    ENTITIES = ["mary", "john", "daniel", "sandra"]
    LOCATIONS = ["bathroom", "hallway", "garden", "office", "kitchen", "bedroom"]

    def __init__(self, max_rounds: int = 50):
        self.max_rounds = max_rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.statements: list[list[str]] = []
        self.question_entity: str = ""
        self.options: list[str] = []
        self.correct_idx: int = 0

    def reset(self):
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(32)

    def _generate_problem(self):
        # Pick an entity and generate a story with location changes
        entity = random.choice(self.ENTITIES)
        num_statements = random.randint(2, 4)

        # Generate movement statements for multiple entities
        self.statements = []
        entity_locations = {}
        for _ in range(num_statements):
            e = random.choice(self.ENTITIES)
            loc = random.choice(self.LOCATIONS)
            self.statements.append([e, "moved", "to", loc])
            entity_locations[e] = loc

        # Ensure our target entity has at least one statement
        if entity not in entity_locations:
            loc = random.choice(self.LOCATIONS)
            self.statements.append([entity, "moved", "to", loc])
            entity_locations[entity] = loc

        self.question_entity = entity
        correct_location = entity_locations[entity]

        # Build 5 options
        self.correct_idx = random.randint(0, 4)
        distractors = [l for l in self.LOCATIONS if l != correct_location]
        random.shuffle(distractors)

        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct_location)
            else:
                self.options.append(distractors.pop())

    def get_statement_tokens(self) -> list[list[str]]:
        return self.statements

    def get_problem_tokens(self) -> list[str]:
        return [self.question_entity, "location", "?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return [self.question_entity, "location"]

    def step(self, action: int):
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)
        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0
        done = self.round >= self.max_rounds
        info = {"correct": correct,
                "accuracy": self.correct_count / max(self.total_count, 1)}
        if not done:
            self._generate_problem()
        return torch.zeros(32), reward, done, info

    def obs_size(self):
        return 32

    def num_actions(self):
        return 5


def ppo_train_episodic(wm, an, env, episodes: int):
    """PPO training for episodic env (observes statements before question)."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False

            while not done:
                # Observe story statements (episodic — creates fresh edges)
                for stmt in env.get_statement_tokens():
                    wm.observe_sequence(stmt)

                # Observe question
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)

                state = wm.get_compact_state_tensor(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action)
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


def evaluate_episodic(wm, an, env, episodes: int = 10) -> float:
    """Evaluate episodic task accuracy."""
    correct = total = 0
    for _ in range(episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            for stmt in env.get_statement_tokens():
                wm.observe_sequence(stmt)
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


def test_episodic(train_eps: int = 200, eval_eps: int = 10):
    """Test whether the AN can use recency to solve episodic location tracking."""
    print("\n  STAGE 3: Episodic Task (Location Tracking)")
    print("  " + "─" * 55)

    # Pre-teach entity-location vocabulary
    teaching = [
        ["mary", "moved", "to", "bathroom"],
        ["john", "moved", "to", "hallway"],
        ["daniel", "moved", "to", "garden"],
        ["sandra", "moved", "to", "office"],
        ["mary", "moved", "to", "kitchen"],
        ["john", "moved", "to", "bedroom"],
        ["daniel", "moved", "to", "bathroom"],
        ["sandra", "moved", "to", "hallway"],
        ["mary", "location", "bathroom"],
        ["john", "location", "hallway"],
        ["daniel", "location", "garden"],
        ["sandra", "location", "office"],
    ]
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(teaching, verbose=False)
    diag = wm.get_diagnostics()
    print(f"    WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)

    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)

    env = EpisodicLocationEnv(max_rounds=50)

    # Baseline (untrained)
    baseline = evaluate_episodic(wm, an, env, eval_eps)
    print(f"    Baseline (untrained): {baseline:.1%} (random=20%)")

    # Train
    print(f"    Training ({train_eps} eps)...")
    ppo_train_episodic(wm, an, env, train_eps)

    # Evaluate
    final = evaluate_episodic(wm, an, env, eval_eps)
    print(f"    After training: {final:.1%}")
    print(f"    Delta: {final - baseline:+.1%}")
    print(f"    Above random: {'YES' if final > 0.25 else 'NO'}")

    return final


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  EDGE RECENCY SIGNAL — Internal Validation")
    print("=" * 60)

    random.seed(42)
    torch.manual_seed(42)

    # Stage 1: Signal isolation
    signal_ok = test_signal_isolation()

    # Stage 2: Regression check
    regression_ok, reg_results = test_regression()

    # Stage 3: Episodic task
    episodic_acc = test_episodic()

    # Summary
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(f"    Signal isolation:  {'PASS' if signal_ok else 'FAIL'}")
    print(f"    Regression check:  {'PASS' if regression_ok else 'FAIL'}")
    for task, acc in reg_results.items():
        print(f"      {task}: {acc:.1%}")
    print(f"    Episodic task:     {episodic_acc:.1%} (random=20%)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
