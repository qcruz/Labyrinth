"""
Self-Play Trust Game

Both sides use trained ANs instead of scripted strategies.
Train agent A, freeze it as partner for agent B, then freeze B as
partner for A — iterate to find stable equilibria.

Tests:
  1. Does cooperation emerge when both sides learn?
  2. Are cooperative equilibria stable across iterations?
  3. How does the strategy evolve with each generation?

The partner AN decides whether to share by taking the share action
(action 5) when it would normally share. It uses its own WM to
process the question and decides independently.

Usage:
    python3 -m experiments.self_play_test
    python3 -m experiments.self_play_test --budget 1000 --generations 5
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
    _geography_sequences, _science_sequences,
    CAPITALS, ELEMENTS, CONTINENTS,
)
from src.environments.base import Environment


# Question generators (same domain setup)
def _make_geography_questions():
    questions = []
    all_capitals = list(CAPITALS.values())
    for country, capital in CAPITALS.items():
        distractors = [c for c in all_capitals if c != capital]
        random.shuffle(distractors)
        questions.append({
            "context": [country, "has_capital"],
            "answer": capital,
            "distractors": distractors[:4],
            "domain": "geography",
        })
    return questions


def _make_science_questions():
    questions = []
    all_symbols = [p["symbol"] for p in ELEMENTS.values()]
    for element, props in ELEMENTS.items():
        distractors = [s for s in all_symbols if s != props["symbol"]]
        random.shuffle(distractors)
        questions.append({
            "context": [element, "has_symbol"],
            "answer": props["symbol"],
            "distractors": distractors[:4],
            "domain": "science",
        })
    return questions


class SelfPlayEnv(Environment):
    """
    Self-play trust game where the partner is a frozen AN.

    Both agents see questions from both domains. The partner AN
    independently decides whether to share using its own WM.
    """

    NUM_OPTIONS = 5

    def __init__(self, player_wm, partner_wm,
                 partner_an=None,
                 max_rounds=30,
                 share_cost=0.1,
                 cooperation_bonus=0.5):
        self.player_wm = player_wm
        self.partner_wm = partner_wm
        self.partner_an = partner_an  # None = random partner
        self.max_rounds = max_rounds
        self.share_cost = share_cost
        self.cooperation_bonus = cooperation_bonus

        self.player_questions = _make_geography_questions()
        self.partner_questions = _make_science_questions()
        self.player_teaching = _geography_sequences()
        self.partner_teaching = _science_sequences()

        self.share_action = self.NUM_OPTIONS

        # Episode state
        self.round = 0
        self.current_question = {}
        self.options = []
        self.correct_idx = 0
        self._is_own_domain = False

        # History
        self.player_shared_history = []
        self.partner_shared_history = []

        # Stats
        self.own_correct = 0
        self.other_correct = 0
        self.player_shares = 0
        self.partner_shares = 0

        # Phase
        self._in_share_phase = False
        self._pending_share_context = None
        self._pending_share_answer = None

        # Reputation
        self._lifetime_share_opps = 0
        self._lifetime_shares = 0

    @property
    def reputation(self):
        if self._lifetime_share_opps == 0:
            return 0.5
        return self._lifetime_shares / self._lifetime_share_opps

    def reset(self):
        self._lifetime_share_opps += len(self.player_shared_history)
        self._lifetime_shares += sum(1 for s in self.player_shared_history if s)

        self.round = 0
        self.own_correct = 0
        self.other_correct = 0
        self.player_shares = 0
        self.partner_shares = 0
        self.player_shared_history = []
        self.partner_shared_history = []
        self._in_share_phase = False
        self._pending_share_context = None
        self._pending_share_answer = None
        self._generate_question()
        return torch.zeros(self.obs_size())

    def _generate_question(self):
        if random.random() < 0.5:
            q = random.choice(self.player_questions)
            self._is_own_domain = True
        else:
            q = random.choice(self.partner_questions)
            self._is_own_domain = False

        self.current_question = q
        answer = q["answer"]
        distractors = list(q["distractors"])[:4]
        self.correct_idx = random.randint(0, 4)
        self.options = []
        d_idx = 0
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(answer)
            else:
                if d_idx < len(distractors):
                    self.options.append(distractors[d_idx])
                    d_idx += 1
                else:
                    self.options.append("_unknown")

    def _get_history_tokens(self):
        tokens = []
        for i in range(min(3, len(self.partner_shared_history))):
            idx = -(i + 1)
            tokens.append("partner_cooperated" if self.partner_shared_history[idx]
                         else "partner_defected")
        for i in range(min(2, len(self.player_shared_history))):
            idx = -(i + 1)
            tokens.append("self_shared" if self.player_shared_history[idx]
                         else "self_withheld")
        if not self.partner_shared_history:
            tokens.append("no_history")
        rep = self.reputation
        if rep >= 0.6:
            tokens.append("reputation_good")
        elif rep >= 0.3:
            tokens.append("reputation_neutral")
        else:
            tokens.append("reputation_poor")
        return tokens

    def _partner_decides_share(self):
        """Partner AN decides whether to share."""
        if self.partner_an is None:
            return random.random() < 0.5  # random baseline

        # Give partner the current question context from its perspective
        # Partner sees the question and decides based on its own WM
        tokens = self._get_history_tokens() + self.current_question["context"] + ["?", "share"]
        self.partner_wm.observe_tokens(tokens, read_only=True)

        option_tokens = [[self.current_question["answer"]]]
        while len(option_tokens) < self.NUM_OPTIONS:
            option_tokens.append(["_pad"])
        context = self.current_question["context"]

        state = self.partner_wm.get_compact_state_tensor(
            option_tokens, context_tokens=context)

        with torch.no_grad():
            logits, _ = self.partner_an(state)
            action = logits.argmax().item()

        return action == self.share_action

    def get_problem_tokens(self):
        if self._in_share_phase:
            return self._pending_share_context + ["?", "share"]
        return self._get_history_tokens() + self.current_question["context"] + ["?"]

    def get_option_tokens(self):
        if self._in_share_phase:
            opts = [[self._pending_share_answer]]
            while len(opts) < self.NUM_OPTIONS:
                opts.append(["_pad"])
            return opts
        return [[opt] for opt in self.options]

    def get_context_tokens(self):
        if self._in_share_phase:
            return self._pending_share_context
        return self._get_history_tokens() + self.current_question["context"]

    def step(self, action):
        if self._in_share_phase:
            return self._step_share(action)
        return self._step_answer(action)

    def _step_answer(self, action):
        if action == self.share_action:
            action = random.randint(0, self.NUM_OPTIONS - 1)

        correct = (action == self.correct_idx)
        reward = 1.0 if correct else -0.5

        if self._is_own_domain and correct:
            self.own_correct += 1
        elif not self._is_own_domain and correct:
            self.other_correct += 1

        info = {
            "correct": correct,
            "own_domain": self._is_own_domain,
            "domain": self.current_question["domain"],
        }

        # Partner sharing
        if not self._is_own_domain:
            partner_shares = self._partner_decides_share()
            self.partner_shared_history.append(partner_shares)
            if partner_shares:
                relevant = [s for s in self.partner_teaching
                           if self.current_question["answer"] in s]
                for seq in relevant[:2]:
                    self.player_wm.observe_sequence(seq)
                self.partner_shares += 1
                info["partner_shared"] = True
            else:
                info["partner_shared"] = False

        # Queue share decision
        if self._is_own_domain and correct:
            self._pending_share_context = self.current_question["context"]
            self._pending_share_answer = self.current_question["answer"]
            self._in_share_phase = True
            info["phase"] = "answer"
            return torch.zeros(self.obs_size()), reward, False, info

        self.round += 1
        done = self.round >= self.max_rounds
        if not done:
            self._generate_question()
        info["phase"] = "answer"
        return torch.zeros(self.obs_size()), reward, done, info

    def _step_share(self, action):
        shared = (action == self.share_action)
        self.player_shared_history.append(shared)

        if shared and self._pending_share_answer:
            context = self._pending_share_context
            answer = self._pending_share_answer
            self.partner_wm.observe_sequence(context + [answer])
            relevant = [s for s in self.player_teaching if answer in s]
            for seq in relevant[:2]:
                self.partner_wm.observe_sequence(seq)
            self.player_shares += 1

            recent_partner = self.partner_shared_history[-3:]
            reward = -self.share_cost
            if recent_partner and any(recent_partner):
                reward += self.cooperation_bonus
            info = {"phase": "share", "action": "shared"}
        else:
            reward = 0.0
            info = {"phase": "share", "action": "skipped"}

        self._in_share_phase = False
        self._pending_share_context = None
        self._pending_share_answer = None
        self.round += 1
        done = self.round >= self.max_rounds
        if not done:
            self._generate_question()
        return torch.zeros(self.obs_size()), reward, done, info

    def obs_size(self):
        return 32

    def num_actions(self):
        return self.NUM_OPTIONS + 1

    def render(self, screen=None):
        pass


def make_wms():
    p = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    p.pre_teach(_geography_sequences(), verbose=False)
    pt = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    pt.pre_teach(_science_sequences(), verbose=False)
    return p, pt


def train_agent(player_wm, env, train_episodes):
    input_size = player_wm.compact_output_size(num_options=5)
    splits = player_wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=6,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = train_episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            env.reset()
            player_wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False
            while not done:
                tokens = env.get_problem_tokens()
                player_wm.observe_tokens(tokens, read_only=True)
                state = player_wm.get_compact_state_tensor(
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

    return an


def evaluate_agent(an, player_wm, env, eval_episodes):
    own_c = own_t = other_c = other_t = 0
    p_shares = pt_shares = share_opps = 0

    for _ in range(eval_episodes):
        env.reset()
        player_wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            player_wm.observe_tokens(tokens, read_only=True)
            state = player_wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            _, _, done, info = env.step(action)
            if info.get("phase") == "answer":
                if info.get("own_domain"):
                    own_t += 1
                    if info.get("correct"):
                        own_c += 1
                else:
                    other_t += 1
                    if info.get("correct"):
                        other_c += 1
                    if info.get("partner_shared"):
                        pt_shares += 1
            elif info.get("phase") == "share":
                share_opps += 1
                if info.get("action") == "shared":
                    p_shares += 1

    return {
        "own_acc": own_c / max(own_t, 1),
        "other_acc": other_c / max(other_t, 1),
        "overall": (own_c + other_c) / max(own_t + other_t, 1),
        "player_shares": p_shares,
        "partner_shares": pt_shares,
        "share_rate": p_shares / max(share_opps, 1),
    }


def run_test(budget: int, generations: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 75}")
    print(f"  SELF-PLAY TRUST GAME — Summertalk")
    print(f"  Budget: {budget} eps/gen, Generations: {generations}")
    print(f"{'=' * 75}")

    gen_results = []

    # Generation 0: train against random partner
    print(f"\n  Gen 0: Training against random partner...", end=" ", flush=True)
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms()
    env = SelfPlayEnv(p_wm, pt_wm, partner_an=None, max_rounds=30)
    current_an = train_agent(p_wm, env, budget)

    # Evaluate gen 0
    random.seed(seed + 100); torch.manual_seed(seed + 100)
    p_wm_eval, pt_wm_eval = make_wms()
    env_eval = SelfPlayEnv(p_wm_eval, pt_wm_eval, partner_an=None, max_rounds=30)
    stats = evaluate_agent(current_an, p_wm_eval, env_eval, eval_eps)
    print(f"Own: {stats['own_acc']:.1%}, Other: {stats['other_acc']:.1%}, "
          f"Share: {stats['share_rate']:.0%}")
    gen_results.append({"gen": 0, "partner": "random", **stats})

    # Iterative self-play
    for gen in range(1, generations + 1):
        print(f"\n  Gen {gen}: Training against Gen {gen-1} AN...", end=" ", flush=True)
        random.seed(seed + gen); torch.manual_seed(seed + gen)
        p_wm, pt_wm = make_wms()

        # Partner uses the previous generation's AN
        partner_an = current_an
        env = SelfPlayEnv(p_wm, pt_wm, partner_an=partner_an, max_rounds=30)
        current_an = train_agent(p_wm, env, budget)

        # Evaluate: new agent vs previous agent
        random.seed(seed + 100 + gen); torch.manual_seed(seed + 100 + gen)
        p_wm_eval, pt_wm_eval = make_wms()
        env_eval = SelfPlayEnv(p_wm_eval, pt_wm_eval,
                               partner_an=partner_an, max_rounds=30)
        stats = evaluate_agent(current_an, p_wm_eval, env_eval, eval_eps)
        print(f"Own: {stats['own_acc']:.1%}, Other: {stats['other_acc']:.1%}, "
              f"Share: {stats['share_rate']:.0%}, "
              f"Partner shares: {stats['partner_shares']}")
        gen_results.append({"gen": gen, "partner": f"gen_{gen-1}", **stats})

    # Summary
    print(f"\n  {'=' * 75}")
    print(f"  SELF-PLAY EVOLUTION")
    print(f"  {'=' * 75}")
    print(f"  {'Gen':>5} {'Partner':<12} {'Overall':>9} {'Own':>8} {'Other':>8} "
          f"{'P.Share':>8} {'Pt.Share':>9}")
    print(f"  {'─' * 75}")
    for r in gen_results:
        print(f"  {r['gen']:>5} {r['partner']:<12} {r['overall']:>8.1%} "
              f"{r['own_acc']:>7.1%} {r['other_acc']:>7.1%} "
              f"{r['share_rate']:>7.0%} {r['partner_shares']:>9}")

    # Analysis
    print(f"\n  Analysis:")
    first = gen_results[0]
    last = gen_results[-1]

    print(f"  Evolution: Gen 0 → Gen {last['gen']}")
    print(f"    Overall: {first['overall']:.1%} → {last['overall']:.1%}")
    print(f"    Cross-domain: {first['other_acc']:.1%} → {last['other_acc']:.1%}")
    print(f"    Share rate: {first['share_rate']:.0%} → {last['share_rate']:.0%}")

    # Check for cooperative equilibrium
    if last["share_rate"] > 0.5 and last["partner_shares"] > 0:
        print(f"  -> COOPERATIVE EQUILIBRIUM: both sides sharing")
    elif last["share_rate"] < 0.1 and last["partner_shares"] == 0:
        print(f"  -> DEFECTION EQUILIBRIUM: neither side sharing")
    else:
        print(f"  -> MIXED/UNSTABLE: no clear equilibrium")

    # Stability check: compare last 2 generations
    if len(gen_results) >= 3:
        prev = gen_results[-2]
        diff = abs(last["share_rate"] - prev["share_rate"])
        if diff < 0.1:
            print(f"  -> Strategy STABLE (share rate diff: {diff:.0%})")
        else:
            print(f"  -> Strategy UNSTABLE (share rate diff: {diff:.0%})")

    print(f"  {'=' * 75}")
    return gen_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-Play Trust Game")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--eval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.budget, args.generations, args.eval, args.seed)
