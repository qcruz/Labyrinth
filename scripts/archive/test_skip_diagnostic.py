#!/usr/bin/env python3
"""Skip-testing diagnostic: isolate each control token's impact.

Runs the same D2 problems under multiple conditions where specific
control tokens are "silenced" — they still appear in options and the
AN can select them, but they don't modify context. Measures each
token's actual contribution vs its step cost.

Conditions:
  1. Full        — all tokens functional
  2. Skip-decompose — decompose no-ops (still selectable)
  3. Skip-review    — review no-ops (still selectable)
  4. Skip-both      — both no-op
  5. No-enrichment  — only optionState + submit available

Per-question logs: control sequence, context length at submit,
tokens that would have been added/removed, confidence, correct/incorrect.
"""

import sys, os, random, copy
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains, generate_proof_sequences,
    generate_property_sequences,
)


def build_wm(scale="medium"):
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    if scale == "small":
        data += generate_equivalence_chains(500, difficulty=2, max_val=20)
        data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
        data += generate_property_sequences(max_val=20, count=100)
    elif scale == "medium":
        data += generate_equivalence_chains(2000, difficulty=2, max_val=50)
        data += generate_proof_sequences(2000, max_val=50, ops=["+", "-", "*"])
        data += generate_property_sequences(max_val=50, count=500)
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


class OneHopOnly(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_one_hop()


class SkipDecompose(OneHopOnly):
    """Decompose is selectable but doesn't modify context."""
    def step(self, action):
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        if chosen == "decompose":
            # Log what would have been added, but don't add it
            self.step_count += 1
            info = {"control": "decompose", "step": self.step_count,
                    "correct": False, "confidence": 0.5,
                    "decompose_skipped": True}
            done = self.step_count >= self.max_steps
            if done:
                info["timeout"] = True
                self._on_done(info)
            if not done:
                self._refresh_options()
            return torch.zeros(self.OBS_SIZE), 0.0, done, info
        return super().step(action)


class SkipReview(OneHopOnly):
    """Review is selectable but doesn't modify context."""
    def step(self, action):
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        if chosen == "review":
            self.step_count += 1
            info = {"control": "review", "step": self.step_count,
                    "correct": False, "confidence": 0.5,
                    "review_skipped": True, "review_filtered": 0}
            done = self.step_count >= self.max_steps
            if done:
                info["timeout"] = True
                self._on_done(info)
            if not done:
                self._refresh_options()
            return torch.zeros(self.OBS_SIZE), 0.0, done, info
        return super().step(action)


class SkipBoth(OneHopOnly):
    """Both decompose and review are selectable but don't modify context."""
    def step(self, action):
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        if chosen == "decompose":
            self.step_count += 1
            info = {"control": "decompose", "step": self.step_count,
                    "correct": False, "confidence": 0.5,
                    "decompose_skipped": True}
            done = self.step_count >= self.max_steps
            if done:
                info["timeout"] = True
                self._on_done(info)
            if not done:
                self._refresh_options()
            return torch.zeros(self.OBS_SIZE), 0.0, done, info
        if chosen == "review":
            self.step_count += 1
            info = {"control": "review", "step": self.step_count,
                    "correct": False, "confidence": 0.5,
                    "review_skipped": True, "review_filtered": 0}
            done = self.step_count >= self.max_steps
            if done:
                info["timeout"] = True
                self._on_done(info)
            if not done:
                self._refresh_options()
            return torch.zeros(self.OBS_SIZE), 0.0, done, info
        return super().step(action)


def collect_detailed(wm, an, env, batch_size=10):
    """Collect episodes with detailed per-question logging."""
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    question_logs = []

    for _ in range(batch_size):
        env.reset(); wm.reset_memory(); done = False
        q_controls = []  # sequence of controls chosen
        q_ctx_len_at_submit = 0

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                action = logits[:len(env.options)].argmax().item()

            obs, reward, done, info = env.step(action)

            ctrl = info.get("control", "")
            if ctrl:
                control_counts[ctrl] += 1
                q_controls.append(ctrl)

            if ctrl == "submit":
                q_ctx_len_at_submit = len(env.context_tokens)

            if info.get("content_selected") is not None:
                total_attempts += 1
                correct = info.get("correct", False)
                if correct:
                    total_correct += 1
                question_logs.append({
                    "correct": correct,
                    "controls": list(q_controls),
                    "ctx_len_at_submit": q_ctx_len_at_submit,
                    "confidence": info.get("confidence", 0.5),
                    "n_decompose": q_controls.count("decompose"),
                    "n_review": q_controls.count("review"),
                    "n_steps": len(q_controls),
                })
                q_controls = []

    acc = total_correct / max(total_attempts, 1)
    return acc, control_counts, question_logs


def ppo_update_simple(an, wm, env, optimizer, n_eps=5, ent=0.08):
    """Quick PPO update for training."""
    all_steps = []
    for _ in range(n_eps):
        ctxs, opts_list, actions, lps, vals, rews, corrects = [], [], [], [], [], [], []
        content_steps = []
        env.reset(); wm.reset_memory(); done = False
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
            ctxs.append(ctx_t.clone()); opts_list.append(opt_t.clone())
            actions.append(action.item()); lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward); corrects.append(1.0 if info.get("correct", False) else 0.0)
            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx, c_opts = info["_content_ctx"], info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_action = c_logits.argmax().item()
                    c_dist = torch.distributions.Categorical(F.softmax(c_logits, dim=-1))
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                content_steps.append((len(rews)-1, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))
        if not rews:
            continue
        for ins_idx, c_ctx, c_opts, c_act, c_lp, c_val, c_ci in reversed(content_steps):
            pos = ins_idx + 1
            ctxs.insert(pos, c_ctx); opts_list.insert(pos, c_opts)
            actions.insert(pos, c_act); lps.insert(pos, c_lp)
            vals.insert(pos, c_val); rews.insert(pos, rews[ins_idx])
            corrects.insert(pos, 1.0 if c_act == c_ci else 0.0)
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))

    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)
    all_advs_t = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs_t.mean(), all_advs_t.std() + 1e-8
    for _ in range(2):
        total_loss = torch.tensor(0.0); total_steps = 0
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
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)
            ppo_loss = (-torch.min(ratio * adv_b,
                        torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_b)
                        - ent * dist.entropy().mean())
            mean_conf = conf.mean(dim=-1) if conf.dim() > 1 else conf
            bce = F.binary_cross_entropy(mean_conf, corr_b)
            total_loss = total_loss + (ppo_loss + 0.5 * bce) * len(steps)
            total_steps += len(steps)
        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def fmt_controls(counts):
    total = sum(counts.values())
    if total == 0:
        return "(none)"
    return " ".join(f"{c}={counts[c]/total*100:.0f}%" for c in sorted(counts.keys()))


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM (medium)...")
    wm = build_wm("medium")
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Train a shared AN on D2 with all enrichment tokens
    print("\nTraining shared AN (20 eps)...")
    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    env_train = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                           enabled_controls=["decompose", "review", "optionState", "submit"])
    env_train.set_tools(wm, an=an)

    for ep in range(20):
        ppo_update_simple(an, wm, env_train, optimizer, n_eps=5,
                          ent=0.12 if ep < 10 else 0.06)
    print("Training done.\n")

    # Save trained state
    trained_state = copy.deepcopy(an.state_dict())

    # ── Run skip-test conditions ──
    conditions = [
        ("Full (all functional)", OneHopOnly,
         ["decompose", "review", "optionState", "submit"]),
        ("Skip-decompose", SkipDecompose,
         ["decompose", "review", "optionState", "submit"]),
        ("Skip-review", SkipReview,
         ["decompose", "review", "optionState", "submit"]),
        ("Skip-both", SkipBoth,
         ["decompose", "review", "optionState", "submit"]),
        ("No-enrichment", OneHopOnly,
         ["optionState", "submit"]),
    ]

    n_eval = 20  # episodes per condition
    all_results = {}

    print(f"{'='*70}")
    print(f"SKIP-TESTING DIAGNOSTIC ({n_eval} episodes per condition)")
    print(f"{'='*70}\n")

    for label, env_cls, controls in conditions:
        # Reload trained AN
        an.load_state_dict(copy.deepcopy(trained_state))
        env_eval = env_cls(difficulty=2, max_rounds=20, max_steps_per_round=8,
                           enabled_controls=controls)
        env_eval.set_tools(wm, an=an)

        acc, counts, logs = collect_detailed(wm, an, env_eval, batch_size=n_eval)

        # Compute stats from logs
        avg_steps = sum(l["n_steps"] for l in logs) / max(len(logs), 1)
        avg_ctx_len = sum(l["ctx_len_at_submit"] for l in logs) / max(len(logs), 1)
        avg_conf = sum(l["confidence"] for l in logs) / max(len(logs), 1)
        avg_decompose = sum(l["n_decompose"] for l in logs) / max(len(logs), 1)
        avg_review = sum(l["n_review"] for l in logs) / max(len(logs), 1)

        all_results[label] = {
            "acc": acc, "counts": counts, "logs": logs,
            "avg_steps": avg_steps, "avg_ctx_len": avg_ctx_len,
            "avg_conf": avg_conf, "avg_decompose": avg_decompose,
            "avg_review": avg_review,
        }

        print(f"  {label:30s}  acc={acc:.1%}  steps={avg_steps:.1f}  "
              f"ctx_len={avg_ctx_len:.1f}  conf={avg_conf:.2f}")
        print(f"    {fmt_controls(counts)}")
        print(f"    avg decompose/q: {avg_decompose:.1f}  avg review/q: {avg_review:.1f}")
        print()

    # Summary comparison
    print(f"\n{'='*70}")
    print("IMPACT ANALYSIS")
    print(f"{'='*70}")
    full_acc = all_results["Full (all functional)"]["acc"]
    for label in all_results:
        r = all_results[label]
        delta = r["acc"] - full_acc
        marker = "  <-- baseline" if label == "Full (all functional)" else ""
        print(f"  {label:30s}  {r['acc']:.1%}  ({delta:+.1%}){marker}")

    # Decompose impact = Full - SkipDecompose
    dec_impact = full_acc - all_results["Skip-decompose"]["acc"]
    rev_impact = full_acc - all_results["Skip-review"]["acc"]
    both_impact = full_acc - all_results["Skip-both"]["acc"]
    enrich_impact = full_acc - all_results["No-enrichment"]["acc"]

    print(f"\n  Decompose contribution:  {dec_impact:+.1%}")
    print(f"  Review contribution:     {rev_impact:+.1%}")
    print(f"  Combined contribution:   {both_impact:+.1%}")
    print(f"  Total enrichment value:  {enrich_impact:+.1%}")
    print(f"  Interaction effect:      {both_impact - dec_impact - rev_impact:+.1%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
