"""
Test three approaches to give control tokens distinguishable signal.

Option 2: Workflow state encoding — inject phase features into context
Option 3: Learned control embeddings — trainable per-token embeddings
Option 5: WM identity — unique WM neighborhoods, stop zeroing signal

Baseline: compound mode (auto-retrieve + auto-optionState, no control learning)
Tests on FactsQA at Full WM (340 nodes) — 3 seeds × 100 train × 20 eval.
"""

import os
import random
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.control_env import (
    ALL_CONTROL_TOKENS, CTRL_RETRIEVE, CTRL_OPTION_STATE,
)
from src.environments.room_navigation import ROOMS


def log(msg):
    print(msg, flush=True)


def build_full_wm(give_control_identity=False):
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    vocab = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["sandbox", "home", "welcome", "choose"],
        ["solve", "x", "=", "equation", "answer"],
    ]
    for seq in vocab * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])

    if give_control_identity:
        # Give each control token a unique WM neighborhood via
        # distinctive co-occurrence sequences. Repeated to build
        # strong edges.
        identity_seqs = [
            ["retrieve", "search", "find", "lookup", "query", "fetch"],
            ["retrieve", "neighbors", "context", "pull", "gather"],
            ["optionState", "choose", "pick", "select", "decide", "option"],
            ["optionState", "answer", "content", "choice", "respond"],
            ["generate", "write", "compose", "create", "produce", "output"],
            ["generate", "text", "words", "sentence", "draft"],
            ["review", "check", "assess", "evaluate", "quality", "confidence"],
            ["review", "inspect", "verify", "proofread"],
            ["submit", "commit", "send", "finalize", "done", "complete"],
            ["submit", "deliver", "finish", "accept"],
            ["absorb", "learn", "memorize", "store", "remember", "retain"],
            ["absorb", "integrate", "knowledge", "encode"],
            ["skip", "pass", "ignore", "next", "decline", "abstain"],
            ["skip", "bypass", "omit", "continue"],
        ]
        for seq in identity_seqs * 5:
            wm.observe_sequence(seq)

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


# ── Option 2: Workflow state encoding ──

def inject_workflow_state(ctx_t, env):
    """Replace zeroed context with workflow phase features."""
    phase = torch.zeros_like(ctx_t)
    # Encode workflow state in first few dimensions
    phase[0] = 1.0 if env._has_retrieved else 0.0
    phase[1] = min(len(env.working_buffer) / 10.0, 1.0)
    phase[2] = min(env.step_count / 20.0, 1.0)
    phase[3] = 1.0 if env._in_option_state else 0.0
    # Steps this round if available
    if hasattr(env, 'steps_this_round'):
        phase[4] = min(env.steps_this_round / 5.0, 1.0)
    return phase


# ── Option 3: Learned control embeddings ──

class ControlEmbeddings(nn.Module):
    """Trainable embeddings for control tokens, replaces zero option signal."""
    def __init__(self, num_signals=12):
        super().__init__()
        self.embeddings = nn.ParameterDict({
            tok.replace(" ", "_"): nn.Parameter(torch.randn(num_signals) * 0.1)
            for tok in ALL_CONTROL_TOKENS
        })

    def get(self, token_name):
        key = token_name.replace(" ", "_")
        if key in self.embeddings:
            return self.embeddings[key]
        return None


def inject_learned_embeddings(opt_t, options, ctrl_embeds, detach=False):
    """Replace zero option signal with learned embeddings."""
    for i, opt in enumerate(options):
        emb = ctrl_embeds.get(opt)
        if emb is not None:
            opt_t[i] = emb.detach() if detach else emb
    return opt_t


# ── Shared training/eval ──

def get_state(wm, env, variant, ctrl_embeds=None):
    """Get state with variant-specific modifications."""
    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    if variant == "opt5_identity":
        # Option 5: DON'T zero context, DON'T zero control signal
        # Use real WM state for everything
        ctx_t, opt_t = wm.get_compact_state_structured(
            env.get_option_tokens(), context_tokens=env.context_tokens)
    else:
        ctx_t, opt_t = wm.get_compact_state_structured(
            env.get_option_tokens(), context_tokens=env.get_context_tokens())

    if variant == "opt2_workflow" and not env._in_option_state:
        ctx_t = inject_workflow_state(ctx_t, env)

    if variant == "opt3_learned" and not env._in_option_state and ctrl_embeds:
        opt_t = inject_learned_embeddings(opt_t, env.options, ctrl_embeds)

    return ctx_t, opt_t


def ppo_update(an, ctxs, opts_list, actions, lps, advs, rets, corrects,
               option_names_list=None, ctrl_embeds=None):
    """PPO update with optional learned control embeddings."""
    if not actions:
        return
    by_width = {}
    for t in range(len(actions)):
        n = opts_list[t].shape[0]
        by_width.setdefault(n, []).append(t)

    all_advs = torch.tensor(advs)
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    optimizer = getattr(an, '_optimizer', None)
    if optimizer is None:
        return

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0
        for width, indices in by_width.items():
            ctx_b = torch.stack([ctxs[i] for i in indices])
            opt_b = torch.stack([opts_list[i] for i in indices]).detach().clone()

            # Re-inject learned embeddings with fresh graph connection
            if ctrl_embeds and option_names_list:
                for b_idx, orig_idx in enumerate(indices):
                    names = option_names_list[orig_idx]
                    if names:
                        for j, name in enumerate(names):
                            emb = ctrl_embeds.get(name)
                            if emb is not None:
                                opt_b[b_idx, j] = emb  # fresh param, new graph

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
            if ctrl_embeds:
                torch.nn.utils.clip_grad_norm_(ctrl_embeds.parameters(), 0.5)
            optimizer.step()


def train_and_eval(wm, an, env, variant, train_eps=100, eval_eps=20):
    """Train and eval with a specific variant."""
    ctrl_embeds = None
    extra_params = []

    if variant == "opt3_learned":
        ctrl_embeds = ControlEmbeddings(num_signals=wm.compact_num_signals())
        extra_params = list(ctrl_embeds.parameters())

    all_params = list(an.parameters()) + extra_params
    optimizer = torch.optim.Adam(all_params, lr=3e-4)
    an._optimizer = optimizer

    for ep in range(train_eps):
        env.reset()
        wm.reset_memory()
        done = False
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        option_names_list = []  # store option names for learned embedding re-injection

        while not done:
            ctx_t, opt_t = get_state(wm, env, variant, ctrl_embeds)

            # Store option names for this step (needed for opt3 PPO re-injection)
            if variant == "opt3_learned" and not env._in_option_state:
                option_names_list.append(list(env.options))
            else:
                option_names_list.append(None)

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

        # GAE
        gae, nv = 0.0, 0.0
        advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae)
            rets.insert(0, gae + vals[t])
            nv = vals[t]

        ppo_update(an, ctxs, opts_list, actions, lps, advs, rets, corrects,
                   option_names_list=option_names_list,
                   ctrl_embeds=ctrl_embeds if variant == "opt3_learned" else None)

    # ── Eval (greedy) ──
    correct_count = 0
    total_count = 0
    total_reward = 0.0
    total_steps = 0
    control_usage = {}

    for ep in range(eval_eps):
        env.reset()
        wm.reset_memory()
        done = False

        while not done:
            ctx_t, opt_t = get_state(wm, env, variant, ctrl_embeds)
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()

            opts = env.options
            if action < len(opts):
                chosen = opts[action]
                if chosen in ALL_CONTROL_TOKENS:
                    control_usage[chosen] = control_usage.get(chosen, 0) + 1

            obs, reward, done, info = env.step(action)
            total_reward += reward
            total_steps += 1

            if done:
                if info.get("accuracy") is not None:
                    correct_count += int(
                        info["accuracy"] * max(info.get("total_count", 1), 1))
                    total_count += max(info.get("total_count", 1), 1)

    accuracy = correct_count / max(total_count, 1)
    return {
        "accuracy": round(accuracy * 100, 1),
        "avg_reward": round(total_reward / max(eval_eps, 1), 2),
        "avg_steps": round(total_steps / max(eval_eps, 1), 1),
        "control_usage": control_usage,
    }


def main():
    log("=" * 60)
    log("  CONTROL TOKEN SIGNAL COMPARISON")
    log("  FactsQA @ Full WM (340 nodes)")
    log("  3 seeds x 4 variants x 100 train x 20 eval")
    log("=" * 60)

    variants = [
        ("Compound (baseline)", "compound", False),
        ("Opt2: Workflow State", "opt2_workflow", False),
        ("Opt3: Learned Embeds", "opt3_learned", False),
        ("Opt5: WM Identity",   "opt5_identity", True),
    ]

    seeds = [42, 123, 999]

    for vname, variant, needs_identity_wm in variants:
        accs = []
        ctrl_counts = {}
        t0 = time.time()

        for seed in seeds:
            random.seed(seed)
            torch.manual_seed(seed)
            wm = build_full_wm(give_control_identity=needs_identity_wm)
            an = build_an(wm)
            env = FactsQAEnv(difficulty=3)
            env.set_tools(wm, an=an)

            # For opt5, don't register control tokens as zero-signal
            if variant == "opt5_identity":
                # Undo the zero registration so WM uses natural signal
                if hasattr(wm, '_control_tokens'):
                    wm._control_tokens.clear()

            result = train_and_eval(wm, an, env, variant,
                                    train_eps=100, eval_eps=20)
            accs.append(result["accuracy"])
            for k, v in result["control_usage"].items():
                ctrl_counts[k] = ctrl_counts.get(k, 0) + v

        elapsed = time.time() - t0
        avg_acc = sum(accs) / len(accs)
        ctrl_str = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl_counts.items()))
        log(f"\n  {vname}:")
        log(f"    Accuracy: {accs}  avg={avg_acc:.1f}%")
        log(f"    Controls: {ctrl_str}")
        log(f"    Time: {elapsed:.1f}s")

    log(f"\n{'=' * 60}")
    log("  DONE")
    log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
