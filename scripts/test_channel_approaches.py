#!/usr/bin/env python3
"""Test 4 approaches to learned WM channel weighting.

Usage:
  python3 -u scripts/test_channel_approaches.py --approach 1
  python3 -u scripts/test_channel_approaches.py --approach 2
  python3 -u scripts/test_channel_approaches.py --approach 3
  python3 -u scripts/test_channel_approaches.py --approach 4

Run all 4 in parallel:
  for i in 1 2 3 4; do python3 -u scripts/test_channel_approaches.py --approach $i > logs/approach_${i}.log 2>&1 & done

Each approach:
- TokenMath D1 only (96% WM ceiling, clearest signal)
- 20 epochs, fresh AN, enriched WM
- Saves checkpoint to checkpoints/channel_approach_{N}.pt
- Reports: last epoch acc, % above random, control counts/combos

Approaches:
  1. Channel-accuracy features: richer input features (range, entropy, gap)
     to the weight head instead of variance
  2. Dedicated scoring network: Linear(13,32)->ReLU->Linear(32,1) per option,
     learns nonlinear channel->score mapping
  3. Rank control token: evaluate uses WM channel scores (learned weights)
     instead of AN logits to eliminate weakest option before submit
  4. Two-pass blend: WM score + AN logits blended with learned alpha
"""

import sys, os, argparse, random, time, math
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update,
)
from scripts.train_incremental import build_wm_enriched
from src.environments.token_math import TokenMathEnv

EPOCHS = 20
BATCH_SIZE = 5
RANDOM_BASELINE = 0.20


# ── Scoring modules ──────────────────────────────────────────────────

class Approach1_FeatureWeights(nn.Module):
    """Channel weight head with richer input features.

    Instead of per-channel variance (which doesn't distinguish good channels),
    compute per-channel: range, entropy, max-vs-mean gap across options.
    These 3 features x 13 channels = 39-dim input.
    """
    def __init__(self):
        super().__init__()
        # 3 features per channel: range, entropy, max-vs-mean gap
        self.head = nn.Sequential(
            nn.Linear(39, 64),
            nn.ReLU(),
            nn.Linear(64, 13),
            nn.Sigmoid(),
        )

    def compute_features(self, norm_channels):
        """Compute rich features from normalized channels. (N, 13) -> (39,)"""
        # Per-channel range across options
        ch_range = norm_channels.max(dim=0).values - norm_channels.min(dim=0).values  # (13,)

        # Per-channel entropy (treat normalized values as probabilities)
        # Softmax across options per channel to get distribution
        probs = F.softmax(norm_channels * 5.0, dim=0)  # sharpen a bit
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=0)  # (13,)

        # Per-channel max-vs-mean gap
        ch_max = norm_channels.max(dim=0).values
        ch_mean = norm_channels.mean(dim=0)
        gap = ch_max - ch_mean  # (13,)

        return torch.cat([ch_range, entropy, gap])  # (39,)

    def forward(self, norm_channels, opt_t, ctx_t):
        """Score options using learned channel weights from rich features."""
        features = self.compute_features(norm_channels).unsqueeze(0)  # (1, 39)
        weights = self.head(features).squeeze(0)  # (13,)
        return (norm_channels * weights).sum(dim=-1)  # (N,)

    def train_step(self, norm_channels_batch, targets):
        """CE loss on weighted channel scores. Returns loss tensor."""
        batch_size = norm_channels_batch.shape[0]
        all_scores = []
        for i in range(batch_size):
            features = self.compute_features(norm_channels_batch[i]).unsqueeze(0)
            weights = self.head(features).squeeze(0)
            scores = (norm_channels_batch[i] * weights).sum(dim=-1)
            all_scores.append(scores)
        scores_batch = torch.stack(all_scores)
        return F.cross_entropy(scores_batch, targets)


class Approach2_ScoringNetwork(nn.Module):
    """Dedicated per-option scoring network.

    Takes 13 normalized WM channels per option, outputs a scalar score.
    Shared weights across all options — learns a nonlinear function from
    channel values to "how good is this option".
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(13, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, norm_channels, opt_t, ctx_t):
        """Score each option independently. (N, 13) -> (N,)"""
        return self.net(norm_channels).squeeze(-1)

    def train_step(self, norm_channels_batch, targets):
        """CE loss on per-option scores. (B, N, 13) -> loss"""
        scores = self.net(norm_channels_batch).squeeze(-1)  # (B, N)
        return F.cross_entropy(scores, targets)


class Approach3_RankElimination(nn.Module):
    """WM-channel-based rank scorer for evaluate control token.

    Same architecture as Approach 1 (feature weights) but used in evaluate
    to eliminate the worst option, not in submit. Submit uses plain
    normalized channel sum. The learned part is WHICH option to remove.
    """
    def __init__(self):
        super().__init__()
        # Scoring network for ranking/elimination (same as Approach 2)
        self.rank_net = nn.Sequential(
            nn.Linear(13, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, norm_channels, opt_t, ctx_t):
        """Submit scorer: plain normalized channel sum (no learned weights).
        The learning happens in evaluate, not submit."""
        return norm_channels.sum(dim=-1)

    def rank_scores(self, norm_channels):
        """Rank scorer for evaluate: learned per-option scores."""
        return self.rank_net(norm_channels).squeeze(-1)

    def train_step(self, norm_channels_batch, targets):
        """CE loss — train the rank network to identify correct option."""
        scores = self.rank_net(norm_channels_batch).squeeze(-1)
        return F.cross_entropy(scores, targets)


class Approach4_TwoPassBlend(nn.Module):
    """Blend WM channel scores with AN policy logits via learned alpha.

    Submit computes: score = sigmoid(alpha) * wm_score + (1-sigmoid(alpha)) * an_score
    Alpha is a learned parameter trained via CE loss.
    """
    def __init__(self):
        super().__init__()
        # Learned blend parameter (initialized to 0 = 50/50 blend)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))
        # Small network for WM channel scoring (same as Approach 2)
        self.wm_scorer = nn.Sequential(
            nn.Linear(13, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, norm_channels, opt_t, ctx_t):
        """Blend WM scores with AN logits at inference."""
        wm_scores = self.wm_scorer(norm_channels).squeeze(-1)  # (N,)
        # AN logits not available at inference in this callback —
        # store them from the last forward pass
        if hasattr(self, '_last_an_logits') and self._last_an_logits is not None:
            an_scores = self._last_an_logits
            # Normalize both to same scale
            wm_norm = (wm_scores - wm_scores.mean()) / (wm_scores.std() + 1e-8)
            an_norm = (an_scores - an_scores.mean()) / (an_scores.std() + 1e-8)
            alpha = torch.sigmoid(self.alpha_raw)
            return alpha * wm_norm + (1 - alpha) * an_norm
        return wm_scores

    def train_step(self, norm_channels_batch, targets, an_logits_batch=None):
        """CE loss on blended scores."""
        wm_scores = self.wm_scorer(norm_channels_batch).squeeze(-1)  # (B, N)
        if an_logits_batch is not None:
            wm_norm = (wm_scores - wm_scores.mean(dim=-1, keepdim=True)) / (wm_scores.std(dim=-1, keepdim=True) + 1e-8)
            an_norm = (an_logits_batch - an_logits_batch.mean(dim=-1, keepdim=True)) / (an_logits_batch.std(dim=-1, keepdim=True) + 1e-8)
            alpha = torch.sigmoid(self.alpha_raw)
            scores = alpha * wm_norm + (1 - alpha) * an_norm
        else:
            scores = wm_scores
        return F.cross_entropy(scores, targets)


# ── Training helpers ─────────────────────────────────────────────────

def normalize_channels(wm_channels):
    """Per-channel min-max normalization across options. (N, 13) -> (N, 13)"""
    ch_min = wm_channels.min(dim=0, keepdim=True).values
    ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
    return (wm_channels - ch_min) / ch_range


def normalize_channels_batched(wm_channels):
    """Per-channel min-max normalization, batched. (B, N, 13) -> (B, N, 13)"""
    ch_min = wm_channels.min(dim=1, keepdim=True).values
    ch_range = wm_channels.max(dim=1, keepdim=True).values - ch_min + 1e-8
    return (wm_channels - ch_min) / ch_range


def train_scorer(scorer, submit_samples, optimizer, an=None, approach=0):
    """Train the scoring module on submit samples via CE loss."""
    if not submit_samples:
        return 0.0

    # Group by option width
    by_width = {}
    for ctx_t, opt_t, cidx in submit_samples:
        if cidx < 0 or cidx >= opt_t.shape[0]:
            continue
        n = opt_t.shape[0]
        by_width.setdefault(n, []).append((ctx_t, opt_t, cidx))

    total_loss = 0.0
    total_n = 0
    for width, samples in by_width.items():
        opt_b = torch.stack([s[1] for s in samples])
        tgt_b = torch.tensor([s[2] for s in samples], dtype=torch.long)
        wm_channels = opt_b[:, :, :13]
        norm_ch = normalize_channels_batched(wm_channels)

        if approach == 4 and an is not None:
            # Get AN logits for blend
            ctx_b = torch.stack([s[0] for s in samples])
            with torch.no_grad():
                logits, _ = an((ctx_b, opt_b))
            loss = scorer.train_step(norm_ch, tgt_b, an_logits_batch=logits.detach())
        else:
            loss = scorer.train_step(norm_ch, tgt_b)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(scorer.parameters(), 0.5)
        optimizer.step()

        total_loss += loss.item() * len(samples)
        total_n += len(samples)

    return total_loss / max(total_n, 1)


def collect_with_an_logits(wm, an, env, batch_size=5):
    """Like collect_episodes but also stores AN logits for Approach 4."""
    all_steps = []
    submit_samples = []
    submit_logits = []  # AN logits at submit time for Approach 4
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    combo_counts = Counter()

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects, nov_targets = \
            [], [], [], [], [], [], [], []
        current_combo = []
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
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            nov_targets.append(None)
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)

            if "control" in info:
                ctrl = info["control"]
                control_counts[ctrl] += 1
                current_combo.append(ctrl)
                if ctrl == "submit":
                    combo_counts["->".join(current_combo)] += 1
                    current_combo = []
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1
            if "submit_data" in info:
                sd = info["submit_data"]
                submit_samples.append((sd["ctx_t"], sd["opt_t"], sd["correct_idx"]))
                # Get AN logits on the answer options for Approach 4
                with torch.no_grad():
                    sl, _ = an((sd["ctx_t"], sd["opt_t"]))
                submit_logits.append(sl.detach())

        if not rews:
            continue

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t], None))

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc, control_counts, combo_counts, submit_samples, submit_logits


# ── Approach 3: patched evaluate ─────────────────────────────────────

def patch_evaluate_for_approach3(env, scorer):
    """Replace evaluate's AN-logit scoring with learned WM-channel scoring."""
    import types

    original_do_evaluate = env._do_evaluate

    def patched_evaluate(self, info):
        if not self._pending_answers or not self._wm:
            info["evaluate_empty"] = True
            return -0.1

        candidates = self._pending_answers["candidates"]
        if len(candidates) <= 1:
            info["evaluate_too_few"] = True
            return -0.1

        question_ctx = self._pre_option_context
        opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
        ctx_t, opt_t = self._wm.get_compact_state_structured(
            opt_tokens, context_tokens=question_ctx)

        if opt_t is not None and opt_t.numel() > 0:
            wm_channels = opt_t[:, :13]
            norm_ch = normalize_channels(wm_channels)
            with torch.no_grad():
                rank_scores = scorer.rank_scores(norm_ch)
            worst_idx = rank_scores.argmin().item()
        else:
            worst_idx = 0

        removed_token = candidates[worst_idx]
        old_correct_idx = self._pending_answers["correct_idx"]
        new_candidates = [c for i, c in enumerate(candidates) if i != worst_idx]

        if worst_idx == old_correct_idx:
            new_correct_idx = -1
        elif worst_idx < old_correct_idx:
            new_correct_idx = old_correct_idx - 1
        else:
            new_correct_idx = old_correct_idx

        self._pending_answers["candidates"] = new_candidates
        self._pending_answers["correct_idx"] = new_correct_idx

        new_ctx = []
        removed = False
        for t in self.context_tokens:
            if t == removed_token and not removed:
                removed = True
                continue
            new_ctx.append(t)
        self.context_tokens = new_ctx

        info["evaluate_removed"] = removed_token
        info["evaluate_remaining"] = len(new_candidates)
        return 0.0

    env._do_evaluate = types.MethodType(patched_evaluate, env)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--approach", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    approach = args.approach
    epochs = args.epochs

    print(f"=== Approach {approach} — Channel Weighting Test ===")
    print(f"Domain: TokenMath D1 | Epochs: {epochs} | Random baseline: {RANDOM_BASELINE:.0%}")

    names = {
        1: "Channel-accuracy features (range/entropy/gap)",
        2: "Dedicated scoring network (MLP per option)",
        3: "Rank elimination (learned WM-channel evaluate)",
        4: "Two-pass blend (WM + AN with learned alpha)",
    }
    print(f"Method: {names[approach]}\n")

    random.seed(42); torch.manual_seed(42)

    # Build WM and AN
    wm = build_wm_enriched()
    an = build_an(wm)

    # Main PPO optimizer (excludes channel_weight_head which we won't use)
    cw_params = set(id(p) for p in an.channel_weight_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in cw_params]
    ppo_optimizer = torch.optim.Adam(main_params, lr=5e-4)

    # Create scoring module for this approach
    if approach == 1:
        scorer = Approach1_FeatureWeights()
    elif approach == 2:
        scorer = Approach2_ScoringNetwork()
    elif approach == 3:
        scorer = Approach3_RankElimination()
    elif approach == 4:
        scorer = Approach4_TwoPassBlend()

    scorer_optimizer = torch.optim.Adam(scorer.parameters(), lr=0.01)

    # Build environment
    env = TokenMathEnv(difficulty=1)
    controls = {"optionState", "submit"}
    if approach == 3:
        controls.add("evaluate")
    env.set_tools(wm, an=an)
    env._enabled_controls = set(controls)

    # Set submit scorer on env (all approaches use the scorer callback)
    env._submit_scorer = lambda nc, ot, ct: scorer(nc, ot, ct)

    # Approach 3: also patch evaluate to use learned WM-channel scoring
    if approach == 3:
        patch_evaluate_for_approach3(env, scorer)

    # Approach 4: wire AN logits into scorer before each submit
    if approach == 4:
        original_submit = env._do_submit

        import types

        def submit_with_logits(self, info):
            # Before submit, compute AN logits on pending answers and cache them
            if self._pending_answers and self._an and self._wm:
                candidates = self._pending_answers["candidates"]
                question_ctx = self._pre_option_context
                opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
                ctx_t, opt_t = self._wm.get_compact_state_structured(
                    opt_tokens, context_tokens=question_ctx)
                if opt_t is not None:
                    with torch.no_grad():
                        logits, _ = self._an((ctx_t, opt_t))
                    scorer._last_an_logits = logits
                else:
                    scorer._last_an_logits = None
            return original_submit(info)

        env._do_submit = types.MethodType(submit_with_logits, env)

    print(f"Controls: {sorted(controls)}")
    print(f"Scorer params: {sum(p.numel() for p in scorer.parameters())}")
    print()

    # Training loop
    t0 = time.time()
    accs = []
    for ep in range(1, epochs + 1):
        steps, acc, ctrl_counts, combo_counts, submit_samples, submit_logits = \
            collect_with_an_logits(wm, an, env, batch_size=BATCH_SIZE)

        # PPO update for AN workflow learning
        ppo_update(an, steps, ppo_optimizer, entropy_coeff=0.15)

        # Train scorer on submit samples
        if approach == 4:
            # Approach 4 needs AN logits alongside submit samples
            # Pair them up
            paired = list(zip(submit_samples, submit_logits)) if submit_logits else []
            # Train with logits
            scorer_loss = 0.0
            if paired:
                by_width = {}
                for (ctx_t, opt_t, cidx), sl in paired:
                    if cidx < 0 or cidx >= opt_t.shape[0]:
                        continue
                    n = opt_t.shape[0]
                    by_width.setdefault(n, []).append((ctx_t, opt_t, cidx, sl))

                total_loss = 0.0
                total_n = 0
                for width, samples in by_width.items():
                    opt_b = torch.stack([s[1] for s in samples])
                    tgt_b = torch.tensor([s[2] for s in samples], dtype=torch.long)
                    logits_b = torch.stack([s[3] for s in samples])
                    wm_channels = opt_b[:, :, :13]
                    norm_ch = normalize_channels_batched(wm_channels)
                    loss = scorer.train_step(norm_ch, tgt_b, an_logits_batch=logits_b)
                    scorer_optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(scorer.parameters(), 0.5)
                    scorer_optimizer.step()
                    total_loss += loss.item() * len(samples)
                    total_n += len(samples)
                scorer_loss = total_loss / max(total_n, 1)
        else:
            scorer_loss = train_scorer(scorer, submit_samples, scorer_optimizer,
                                       an=an, approach=approach)

        accs.append(acc)
        above_random = acc - RANDOM_BASELINE

        ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(ctrl_counts.items()))
        top_combos = combo_counts.most_common(3)
        combo_str = " | ".join(f"{c}:{n}" for c, n in top_combos) if top_combos else "(none)"

        # Approach 4: report alpha
        extra = ""
        if approach == 4:
            alpha = torch.sigmoid(scorer.alpha_raw).item()
            extra = f" alpha={alpha:.3f}"

        print(f"  ep {ep:3d}: acc={acc:.0%} (+{above_random:+.0%} vs random)"
              f" loss={scorer_loss:.3f}{extra}"
              f" | {ctrl_str} | {combo_str}"
              f" [{time.time()-t0:.0f}s]", flush=True)

    # Summary
    print(f"\n{'='*60}")
    print(f"Approach {approach}: {names[approach]}")
    print(f"  Last epoch:  {accs[-1]:.1%}")
    print(f"  Above random: {accs[-1] - RANDOM_BASELINE:+.1%}")
    print(f"  Best epoch:  {max(accs):.1%} (ep {accs.index(max(accs))+1})")
    print(f"  Avg (last 5): {sum(accs[-5:])/5:.1%}")
    print(f"  Time: {time.time()-t0:.0f}s")

    # Trend: first half vs second half
    half = len(accs) // 2
    first_half = sum(accs[:half]) / half if half > 0 else 0
    second_half = sum(accs[half:]) / (len(accs) - half) if len(accs) - half > 0 else 0
    print(f"  Trend: first half={first_half:.1%}, second half={second_half:.1%}, delta={second_half-first_half:+.1%}")

    # Save checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/channel_approach_{approach}.pt"
    torch.save({
        "approach": approach,
        "an_state": an.state_dict(),
        "scorer_state": scorer.state_dict(),
        "ppo_opt_state": ppo_optimizer.state_dict(),
        "scorer_opt_state": scorer_optimizer.state_dict(),
        "epoch": epochs,
        "accs": accs,
    }, ckpt_path)
    print(f"  Saved: {ckpt_path}")


if __name__ == "__main__":
    main()
