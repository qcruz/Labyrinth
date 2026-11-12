"""Diagnostic: check WM channel values for stuck D1 domains.

For Memory, Category, Sequence, Logic — generate one question each,
compute 30-channel vectors for all 5 options, and print which channels
discriminate the correct answer from distractors.
"""
import sys, os, random, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.memory_test import MemoryTestEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.control_env import ControlEnv

# Load WM
ckpt_path = "checkpoints/leading_model.pt"
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
wm = TokenGraphWorldModel()
wm_state = ckpt.get("world_model", ckpt)
wm.load_state_dict(wm_state)
print(f"WM: {len(wm.vocab)} nodes, {len(wm._edges)} edges")

CHANNEL_NAMES = [
    "0:edge_wt", "1:edge_cnt", "2:neighbor", "3:act_spread",
    "4:decay", "5:freq", "6:avg_edge", "7:act_direct",
    "8:hub_score", "9:last_seen", "10:cooc_density", "11:unique_seq",
    "12:bridge", "13:seq_cooc", "14:seq_fwd", "15:seq_bwd",
    "16:fwd_diversity", "17:bwd_diversity", "18:act_edge_wt",
    "19:act_edge_cnt", "20:act_neighbor", "21:act_hub",
    "22:act_cooc", "23:act_bridge", "24:act_seq_cooc",
    "25:peak_fwd", "26:peak_bwd", "27:signed_dir", "28:ctx_member",
    "29:ctrl_id",
]

def diagnose_domain(name, env_cls, difficulty=1):
    print(f"\n{'='*70}")
    print(f"  {name} D1")
    print(f"{'='*70}")

    env = env_cls(difficulty=difficulty)
    ControlEnv.set_tools(env, wm)
    env._use_activated = True
    env.reset()

    # Get the question
    ctx = env.context_tokens
    print(f"Context: {' '.join(ctx[:20])}{'...' if len(ctx)>20 else ''}")

    # Get content options
    opts, correct_idx = env._get_content_options()
    print(f"Options: {opts}")
    print(f"Correct: [{correct_idx}] = {opts[correct_idx]}")

    # Activate context in WM
    wm.activate_context(ctx)

    # Get scoring state (activated path)
    opt_tokens = [[t] for t in opts]
    ctx_t, opt_t = env._get_scoring_state(opt_tokens, context_tokens=ctx)

    if opt_t is None or opt_t.numel() == 0:
        print("  NO WM SIGNAL — opt_t is empty!")
        return

    n_opts, n_ch = opt_t.shape
    print(f"\nRaw channel values ({n_opts} options x {n_ch} channels):")

    # Print per-option channel values
    for i in range(n_opts):
        marker = " <<<CORRECT" if i == correct_idx else ""
        print(f"\n  Option [{i}] = '{opts[i]}'{marker}")
        vals = opt_t[i]
        for ch in range(min(n_ch, len(CHANNEL_NAMES))):
            v = vals[ch].item()
            if v != 0.0:
                print(f"    {CHANNEL_NAMES[ch]:25s} = {v:.4f}")

    # Discriminating channels: where correct > all distractors
    print(f"\n  Channel discrimination (correct vs best distractor):")
    correct_vals = opt_t[correct_idx]
    distractor_vals = torch.cat([opt_t[:correct_idx], opt_t[correct_idx+1:]], dim=0)
    dist_max = distractor_vals.max(dim=0).values
    dist_mean = distractor_vals.mean(dim=0)

    for ch in range(min(n_ch - 1, len(CHANNEL_NAMES))):  # skip ctrl_id
        cv = correct_vals[ch].item()
        dmax = dist_max[ch].item()
        dmean = dist_mean[ch].item()
        if cv > 0 or dmax > 0:
            winner = "CORRECT" if cv > dmax else "DISTRACTOR" if dmax > cv else "TIE"
            gap = cv - dmax
            print(f"    {CHANNEL_NAMES[ch]:25s}  correct={cv:.4f}  dist_max={dmax:.4f}  dist_mean={dmean:.4f}  gap={gap:+.4f}  {winner}")

    # Overall: sum of channels
    correct_sum = correct_vals[:-1].sum().item()
    dist_sums = distractor_vals[:, :-1].sum(dim=1)
    print(f"\n  Channel sum: correct={correct_sum:.4f}, dist_max={dist_sums.max().item():.4f}, dist_mean={dist_sums.mean().item():.4f}")
    correct_rank = (dist_sums >= correct_sum).sum().item() + 1
    print(f"  Correct answer rank by sum: {correct_rank}/{n_opts}")

    # After normalization (what the MLP sees)
    n_data_ch = n_ch - 1
    wm_channels = opt_t[:, :n_data_ch]
    ch_min = wm_channels.min(dim=0, keepdim=True).values
    ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
    norm = (wm_channels - ch_min) / ch_range

    print(f"\n  After min-max normalization (MLP input):")
    correct_norm = norm[correct_idx]
    dist_norm = torch.cat([norm[:correct_idx], norm[correct_idx+1:]], dim=0)
    dist_norm_max = dist_norm.max(dim=0).values

    discriminating = []
    anti_discriminating = []
    for ch in range(n_data_ch):
        cv = correct_norm[ch].item()
        dmax = dist_norm_max[ch].item()
        if cv > 0 or dmax > 0:
            gap = cv - dmax
            if gap > 0.01:
                discriminating.append((CHANNEL_NAMES[ch], gap, cv, dmax))
            elif gap < -0.01:
                anti_discriminating.append((CHANNEL_NAMES[ch], gap, cv, dmax))

    discriminating.sort(key=lambda x: -x[1])
    anti_discriminating.sort(key=lambda x: x[1])

    print(f"  Channels favoring CORRECT ({len(discriminating)}):")
    for name, gap, cv, dmax in discriminating:
        print(f"    {name:25s}  correct={cv:.3f}  dist_max={dmax:.3f}  gap={gap:+.3f}")

    print(f"  Channels favoring DISTRACTOR ({len(anti_discriminating)}):")
    for name, gap, cv, dmax in anti_discriminating:
        print(f"    {name:25s}  correct={cv:.3f}  dist_max={dmax:.3f}  gap={gap:+.3f}")

    # Run 5 more questions and just report rank
    print(f"\n  Quick 5-question rank check:")
    ranks = []
    for trial in range(5):
        env._new_question() if hasattr(env, '_new_question') else env._new_round()
        opts2, cidx2 = env._get_content_options()
        wm.activate_context(env.context_tokens)
        opt_tokens2 = [[t] for t in opts2]
        _, opt_t2 = env._get_scoring_state(opt_tokens2, context_tokens=env.context_tokens)
        if opt_t2 is not None and opt_t2.numel() > 0:
            nd = opt_t2.shape[1] - 1
            wmc = opt_t2[:, :nd]
            ch_min2 = wmc.min(dim=0, keepdim=True).values
            ch_range2 = wmc.max(dim=0, keepdim=True).values - ch_min2 + 1e-8
            norm2 = (wmc - ch_min2) / ch_range2
            scores = norm2.sum(dim=1)
            rank = (scores >= scores[cidx2]).sum().item()
            ranks.append(rank)
            print(f"    Q{trial+1}: '{opts2[cidx2]}' rank={rank}/{len(opts2)} (ctx: {' '.join(env.context_tokens[:8])})")
        else:
            ranks.append(5)
            print(f"    Q{trial+1}: NO SIGNAL")
    avg_rank = sum(ranks) / len(ranks)
    print(f"  Avg rank: {avg_rank:.1f}/5 (1.0=perfect, 3.0=random)")


# Run diagnostics
random.seed(42)
diagnose_domain("Memory", MemoryTestEnv, 1)
diagnose_domain("Category", CategoryMembershipEnv, 1)
diagnose_domain("Sequence", SequenceCompletionEnv, 1)
diagnose_domain("Logic", LogicPuzzleEnv, 1)
diagnose_domain("Equiv", EquivalenceProofEnv, 1)
diagnose_domain("AdvMath", AdvancedMathEnv, 1)
