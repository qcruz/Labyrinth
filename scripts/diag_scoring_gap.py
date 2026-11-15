#!/usr/bin/env python3
"""Diagnose why scoring AN works in isolation but fails during training.

Runs a few episodes like collect_episodes does, but prints detailed info
about each submit: WM activation state, scoring AN logits, correct answer,
and whether the scoring AN picked correctly.
"""
import sys, os, torch, random
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_wm, build_an
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.category_membership import CategoryMembershipEnv

CKPT_PATH = "checkpoints/incremental_v29_3opt_d1.pt"
USE_ACTIVATED = True

def main():
    ckpt = torch.load(CKPT_PATH, weights_only=False)

    # Build WM from checkpoint
    from src.world_model.token_graph_world_model import TokenGraphWorldModel
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ckpt["wm_state"])
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Build policy AN and scoring AN
    an = build_an(wm, use_activated=USE_ACTIVATED)
    scoring_an = build_an(wm, use_activated=USE_ACTIVATED)

    an.load_state_dict(ckpt["an_state"], strict=False)
    if "scoring_an_state" in ckpt:
        scoring_an.load_state_dict(ckpt["scoring_an_state"], strict=False)

    print(f"Loaded epoch {ckpt['epoch']}")

    ENABLED_CONTROLS = {"optionState", "submit", "decompose", "review", "evaluate", "absorb", "retrieve", "generate"}

    test_envs = [
        ("FactsQA", FactsQAEnv(difficulty=1, max_rounds=5)),
        ("GapDetect", GapDetectionEnv(difficulty=1, max_rounds=5)),
        ("TokenMath", TokenMathEnv(difficulty=1, max_rounds=5)),
        ("Category", CategoryMembershipEnv(difficulty=1, max_rounds=5)),
    ]

    for env_name, env in test_envs:
        print(f"\n{'='*60}")
        print(f"Domain: {env_name}")
        print(f"{'='*60}")

        env.set_tools(wm, an=an)
        env._scoring_an = scoring_an
        env._use_activated = USE_ACTIVATED
        env._enabled_controls = set(ENABLED_CONTROLS)

        correct_count = 0
        total_submits = 0

        for ep in range(3):
            env.reset()
            wm.reset_memory()
            ctx_tokens = env.get_context_tokens()
            wm.activate_context(ctx_tokens)
            done = False
            step_num = 0

            while not done:
                tokens = env.get_problem_tokens()
                if tokens:
                    wm.observe_tokens(tokens, read_only=True)
                    wm.activate_context(tokens)

                ctx_t, opt_t = wm.get_compact_state_activated(env.get_option_tokens())

                # Check activation state
                n_activated = len([v for v in wm._ctx_activation.values() if v > 0.01])

                with torch.no_grad():
                    logits, value = an((ctx_t, opt_t))
                    dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                    action = dist.sample()

                obs, reward, done, info = env.step(action.item())
                step_num += 1

                ctrl = info.get("control", "?")

                if ctrl == "submit" and info.get("content_selected") is not None:
                    total_submits += 1
                    is_correct = info.get("correct", False)
                    if is_correct:
                        correct_count += 1

                    # Get details
                    wm_signal = info.get("wm_signal", [])
                    options = info.get("content_options", [])
                    selected = info.get("content_selected", "")

                    # Find correct answer
                    correct_ans = "?"
                    if hasattr(env, '_answer_options') and hasattr(env, '_answer_correct_idx'):
                        if env._answer_correct_idx >= 0 and env._answer_correct_idx < len(env._answer_options):
                            correct_ans = env._answer_options[env._answer_correct_idx]
                    elif hasattr(env, '_pending_answers') and env._pending_answers:
                        pa = env._pending_answers
                        if pa.get("correct_idx", -1) >= 0:
                            correct_ans = pa["candidates"][pa["correct_idx"]]

                    # Also test scoring AN directly on the same state
                    if "submit_data" in info:
                        sd = info["submit_data"]
                        with torch.no_grad():
                            direct_logits, _ = scoring_an.forward(
                                (sd["ctx_t"].unsqueeze(0), sd["opt_t"].unsqueeze(0)))
                            direct_logits = direct_logits.squeeze(0)
                        direct_pick = direct_logits.argmax().item()
                        direct_correct = (direct_pick == sd["correct_idx"])

                        print(f"  ep{ep} step{step_num}: {'OK' if is_correct else 'WRONG'} "
                              f"| opts={options} correct_idx={sd['correct_idx']} "
                              f"| wm_signal={[f'{s:.2f}' for s in wm_signal]} "
                              f"| direct_logits={[f'{l:.2f}' for l in direct_logits.tolist()]} "
                              f"| direct_pick={direct_pick} ({'OK' if direct_correct else 'WRONG'})"
                              f"| n_activated={n_activated}")
                    else:
                        print(f"  ep{ep} step{step_num}: {'OK' if is_correct else 'WRONG'} "
                              f"| selected={selected} | opts={options} "
                              f"| wm_signal={[f'{s:.2f}' for s in wm_signal]} "
                              f"| n_activated={n_activated}"
                              f"| NO submit_data!")

                elif ctrl == "submit":
                    # Bare submit
                    print(f"  ep{ep} step{step_num}: BARE SUBMIT (no content)")

                # Re-activate on new question
                if info.get("new_question"):
                    new_ctx = env.get_context_tokens()
                    wm.clear_context_activation()
                    wm.activate_context(new_ctx)

        acc = correct_count / max(total_submits, 1)
        print(f"\n  {env_name} summary: {correct_count}/{total_submits} = {acc:.0%}")

    # Also test scoring AN in isolation (like the previous diagnostic)
    print(f"\n{'='*60}")
    print("ISOLATION TEST: Scoring AN on pre-built states")
    print(f"{'='*60}")

    for env_name, env in test_envs:
        env.reset()
        wm.reset_memory()
        ctx_tokens = env.get_context_tokens()
        wm.activate_context(ctx_tokens)

        iso_correct = 0
        iso_total = 0

        for _ in range(20):  # 20 questions
            # Get the question context
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
                wm.activate_context(tokens)

            # Force optionState to get content options
            os_idx = None
            opt_tokens_list = env.get_option_tokens()
            for i, tok in enumerate(opt_tokens_list):
                if tok == ["optionState"]:
                    os_idx = i
                    break

            if os_idx is None:
                break

            obs, _, done, info = env.step(os_idx)
            if done:
                break

            # Now get content options and score them
            if hasattr(env, '_pending_answers') and env._pending_answers:
                pa = env._pending_answers
                candidates = pa["candidates"]
                correct_idx = pa["correct_idx"]

                opt_toks = [t.split() if ' ' in t else [t] for t in candidates]
                ctx_t, opt_t = wm.get_compact_state_activated(opt_toks)

                with torch.no_grad():
                    logits, _ = scoring_an.forward((ctx_t.unsqueeze(0), opt_t.unsqueeze(0)))
                    logits = logits.squeeze(0)

                pick = logits.argmax().item()
                if pick == correct_idx:
                    iso_correct += 1
                iso_total += 1

                # Submit to advance to next question
                sub_idx = None
                for i, tok in enumerate(env.get_option_tokens()):
                    if tok == ["submit"]:
                        sub_idx = i
                        break
                if sub_idx is not None:
                    obs, _, done, info = env.step(sub_idx)
                    if done:
                        break
                    if info.get("new_question"):
                        new_ctx = env.get_context_tokens()
                        wm.clear_context_activation()
                        wm.activate_context(new_ctx)

        print(f"  {env_name} isolation: {iso_correct}/{iso_total} = {iso_correct/max(iso_total,1):.0%}")


if __name__ == "__main__":
    main()
