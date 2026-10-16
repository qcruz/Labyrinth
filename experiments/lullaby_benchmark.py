"""
Lullaby Benchmark — Evaluate audio capabilities of the agent.

Tests:
  1. Discrimination: binary classification of audio clips (silence vs tone, etc.)
  2. Prediction: given audio context, pick the correct next token
  3. Reproduction: reproduce a short audio clip token-by-token
  4. Pattern completion: fill in missing tokens in a repeating pattern
  5. Type classification: identify audio type from multiple choices

All tests use raw waveform tokens (a0-a15) — no domain-specific features.
Measures how well the architecture generalizes to audio input.

Usage:
    python3 -u experiments/lullaby_benchmark.py
    python3 -u experiments/lullaby_benchmark.py --from-checkpoint
"""

import argparse
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.tools.audio_tool import AudioTool
from src.environments.audio_listen import AudioListenEnv
from src.environments.audio_gen import AudioGenEnv


def build_audio_wm(audio_tool: AudioTool, n_training_seqs: int = 200):
    """Build a WM pre-taught with audio token patterns."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    # Teach audio vocabulary
    for token in audio_tool.get_vocab_tokens():
        wm.observe_sequence([token])

    # Teach audio patterns
    seqs = audio_tool.generate_training_sequences(n_training_seqs)
    for seq in seqs:
        wm.observe_sequence(seq)

    # Task vocabulary
    task_vocab = [
        ["audio", "listen", "silence", "tone"],
        ["audio", "reproduce", "match", "pattern"],
        ["low", "high", "ascending", "descending"],
        ["loud", "soft", "steady", "beep"],
    ]
    for seq in task_vocab:
        wm.observe_sequence(seq)

    return wm, seqs


def eval_discrimination(wm, an, difficulty=1, n_eps=50):
    """Test 1: Binary audio discrimination."""
    env = AudioListenEnv(difficulty=difficulty, rounds=30)
    env.set_tools(wm)

    correct_total, total = 0, 0
    for _ in range(n_eps):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits.flatten(), dim=-1).argmax().item()
            _, _, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct_total += 1

    return correct_total / max(total, 1)


def eval_prediction(wm, an, audio_tool: AudioTool, n_eps=50):
    """Test 2: Audio token prediction — given context, pick next token."""
    seqs = audio_tool.generate_training_sequences(100)
    long_seqs = [s for s in seqs if len(s) >= 8]

    correct, total = 0, 0
    for _ in range(n_eps):
        seq = random.choice(long_seqs)
        # Pick a point in the sequence
        split = random.randint(3, len(seq) - 2)
        context = seq[:split]
        target = seq[split]

        # Build options: correct + 4 random audio tokens
        all_tokens = audio_tool.get_vocab_tokens()
        distractors = [t for t in all_tokens if t != target]
        random.shuffle(distractors)
        correct_idx = random.randint(0, 4)
        options = []
        d_iter = iter(distractors)
        for i in range(5):
            if i == correct_idx:
                options.append(target)
            else:
                options.append(next(d_iter))

        # Observe context
        wm.reset_memory()
        wm.observe_tokens(context, read_only=True)

        # Get AN decision
        ctx_t, opt_t = wm.get_compact_state_structured(
            [[o] for o in options], context_tokens=context[-5:])
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            action = F.softmax(logits.flatten(), dim=-1).argmax().item()

        if action == correct_idx:
            correct += 1
        total += 1

    return correct / max(total, 1)


def eval_reproduction(wm, an, difficulty=1, n_eps=30):
    """Test 3: Audio reproduction — rebuild a clip token by token."""
    env = AudioGenEnv(clip_len=8, auto_generate=True, difficulty=difficulty)
    env.set_tools(wm)

    exact_matches, close_matches = [], []
    for _ in range(n_eps):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits.flatten(), dim=-1).argmax().item()
            _, _, done, info = env.step(action)

        if "exact_match" in info:
            exact_matches.append(info["exact_match"])
            close_matches.append(info.get("close_match", 0))

    avg_exact = sum(exact_matches) / max(len(exact_matches), 1)
    avg_close = sum(close_matches) / max(len(close_matches), 1)
    return avg_exact, avg_close


def eval_pattern_completion(wm, an, audio_tool: AudioTool, n_eps=50):
    """Test 4: Fill in missing token in a repeating pattern."""
    correct, total = 0, 0

    for _ in range(n_eps):
        # Create a repeating pattern (e.g., a11 a4 a11 a4 ... = sine wave)
        freq = random.choice([261.6, 440.0, 523.3, 349.2])
        dur = 0.5
        samples = audio_tool.generate_sine(freq, dur)
        tokens = audio_tool.samples_to_tokens(samples)

        if len(tokens) < 6:
            continue

        # Remove one token, ask AN to fill it
        gap_idx = random.randint(2, len(tokens) - 2)
        target = tokens[gap_idx]
        context = tokens[:gap_idx] + ["?"] + tokens[gap_idx + 1:gap_idx + 3]

        # Options
        all_tokens = audio_tool.get_vocab_tokens()
        distractors = [t for t in all_tokens if t != target]
        random.shuffle(distractors)
        correct_idx = random.randint(0, 4)
        options = []
        d_iter = iter(distractors)
        for i in range(5):
            if i == correct_idx:
                options.append(target)
            else:
                options.append(next(d_iter))

        wm.reset_memory()
        wm.observe_tokens(context, read_only=True)

        ctx_t, opt_t = wm.get_compact_state_structured(
            [[o] for o in options], context_tokens=context[-5:])
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            action = F.softmax(logits.flatten(), dim=-1).argmax().item()

        if action == correct_idx:
            correct += 1
        total += 1

    return correct / max(total, 1)


def eval_type_classification(wm, an, audio_tool: AudioTool, n_eps=50):
    """Test 5: Classify audio type from clip tokens."""
    types = {
        "silence": lambda: audio_tool.generate_silence(0.4),
        "tone": lambda: audio_tool.generate_sine(
            random.uniform(300, 600), 0.4),
        "beep": lambda: audio_tool.generate_beep(
            440, 0.1, 0.1, 3),
        "sweep": lambda: audio_tool.generate_sweep(
            200, 800, 0.5),
        "two_tone": lambda: audio_tool.generate_two_tone(
            330, 440, 0.4),
    }
    type_names = list(types.keys())

    correct, total = 0, 0
    for _ in range(n_eps):
        # Pick a type and generate clip
        true_type = random.choice(type_names)
        samples = types[true_type]()
        tokens = audio_tool.samples_to_tokens(samples)

        # Context: clip preview
        preview = tokens[:min(10, len(tokens))]
        context = ["audio", "type"] + preview

        # Options: correct type + distractors
        correct_idx = random.randint(0, 4)
        distractors = [t for t in type_names if t != true_type]
        random.shuffle(distractors)
        options = []
        d_iter = iter(distractors)
        for i in range(5):
            if i == correct_idx:
                options.append(true_type)
            else:
                options.append(next(d_iter))

        wm.reset_memory()
        wm.observe_tokens(context, read_only=True)

        ctx_t, opt_t = wm.get_compact_state_structured(
            [[o] for o in options], context_tokens=context[-5:])
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            action = F.softmax(logits.flatten(), dim=-1).argmax().item()

        if action == correct_idx:
            correct += 1
        total += 1

    return correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-checkpoint", action="store_true",
                        help="Load AN from leading model checkpoint")
    parser.add_argument("--n-seqs", type=int, default=200,
                        help="Audio training sequences for WM")
    parser.add_argument("--eps", type=int, default=50,
                        help="Episodes per test")
    args = parser.parse_args()

    start = time.time()
    audio_tool = AudioTool()

    print("=" * 65)
    print("  LULLABY BENCHMARK — Audio Capability Evaluation")
    print("=" * 65)

    # Build WM with audio data
    print(f"\nBuilding audio WM ({args.n_seqs} training sequences)...")
    wm, train_seqs = build_audio_wm(audio_tool, args.n_seqs)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print(f"  Training seqs: {len(train_seqs)}, "
          f"avg len {sum(len(s) for s in train_seqs)/max(len(train_seqs),1):.0f}")

    # Build or load AN
    if args.from_checkpoint:
        from src.training.checkpoint import load_checkpoint
        ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                 "checkpoints", "leading_model.pt")
        result = load_checkpoint(ckpt_path)
        an = result["an"]
        # Merge audio vocab into checkpoint WM
        ckpt_wm = result["wm"]
        for token in audio_tool.get_vocab_tokens():
            if token not in ckpt_wm.vocab:
                ckpt_wm.observe_sequence([token])
        for seq in train_seqs:
            ckpt_wm.observe_sequence(seq)
        wm = ckpt_wm
        print(f"  Loaded checkpoint AN + merged audio into WM "
              f"({wm.get_diagnostics()['total_nodes']} nodes)")
    else:
        an = TransformerActionNetwork(
            input_size=wm.compact_output_size(5), num_actions=5,
            hidden_size=64, num_layers=2, num_heads=4,
            context_size=wm.compact_context_size(),
            num_signals=wm.compact_num_signals(),
            component_splits=wm.compact_component_splits())
        print("  Fresh AN (untrained)")

    # ── Test 1: Discrimination ──
    print(f"\n{'─' * 65}")
    print(f"  TEST 1: Audio Discrimination ({args.eps} eps)")
    print(f"{'─' * 65}")
    for diff in range(1, 6):
        acc = eval_discrimination(wm, an, difficulty=diff, n_eps=args.eps)
        labels = ["silence/tone", "low/high", "asc/desc", "loud/soft", "steady/pattern"]
        print(f"  d{diff} ({labels[diff-1]:<15}): {acc:.1%}  "
              f"{'✓' if acc > 0.6 else '—' if acc > 0.3 else '✗'}")

    # ── Test 2: Token Prediction ──
    print(f"\n{'─' * 65}")
    print(f"  TEST 2: Audio Token Prediction ({args.eps} eps)")
    print(f"{'─' * 65}")
    pred_acc = eval_prediction(wm, an, audio_tool, n_eps=args.eps)
    print(f"  Next-token accuracy: {pred_acc:.1%}  (random=20%)")

    # ── Test 3: Reproduction ──
    print(f"\n{'─' * 65}")
    print(f"  TEST 3: Audio Reproduction ({args.eps} eps)")
    print(f"{'─' * 65}")
    for diff in range(1, 4):
        exact, close = eval_reproduction(wm, an, difficulty=diff,
                                          n_eps=min(args.eps, 30))
        labels = ["simple", "varied", "complex"]
        print(f"  d{diff} ({labels[diff-1]:<8}): exact={exact:.1%} "
              f"close={close:.1%}")

    # ── Test 4: Pattern Completion ──
    print(f"\n{'─' * 65}")
    print(f"  TEST 4: Pattern Completion ({args.eps} eps)")
    print(f"{'─' * 65}")
    pat_acc = eval_pattern_completion(wm, an, audio_tool, n_eps=args.eps)
    print(f"  Fill-in accuracy: {pat_acc:.1%}  (random=20%)")

    # ── Test 5: Type Classification ──
    print(f"\n{'─' * 65}")
    print(f"  TEST 5: Type Classification ({args.eps} eps)")
    print(f"{'─' * 65}")
    type_acc = eval_type_classification(wm, an, audio_tool, n_eps=args.eps)
    print(f"  Classification accuracy: {type_acc:.1%}  (random=20%)")

    # ── Summary ──
    elapsed = time.time() - start
    print(f"\n{'=' * 65}")
    print(f"  LULLABY SUMMARY")
    print(f"{'=' * 65}")
    print(f"  Discrimination (d1):  {eval_discrimination(wm, an, 1, 30):.1%}")
    print(f"  Token Prediction:     {pred_acc:.1%}")
    exact_s, close_s = eval_reproduction(wm, an, 1, 20)
    print(f"  Reproduction (d1):    exact={exact_s:.1%} close={close_s:.1%}")
    print(f"  Pattern Completion:   {pat_acc:.1%}")
    print(f"  Type Classification:  {type_acc:.1%}")
    print(f"  Total time:           {elapsed:.1f}s")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
