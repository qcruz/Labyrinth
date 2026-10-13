"""
Continuous Reading Pipeline — Grow the model through repeated focus sessions.

Loop:
  1. Generate prompts from the model's existing WM knowledge
  2. Send prompts to Llama (or use cached text corpus)
  3. Run unified AN through ReadingWrapper (task + reading interleaved)
  4. Benchmark after each round
  5. Track growth: WM size, benchmark scores, focus selectivity

This is the main training loop for absorption learning. It replaces
one-shot pre-teaching with an incremental growth process where the
AN actively curates what enters the WM.

Usage:
    python3 -m experiments.continuous_reading --rounds 5
    python3 -m experiments.continuous_reading --rounds 5 --llama
    python3 -m experiments.continuous_reading --rounds 10 --llama --natural
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.natural_text_generator import natural_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.reading_wrapper import ReadingWrapper
from src.data_generators.wiki_crawler import (
    fetch_and_tokenize, build_wiki_library, SEED_ARTICLES)
from experiments.coherence_benchmark import run_benchmark as coherence_benchmark


def tokenize_text(text: str) -> list[list[str]]:
    """Split raw text into token segments."""
    segments = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line[:20]:
            line = line.split(":", 1)[1].strip()
        tokens = []
        for word in line.lower().split():
            clean = word.strip(".,!?;:'\"()[]")
            if clean:
                if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
                    tokens.append(clean[:-1])
                else:
                    tokens.append(clean)
        if len(tokens) >= 3:
            segments.append(tokens)
    return segments


def generate_prompts_from_wm(wm, num_prompts: int = 10) -> list[str]:
    """Generate prompts based on tokens the WM already knows about.

    This ensures Llama responses will contain tokens the WM can
    triangulate, making the focus signal meaningful.
    """
    # Get high-frequency content tokens from WM
    content_tokens = []
    noise = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "or",
             "has", "was", "be", "with", "for", "on", "at", "by", "from",
             "its", "this", "that", "it", "?", "REPLY", "type", "comes",
             "after", "before", "includes", "_pad"}

    for token, tid in wm.vocab.items():
        if token not in noise and not token.startswith("d") and len(token) > 1:
            freq = wm._node_frequency[tid] if tid < len(wm._node_frequency) else 0
            if freq > 0:
                content_tokens.append((token, freq))

    content_tokens.sort(key=lambda x: -x[1])
    top_tokens = [t for t, _ in content_tokens[:50]]

    # Generate diverse prompts — keep responses short and factual
    templates = [
        "In one sentence, what is the capital of {topic}?",
        "In one sentence, what is {topic}?",
        "Complete this sentence: {topic} is",
        "Name one fact about {topic}. One sentence only.",
        "What category does {topic} belong to? One sentence.",
    ]

    prompts = []
    random.shuffle(top_tokens)
    for i, token in enumerate(top_tokens[:num_prompts]):
        template = templates[i % len(templates)]
        prompts.append(template.format(topic=token))

    return prompts


def query_llama(prompt: str, timeout: int = 60) -> str:
    """Query local Llama and return clean text."""
    try:
        result = subprocess.run(
            ["ollama", "run", "llama3.1", prompt],
            capture_output=True, text=True, timeout=timeout,
            env={**os.environ, "TERM": "dumb"})
        if result.returncode == 0 and result.stdout.strip():
            clean = re.sub(r'\x1b\[[0-9;?]*[a-zA-Z]', '', result.stdout)
            clean = re.sub(r'\x1b\][^\x07]*\x07', '', clean)
            return clean.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return ""


def generate_llama_segments(wm, num_prompts: int = 10,
                            min_coverage: float = 0.3) -> list[list[str]]:
    """Generate text from Llama using WM-aware prompts.

    Filters segments by WM vocab coverage — only returns segments
    where at least min_coverage fraction of tokens are known to the WM.
    This prevents flooding the WM with irrelevant vocabulary.
    """
    prompts = generate_prompts_from_wm(wm, num_prompts)
    segments = []
    filtered = 0
    for prompt in prompts:
        text = query_llama(prompt)
        if text:
            for seg in tokenize_text(text):
                known = sum(1 for t in seg if t in wm.vocab)
                coverage = known / max(len(seg), 1)
                if coverage >= min_coverage:
                    segments.append(seg)
                else:
                    filtered += 1
    return segments


def get_wiki_segments(num_articles: int = 10, verbose: bool = False) -> list[list[str]]:
    """Fetch Wikipedia articles and return tokenized segments.

    Uses disk cache so repeat runs are instant.
    """
    # Use a subset of seed articles relevant to WM domains
    titles = SEED_ARTICLES[:num_articles]
    segments = fetch_and_tokenize(titles, window_size=6, stride=3,
                                  max_chars=5000, verbose=verbose, delay=0.3)
    return segments


def ppo_train(wm, an, env, episodes):
    """PPO training."""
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


def evaluate_task(wm, an, episodes=10):
    """Evaluate FactsQA accuracy."""
    env = FactsQAEnv(difficulty=1)
    correct = total = 0
    for _ in range(episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits[:5].argmax().item()
            obs, reward, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct += 1
    return correct / max(total, 1)


def run_pipeline(args):
    print("=" * 65)
    print("  CONTINUOUS READING PIPELINE")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Initialize WM ──
    print("\n  Initializing WM...")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    if args.natural:
        teaching = natural_starter_library("minimal")
        print("    Teaching: natural text (minimal)")
    else:
        teaching = facts_starter_library("minimal")
        print("    Teaching: relational triples (minimal)")
    wm.pre_teach(teaching, verbose=False)
    diag = wm.get_diagnostics()
    print(f"    WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Create unified AN (6 actions: 5 task + 1 focus) ──
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=6,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)

    # ── Initial training on task only ──
    print(f"\n  Initial task training ({args.train} eps)...")
    task_env = FactsQAEnv(difficulty=1)
    # Wrap with empty segments for initial training (no reading yet)
    init_env = ReadingWrapper(task_env, wm, [], reading_frequency=0.0)
    ppo_train(wm, an, init_env, args.train)

    baseline = evaluate_task(wm, an, args.eval)
    baseline_coh = coherence_benchmark(wm)
    print(f"    Baseline FactsQA: {baseline:.1%}")
    print(f"    Baseline coherence: bigram={baseline_coh['bigram_avg']:.0%} "
          f"discrim={baseline_coh['discrimination']:.0%}")

    # ── Continuous reading rounds ──
    print(f"\n  Starting continuous reading ({args.rounds} rounds)...")
    print(f"    {'Round':>5} {'FactsQA':>8} {'Delta':>7} {'Bigram':>7} "
          f"{'Discr':>6} {'WM':>5} {'Focus':>6}")
    print(f"    {'─' * 55}")

    history = []
    prev_acc = baseline

    for round_i in range(args.rounds):
        # Generate text for this round
        if args.llama:
            segments = generate_llama_segments(wm, args.prompts_per_round)
            if not segments:
                # Fallback to Wikipedia
                segments = get_wiki_segments(args.wiki_articles, verbose=False)
        else:
            segments = get_wiki_segments(args.wiki_articles, verbose=(round_i == 0))

        random.shuffle(segments)

        # Create reading wrapper with new segments + answer reflection
        task_env = FactsQAEnv(difficulty=1)
        reading_env = ReadingWrapper(
            task_env, wm, segments,
            reading_frequency=0.3,
            focus_repeats=3,
            focus_cost=0.05,
            abstain_cost=0.5,
            reflect_on_answers=True)

        # Train for this round
        ppo_train(wm, an, reading_env, args.train_per_round)

        # Evaluate
        acc = evaluate_task(wm, an, args.eval)
        delta = acc - prev_acc
        stats = reading_env.get_stats()
        diag = wm.get_diagnostics()
        coh = coherence_benchmark(wm)

        print(f"    {round_i+1:>5} {acc:>7.1%} {delta:>+6.1%} "
              f"{coh['bigram_avg']:>6.0%} {coh['discrimination']:>5.0%} "
              f"{diag['total_nodes']:>5} {stats['focused']:>6}")

        # Show focused segment previews
        for seg in reading_env.focused_segments[:2]:
            print(f"          -> {' '.join(seg[:8])}")

        history.append({
            "round": round_i + 1,
            "accuracy": acc,
            "delta": delta,
            "bigram": coh["bigram_avg"],
            "discrimination": coh["discrimination"],
            "wm_nodes": diag["total_nodes"],
            "wm_edges": diag["total_edges"],
            "segments": len(segments),
            "focused": stats["focused"],
            "skipped": stats["skipped"],
            "reflection_focused": stats.get("reflection_focused", 0),
            "reflection_skipped": stats.get("reflection_skipped", 0),
        })

        prev_acc = acc

    # ── Summary ──
    final_diag = wm.get_diagnostics()
    final_acc = evaluate_task(wm, an, args.eval)
    final_coh = coherence_benchmark(wm)

    print(f"\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  {'Metric':<25} {'Baseline':>10} {'Final':>10} {'Delta':>10}")
    print(f"  {'─' * 55}")
    print(f"  {'FactsQA':<25} {baseline:>9.1%} {final_acc:>9.1%} {final_acc-baseline:>+9.1%}")
    print(f"  {'Bigram coherence':<25} {baseline_coh['bigram_avg']:>9.0%} {final_coh['bigram_avg']:>9.0%} {final_coh['bigram_avg']-baseline_coh['bigram_avg']:>+9.0%}")
    print(f"  {'Discrimination':<25} {baseline_coh['discrimination']:>9.0%} {final_coh['discrimination']:>9.0%} {final_coh['discrimination']-baseline_coh['discrimination']:>+9.0%}")
    print(f"  {'WM nodes':<25} {history[0].get('wm_nodes',0):>9} {final_diag['total_nodes']:>9} {'+' + str(final_diag['total_nodes']-history[0].get('wm_nodes',0)):>9}")

    total_focused = sum(h["focused"] for h in history)
    total_skipped = sum(h["skipped"] for h in history)
    total_segs = sum(h["segments"] for h in history)
    total_refl_focused = sum(h.get("reflection_focused", 0) for h in history)
    total_refl_skipped = sum(h.get("reflection_skipped", 0) for h in history)
    print(f"\n  Total segments seen: {total_segs}")
    print(f"  Total focused: {total_focused} ({total_focused/max(total_focused+total_skipped,1):.0%})")
    print(f"  Total skipped: {total_skipped}")
    print(f"  Answer reflections: {total_refl_focused} focused, {total_refl_skipped} skipped "
          f"({total_refl_focused/max(total_refl_focused+total_refl_skipped,1):.0%})")

    # Save history
    if args.save:
        with open(args.save, "w") as f:
            json.dump({
                "baseline": baseline,
                "final": final_acc,
                "rounds": history,
                "config": vars(args),
            }, f, indent=2)
        print(f"\n  History saved to {args.save}")

    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continuous Reading Pipeline")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Number of reading rounds")
    parser.add_argument("--train", type=int, default=200,
                        help="Initial training episodes")
    parser.add_argument("--train-per-round", type=int, default=100,
                        help="Training episodes per reading round")
    parser.add_argument("--eval", type=int, default=10,
                        help="Eval episodes per benchmark")
    parser.add_argument("--prompts-per-round", type=int, default=5,
                        help="Llama prompts per round")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llama", action="store_true",
                        help="Use Llama for text generation")
    parser.add_argument("--natural", action="store_true",
                        help="Use natural text teaching (no triples)")
    parser.add_argument("--wiki-articles", type=int, default=10,
                        help="Number of Wikipedia articles to use per round")
    parser.add_argument("--save", type=str, default="",
                        help="Save history to JSON file")
    args = parser.parse_args()
    run_pipeline(args)
