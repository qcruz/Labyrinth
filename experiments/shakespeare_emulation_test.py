"""
Shakespeare Emulation — P3 Source-Aware Text Generation.

Tests whether Summertalk can generate Shakespearean text after absorbing
Romeo & Juliet into the WM and training on Shakespeare dialogue patterns.

Conditions:
  A) Baseline: WM facts only, trained on simple patterns
  B) Shakespeare: WM facts + Shakespeare, trained on Shakespeare patterns

Evaluation:
  1. TextGeneration accuracy (does it learn the patterns?)
  2. Free generation from prompts (AN generates token by token)
  3. Llama grades generated text for Shakespearean style (1-5)

Usage:
    python3 -u -m experiments.shakespeare_emulation_test
    python3 -u -m experiments.shakespeare_emulation_test --train 200
"""

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.environments.text_generation import TextGenerationEnv, ALL_VOCAB
from experiments.shakespeare_absorption import (
    download_play, extract_play_body, parse_dialogue,
    build_absorption_sequences, PLAYS
)


def build_shakespeare_patterns(dialogues, max_patterns=200, max_gen_tokens=8):
    """Extract (prompt, continuation) patterns from Shakespeare dialogue.

    Uses sliding windows over longer dialogues to maximize training data.
    Longer continuations (8 tokens) teach sentence-level coherence.
    """
    patterns = []
    for d in dialogues:
        tokens = d["tokens"]
        if len(tokens) < 6:
            continue
        # Sliding windows: multiple patterns per dialogue
        for start in range(0, max(1, len(tokens) - 5), 4):
            prompt_len = min(3, (len(tokens) - start) // 3)
            remaining = tokens[start + prompt_len:]
            cont_len = min(max_gen_tokens, len(remaining))
            if cont_len < 3:
                continue
            prompt = tokens[start:start + prompt_len]
            continuation = remaining[:cont_len]
            patterns.append((prompt, continuation))

    random.shuffle(patterns)
    return patterns[:max_patterns]


class ShakespeareTextGenEnv(TextGenerationEnv):
    """TextGenerationEnv with Shakespeare dialogue as generation targets.

    Uses contextual distractors from WM neighbors — words that could
    plausibly follow the current context but are wrong. This forces the
    AN to learn word order and coherence, not just vocabulary membership.
    """

    def __init__(self, shakespeare_patterns, wm=None, difficulty=1, max_gen_tokens=8):
        super().__init__(difficulty=difficulty, max_gen_tokens=max_gen_tokens)
        self.patterns = [(p, c[:max_gen_tokens]) for p, c in shakespeare_patterns
                         if len(c) >= min(3, max_gen_tokens)]
        if not self.patterns:
            self.patterns = [(p, c) for p, c in shakespeare_patterns if len(c) >= 2]

        self._wm = wm  # For contextual distractors

        # Build vocab from all patterns for fallback distractors
        all_shak_words = set()
        for p, c in shakespeare_patterns:
            all_shak_words.update(p)
            all_shak_words.update(c)
        self._shak_vocab = list(all_shak_words)

    def _generate_options(self):
        if self.gen_step >= len(self.target):
            return
        correct = self.target[self.gen_step]
        self.correct_idx = random.randint(0, 4)

        # Contextual distractors: WM neighbors of current context
        distractors = []
        if self._wm:
            context = self.prompt + self.generated
            recent = context[-3:] if context else []
            for ctx_token in recent:
                if ctx_token in self._wm.vocab:
                    nid = self._wm.vocab[ctx_token]
                    nb_ids = self._wm._neighbors.get(nid, set())
                    for nb_id in list(nb_ids)[:20]:
                        word = self._wm.reverse_vocab.get(nb_id, "")
                        if word and word != correct and word not in distractors:
                            distractors.append(word)

        # Fill remaining with Shakespeare vocab
        if len(distractors) < 10:
            extras = [w for w in self._shak_vocab if w != correct and w not in distractors]
            random.shuffle(extras)
            distractors.extend(extras)

        random.shuffle(distractors)

        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            elif distractors:
                self.options.append(distractors.pop())
            else:
                self.options.append(f"unknown{i}")


def make_wm(include_shakespeare=False, dialogues=None):
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library("standard"), verbose=False)
    if include_shakespeare and dialogues:
        sequences = build_absorption_sequences(dialogues, source_tag="shakespeare")
        for rep in range(3):
            batch = list(sequences)
            random.shuffle(batch)
            for seq in batch:
                wm.observe_sequence(seq)
    return wm


def make_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def ppo_train(wm, an, env, episodes, batch_size=5):
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    for _ in range(episodes // batch_size):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            env.reset(); wm.reset_memory(); done = False
            states, actions, lps, vals, rews = [], [], [], [], []
            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                state = wm.get_compact_state_tensor(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    logits, value = an(state)
                    dist = torch.distributions.Categorical(
                        F.softmax(logits, dim=-1))
                    action = dist.sample()
                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)
            if not rews:
                continue
            gae, nv = 0.0, 0.0; advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
            all_s.extend(states); all_a.extend(actions); all_lp.extend(lps)
            all_adv.extend(advs); all_ret.extend(rets)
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
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(at)
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * dist.entropy().mean())
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def evaluate_accuracy(wm, an, env, episodes=10):
    correct = total = 0
    for _ in range(episodes):
        env.reset(); wm.reset_memory(); done = False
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


def free_generate(wm, an, prompt_tokens, vocab, num_tokens=8):
    """Generate tokens autoregressively from a prompt.

    At each step, pick top-5 WM candidates as options, AN selects one,
    append to context, repeat.
    """
    generated = list(prompt_tokens)
    wm.reset_memory()

    for _ in range(num_tokens):
        wm.observe_tokens(generated + ["?"], read_only=True)
        # Get top candidates from WM as options
        pivots = wm.find_pivot_candidates(generated[-3:], k=20)
        # Filter out tokens already in recent context
        recent = set(generated[-5:])
        candidates = [t for t, _ in pivots if t not in recent and t != "REPLY"]
        # Pad to 5 options
        while len(candidates) < 5:
            candidates.append(random.choice(vocab))
        options = candidates[:5]
        option_tokens = [[t] for t in options]

        state = wm.get_compact_state_tensor(
            option_tokens, context_tokens=generated)
        with torch.no_grad():
            logits, _ = an(state)
            action = logits.argmax().item()

        chosen = options[action]
        generated.append(chosen)

    return generated


def ask_llama(prompt):
    data = json.dumps({
        'model': 'llama3.1',
        'prompt': prompt,
        'stream': False,
        'options': {'temperature': 0.1, 'num_predict': 30}
    }).encode()
    req = urllib.request.Request('http://localhost:11434/api/generate',
                                 data=data,
                                 headers={'Content-Type': 'application/json'})
    resp = urllib.request.urlopen(req, timeout=60)
    return json.loads(resp.read())['response'].strip()


def llama_grade(text):
    """Have Llama rate text 1-5 for Shakespearean style."""
    prompt = f'''Rate this text 1-5 for Shakespearean style (archaic vocabulary, poetic imagery, dramatic language).
1 = completely modern  5 = authentic Shakespeare style

Text: "{text}"

Respond with ONLY a single number 1-5.'''
    response = ask_llama(prompt)
    try:
        return int(response.strip()[0])
    except (ValueError, IndexError):
        return 0


def main(args):
    random.seed(args.seed); torch.manual_seed(args.seed)

    print("=" * 65, flush=True)
    print("  SHAKESPEARE EMULATION — P3", flush=True)
    print(f"  Train: {args.train} eps | Seed: {args.seed}", flush=True)
    print("=" * 65, flush=True)

    # Download and parse Shakespeare
    print("\nDownloading Romeo & Juliet...", flush=True)
    raw = download_play("romeo")
    body = extract_play_body(raw)
    dialogues = parse_dialogue(body)
    shak_patterns = build_shakespeare_patterns(dialogues, max_patterns=200, max_gen_tokens=8)
    print(f"  {len(dialogues)} dialogues, {len(shak_patterns)} generation patterns",
          flush=True)

    # Shakespeare vocab for free generation
    shak_vocab = list(set(t for d in dialogues for t in d["tokens"]))

    # Generation prompts for evaluation
    gen_prompts = [
        ["but", "soft", "what"],
        ["o", "romeo", "romeo"],
        ["good", "night", "good"],
        ["what", "light", "through"],
        ["thou", "art", "a"],
        ["my", "love", "is"],
        ["come", "gentle", "night"],
        ["parting", "is", "such"],
    ]

    # ── Condition A: Baseline (no Shakespeare) ──
    print(f"\n{'─' * 65}", flush=True)
    print("  CONDITION A: BASELINE (facts WM, simple patterns)", flush=True)
    print(f"{'─' * 65}", flush=True)

    t0 = time.time()
    wm_base = make_wm(include_shakespeare=False)
    an_base = make_an(wm_base)
    env_base = TextGenerationEnv(difficulty=1)
    ppo_train(wm_base, an_base, env_base, args.train)
    acc_base = evaluate_accuracy(wm_base, an_base, env_base, 10)
    print(f"  TextGen accuracy: {acc_base:.1%} ({time.time()-t0:.1f}s)", flush=True)

    # Free generation
    print(f"  Free generation:", flush=True)
    base_texts = []
    for prompt in gen_prompts:
        gen = free_generate(wm_base, an_base, prompt, ALL_VOCAB, num_tokens=12)
        text = " ".join(gen)
        base_texts.append(text)
        print(f"    \"{text}\"", flush=True)

    # ── Condition B: Shakespeare ──
    print(f"\n{'─' * 65}", flush=True)
    print("  CONDITION B: SHAKESPEARE (facts+shak WM, shak patterns)", flush=True)
    print(f"{'─' * 65}", flush=True)

    t0 = time.time()
    wm_shak = make_wm(include_shakespeare=True, dialogues=dialogues)
    an_shak = make_an(wm_shak)
    env_shak = ShakespeareTextGenEnv(shak_patterns, wm=wm_shak, difficulty=1, max_gen_tokens=8)
    ppo_train(wm_shak, an_shak, env_shak, args.train)
    acc_shak = evaluate_accuracy(wm_shak, an_shak, env_shak, 10)
    diag = wm_shak.get_diagnostics()
    print(f"  TextGen accuracy: {acc_shak:.1%} "
          f"({diag['total_nodes']} nodes, {time.time()-t0:.1f}s)", flush=True)

    # Free generation
    print(f"  Free generation:", flush=True)
    shak_texts = []
    for prompt in gen_prompts:
        gen = free_generate(wm_shak, an_shak, prompt, shak_vocab, num_tokens=12)
        text = " ".join(gen)
        shak_texts.append(text)
        print(f"    \"{text}\"", flush=True)

    # ── Llama Grading ──
    print(f"\n{'─' * 65}", flush=True)
    print("  LLAMA GRADING", flush=True)
    print(f"{'─' * 65}", flush=True)

    base_scores = []
    shak_scores = []
    for i, prompt in enumerate(gen_prompts):
        prompt_str = " ".join(prompt)
        s_base = llama_grade(base_texts[i])
        s_shak = llama_grade(shak_texts[i])
        base_scores.append(s_base)
        shak_scores.append(s_shak)
        print(f"  Prompt: \"{prompt_str}\"", flush=True)
        print(f"    Base: {s_base}/5  \"{base_texts[i][:60]}\"", flush=True)
        print(f"    Shak: {s_shak}/5  \"{shak_texts[i][:60]}\"", flush=True)

    # ── Summary ──
    print(f"\n{'=' * 65}", flush=True)
    print("  RESULTS", flush=True)
    print(f"{'=' * 65}", flush=True)
    print(f"  {'Metric':<35} {'Baseline':>10} {'Shakespeare':>12}", flush=True)
    print(f"  {'─' * 59}", flush=True)
    print(f"  {'TextGen accuracy':<35} {acc_base:>9.1%} {acc_shak:>11.1%}", flush=True)
    avg_base = sum(base_scores) / len(base_scores) if base_scores else 0
    avg_shak = sum(shak_scores) / len(shak_scores) if shak_scores else 0
    print(f"  {'Llama style score (avg)':<35} {avg_base:>9.1f}/5 {avg_shak:>10.1f}/5",
          flush=True)
    print(f"  {'Llama delta':<35} {'':>10} {avg_shak-avg_base:>+10.1f}", flush=True)
    wins = sum(1 for s, b in zip(shak_scores, base_scores) if s > b)
    ties = sum(1 for s, b in zip(shak_scores, base_scores) if s == b)
    print(f"  {'Shak wins/ties/losses':<35} {'':>10} {wins}/{ties}/{len(gen_prompts)-wins-ties}",
          flush=True)
    print(f"{'=' * 65}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
