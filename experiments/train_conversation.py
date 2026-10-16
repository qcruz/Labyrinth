"""
Train AN on Llama conversation — observe grade improvement over episodes.

Phase 1: Content-only token selection (Variant C).
AN picks tokens to build responses, Llama grades them.

Modes:
  --live       Train against live Llama (slow, realistic grades)
  --offline    Train against cached messages with heuristic grades (fast)
  --collect N  Collect N Llama messages and cache them, then exit

Usage:
    python3 -u experiments/train_conversation.py --live --episodes 15
    python3 -u experiments/train_conversation.py --collect 20
    python3 -u experiments/train_conversation.py --offline --episodes 100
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
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.tools.text_gen import TextGenTool
from src.tools.text_corpus import load_corpus, corpus_stats
from src.environments.llama_conversation import (
    LlamaConversationEnv, _tokenize, _call_llama, _grade_response, TOPICS,
    ALL_CONTROL_TOKENS, CTRL_SUBMIT, CTRL_ABSORB, CTRL_FEED_INPUT,
    CTRL_FEED_SELF, MIN_TOKENS_TO_SUBMIT, MAX_STEPS_PER_EXCHANGE,
)

CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                           "data", "llama_conversation_cache.json")
CORPUS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "data", "text_corpus", "corpus.json")


def collect_llama_messages(n: int) -> list[dict]:
    """Collect n Llama opening messages across topics and cache them."""
    cache = load_cache()
    existing = len(cache)
    print(f"Collecting {n} Llama messages (have {existing} cached)...")

    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        msg = _call_llama(topic, max_tokens=150)
        if not msg:
            print(f"  [{i+1}] Llama unavailable, stopping")
            break
        tokens = _tokenize(msg)
        cache.append({
            "topic": topic, "message": msg[:300],
            "tokens": tokens, "token_count": len(tokens)
        })
        print(f"  [{i+1}/{n}] {topic}: {len(tokens)} tokens")

        # Also store to TextGen corpus
        store_to_corpus(tokens)

    save_cache(cache)
    print(f"Cache now has {len(cache)} messages")
    return cache


def load_cache() -> list[dict]:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            return json.load(f)
    return []


def save_cache(cache: list[dict]):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def store_to_corpus(tokens: list[str]):
    """Append tokens to TextGen corpus."""
    if len(tokens) < 5:
        return
    corpus = {"sequences": [], "sources": {}, "total_tokens": 0}
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH) as f:
            corpus = json.load(f)

    corpus["sequences"].append(tokens)
    corpus["total_tokens"] = sum(len(s) for s in corpus["sequences"])
    src_count = corpus.get("sources", {})
    src_count["llama_conversation"] = src_count.get("llama_conversation", 0) + 1
    corpus["sources"] = src_count

    with open(CORPUS_PATH, "w") as f:
        json.dump(corpus, f)


def heuristic_grade(wm, output_tokens: list[str], topic_tokens: list[str],
                    llama_tokens: list[str]) -> int:
    """Approximate grade without Llama API call.

    Scores based on:
    - Topic relevance (overlap with topic/llama tokens in WM)
    - Token diversity (not just function words)
    - WM connectivity (tokens connected to conversation context)
    """
    if not output_tokens:
        return 1

    function_words = {"the", "is", "and", "a", "to", "in", "of", "that",
                      "for", "it", "with", "on", "was", "are", "be", "an"}

    content_tokens = [t for t in output_tokens if t not in function_words]
    content_ratio = len(content_tokens) / len(output_tokens) if output_tokens else 0

    # Check WM connectivity to topic
    topic_connected = 0
    for t in content_tokens:
        tid = wm.vocab.get(t)
        if tid is None:
            continue
        for lt in llama_tokens[:20]:
            lid = wm.vocab.get(lt)
            if lid is not None:
                w = wm._get_raw_edge_weight(tid, lid)
                if w > 0:
                    topic_connected += 1
                    break

    connectivity_ratio = topic_connected / max(len(content_tokens), 1)

    # Unique tokens (not just repeating)
    unique_ratio = len(set(output_tokens)) / len(output_tokens) if output_tokens else 0

    # Combined score → grade 1-5
    score = (content_ratio * 0.4 + connectivity_ratio * 0.4 + unique_ratio * 0.2)
    if score > 0.7:
        return 4
    elif score > 0.5:
        return 3
    elif score > 0.3:
        return 2
    else:
        return 1


class OfflineConversationEnv:
    """Conversation env using cached messages — variable-width with control tokens.

    Mirrors LlamaConversationEnv but uses heuristic grading instead of live Llama.
    Options: 6-8 content tokens + context-dependent control tokens (8-12 total).
    """

    _ALL_CTRL = ALL_CONTROL_TOKENS
    _SUBMIT = CTRL_SUBMIT
    _ABSORB = CTRL_ABSORB
    _FEED_INPUT = CTRL_FEED_INPUT
    _FEED_SELF = CTRL_FEED_SELF
    _MIN_SUBMIT = MIN_TOKENS_TO_SUBMIT
    _MAX_STEPS = MAX_STEPS_PER_EXCHANGE

    def __init__(self, cache: list[dict], wm, textgen,
                 max_exchanges: int = 3, max_steps: int = None):
        self.cache = cache
        self._wm = wm
        self._textgen = textgen
        self.max_exchanges = max_exchanges
        self.max_steps = max_steps or self._MAX_STEPS

        # Episode state
        self.exchange = 0
        self.step_in_exchange = 0
        self.output_buffer: list[str] = []
        self.topic = ""
        self.llama_tokens: list[str] = []
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx = 0
        self.absorbed_this_exchange = False

        self.total_grade = 0.0
        self.num_responses = 0

        # Ensure control tokens in WM
        if self._wm:
            for ct in self._ALL_CTRL:
                if ct not in self._wm.vocab:
                    self._wm.observe_sequence([ct])

    def reset(self):
        self.exchange = 0
        self.step_in_exchange = 0
        self.output_buffer = []
        self.total_grade = 0.0
        self.num_responses = 0
        self.absorbed_this_exchange = False

        entry = random.choice(self.cache)
        self.topic = entry["topic"]
        self.llama_tokens = entry["tokens"]

        if self._wm and self.llama_tokens:
            self._wm.observe_sequence(self.llama_tokens)

        self._refresh_options()
        return torch.zeros(32)

    def _refresh_options(self):
        """Build variable-width options: 6-8 content + control tokens."""
        base_context = (
            ["conversation:", self.topic.lower().split()[0]]
            + self.llama_tokens[:10]
        )
        if self.output_buffer:
            self.context_tokens = base_context + ["response:"] + self.output_buffer[-6:]
        else:
            self.context_tokens = base_context

        # Content candidates (target 6-8)
        candidates = []
        recent = self.output_buffer[-3:] if self.output_buffer else _tokenize(self.topic)[:2]
        exclude = set(self.output_buffer[-3:]) | set(self._ALL_CTRL)

        if self._textgen and self._textgen._trained:
            try:
                gen = self._textgen.generate(recent, max_tokens=10,
                                              temperature=1.0, top_k=30)
                new = gen[len(recent):]
                for t in new:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                            and t not in exclude):
                        candidates.append(t)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        if self._wm and len(candidates) < 8:
            try:
                pivots = self._wm.find_pivot_candidates(
                    self.context_tokens[-5:], k=20)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in exclude and len(token) > 1
                            and token not in self._ALL_CTRL):
                        candidates.append(token)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        if len(candidates) < 6:
            fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                        "for", "it", "with", "on", "was", "are", "be", "this",
                        "from", "or", "an", "by"]
            for t in fallback:
                if t not in candidates and t not in exclude:
                    candidates.append(t)
                if len(candidates) >= 6:
                    break

        content_options = candidates[:8]

        # Control tokens (context-dependent)
        control_options = []
        if len(self.output_buffer) >= self._MIN_SUBMIT:
            control_options.append(self._SUBMIT)
        if not self.absorbed_this_exchange:
            control_options.append(self._ABSORB)
        control_options.append(self._FEED_INPUT)
        if len(self.output_buffer) >= 2:
            control_options.append(self._FEED_SELF)

        self.options = content_options + control_options

        # Best option scoring
        best_idx, best_score = 0, -1.0
        for i, opt in enumerate(self.options):
            if opt in self._ALL_CTRL:
                score = 0.5 if (opt == self._SUBMIT and len(self.output_buffer) >= 8) else 0.0
            else:
                score = self._token_relevance(opt)
            if score > best_score:
                best_score = score
                best_idx = i
        self.correct_idx = best_idx

    def _token_relevance(self, token: str) -> float:
        if not self._wm:
            return 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        score = 0.0
        for ct in self.context_tokens[-8:]:
            cid = self._wm.vocab.get(ct)
            if cid is not None:
                score += self._wm._get_raw_edge_weight(cid, tid)
        return score

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int):
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "step": self.step_in_exchange,
                "exchange": self.exchange, "chosen": chosen,
                "num_options": len(self.options)}

        self.step_in_exchange += 1
        reward = 0.0

        if chosen == self._SUBMIT:
            reward = self._do_submit(info)

        elif chosen == self._ABSORB:
            if self._wm and self.llama_tokens:
                self._wm.observe_sequence(self.llama_tokens)
            self.absorbed_this_exchange = True
            info["action"] = "absorb"
            reward = 0.05
            self._refresh_options()

        elif chosen == self._FEED_INPUT:
            if self._wm:
                self._wm.observe_tokens(self.llama_tokens[:15], read_only=True)
            info["action"] = "feed_input"
            reward = 0.0
            self._refresh_options()

        elif chosen == self._FEED_SELF:
            if self._wm and self.output_buffer:
                self._wm.observe_tokens(self.output_buffer, read_only=True)
            info["action"] = "feed_self"
            reward = 0.0
            self._refresh_options()

        else:
            # Content token
            self.output_buffer.append(chosen)
            info["action"] = "write"
            relevance = self._token_relevance(chosen)
            reward = min(0.15, relevance * 0.05)

            if self.step_in_exchange >= self.max_steps:
                reward = self._do_submit(info)
            else:
                self._refresh_options()

        done = self.exchange >= self.max_exchanges
        if done:
            info["avg_grade"] = self.total_grade / max(self.num_responses, 1)
            info["num_responses"] = self.num_responses

        return torch.zeros(32), reward, done, info

    def _do_submit(self, info: dict) -> float:
        """Submit buffer for heuristic grading."""
        output_text = " ".join(self.output_buffer) if self.output_buffer else ""
        info["output"] = output_text
        info["action"] = "submit"
        info["buffer_len"] = len(self.output_buffer)

        if not output_text:
            grade = 1
        else:
            grade = heuristic_grade(
                self._wm, self.output_buffer,
                _tokenize(self.topic), self.llama_tokens)

        self.num_responses += 1
        self.total_grade += grade
        info["grade"] = grade

        grade_reward = (grade - 1) / 4.0

        # Advance exchange
        self.exchange += 1
        self.step_in_exchange = 0
        self.output_buffer = []
        self.absorbed_this_exchange = False

        if self.exchange < self.max_exchanges:
            entry = random.choice(self.cache)
            self.llama_tokens = entry["tokens"]
            if self._wm:
                self._wm.observe_sequence(self.llama_tokens)
            self._refresh_options()

        return grade_reward


def collect_training_steps(wm, an, env, batch_size=5):
    """Collect training steps from conversation env."""
    all_steps = []
    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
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
        gae, nv = 0.0, 0.0
        advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae)
            rets.insert(0, gae + vals[t])
            nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
    return all_steps


def ppo_update(an, all_steps, optimizer, bce_weight=0.5):
    """PPO + BCE update with group-by-width batching."""
    if not all_steps:
        return

    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)

    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0
        for width, steps in by_width.items():
            ctx_batch = torch.stack([s[0] for s in steps])
            opt_batch = torch.stack([s[1] for s in steps])
            act_batch = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_batch = torch.tensor([s[3] for s in steps])
            adv_batch = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_batch = torch.tensor([s[5] for s in steps])
            corr_batch = torch.tensor([s[6] for s in steps])

            logits, v = an((ctx_batch, opt_batch))
            conf = an.last_confidence
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_batch)
            ratio = torch.exp(nlp - olp_batch)

            ppo_loss = (-torch.min(ratio * adv_batch,
                                  torch.clamp(ratio, 0.8, 1.2) * adv_batch).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_batch)
                        - 0.05 * dist.entropy().mean())
            bce_loss = F.binary_cross_entropy(conf, corr_batch)
            batch_loss = ppo_loss + bce_weight * bce_loss

            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad()
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def run_live_training(episodes: int = 15):
    """Train against live Llama, logging grade trends."""
    print(f"\n{'═' * 70}")
    print(f"  LIVE CONVERSATION TRAINING — {episodes} episodes")
    print(f"{'═' * 70}\n")

    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "checkpoints", "leading_model.pt")
    result = load_checkpoint(ckpt_path)
    wm, an = result["wm"], result["an"]

    # Build TextGen
    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
    if sequences:
        tg.build_vocab(sequences)
        for token in wm.vocab:
            if token not in tg.token_to_id:
                tg.token_to_id[token] = len(tg.token_to_id)
        tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}
        tg.train(sequences, epochs=20, lr=1e-3, verbose=False)
        print(f"TextGen: {len(sequences)} seqs, vocab={len(tg.token_to_id)}")

    env = LlamaConversationEnv(max_exchanges=3)
    env.set_tools(wm, tg)

    optimizer = torch.optim.Adam(an.parameters(), lr=1e-4)
    grades = []
    outputs = []

    for ep in range(episodes):
        t0 = time.time()
        steps = collect_training_steps(wm, an, env, batch_size=1)
        ppo_update(an, steps, optimizer)

        # Extract results from last step's info
        ep_grades = []
        ep_outputs = []
        for s in steps:
            # Can't easily get info from steps, so re-run one episode greedy for logging
            pass

        # Run one greedy episode for logging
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
                action = F.softmax(logits, dim=-1).argmax().item()
            obs, reward, done, info = env.step(action)
            if "grade" in info:
                ep_grades.append(info["grade"])
                ep_outputs.append(info.get("output", ""))

        # Store Llama's messages to corpus
        for entry in env.transcript:
            if entry.get("speaker") == "llama" and "text" in entry:
                store_to_corpus(_tokenize(entry["text"]))

        elapsed = time.time() - t0
        avg_grade = sum(ep_grades) / len(ep_grades) if ep_grades else 0
        grades.append(avg_grade)

        print(f"  Ep {ep+1:>3}/{episodes} | grade: {avg_grade:.1f}/5 | "
              f"topic: {env.topic[:30]} | time: {elapsed:.1f}s")
        for i, (g, o) in enumerate(zip(ep_grades, ep_outputs)):
            tokens = o.split()
            content = [t for t in tokens if t not in
                       {"the", "is", "and", "a", "to", "in", "of", "that", "for", "it"}]
            print(f"    Exchange {i+1}: grade {g}/5 | "
                  f"content tokens: {content[:8]} | full: {o[:60]}")

    # Summary
    print(f"\n{'─' * 70}")
    print(f"  GRADE TREND (per episode):")
    for i, g in enumerate(grades):
        bar = "█" * int(g * 4)
        print(f"    Ep {i+1:>3}: {g:.1f}/5 {bar}")

    if len(grades) >= 4:
        first_half = sum(grades[:len(grades)//2]) / (len(grades)//2)
        second_half = sum(grades[len(grades)//2:]) / (len(grades) - len(grades)//2)
        print(f"\n  First half avg:  {first_half:.2f}/5")
        print(f"  Second half avg: {second_half:.2f}/5")
        print(f"  Trend: {'+' if second_half > first_half else ''}"
              f"{second_half - first_half:.2f}")

    return grades


def run_offline_training(episodes: int = 100, batch_size: int = 5):
    """Fast training against cached messages with heuristic grades."""
    cache = load_cache()
    if len(cache) < 5:
        print(f"Need at least 5 cached messages. Have {len(cache)}.")
        print(f"Run: python3 -u experiments/train_conversation.py --collect 20")
        return

    print(f"\n{'═' * 70}")
    print(f"  OFFLINE CONVERSATION TRAINING — {episodes} episodes")
    print(f"  Cache: {len(cache)} messages")
    print(f"{'═' * 70}\n")

    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "checkpoints", "leading_model.pt")
    result = load_checkpoint(ckpt_path)
    wm, an = result["wm"], result["an"]

    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
    if sequences:
        tg.build_vocab(sequences)
        for token in wm.vocab:
            if token not in tg.token_to_id:
                tg.token_to_id[token] = len(tg.token_to_id)
        tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}
        tg.train(sequences, epochs=20, lr=1e-3, verbose=False)
        print(f"TextGen: {len(sequences)} seqs, vocab={len(tg.token_to_id)}")

    env = OfflineConversationEnv(cache, wm, tg, max_exchanges=3)
    optimizer = torch.optim.Adam(an.parameters(), lr=1e-4)

    num_rounds = episodes // batch_size
    grade_history = []

    t0 = time.time()
    for round_i in range(num_rounds):
        steps = collect_training_steps(wm, an, env, batch_size=batch_size)
        ppo_update(an, steps, optimizer)

        # Eval: run 3 greedy episodes
        if (round_i + 1) % max(1, num_rounds // 10) == 0:
            eval_grades = []
            for _ in range(3):
                env.reset()
                wm.reset_memory()
                done = False
                ep_output = []
                while not done:
                    tokens = env.get_problem_tokens()
                    wm.observe_tokens(tokens, read_only=True)
                    ctx_t, opt_t = wm.get_compact_state_structured(
                        env.get_option_tokens(),
                        context_tokens=env.get_context_tokens())
                    with torch.no_grad():
                        logits, _ = an((ctx_t, opt_t))
                        action = F.softmax(logits, dim=-1).argmax().item()
                    obs, reward, done, info = env.step(action)
                    if "grade" in info:
                        eval_grades.append(info["grade"])
                    if "output" in info:
                        ep_output.append(info["output"])

            avg_g = sum(eval_grades) / len(eval_grades) if eval_grades else 0
            grade_history.append(avg_g)
            elapsed = time.time() - t0
            print(f"  Round {round_i+1:>4}/{num_rounds} | "
                  f"grade: {avg_g:.1f}/5 | "
                  f"time: {elapsed:.0f}s")
            if ep_output:
                # Show last output
                tokens = ep_output[-1].split()
                content = [t for t in tokens if t not in
                           {"the", "is", "and", "a", "to", "in", "of", "that"}]
                print(f"    Last output: {ep_output[-1][:70]}")
                print(f"    Content tokens: {content[:10]}")

    print(f"\n{'─' * 70}")
    print(f"  GRADE TREND:")
    for i, g in enumerate(grade_history):
        bar = "█" * int(g * 4)
        print(f"    Eval {i+1:>3}: {g:.1f}/5 {bar}")

    if len(grade_history) >= 2:
        first = grade_history[0]
        last = grade_history[-1]
        print(f"\n  Start: {first:.2f}/5 → End: {last:.2f}/5 | "
              f"Δ = {last - first:+.2f}")

    total = time.time() - t0
    print(f"  Total time: {total:.1f}s ({total/60:.1f}min)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true",
                        help="Train against live Llama")
    parser.add_argument("--offline", action="store_true",
                        help="Train against cached messages")
    parser.add_argument("--collect", type=int, default=0,
                        help="Collect N Llama messages and cache them")
    parser.add_argument("--episodes", type=int, default=15,
                        help="Training episodes")
    parser.add_argument("--batch", type=int, default=5,
                        help="Batch size for offline training")
    args = parser.parse_args()

    if args.collect > 0:
        test = _call_llama("Say ok", max_tokens=5)
        if not test:
            print("Llama not available. Start ollama first.")
            sys.exit(1)
        collect_llama_messages(args.collect)
        return

    if args.live:
        test = _call_llama("Say ok", max_tokens=5)
        if not test:
            print("Llama not available. Start ollama first.")
            sys.exit(1)
        run_live_training(args.episodes)
    elif args.offline:
        run_offline_training(args.episodes, args.batch)
    else:
        print("Specify --live, --offline, or --collect N")
        print("Example: python3 -u experiments/train_conversation.py --collect 20")
        print("         python3 -u experiments/train_conversation.py --offline --episodes 100")
        print("         python3 -u experiments/train_conversation.py --live --episodes 15")


if __name__ == "__main__":
    main()
