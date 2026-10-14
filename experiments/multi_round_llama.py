"""
Multi-Round Llama Sessions — P3 Cumulative Knowledge Acquisition.

Multiple conversation rounds with Llama, with verification between
each round. Tests whether knowledge compounds: does round 2 build
on round 1? Does retention improve with repeated exposure?

Structure:
  Round 1: Ask 5 questions, absorb, verify all 5
  Round 2: Ask 5 NEW questions, absorb, verify all 10
  Round 3: Ask 5 NEW questions, absorb, verify all 15
  ... and also re-verify round 1 questions (retention over time)

Tracks:
  - Per-round retention (how much of THIS round stuck)
  - Cumulative retention (how much of ALL rounds stuck)
  - Retroactive retention (does new learning erase old?)
  - WM growth per round
  - CFI trajectory

Usage:
    python3 -m experiments.multi_round_llama
    python3 -m experiments.multi_round_llama --rounds 3 --per-round 5
"""

import argparse
import json
import os
import random
import sys
import urllib.request
import urllib.error
from datetime import datetime

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.conversation_generator import conversation_starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.topic_continuation import topic_continuation_starter_library
from src.environments.text_generation import text_generation_starter_library
from src.environments.facts_qa import FactsQAEnv
from chat import find_reply_sequences, find_relevant_tokens, tokenize


# ── Questions organized by round ──

ROUND_QUESTIONS = [
    # Round 1: Basic geography
    [
        ("What is the capital of Portugal? Answer in one sentence.", "capital Portugal", "Lisbon"),
        ("What is the capital of South Korea? Answer in one sentence.", "capital South Korea", "Seoul"),
        ("What continent is Nigeria in? Answer in one sentence.", "where Nigeria continent", "Africa"),
        ("What is the capital of Greece? Answer in one sentence.", "capital Greece", "Athens"),
        ("What continent is Chile in? Answer in one sentence.", "where Chile continent", "South America"),
    ],
    # Round 2: Science
    [
        ("What is the chemical symbol for sodium? Answer in one sentence.", "symbol sodium", "Na"),
        ("What is the boiling point of water in Celsius? Answer in one sentence.", "boiling water Celsius", "100"),
        ("What planet is closest to the Sun? Answer in one sentence.", "closest planet Sun", "Mercury"),
        ("What is the chemical symbol for potassium? Answer in one sentence.", "symbol potassium", "K"),
        ("How many bones are in the adult human body? Answer in one sentence.", "bones human body", "206"),
    ],
    # Round 3: General knowledge
    [
        ("What is the largest ocean on Earth? Answer in one sentence.", "largest ocean", "Pacific"),
        ("Who wrote Romeo and Juliet? Answer in one sentence.", "wrote Romeo Juliet", "Shakespeare"),
        ("What language is most spoken in Brazil? Answer in one sentence.", "language Brazil", "Portuguese"),
        ("What is the longest river in the world? Answer in one sentence.", "longest river world", "Nile"),
        ("How many strings does a standard guitar have? Answer in one sentence.", "strings guitar", "six"),
    ],
]


def ask_llama(prompt: str, model: str = "llama3.1", max_tokens: int = 80) -> str | None:
    url = "http://localhost:11434/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.7},
    }).encode()
    req = urllib.request.Request(url, data=payload,
                                headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            return data.get("response", "").strip()
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        return None


def build_summertalk(train_episodes: int = 200, seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)

    all_data = (list(starter_library("standard"))
                + list(facts_starter_library("standard"))
                + list(text_starter_library("standard"))
                + list(conversation_starter_library("standard"))
                + list(topic_continuation_starter_library("standard"))
                + list(text_generation_starter_library("comprehensive")))
    random.shuffle(all_data)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)

    env = FactsQAEnv(difficulty=2)
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    for _ in range(train_episodes // batch_size):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False
            while not done:
                tk = env.get_problem_tokens()
                wm.observe_tokens(tk, read_only=True)
                s = wm.get_compact_state_tensor(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    lo, v = an(s)
                    p = F.softmax(lo, -1)
                    d = torch.distributions.Categorical(p)
                    a = d.sample()
                states.append(s.clone())
                actions.append(a.item())
                lps.append(d.log_prob(a).item())
                vals.append(v.item())
                _, r, done, _ = env.step(a.item())
                rews.append(r)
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
            lo, v = an(st)
            p = F.softmax(lo, -1)
            d = torch.distributions.Categorical(p)
            nlp = d.log_prob(at)
            ent = d.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(v, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    return wm, an


def summertalk_respond(wm, an, query_tokens):
    wm.reset_memory()
    wm.observe_tokens(query_tokens, read_only=True)
    reply_responses = find_reply_sequences(wm, query_tokens)
    if reply_responses:
        candidates = []
        for resp_tokens in reply_responses[:4]:
            candidates.append(" ".join(resp_tokens))
        candidates.append("I don't know about that")
        while len(candidates) < 5:
            candidates.append("I don't know about that")
        option_tokens = [c.split() for c in candidates]
        state = wm.get_compact_state_tensor(
            option_tokens, context_tokens=query_tokens)
        with torch.no_grad():
            logits, _ = an(state)
            action = logits.argmax().item()
        return candidates[action]
    relevant = find_relevant_tokens(wm, query_tokens, n=10)
    if not relevant:
        return "I don't have information about that."
    top_token, top_score = relevant[0]
    if top_score < 5:
        return "I don't have information about that."
    return top_token


def verify_all(wm, an, all_questions_so_far, log):
    """Verify retention of all questions asked so far."""
    correct = 0
    total = 0
    results = []
    for question, verify_q, expected in all_questions_so_far:
        tokens = tokenize(verify_q)
        response = summertalk_respond(wm, an, tokens)
        is_correct = expected.lower() in response.lower()
        if is_correct:
            correct += 1
        total += 1
        results.append((verify_q, response, expected, is_correct))
    return correct, total, results


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  MULTI-ROUND LLAMA SESSIONS — P3 Cumulative Knowledge")
    log(f"  {args.rounds} rounds, {args.per_round} questions/round")
    log("=" * 70)

    # Check ollama
    test = ask_llama("Say hello", model=args.model, max_tokens=10)
    if test is None:
        log("  ERROR: Cannot connect to ollama. Start with: ollama serve")
        return
    log(f"  Llama ({args.model}) responding.")

    # Build agent
    log(f"  Building Summertalk ({args.train} train eps)...")
    wm, an = build_summertalk(args.train, args.seed)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    all_questions_so_far = []
    round_results = []
    absorption_volumes = [1, 2, 3]  # Increase absorption per round

    for round_idx in range(min(args.rounds, len(ROUND_QUESTIONS))):
        vol = absorption_volumes[min(round_idx, len(absorption_volumes) - 1)]
        questions = ROUND_QUESTIONS[round_idx][:args.per_round]

        log(f"\n{'─' * 70}")
        log(f"  ROUND {round_idx + 1} ({len(questions)} questions, {vol}x absorption)")
        log(f"{'─' * 70}")

        diag_before = wm.get_diagnostics()

        # Ask Llama and absorb
        round_exchanges = []
        for question, verify_q, expected in questions:
            llama_resp = ask_llama(question, model=args.model)
            if llama_resp is None:
                log(f"    [SKIP] {question[:40]}... (no response)")
                continue

            resp_tokens = tokenize(llama_resp)
            q_tokens = tokenize(question.replace("Answer in one sentence.", "").strip())

            # Absorb at specified volume
            for _ in range(vol):
                wm.observe_sequence(resp_tokens)
                qa_seq = q_tokens + ["REPLY"] + resp_tokens
                wm.observe_sequence(qa_seq)

            log(f"    Q: {question[:50]}...")
            log(f"    A: {llama_resp[:60]}...")

            all_questions_so_far.append((question, verify_q, expected))
            round_exchanges.append({
                "question": question,
                "llama": llama_resp,
                "tokens": len(resp_tokens),
            })

        diag_after = wm.get_diagnostics()
        growth = diag_after['total_nodes'] - diag_before['total_nodes']
        log(f"\n  WM growth: +{growth} nodes "
            f"({diag_after['total_nodes']} total)")

        # Verify THIS round
        round_qs = questions[:len(round_exchanges)]
        round_correct = 0
        for q, vq, exp in round_qs:
            tokens = tokenize(vq)
            resp = summertalk_respond(wm, an, tokens)
            hit = exp.lower() in resp.lower()
            if hit:
                round_correct += 1
            mark = "OK" if hit else "MISS"
            log(f"    [{mark}] {vq} → {resp[:40]}...")

        round_retention = round_correct / max(len(round_qs), 1)
        log(f"  Round {round_idx + 1} retention: "
            f"{round_correct}/{len(round_qs)} ({round_retention:.0%})")

        # Verify ALL cumulative
        cum_correct, cum_total, cum_results = verify_all(
            wm, an, all_questions_so_far, log)
        cum_retention = cum_correct / max(cum_total, 1)
        log(f"  Cumulative retention: "
            f"{cum_correct}/{cum_total} ({cum_retention:.0%})")

        # Check retroactive (round 1 questions still retained?)
        if round_idx > 0:
            r1_qs = ROUND_QUESTIONS[0][:args.per_round]
            r1_correct = 0
            for q, vq, exp in r1_qs:
                tokens = tokenize(vq)
                resp = summertalk_respond(wm, an, tokens)
                if exp.lower() in resp.lower():
                    r1_correct += 1
            retro = r1_correct / max(len(r1_qs), 1)
            log(f"  Round 1 retroactive: "
                f"{r1_correct}/{len(r1_qs)} ({retro:.0%})")
        else:
            retro = round_retention

        round_results.append({
            "round": round_idx + 1,
            "round_retention": round_retention,
            "cumulative_retention": cum_retention,
            "retroactive_r1": retro,
            "wm_nodes": diag_after['total_nodes'],
            "exchanges": round_exchanges,
        })

    # ── Summary ──
    log(f"\n{'═' * 70}")
    log("  SUMMARY")
    log(f"{'═' * 70}")
    log(f"  {'Round':<8} {'This Round':>12} {'Cumulative':>12} {'R1 Retro':>12} {'WM Nodes':>10}")
    log(f"  {'─' * 56}")
    for r in round_results:
        log(f"  {r['round']:<8} {r['round_retention']:>11.0%} "
            f"{r['cumulative_retention']:>11.0%} "
            f"{r['retroactive_r1']:>11.0%} "
            f"{r['wm_nodes']:>10}")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in [f"multi_round_llama_{ts}.txt", "latest_multi_round_llama.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)

    with open(os.path.join(transcript_dir, f"multi_round_llama_data_{ts}.json"), "w") as f:
        json.dump({"config": vars(args), "results": round_results}, f, indent=2)

    log(f"  Saved to experiments/transcripts/latest_multi_round_llama.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--per-round", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="llama3.1")
    args = parser.parse_args()
    main(args)
