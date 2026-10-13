"""
Conversational Samples — Generate readable agent conversation transcripts.

Tests two modes:
  1. Agent ↔ Agent: Two ANs with different knowledge domains converse,
     sharing knowledge through natural language exchange.
  2. Agent solo Q&A: Single agent answering a curated set of questions
     across all domains, demonstrating retrieval quality.

Saves transcripts to experiments/transcripts/ for human review.

Usage:
    python3 -m experiments.conversation_samples
    python3 -m experiments.conversation_samples --train 1000
"""

import argparse
import random
import sys
import os
import json
from datetime import datetime

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import (
    facts_starter_library, _geography_sequences, _science_sequences,
    _taxonomy_sequences, _temporal_sequences,
    CAPITALS, ELEMENTS, CATEGORIES, CONTINENTS, DAYS, MONTHS,
)
from src.data_generators.conversation_generator import conversation_starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.topic_continuation import topic_continuation_starter_library
from src.environments.text_generation import text_generation_starter_library
from src.environments.facts_qa import FactsQAEnv
from chat import find_reply_sequences, find_relevant_tokens, tokenize


def build_agent(domain_seqs: list[list[str]], conv_seqs: list[list[str]],
                train_episodes: int = 200, seed: int = 42, label: str = "agent"):
    """Build a WM + trained AN for a specific domain."""
    random.seed(seed)
    torch.manual_seed(seed)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    all_data = domain_seqs + conv_seqs
    random.shuffle(all_data)
    wm.pre_teach(all_data, verbose=False)

    # Train AN on FactsQA
    env = FactsQAEnv(difficulty=2)
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for _ in range(updates):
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

    diag = wm.get_diagnostics()
    print(f"  {label}: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm, an


def agent_respond(wm, an, query_tokens: list[str]) -> str:
    """Get an agent's response to a query (reuses chat.py logic)."""
    wm.reset_memory()
    wm.observe_tokens(query_tokens, read_only=True)

    reply_responses = find_reply_sequences(wm, query_tokens)

    if reply_responses:
        candidates = []
        for resp_tokens in reply_responses[:4]:
            candidates.append(" ".join(resp_tokens))
        candidates.append("I don't know")
        while len(candidates) < 5:
            candidates.append("I don't know")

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


def run_solo_qa(wm, an, label: str) -> list[dict]:
    """Run the agent through a curated set of questions."""
    questions = [
        # Geography
        ("what capital France", "Paris"),
        ("what capital Japan", "Tokyo"),
        ("where is Germany", "Europe"),
        ("tell about Brazil", None),
        ("what capital Egypt", "Cairo"),
        # Science
        ("symbol oxygen", "O"),
        ("symbol gold", "Au"),
        ("what state iron", "solid"),
        ("tell about hydrogen", None),
        ("number carbon", "6"),
        # Taxonomy
        ("what is a cat", "mammal"),
        ("what is an eagle", "bird"),
        ("what is a shark", "fish"),
        ("what is a snake", "reptile"),
        ("what is an apple", "fruit"),
        # Temporal
        ("what after Monday", "Tuesday"),
        ("what after January", "February"),
        ("what before Friday", "Thursday"),
        # Social
        ("hello", None),
        ("what can you do", None),
    ]

    exchanges = []
    for query_str, expected in questions:
        tokens = tokenize(query_str)
        response = agent_respond(wm, an, tokens)

        correct = None
        if expected:
            correct = expected.lower() in response.lower()

        exchanges.append({
            "query": query_str,
            "response": response,
            "expected": expected,
            "correct": correct,
        })

    return exchanges


def run_agent_dialogue(wm_a, an_a, wm_b, an_b,
                       label_a: str, label_b: str,
                       num_rounds: int = 15) -> list[dict]:
    """Two agents converse — agent A asks, agent B answers, then swap.

    After each answer, the answering agent's response gets written to
    the questioner's WM as a teaching sequence (knowledge exchange via
    conversation).
    """
    # Curated conversation starters for cross-domain exchange
    a_asks_b = [
        "what capital France",
        "where is Japan",
        "tell about Germany",
        "what capital India",
        "where is Brazil",
        "what after Monday",
        "what is a cat",
    ]
    b_asks_a = [
        "symbol oxygen",
        "tell about gold",
        "symbol iron",
        "what state carbon",
        "number hydrogen",
        "what is an eagle",
        "what after March",
    ]

    exchanges = []
    for i in range(min(num_rounds, len(a_asks_b) + len(b_asks_a))):
        if i % 2 == 0 and i // 2 < len(a_asks_b):
            # A asks B
            query_str = a_asks_b[i // 2]
            asker, answerer = label_a, label_b
            asker_wm, answerer_wm = wm_a, wm_b
            answerer_an = an_b
        elif i // 2 < len(b_asks_a):
            # B asks A
            query_str = b_asks_a[i // 2]
            asker, answerer = label_b, label_a
            asker_wm, answerer_wm = wm_b, wm_a
            answerer_an = an_a
        else:
            break

        tokens = tokenize(query_str)
        response = agent_respond(answerer_wm, answerer_an, tokens)

        # Knowledge transfer: write the exchange to the asker's WM
        resp_tokens = tokenize(response)
        if resp_tokens and "don't" not in response.lower():
            exchange_seq = tokens + ["REPLY"] + resp_tokens
            asker_wm.observe_sequence(exchange_seq)

        exchanges.append({
            "speaker": asker,
            "role": "asks",
            "query": query_str,
            "respondent": answerer,
            "response": response,
        })

    return exchanges


def format_solo_transcript(exchanges: list[dict], label: str) -> str:
    """Format solo Q&A as readable text."""
    lines = [f"{'=' * 60}"]
    lines.append(f"  {label} — Solo Q&A")
    lines.append(f"{'=' * 60}")
    lines.append("")

    correct_count = sum(1 for e in exchanges if e.get("correct") is True)
    total_graded = sum(1 for e in exchanges if e.get("correct") is not None)

    for e in exchanges:
        mark = ""
        if e["correct"] is True:
            mark = " [correct]"
        elif e["correct"] is False:
            mark = " [WRONG]"

        lines.append(f"  you> {e['query']}")
        lines.append(f"  bot> {e['response']}{mark}")
        if e["correct"] is False and e["expected"]:
            lines.append(f"       (expected: {e['expected']})")
        lines.append("")

    if total_graded > 0:
        lines.append(f"  Score: {correct_count}/{total_graded} "
                     f"({correct_count/total_graded:.0%})")
    lines.append("")
    return "\n".join(lines)


def format_dialogue_transcript(exchanges: list[dict],
                                label_a: str, label_b: str) -> str:
    """Format agent dialogue as readable text."""
    lines = [f"{'=' * 60}"]
    lines.append(f"  {label_a} <-> {label_b} — Cross-Domain Dialogue")
    lines.append(f"{'=' * 60}")
    lines.append("")

    for e in exchanges:
        lines.append(f"  {e['speaker']}> {e['query']}")
        lines.append(f"  {e['respondent']}> {e['response']}")
        lines.append("")

    return "\n".join(lines)


def run_post_exchange_qa(wm_a, an_a, wm_b, an_b,
                         label_a: str, label_b: str) -> str:
    """After dialogue, test whether agents learned from the exchange."""
    lines = [f"{'=' * 60}"]
    lines.append(f"  Post-Exchange Verification")
    lines.append(f"{'=' * 60}")
    lines.append("")

    # Test agent A on science questions (B's domain)
    a_tests = [
        ("symbol oxygen", "O"),
        ("symbol gold", "Au"),
        ("what state iron", "solid"),
    ]
    lines.append(f"  {label_a} answering {label_b}'s domain after exchange:")
    for query_str, expected in a_tests:
        tokens = tokenize(query_str)
        response = agent_respond(wm_a, an_a, tokens)
        correct = expected.lower() in response.lower()
        mark = "[correct]" if correct else "[WRONG]"
        lines.append(f"    Q: {query_str}")
        lines.append(f"    A: {response} {mark}")
    lines.append("")

    # Test agent B on geography questions (A's domain)
    b_tests = [
        ("what capital France", "Paris"),
        ("what capital Japan", "Tokyo"),
        ("where is Germany", "Europe"),
    ]
    lines.append(f"  {label_b} answering {label_a}'s domain after exchange:")
    for query_str, expected in b_tests:
        tokens = tokenize(query_str)
        response = agent_respond(wm_b, an_b, tokens)
        correct = expected.lower() in response.lower()
        mark = "[correct]" if correct else "[WRONG]"
        lines.append(f"    Q: {query_str}")
        lines.append(f"    A: {response} {mark}")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Conversation Samples")
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Ensure output directory exists
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  CONVERSATION SAMPLES — {args.train} training episodes")
    print(f"{'=' * 60}\n")

    # Build shared conversation data
    conv_data = conversation_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")
    gen_data = text_generation_starter_library("comprehensive")
    shared_conv = conv_data + topic_data + gen_data

    # --- Agent A: Geography + Taxonomy specialist ---
    geo_data = _geography_sequences() + _taxonomy_sequences() + _temporal_sequences()
    print("  Building Agent A (Geography + Taxonomy)...")
    wm_a, an_a = build_agent(geo_data, shared_conv, args.train, args.seed, "Agent A")

    # --- Agent B: Science specialist ---
    sci_data = _science_sequences() + _taxonomy_sequences() + _temporal_sequences()
    print("  Building Agent B (Science + Taxonomy)...")
    wm_b, an_b = build_agent(sci_data, shared_conv, args.train, args.seed + 1, "Agent B")

    # --- Full agent: all domains ---
    all_domain_data = (
        _geography_sequences() + _science_sequences()
        + _taxonomy_sequences() + _temporal_sequences()
    )
    print("  Building Full Agent (all domains)...")
    wm_full, an_full = build_agent(all_domain_data, shared_conv, args.train, args.seed, "Full Agent")

    # ============================
    # 1. Solo Q&A — Full Agent
    # ============================
    print("\n  Running solo Q&A (Full Agent)...")
    solo_exchanges = run_solo_qa(wm_full, an_full, "Full Agent")
    solo_text = format_solo_transcript(solo_exchanges, "Full Agent")
    print(solo_text)

    # ============================
    # 2. Solo Q&A — Specialist Agents (before exchange)
    # ============================
    print("  Running solo Q&A (specialists before exchange)...")
    solo_a = run_solo_qa(wm_a, an_a, "Agent A (Geo)")
    solo_b = run_solo_qa(wm_b, an_b, "Agent B (Sci)")
    solo_a_text = format_solo_transcript(solo_a, "Agent A (Geography specialist)")
    solo_b_text = format_solo_transcript(solo_b, "Agent B (Science specialist)")

    # ============================
    # 3. Agent ↔ Agent Dialogue
    # ============================
    print("  Running agent dialogue...")
    dialogue = run_agent_dialogue(wm_a, an_a, wm_b, an_b,
                                  "Agent_A(Geo)", "Agent_B(Sci)", num_rounds=14)
    dialogue_text = format_dialogue_transcript(dialogue, "Agent_A(Geo)", "Agent_B(Sci)")
    print(dialogue_text)

    # ============================
    # 4. Post-exchange verification
    # ============================
    post_text = run_post_exchange_qa(wm_a, an_a, wm_b, an_b,
                                     "Agent_A(Geo)", "Agent_B(Sci)")
    print(post_text)

    # ============================
    # Save transcript
    # ============================
    transcript_path = os.path.join(transcript_dir, f"conversation_{timestamp}.txt")

    full_transcript = "\n".join([
        f"Labyrinth Conversation Samples",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Training: {args.train} episodes, seed {args.seed}",
        f"",
        f"=" * 60,
        f"  SECTION 1: Full Agent Solo Q&A",
        f"=" * 60,
        f"",
        solo_text,
        f"",
        f"=" * 60,
        f"  SECTION 2: Specialist Agents Before Exchange",
        f"=" * 60,
        f"",
        solo_a_text,
        solo_b_text,
        f"",
        f"=" * 60,
        f"  SECTION 3: Agent-to-Agent Dialogue (Knowledge Exchange)",
        f"=" * 60,
        f"",
        dialogue_text,
        f"",
        f"=" * 60,
        f"  SECTION 4: Post-Exchange Verification",
        f"=" * 60,
        f"",
        post_text,
    ])

    with open(transcript_path, "w") as f:
        f.write(full_transcript)
    print(f"\n  Transcript saved: {transcript_path}")

    # Also save a stable latest copy for easy git tracking
    latest_path = os.path.join(transcript_dir, "latest_conversation.txt")
    with open(latest_path, "w") as f:
        f.write(full_transcript)
    print(f"  Latest copy: {latest_path}")


if __name__ == "__main__":
    main()
