"""
Summertalk ↔ Llama Conversation — Cross-architecture knowledge exchange.

Summertalk converses with on-device Llama (via ollama). The flow:
  1. Summertalk asks questions based on its knowledge gaps or curiosity
  2. Llama responds in natural language
  3. Summertalk absorbs the response via observe_sequence()
  4. Verification: test whether Summertalk retained the knowledge

Metrics tracked:
  - Knowledge acquisition: % of Llama-provided facts retained
  - Vocabulary growth: unique tokens in WM before/after
  - Conversational Fluency Index (CFI):
      * Unique complete sentences the agent can produce
      * Vocabulary size used in outputs
      * Average response length
      * Grammatical complexity (tokens per response)

Saves full conversation transcripts for human review.

Usage:
    python3 -m experiments.llama_conversation
    python3 -m experiments.llama_conversation --rounds 30 --train 500

Requires: ollama running locally with llama3.1 model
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


# ── Llama interface ──

def ask_llama(prompt: str, model: str = "llama3.1",
              max_tokens: int = 80) -> str | None:
    """Query local ollama instance. Returns response text or None on failure."""
    url = "http://localhost:11434/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.7},
    }).encode()

    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            return data.get("response", "").strip()
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        print(f"    [llama error: {e}]")
        return None


# ── Summertalk agent ──

def build_summertalk(train_episodes: int = 200, seed: int = 42):
    """Build a full Summertalk agent (WM + trained AN)."""
    random.seed(seed)
    torch.manual_seed(seed)

    # Load all standard teaching data
    math_data = list(starter_library("standard"))
    facts_data = list(facts_starter_library("standard"))
    text_data = list(text_starter_library("standard"))
    conv_data = list(conversation_starter_library("standard"))
    topic_data = list(topic_continuation_starter_library("standard"))
    gen_data = list(text_generation_starter_library("comprehensive"))

    all_data = math_data + facts_data + text_data + conv_data + topic_data + gen_data
    random.shuffle(all_data)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)

    # Train AN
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

    return wm, an


def summertalk_respond(wm, an, query_tokens: list[str]) -> str:
    """Get Summertalk's response to a query."""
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


def compute_fluency_metrics(responses: list[str]) -> dict:
    """Compute Conversational Fluency Index metrics."""
    if not responses:
        return {"unique_sentences": 0, "vocab_size": 0,
                "avg_length": 0, "max_length": 0, "cfi": 0.0}

    # Filter out non-answers
    real_responses = [r for r in responses
                      if "don't" not in r.lower() and len(r.split()) > 1]

    unique_sentences = len(set(real_responses))
    all_tokens = set()
    total_length = 0
    max_length = 0
    for r in real_responses:
        words = r.split()
        all_tokens.update(words)
        total_length += len(words)
        max_length = max(max_length, len(words))

    vocab_size = len(all_tokens)
    avg_length = total_length / max(len(real_responses), 1)

    # CFI = unique_sentences * vocab_size * avg_length / 1000
    # Unbounded, tracks growth over time
    cfi = unique_sentences * vocab_size * avg_length / 1000

    return {
        "unique_sentences": unique_sentences,
        "total_responses": len(real_responses),
        "vocab_size": vocab_size,
        "avg_length": round(avg_length, 1),
        "max_length": max_length,
        "cfi": round(cfi, 2),
    }


# ── Conversation topics ──

# Questions Summertalk asks Llama — things outside its current knowledge
LLAMA_QUESTIONS = [
    # Novel geography (not in training data)
    "What is the capital of Portugal? Answer in one sentence.",
    "What is the capital of South Korea? Answer in one sentence.",
    "What continent is Nigeria in? Answer in one sentence.",
    # Novel science
    "What is the chemical symbol for sodium? Answer in one sentence.",
    "What is the boiling point of water in Celsius? Answer in one sentence.",
    "What planet is closest to the Sun? Answer in one sentence.",
    # Novel taxonomy
    "Is a dolphin a mammal or a fish? Answer in one sentence.",
    "What type of animal is a frog? Answer in one sentence.",
    # General knowledge
    "What is the largest ocean on Earth? Answer in one sentence.",
    "How many days are in a leap year? Answer in one sentence.",
    "What language is most spoken in Brazil? Answer in one sentence.",
    "Who wrote Romeo and Juliet? Answer in one sentence.",
    # Deeper science
    "What is photosynthesis? Answer in one sentence.",
    "What is DNA? Answer in one sentence.",
    "What causes tides in the ocean? Answer in one sentence.",
]

# Verification questions — test if Summertalk retained Llama's answers
VERIFICATION = [
    ("what capital Portugal", "Lisbon"),
    ("what capital South Korea", "Seoul"),
    ("where Nigeria", "Africa"),
    ("symbol sodium", "Na"),
    ("boiling water", "100"),
    ("closest planet Sun", "Mercury"),
    ("dolphin mammal fish", "mammal"),
    ("what is a frog", "amphibian"),
    ("largest ocean", "Pacific"),
    ("days leap year", "366"),
    ("language Brazil", "Portuguese"),
    ("who wrote Romeo Juliet", "Shakespeare"),
    ("what photosynthesis", "plant"),
    ("what DNA", None),  # Accept any reasonable answer
    ("what causes tides", "moon"),
]


def run_conversation(wm, an, num_rounds: int = 15, model: str = "llama3.1"):
    """Run Summertalk ↔ Llama conversation."""
    exchanges = []
    wm_vocab_before = len(wm.vocab)
    diag_before = wm.get_diagnostics()

    # Collect Summertalk's pre-conversation responses for fluency baseline
    pre_responses = []
    for q, _ in VERIFICATION:
        tokens = tokenize(q)
        resp = summertalk_respond(wm, an, tokens)
        pre_responses.append(resp)

    rounds_to_run = min(num_rounds, len(LLAMA_QUESTIONS))

    for i in range(rounds_to_run):
        question = LLAMA_QUESTIONS[i]

        # Summertalk asks Llama
        llama_response = ask_llama(question, model=model)
        if llama_response is None:
            exchanges.append({
                "round": i + 1,
                "summertalk_asks": question,
                "llama_responds": "[ERROR: no response]",
                "absorbed": False,
            })
            continue

        # Absorb Llama's response into Summertalk's WM
        resp_tokens = tokenize(llama_response)
        if resp_tokens:
            # Teach as raw sentence (format independence!)
            wm.observe_sequence(resp_tokens)
            # Also teach as Q&A pair for REPLY retrieval
            q_tokens = tokenize(question)
            qa_seq = q_tokens + ["REPLY"] + resp_tokens
            wm.observe_sequence(qa_seq)

        # Summertalk tries to respond to the same question
        q_tokens_simple = tokenize(question.replace("Answer in one sentence.", "").strip())
        summertalk_response = summertalk_respond(wm, an, q_tokens_simple)

        exchanges.append({
            "round": i + 1,
            "summertalk_asks": question,
            "llama_responds": llama_response,
            "summertalk_echo": summertalk_response,
            "absorbed": True,
            "llama_tokens": len(resp_tokens),
        })

    # Post-conversation verification
    verifications = []
    post_responses = []
    for query_str, expected in VERIFICATION:
        tokens = tokenize(query_str)
        response = summertalk_respond(wm, an, tokens)
        post_responses.append(response)

        correct = None
        if expected:
            correct = expected.lower() in response.lower()

        verifications.append({
            "query": query_str,
            "response": response,
            "expected": expected,
            "correct": correct,
        })

    diag_after = wm.get_diagnostics()

    return {
        "exchanges": exchanges,
        "verifications": verifications,
        "wm_before": {
            "nodes": diag_before["total_nodes"],
            "edges": diag_before["total_edges"],
            "vocab": wm_vocab_before,
        },
        "wm_after": {
            "nodes": diag_after["total_nodes"],
            "edges": diag_after["total_edges"],
            "vocab": len(wm.vocab),
        },
        "fluency_pre": compute_fluency_metrics(pre_responses),
        "fluency_post": compute_fluency_metrics(post_responses),
    }


def format_transcript(results: dict, train_eps: int, seed: int) -> str:
    """Format results as a readable transcript."""
    lines = []
    lines.append(f"Labyrinth — Summertalk x Llama Conversation")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Training: {train_eps} episodes, seed {seed}")
    lines.append("")

    # Section 1: Conversation
    lines.append("=" * 65)
    lines.append("  SECTION 1: Summertalk asks Llama")
    lines.append("=" * 65)
    lines.append("")

    for ex in results["exchanges"]:
        lines.append(f"  [{ex['round']}] Summertalk> {ex['summertalk_asks']}")
        lines.append(f"      Llama> {ex['llama_responds']}")
        if "summertalk_echo" in ex:
            lines.append(f"      Summertalk (echo)> {ex['summertalk_echo']}")
        lines.append("")

    # Section 2: Verification
    lines.append("=" * 65)
    lines.append("  SECTION 2: Post-Conversation Verification")
    lines.append("=" * 65)
    lines.append("")

    correct_count = sum(1 for v in results["verifications"]
                        if v.get("correct") is True)
    total_graded = sum(1 for v in results["verifications"]
                       if v.get("correct") is not None)

    for v in results["verifications"]:
        mark = ""
        if v["correct"] is True:
            mark = " [correct]"
        elif v["correct"] is False:
            mark = " [WRONG]"

        lines.append(f"  Q: {v['query']}")
        lines.append(f"  A: {v['response']}{mark}")
        if v["correct"] is False and v["expected"]:
            lines.append(f"     (expected: {v['expected']})")
        lines.append("")

    if total_graded > 0:
        lines.append(f"  Retention Score: {correct_count}/{total_graded} "
                     f"({correct_count/total_graded:.0%})")
    lines.append("")

    # Section 3: WM Growth
    lines.append("=" * 65)
    lines.append("  SECTION 3: World Model Growth")
    lines.append("=" * 65)
    lines.append("")

    wb = results["wm_before"]
    wa = results["wm_after"]
    lines.append(f"  Before conversation:")
    lines.append(f"    Nodes: {wb['nodes']}, Edges: {wb['edges']}, "
                 f"Vocab: {wb['vocab']}")
    lines.append(f"  After conversation:")
    lines.append(f"    Nodes: {wa['nodes']}, Edges: {wa['edges']}, "
                 f"Vocab: {wa['vocab']}")
    lines.append(f"  Growth:")
    lines.append(f"    +{wa['nodes'] - wb['nodes']} nodes, "
                 f"+{wa['edges'] - wb['edges']} edges, "
                 f"+{wa['vocab'] - wb['vocab']} vocab tokens")
    lines.append("")

    # Section 4: Fluency Index
    lines.append("=" * 65)
    lines.append("  SECTION 4: Conversational Fluency Index (CFI)")
    lines.append("=" * 65)
    lines.append("")

    fp = results["fluency_pre"]
    fa = results["fluency_post"]
    lines.append(f"  Pre-conversation:")
    lines.append(f"    Unique sentences: {fp['unique_sentences']}")
    lines.append(f"    Vocabulary used:  {fp['vocab_size']} tokens")
    lines.append(f"    Avg response len: {fp['avg_length']} tokens")
    lines.append(f"    Max response len: {fp['max_length']} tokens")
    lines.append(f"    CFI:              {fp['cfi']}")
    lines.append(f"  Post-conversation:")
    lines.append(f"    Unique sentences: {fa['unique_sentences']}")
    lines.append(f"    Vocabulary used:  {fa['vocab_size']} tokens")
    lines.append(f"    Avg response len: {fa['avg_length']} tokens")
    lines.append(f"    Max response len: {fa['max_length']} tokens")
    lines.append(f"    CFI:              {fa['cfi']}")

    cfi_delta = fa['cfi'] - fp['cfi']
    lines.append(f"  CFI change: {cfi_delta:+.2f}")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Summertalk x Llama Conversation")
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="llama3.1")
    args = parser.parse_args()

    print(f"\n{'=' * 65}")
    print(f"  SUMMERTALK x LLAMA CONVERSATION")
    print(f"{'=' * 65}")

    # Check ollama is running
    print("\n  Checking ollama...")
    test = ask_llama("Say hello", model=args.model, max_tokens=10)
    if test is None:
        print("  ERROR: Cannot connect to ollama. Is it running?")
        print("  Start with: ollama serve")
        return

    print(f"  Llama ({args.model}) is responding.")

    # Build Summertalk
    print(f"\n  Building Summertalk ({args.train} training episodes)...")
    wm, an = build_summertalk(args.train, args.seed)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Run conversation
    print(f"\n  Starting conversation ({args.rounds} rounds)...")
    results = run_conversation(wm, an, args.rounds, args.model)

    # Format and save
    transcript = format_transcript(results, args.train, args.seed)
    print(f"\n{transcript}")

    # Save to file
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(transcript_dir, f"llama_conversation_{timestamp}.txt")
    latest = os.path.join(transcript_dir, "latest_llama_conversation.txt")

    with open(path, "w") as f:
        f.write(transcript)
    with open(latest, "w") as f:
        f.write(transcript)

    print(f"  Saved: {path}")
    print(f"  Latest: {latest}")


if __name__ == "__main__":
    main()
