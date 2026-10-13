"""
Absorption Fidelity Test — How faithfully does Summertalk reproduce Llama?

After absorbing Llama's responses, Summertalk is prompted with the same
questions. Fidelity measures how closely Summertalk's output matches
Llama's original response, testing the full pipeline:

    Llama response → tokenize → observe_sequence() → WM storage →
    retrieval → AN selection → output

Metrics:
  - Token Overlap (Jaccard): shared tokens / union of tokens
  - Content Fidelity: overlap on content words only (no stop words)
  - Sequence Preservation: longest common subsequence / max length
  - Length Ratio: len(summertalk) / len(llama)
  - Exact Echo Rate: % of responses that are near-identical

Multiple absorption volumes tested:
  - 1x: single observe_sequence() call
  - 3x: three repetitions (strengthens edges)
  - 5x: five repetitions

Usage:
    python3 -m experiments.fidelity_test
    python3 -m experiments.fidelity_test --train 500 --rounds 20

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
    url = "http://localhost:11434/api/generate"
    payload = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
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


# ── Fidelity metrics ──

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "need", "dare",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "and", "but", "or", "nor", "not", "so", "yet", "both",
    "either", "neither", "each", "every", "all", "any", "few", "more",
    "most", "other", "some", "such", "no", "only", "own", "same",
    "than", "too", "very", "just", "also", "that", "which", "who",
    "whom", "what", "this", "these", "those", "it", "its",
}


def token_overlap(a_tokens: list[str], b_tokens: list[str]) -> float:
    """Jaccard similarity between token sets."""
    set_a = set(t.lower() for t in a_tokens)
    set_b = set(t.lower() for t in b_tokens)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def content_fidelity(a_tokens: list[str], b_tokens: list[str]) -> float:
    """Jaccard similarity on content words only (stop words removed)."""
    set_a = set(t.lower() for t in a_tokens if t.lower() not in STOP_WORDS)
    set_b = set(t.lower() for t in b_tokens if t.lower() not in STOP_WORDS)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def longest_common_subsequence(a: list[str], b: list[str]) -> int:
    """Length of LCS between two token lists."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    # Space-optimized LCS
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i-1].lower() == b[j-1].lower():
                curr[j] = prev[j-1] + 1
            else:
                curr[j] = max(prev[j], curr[j-1])
        prev = curr
    return prev[n]


def sequence_preservation(a_tokens: list[str], b_tokens: list[str]) -> float:
    """LCS length / max(len(a), len(b)). Measures ordering preservation."""
    if not a_tokens and not b_tokens:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    lcs = longest_common_subsequence(a_tokens, b_tokens)
    return lcs / max(len(a_tokens), len(b_tokens))


def compute_fidelity(llama_response: str, summertalk_response: str) -> dict:
    """Compute all fidelity metrics for a response pair."""
    lt = tokenize(llama_response)
    st = tokenize(summertalk_response)

    is_refusal = ("don't" in summertalk_response.lower() or
                  "don't have" in summertalk_response.lower() or
                  len(st) < 2)

    return {
        "token_overlap": round(token_overlap(lt, st), 3),
        "content_fidelity": round(content_fidelity(lt, st), 3),
        "sequence_preservation": round(sequence_preservation(lt, st), 3),
        "length_ratio": round(len(st) / max(len(lt), 1), 3),
        "llama_length": len(lt),
        "summertalk_length": len(st),
        "is_refusal": is_refusal,
    }


# ── Agent building ──

def build_summertalk(train_episodes: int = 200, seed: int = 42):
    """Build a full Summertalk agent."""
    random.seed(seed)
    torch.manual_seed(seed)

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
            env.reset(); wm.reset_memory()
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
                advs.insert(0, gae); rets.insert(0, gae + vals[t])
                nv = vals[t]
            all_s.extend(states); all_a.extend(actions)
            all_lp.extend(lps); all_adv.extend(advs); all_ret.extend(rets)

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
                    + 0.5 * F.smooth_l1_loss(v, rt) - 0.05 * ent)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    return wm, an


def summertalk_respond(wm, an, query_tokens: list[str]) -> str:
    """Get Summertalk's response."""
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


# ── Test questions ──

QUESTIONS = [
    "What is the capital of Portugal? Answer in one sentence.",
    "What is the capital of South Korea? Answer in one sentence.",
    "What continent is Nigeria in? Answer in one sentence.",
    "What is the chemical symbol for sodium? Answer in one sentence.",
    "What is the boiling point of water in Celsius? Answer in one sentence.",
    "What planet is closest to the Sun? Answer in one sentence.",
    "Is a dolphin a mammal or a fish? Answer in one sentence.",
    "What type of animal is a frog? Answer in one sentence.",
    "What is the largest ocean on Earth? Answer in one sentence.",
    "How many days are in a leap year? Answer in one sentence.",
    "What language is most spoken in Brazil? Answer in one sentence.",
    "Who wrote Romeo and Juliet? Answer in one sentence.",
    "What is photosynthesis? Answer in one sentence.",
    "What is DNA? Answer in one sentence.",
    "What causes tides in the ocean? Answer in one sentence.",
    "What is the speed of light? Answer in one sentence.",
    "What is the largest planet in our solar system? Answer in one sentence.",
    "What gas do plants absorb from the atmosphere? Answer in one sentence.",
    "How many bones are in the adult human body? Answer in one sentence.",
    "What is the smallest country in the world? Answer in one sentence.",
]


def run_fidelity_test(wm, an, llama_responses: dict[str, str],
                      volume: int = 1) -> list[dict]:
    """Absorb Llama responses at given volume and test fidelity."""
    # Absorb each response
    for question, llama_resp in llama_responses.items():
        resp_tokens = tokenize(llama_resp)
        q_tokens = tokenize(question.replace("Answer in one sentence.", "").strip())
        if resp_tokens:
            for _ in range(volume):
                wm.observe_sequence(resp_tokens)
                qa_seq = q_tokens + ["REPLY"] + resp_tokens
                wm.observe_sequence(qa_seq)

    # Test reproduction
    results = []
    for question, llama_resp in llama_responses.items():
        q_simple = question.replace("Answer in one sentence.", "").strip()
        q_tokens = tokenize(q_simple)
        st_resp = summertalk_respond(wm, an, q_tokens)

        fidelity = compute_fidelity(llama_resp, st_resp)
        fidelity["question"] = q_simple
        fidelity["llama_response"] = llama_resp
        fidelity["summertalk_response"] = st_resp
        results.append(fidelity)

    return results


def format_results(all_results: dict[int, list[dict]],
                   pre_results: list[dict],
                   train_eps: int, seed: int) -> str:
    """Format as readable transcript."""
    lines = []
    lines.append(f"Labyrinth — Absorption Fidelity Test")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Training: {train_eps} episodes, seed {seed}")
    lines.append(f"Questions: {len(QUESTIONS)}")
    lines.append("")

    # Pre-absorption baseline
    lines.append("=" * 70)
    lines.append("  SECTION 1: Pre-Absorption Baseline")
    lines.append("=" * 70)
    lines.append("")

    for r in pre_results:
        lines.append(f"  Q: {r['question']}")
        lines.append(f"  Llama:      {r['llama_response']}")
        lines.append(f"  Summertalk: {r['summertalk_response']}")
        lines.append(f"  Fidelity:   overlap={r['token_overlap']:.0%}  "
                     f"content={r['content_fidelity']:.0%}  "
                     f"sequence={r['sequence_preservation']:.0%}  "
                     f"len_ratio={r['length_ratio']:.2f}")
        lines.append("")

    # Each volume condition
    for volume in sorted(all_results.keys()):
        results = all_results[volume]
        lines.append("=" * 70)
        lines.append(f"  SECTION: {volume}x Absorption Volume")
        lines.append("=" * 70)
        lines.append("")

        for r in results:
            refusal = " [REFUSAL]" if r["is_refusal"] else ""
            lines.append(f"  Q: {r['question']}")
            lines.append(f"  Llama:      {r['llama_response']}")
            lines.append(f"  Summertalk: {r['summertalk_response']}{refusal}")
            lines.append(f"  Fidelity:   overlap={r['token_overlap']:.0%}  "
                         f"content={r['content_fidelity']:.0%}  "
                         f"sequence={r['sequence_preservation']:.0%}  "
                         f"len_ratio={r['length_ratio']:.2f}")
            lines.append("")

    # Summary table
    lines.append("=" * 70)
    lines.append("  SUMMARY")
    lines.append("=" * 70)
    lines.append("")

    lines.append(f"  {'Volume':<10} {'Overlap':>8} {'Content':>8} "
                 f"{'Sequence':>9} {'LenRatio':>9} {'Refusals':>9}")
    lines.append(f"  {'─' * 58}")

    # Pre-absorption
    non_refuse_pre = [r for r in pre_results if not r["is_refusal"]]
    avg_o = sum(r["token_overlap"] for r in pre_results) / max(len(pre_results), 1)
    avg_c = sum(r["content_fidelity"] for r in pre_results) / max(len(pre_results), 1)
    avg_s = sum(r["sequence_preservation"] for r in pre_results) / max(len(pre_results), 1)
    avg_l = sum(r["length_ratio"] for r in pre_results) / max(len(pre_results), 1)
    refusals = sum(1 for r in pre_results if r["is_refusal"])
    lines.append(f"  {'baseline':<10} {avg_o:>7.0%} {avg_c:>7.0%} "
                 f"{avg_s:>8.0%} {avg_l:>8.2f} {refusals:>6}/{len(pre_results)}")

    for volume in sorted(all_results.keys()):
        results = all_results[volume]
        avg_o = sum(r["token_overlap"] for r in results) / max(len(results), 1)
        avg_c = sum(r["content_fidelity"] for r in results) / max(len(results), 1)
        avg_s = sum(r["sequence_preservation"] for r in results) / max(len(results), 1)
        avg_l = sum(r["length_ratio"] for r in results) / max(len(results), 1)
        refusals = sum(1 for r in results if r["is_refusal"])
        lines.append(f"  {f'{volume}x':<10} {avg_o:>7.0%} {avg_c:>7.0%} "
                     f"{avg_s:>8.0%} {avg_l:>8.2f} {refusals:>6}/{len(results)}")

    lines.append(f"  {'─' * 58}")
    lines.append("")

    # Best/worst fidelity examples from highest volume
    best_vol = max(all_results.keys())
    best_results = all_results[best_vol]
    non_refuse = [r for r in best_results if not r["is_refusal"]]
    if non_refuse:
        best = max(non_refuse, key=lambda r: r["content_fidelity"])
        worst = min(non_refuse, key=lambda r: r["content_fidelity"])

        lines.append(f"  Best fidelity ({best_vol}x):")
        lines.append(f"    Q: {best['question']}")
        lines.append(f"    Llama:      {best['llama_response']}")
        lines.append(f"    Summertalk: {best['summertalk_response']}")
        lines.append(f"    Content fidelity: {best['content_fidelity']:.0%}")
        lines.append("")
        lines.append(f"  Worst fidelity ({best_vol}x, non-refusal):")
        lines.append(f"    Q: {worst['question']}")
        lines.append(f"    Llama:      {worst['llama_response']}")
        lines.append(f"    Summertalk: {worst['summertalk_response']}")
        lines.append(f"    Content fidelity: {worst['content_fidelity']:.0%}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Absorption Fidelity Test")
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="llama3.1")
    parser.add_argument("--volumes", type=str, default="1,3,5",
                        help="Comma-separated absorption volumes to test")
    args = parser.parse_args()
    volumes = [int(v) for v in args.volumes.split(",")]

    print(f"\n{'=' * 65}")
    print(f"  ABSORPTION FIDELITY TEST")
    print(f"{'=' * 65}")

    # Check ollama
    print("\n  Checking ollama...")
    test = ask_llama("Say hello", model=args.model, max_tokens=10)
    if test is None:
        print("  ERROR: Cannot connect to ollama. Start with: ollama serve")
        return
    print(f"  Llama ({args.model}) responding.")

    # Collect Llama responses first (same for all conditions)
    questions = QUESTIONS[:args.rounds]
    print(f"\n  Collecting {len(questions)} Llama responses...")
    llama_responses = {}
    for i, q in enumerate(questions):
        resp = ask_llama(q, model=args.model)
        if resp:
            llama_responses[q] = resp
            print(f"    [{i+1}] {resp[:60]}...")
        else:
            print(f"    [{i+1}] [no response]")

    if not llama_responses:
        print("  ERROR: No Llama responses collected.")
        return

    print(f"\n  Collected {len(llama_responses)} responses.")

    # Build fresh Summertalk for pre-absorption baseline
    print(f"\n  Building Summertalk ({args.train} episodes)...")
    wm_base, an = build_summertalk(args.train, args.seed)
    diag = wm_base.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Pre-absorption baseline
    print(f"\n  Testing pre-absorption baseline...")
    pre_results = []
    for question, llama_resp in llama_responses.items():
        q_simple = question.replace("Answer in one sentence.", "").strip()
        q_tokens = tokenize(q_simple)
        st_resp = summertalk_respond(wm_base, an, q_tokens)
        fidelity = compute_fidelity(llama_resp, st_resp)
        fidelity["question"] = q_simple
        fidelity["llama_response"] = llama_resp
        fidelity["summertalk_response"] = st_resp
        pre_results.append(fidelity)

    avg_pre = sum(r["content_fidelity"] for r in pre_results) / len(pre_results)
    print(f"  Baseline content fidelity: {avg_pre:.0%}")

    # Test each volume condition (each gets a fresh WM copy)
    all_results = {}
    for volume in volumes:
        print(f"\n  Testing {volume}x absorption volume...")

        # Fresh WM for each condition (same base teaching)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        wm, _ = build_summertalk(args.train, args.seed)

        results = run_fidelity_test(wm, an, llama_responses, volume=volume)
        all_results[volume] = results

        avg_cf = sum(r["content_fidelity"] for r in results) / len(results)
        refusals = sum(1 for r in results if r["is_refusal"])
        print(f"  {volume}x: content fidelity={avg_cf:.0%}, "
              f"refusals={refusals}/{len(results)}")

    # Format and save
    transcript = format_results(all_results, pre_results, args.train, args.seed)
    print(f"\n{transcript}")

    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(transcript_dir, f"fidelity_{timestamp}.txt")
    latest = os.path.join(transcript_dir, "latest_fidelity.txt")

    with open(path, "w") as f:
        f.write(transcript)
    with open(latest, "w") as f:
        f.write(transcript)

    print(f"\n  Saved: {path}")
    print(f"  Latest: {latest}")


if __name__ == "__main__":
    main()
