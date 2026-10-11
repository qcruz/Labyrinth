"""
Labyrinth Chat — Interactive conversational prototype.

A retrieval-based REPL demonstrating the WM+AN architecture in conversation.
User messages are tokenized and matched against WM knowledge. The AN picks
the most relevant response from WM-derived candidates.

This is NOT generative chat — it retrieves and assembles responses from
the WM's stored knowledge, demonstrating the architecture's ability to
find and present relevant information interactively.

Usage:
    python3 chat.py
    python3 chat.py --train 1000
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.topic_continuation import topic_continuation_starter_library
from src.environments.text_generation import text_generation_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.text_generation import TextGenerationEnv


def train_an(wm, train_episodes=500):
    """Train the AN on facts QA (retrieval task)."""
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

    for update_i in range(updates):
        all_states, all_actions, all_log_probs = [], [], []
        all_advantages, all_returns = [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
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
                    log_prob = dist.log_prob(action)

                states.append(state.clone())
                actions.append(action.item())
                log_probs_old.append(log_prob.item())
                values.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rewards.append(reward)

            advantages, returns = [], []
            gae, next_val = 0.0, 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + 0.99 * next_val - values[t]
                gae = delta + 0.99 * 0.95 * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + values[t])
                next_val = values[t]

            all_states.extend(states)
            all_actions.extend(actions)
            all_log_probs.extend(log_probs_old)
            all_advantages.extend(advantages)
            all_returns.extend(returns)

        if not all_states:
            continue

        states_t = torch.stack(all_states)
        actions_t = torch.tensor(all_actions, dtype=torch.long)
        old_lp_t = torch.tensor(all_log_probs)
        adv_t = torch.tensor(all_advantages)
        ret_t = torch.tensor(all_returns)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_lp - old_lp_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            loss = (-torch.min(s1, s2).mean()
                    + 0.5 * F.smooth_l1_loss(vals, ret_t)
                    - 0.05 * entropy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        if (update_i + 1) % 20 == 0:
            pct = (update_i + 1) / updates * 100
            print(f"\r  Training: {pct:.0f}%", end="", flush=True)

    print(f"\r  Training: done ({train_episodes} episodes)")
    return an


def find_relevant_tokens(wm, query_tokens: list[str], n: int = 10) -> list[tuple[str, float]]:
    """Find tokens most relevant to the query using WM triangulation."""
    query_ids = [wm.vocab[t] for t in query_tokens if t in wm.vocab]
    if not query_ids:
        return []

    # Get all WM tokens that share sequences with the query
    candidate_counts: Counter = Counter()
    for qid in query_ids:
        # Find sequences containing this query token
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if tid == qid:
                # Find other tokens in these sequences
                for (other_tid, other_pos), other_seqs in wm._token_pos_sequences.items():
                    if other_tid != qid and other_tid not in query_ids:
                        shared = seq_set & other_seqs
                        if shared:
                            candidate_counts[other_tid] += len(shared)

    if not candidate_counts:
        return []

    # Convert back to tokens and score
    id_to_token = {v: k for k, v in wm.vocab.items()}
    noise = {"?", ".", ",", "!", ":", ";", "the", "a", "an", "is", "are",
             "of", "to", "in", "and", "or", "has", "was", "be"}
    results = []
    for tid, count in candidate_counts.most_common(n * 3):
        token = id_to_token.get(tid, "")
        if token and token not in query_tokens and token not in noise:
            results.append((token, float(count)))

    return results[:n]


def build_response_candidates(wm, query_tokens: list[str]) -> list[str]:
    """Build 5 response candidates from WM knowledge."""
    relevant = find_relevant_tokens(wm, query_tokens, n=20)

    if not relevant:
        return ["I don't have information about that."]

    # Group by relevance — top tokens are likely answers
    candidates = []

    # Candidate 1-3: individual high-relevance tokens
    for token, score in relevant[:3]:
        candidates.append(token)

    # Candidate 4: combination of top tokens
    if len(relevant) >= 2:
        combo = " ".join(t for t, _ in relevant[:3])
        candidates.append(combo)

    # Candidate 5: "I don't know" fallback
    candidates.append("unknown")

    return candidates[:5]


def respond(wm, an, query_tokens: list[str]) -> str:
    """Generate a response to the user query."""
    wm.reset_memory()
    wm.observe_tokens(query_tokens)

    candidates = build_response_candidates(wm, query_tokens)

    if len(candidates) == 1:
        return candidates[0]

    # Pad to 5 options
    while len(candidates) < 5:
        candidates.append("unknown")

    option_tokens = [[c] for c in candidates]

    # Let the AN pick
    if an is not None:
        state = wm.get_compact_state_tensor(
            option_tokens, context_tokens=query_tokens)
        with torch.no_grad():
            logits, value = an(state)
            action = logits.argmax().item()
        confidence = F.softmax(logits, dim=-1).max().item()
    else:
        # No AN — use WM relevance directly
        flat = [c for c in candidates]
        rich = wm.query_token_relevance_rich(flat, context_tokens=query_tokens)
        scores = rich["blended"]
        action = max(range(len(scores)), key=lambda i: scores[i])
        confidence = max(scores) if scores else 0.0

    chosen = candidates[action]

    # Format response based on query type
    query_str = " ".join(query_tokens)
    if chosen == "unknown":
        return "I'm not sure about that."

    # Try to build a natural response
    # Check if the query looks like a question
    if any(w in query_tokens for w in ["what", "who", "where", "which"]):
        return f"{chosen}"
    elif any(w in query_tokens for w in ["is", "are", "has", "does"]):
        return f"{chosen}"
    else:
        return f"{chosen}"


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer."""
    # Keep case for proper nouns, lowercase common words
    tokens = text.strip().split()
    result = []
    for t in tokens:
        # Strip punctuation
        clean = t.strip(".,!?;:'\"")
        if clean:
            result.append(clean)
    return result


def main():
    parser = argparse.ArgumentParser(description="Labyrinth Chat")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes for AN")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 50)
    print("  LABYRINTH CHAT (retrieval prototype)")
    print("=" * 50)

    # Build WM
    print("\n  Loading knowledge...")
    math_data = list(starter_library("standard"))
    facts_data = list(facts_starter_library("standard"))
    text_data = list(text_starter_library("standard"))
    topic_data = list(topic_continuation_starter_library("standard"))
    gen_data = list(text_generation_starter_library("comprehensive"))
    all_data = math_data + facts_data + text_data + topic_data + gen_data
    random.shuffle(all_data)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Train AN
    print(f"\n  Training AN ({args.train} episodes)...")
    an = train_an(wm, args.train)

    print(f"\n  Ready. Type a message or 'quit' to exit.")
    print(f"  Try: 'France has_capital', 'cat is_a', 'Monday followed_by'")
    print("=" * 50)

    # Conversation history for context
    history: list[list[str]] = []

    while True:
        try:
            user_input = input("\n  you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("  Goodbye.")
            break
        if user_input == "/wm":
            d = wm.get_diagnostics()
            print(f"  WM: {d['total_nodes']} nodes, {d['total_edges']} edges")
            continue
        if user_input == "/history":
            for i, h in enumerate(history[-5:]):
                print(f"  [{i}] {' '.join(h)}")
            continue

        tokens = tokenize(user_input)

        # Add conversation context
        full_context = tokens
        if history:
            # Include last exchange for multi-turn context
            full_context = history[-1] + tokens

        # Observe into WM
        wm.observe_sequence(tokens)

        response = respond(wm, an, tokens)

        print(f"  bot> {response}")

        # Track history
        history.append(tokens)
        if response != "I'm not sure about that.":
            response_tokens = tokenize(response)
            history.append(response_tokens)
            # Write response back to WM
            wm.observe_sequence(tokens + response_tokens)


if __name__ == "__main__":
    main()
