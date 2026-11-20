"""
Human Chat Sandbox — Interactive text conversation with Summertalk.

Loads the leading model checkpoint and runs an interactive REPL where
a human types messages and the agent responds by selecting tokens.

The agent sees your message as WM context, generates a response using
TextGen candidates + WM pivots, and builds its reply token by token.
The AN decides each token (or to stop responding).

All exchanges are logged to a transcript file.

Usage:
    python3 -u scripts/chat_sandbox.py
    python3 -u scripts/chat_sandbox.py --max-tokens 30
    python3 -u scripts/chat_sandbox.py --transcript chat_log.json
"""

import argparse
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.checkpoint import load_checkpoint
from src.tools.text_gen import TextGenTool


def get_response_options(wm, textgen, context_tokens, written_so_far, n=4):
    """Get candidate response tokens from TextGen + WM pivots.

    Returns up to n content tokens plus a 'done' token.
    """
    recent = written_so_far[-5:] if written_so_far else context_tokens[-5:]
    candidates = []

    # TextGen candidates
    if textgen and hasattr(textgen, 'generate') and textgen._trained:
        try:
            gen = textgen.generate(recent, max_tokens=8, temperature=0.9, top_k=30)
            new_tokens = gen[len(recent):]
            for t in new_tokens:
                if (t not in candidates and t not in recent
                        and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>")):
                    candidates.append(t)
                if len(candidates) >= n + 2:
                    break
        except Exception:
            pass

    # WM pivot candidates
    if wm and len(candidates) < n + 2:
        try:
            pivots = wm.find_pivot_candidates(recent, k=15)
            for token, _ in pivots:
                if (token not in candidates and token != "REPLY"
                        and token not in recent):
                    candidates.append(token)
                if len(candidates) >= n + 2:
                    break
        except Exception:
            pass

    # Fallback
    if len(candidates) < n:
        fallback = ["the", "is", "a", "yes", "no", "I", "it", "that",
                     "and", "not", "know", "think", "because", "but", "so"]
        for t in fallback:
            if t not in candidates:
                candidates.append(t)
            if len(candidates) >= n + 2:
                break

    # Return n content options + done
    return candidates[:n] + ["[done]"]


def run_chat(wm, an, textgen=None, max_tokens=20, greedy=False):
    """Interactive chat REPL. Returns transcript."""
    transcript = []

    print("\n" + "=" * 50)
    print("  SUMMERTALK CHAT SANDBOX")
    print("=" * 50)
    print("  Type a message and press Enter.")
    print("  The agent responds token by token.")
    print("  Type 'quit' or 'exit' to end.")
    print("  Type '/greedy' or '/sample' to switch policy.")
    print("  Type '/log' to see the last exchange details.")
    print("=" * 50 + "\n")

    mode = "greedy" if greedy else "sample"

    while True:
        try:
            user_input = input(f"You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n(ended)")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.lower() == "/greedy":
            mode = "greedy"
            print("  (switched to greedy policy)")
            continue
        if user_input.lower() == "/sample":
            mode = "sample"
            print("  (switched to stochastic policy)")
            continue
        if user_input.lower() == "/log" and transcript:
            last = transcript[-1]
            print(f"  Context tokens: {last.get('context_tokens', [])[:10]}...")
            print(f"  Response tokens: {last.get('agent_tokens', [])}")
            print(f"  Token choices: {last.get('token_choices', [])[:5]}...")
            continue

        # Tokenize user input
        user_tokens = user_input.lower().split()

        # Build context: conversation marker + user message
        context_tokens = ["human", "says:"] + user_tokens

        # Feed to WM (read-only — don't absorb human chat into WM)
        wm.observe_tokens(context_tokens + ["?"], read_only=True)

        # Agent generates response token by token
        response_tokens = []
        token_choices = []
        start = time.time()

        for _ in range(max_tokens):
            # Get candidate tokens
            options = get_response_options(
                wm, textgen, context_tokens, response_tokens, n=4)

            # Build WM state for AN
            full_context = context_tokens + (["agent", "says:"] if not response_tokens
                                              else ["agent", "says:"] + response_tokens[-5:])
            wm.observe_tokens(full_context, read_only=True)

            opt_tokens = [[opt] for opt in options]
            wm.clear_context_activation()
            wm.activate_context(full_context)
            ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                probs = F.softmax(logits, dim=-1)
                if mode == "greedy":
                    action = probs.argmax().item()
                else:
                    action = torch.distributions.Categorical(probs).sample().item()

            chosen = options[action] if action < len(options) else options[0]
            token_choices.append({
                "options": list(options),
                "probs": [round(p, 3) for p in probs.squeeze().tolist()],
                "chosen": chosen,
                "action": action,
            })

            if chosen == "[done]":
                break

            response_tokens.append(chosen)

        elapsed = time.time() - start
        response_text = " ".join(response_tokens) if response_tokens else "(no response)"

        print(f"Agent: {response_text}")
        print(f"  [{len(response_tokens)} tokens, {elapsed:.1f}s, {mode}]")

        # Log exchange
        exchange = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "user_input": user_input,
            "context_tokens": context_tokens,
            "agent_tokens": response_tokens,
            "agent_text": response_text,
            "token_choices": token_choices,
            "mode": mode,
            "elapsed": round(elapsed, 2),
        }
        transcript.append(exchange)

    return transcript


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/leading_model.pt")
    parser.add_argument("--max-tokens", type=int, default=20,
                        help="Max tokens per agent response")
    parser.add_argument("--greedy", action="store_true",
                        help="Use greedy (argmax) policy")
    parser.add_argument("--transcript", type=str,
                        default="experiments/transcripts/chat_transcript.json",
                        help="Save transcript to this file")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Train first: python3 -u scripts/train_leading_model.py")
        sys.exit(1)

    print(f"Loading {args.checkpoint}...", flush=True)
    result = load_checkpoint(args.checkpoint)
    wm, an = result["wm"], result["an"]
    textgen = result.get("textgen")

    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    if textgen and textgen._trained:
        print(f"TextGen: loaded (vocab={len(textgen.token_to_id)})")
    else:
        print("TextGen: not available (responses from WM pivots only)")
        textgen = None

    transcript = run_chat(wm, an, textgen=textgen,
                          max_tokens=args.max_tokens, greedy=args.greedy)

    if transcript:
        os.makedirs(os.path.dirname(args.transcript), exist_ok=True)
        with open(args.transcript, "w") as f:
            json.dump(transcript, f, indent=2)
        print(f"\nTranscript saved: {args.transcript} ({len(transcript)} exchanges)")


if __name__ == "__main__":
    main()
