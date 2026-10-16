"""
Conversation Action Space Variants — Test different AN control models.

Variant A (Current): Scripted two-phase (decide → prompt)
Variant B (Mixed): Content tokens + control tokens in same option set each step
Variant C (Minimal): Content tokens only, control via implicit WM state

All variants use the same conversation loop with Llama.
Runs a few episodes of each and logs detailed action traces for comparison.

Usage:
    python3 -u experiments/conversation_variants.py
    python3 -u experiments/conversation_variants.py --variant B --episodes 3
    python3 -u experiments/conversation_variants.py --all --episodes 2
"""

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
from src.training.checkpoint import load_checkpoint
from src.tools.text_gen import TextGenTool

LLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3.1"

TOPICS = [
    "Tell me about photosynthesis",
    "What causes earthquakes",
    "How does memory work in the brain",
    "Explain how computers process information",
    "What is the water cycle",
]


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)
    tokens = [t for t in text.split() if len(t) > 0]
    return [re.sub(r'[^a-z0-9.]', '', t) for t in tokens
            if re.sub(r'[^a-z0-9.]', '', t)]


def call_llama(prompt: str, max_tokens: int = 150, temperature: float = 0.7) -> str:
    try:
        data = json.dumps({
            'model': LLAMA_MODEL, 'prompt': prompt, 'stream': False,
            'options': {'temperature': temperature, 'num_predict': max_tokens}
        }).encode()
        req = urllib.request.Request(
            LLAMA_URL, data=data,
            headers={'Content-Type': 'application/json'})
        resp = urllib.request.urlopen(req, timeout=30)
        return json.loads(resp.read())['response'].strip()
    except Exception as e:
        return ""


def grade_response(topic: str, llama_said: str, summertalk_said: str) -> tuple[int, str]:
    prompt = (
        f"You are grading a student's response in a conversation about: {topic}\n\n"
        f"Your statement: {llama_said[:200]}\n\n"
        f"Student's response: {summertalk_said}\n\n"
        f"Grade from 1-5 (1=incoherent, 5=excellent).\n"
        f"Respond with ONLY the number followed by brief explanation."
    )
    response = call_llama(prompt, max_tokens=50, temperature=0.3)
    if not response:
        return 3, "grading failed"
    grade = 3
    for char in response:
        if char.isdigit() and 1 <= int(char) <= 5:
            grade = int(char)
            break
    return grade, response[:100]


def get_wm_content_candidates(wm, context_tokens: list[str], exclude: list[str],
                               n: int = 5) -> list[str]:
    """Get content token candidates from WM based on current activations."""
    candidates = []
    try:
        pivots = wm.find_pivot_candidates(context_tokens[-5:], k=20)
        for token, _ in pivots:
            if (token not in candidates and token != "REPLY"
                    and token not in exclude and len(token) > 1):
                candidates.append(token)
            if len(candidates) >= n:
                break
    except Exception:
        pass

    if len(candidates) < n:
        fallback = ["the", "is", "and", "a", "to", "in", "of", "that",
                     "for", "it", "with", "on", "was", "are", "be"]
        for t in fallback:
            if t not in candidates and t not in exclude:
                candidates.append(t)
            if len(candidates) >= n:
                break

    return candidates[:n]


def get_textgen_candidates(textgen, prompt: list[str], n: int = 5) -> list[str]:
    """Get token candidates from TextGen."""
    candidates = []
    if textgen and textgen._trained:
        try:
            gen = textgen.generate(prompt, max_tokens=8, temperature=1.0, top_k=30)
            new = gen[len(prompt):]
            for t in new:
                if (t not in candidates
                        and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                        and t not in prompt[-3:]):
                    candidates.append(t)
                if len(candidates) >= n:
                    break
        except Exception:
            pass
    return candidates


# ═══════════════════════════════════════════════════════════════
# VARIANT A: Current scripted two-phase (baseline)
# ═══════════════════════════════════════════════════════════════

def run_variant_a(wm, an, textgen, topic: str, llama_msg: str,
                  max_exchanges: int = 3) -> dict:
    """Scripted: decide phase (absorb/respond/ask/reflect/end) → prompt phase."""
    llama_tokens = _tokenize(llama_msg)
    transcript = []
    output_buffer = []
    trace = []  # detailed action trace

    for exchange in range(max_exchanges):
        # DECIDE PHASE
        context = ["conversation:", topic.split()[0].lower(), "llama:"] + llama_tokens[:20]
        options = ["absorb", "respond", "ask", "reflect", "end_turn"]

        wm.observe_tokens(context, read_only=True)
        ctx_t, opt_t = wm.get_compact_state_structured(
            [[o] for o in options], context_tokens=context)
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)
            action = probs.argmax().item()

        chosen = options[action]
        trace.append({
            "exchange": exchange, "phase": "decide", "options": options,
            "chosen": chosen, "probs": [f"{p:.2f}" for p in probs.squeeze().tolist()],
            "context_preview": context[:8]
        })

        if chosen == "absorb":
            wm.observe_sequence(llama_tokens)
            transcript.append({"action": "absorb", "tokens": len(llama_tokens)})
            # After absorb, default to respond
            chosen = "respond"

        if chosen == "respond":
            # PROMPT PHASE: 3 steps of token selection
            prompt_buf = _tokenize(topic)[:3]
            for step in range(3):
                # Mix TextGen + WM candidates
                tg_cands = get_textgen_candidates(textgen, prompt_buf, 3)
                wm_cands = get_wm_content_candidates(wm, context + prompt_buf,
                                                      prompt_buf[-3:], 4)
                step_options = list(dict.fromkeys(tg_cands + wm_cands))[:5]
                if len(step_options) < 3:
                    step_options += ["the", "is", "and", "a", "to"][:5 - len(step_options)]

                wm.observe_tokens(context + prompt_buf, read_only=True)
                ctx_t, opt_t = wm.get_compact_state_structured(
                    [[o] for o in step_options], context_tokens=context + prompt_buf)
                with torch.no_grad():
                    logits, _ = an((ctx_t, opt_t))
                    probs = F.softmax(logits, dim=-1)
                    pick = probs.argmax().item()

                picked = step_options[min(pick, len(step_options) - 1)]
                prompt_buf.append(picked)
                trace.append({
                    "exchange": exchange, "phase": "prompt", "step": step,
                    "options": step_options, "chosen": picked,
                    "probs": [f"{p:.2f}" for p in probs.squeeze().tolist()],
                    "buffer": list(prompt_buf)
                })

            # Generate via TextGen
            if textgen and textgen._trained:
                gen = textgen.generate(prompt_buf, max_tokens=12,
                                       temperature=0.8, top_k=30,
                                       repetition_penalty=1.3)
                output = " ".join(gen)
            else:
                output = " ".join(prompt_buf)

            grade, explanation = grade_response(topic, llama_msg, output)
            transcript.append({
                "action": "respond", "output": output,
                "grade": grade, "explanation": explanation[:80],
                "prompt_tokens_chosen": prompt_buf[3:]  # just the AN's picks
            })

            # Advance conversation
            llama_msg = call_llama(
                f"Continue conversation about {topic}. "
                f"They said: {output[:100]}\nRespond briefly:", max_tokens=100)
            if llama_msg:
                llama_tokens = _tokenize(llama_msg)
            else:
                break

        elif chosen == "end_turn":
            transcript.append({"action": "end_turn"})
            break
        elif chosen == "reflect":
            transcript.append({"action": "reflect"})
        elif chosen == "ask":
            transcript.append({"action": "ask"})
            # Simplified: just move on
            break

    return {"variant": "A_scripted", "topic": topic, "transcript": transcript,
            "trace": trace, "exchanges": len(transcript)}


# ═══════════════════════════════════════════════════════════════
# VARIANT B: Mixed — content + control tokens in same option set
# ═══════════════════════════════════════════════════════════════

# Control tokens live in WM vocabulary like any other token
CONTROL_TOKENS = ["<submit>", "<absorb>", "<feed_input>", "<feed_self>"]

def run_variant_b(wm, an, textgen, topic: str, llama_msg: str,
                  max_steps: int = 20) -> dict:
    """Mixed: every step offers content tokens + control tokens together."""
    llama_tokens = _tokenize(llama_msg)
    output_buffer = []
    transcript = []
    trace = []
    absorbed = False

    # Ensure control tokens exist in WM
    for ct in CONTROL_TOKENS:
        if ct not in wm.vocab:
            wm.observe_sequence([ct])

    # Initial context: conversation framing + llama's message
    base_context = ["conversation:", topic.split()[0].lower(), "llama:"] + llama_tokens[:15]

    for step in range(max_steps):
        # Build dynamic context: base + output buffer (so AN sees what it's written)
        context = list(base_context)
        if output_buffer:
            context += ["response:"] + output_buffer[-8:]

        # Build options: 3 content tokens + 2 control tokens
        exclude = output_buffer[-3:] + CONTROL_TOKENS
        content_opts = get_textgen_candidates(textgen, output_buffer or _tokenize(topic)[:2], 2)
        content_opts += get_wm_content_candidates(wm, context, exclude, 3)
        content_opts = list(dict.fromkeys(content_opts))[:3]

        # Which control tokens are available?
        controls = []
        if not absorbed:
            controls.append("<absorb>")
        if output_buffer:
            controls.append("<submit>")
            controls.append("<feed_self>")
        else:
            controls.append("<feed_input>")

        # Pad to ensure we always have enough options
        while len(content_opts) < 3:
            for fb in ["the", "is", "and", "a", "to", "in", "of"]:
                if fb not in content_opts and fb not in exclude:
                    content_opts.append(fb)
                    break
            else:
                break

        options = content_opts[:3] + controls[:2]
        if len(options) < 3:
            options += ["the", "is", "and"][:3 - len(options)]

        wm.observe_tokens(context, read_only=True)
        ctx_t, opt_t = wm.get_compact_state_structured(
            [[o] for o in options], context_tokens=context)
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)
            action = probs.argmax().item()

        chosen = options[min(action, len(options) - 1)]
        trace.append({
            "step": step, "options": options, "chosen": chosen,
            "probs": [f"{p:.2f}" for p in probs.squeeze().tolist()],
            "buffer": list(output_buffer[-5:]),
            "context_tail": context[-5:]
        })

        # Execute the chosen action
        if chosen == "<absorb>":
            wm.observe_sequence(llama_tokens)
            absorbed = True
            transcript.append({"step": step, "action": "absorb",
                                "tokens": len(llama_tokens)})

        elif chosen == "<submit>":
            output_text = " ".join(output_buffer)
            grade, explanation = grade_response(topic, llama_msg, output_text)
            transcript.append({
                "step": step, "action": "submit", "output": output_text,
                "grade": grade, "explanation": explanation[:80],
                "buffer_len": len(output_buffer)
            })
            # Could continue to next exchange, but for testing just end
            break

        elif chosen == "<feed_input>":
            # Re-observe llama's message (primes WM differently)
            wm.observe_tokens(llama_tokens[:20], read_only=True)
            transcript.append({"step": step, "action": "feed_input"})

        elif chosen == "<feed_self>":
            # Re-observe own output through WM
            wm.observe_tokens(output_buffer, read_only=True)
            transcript.append({"step": step, "action": "feed_self"})

        else:
            # Content token — add to output buffer
            output_buffer.append(chosen)
            transcript.append({"step": step, "action": "write", "token": chosen})

    # If we ran out of steps without submitting, grade whatever we have
    if not any(t.get("action") == "submit" for t in transcript):
        if output_buffer:
            output_text = " ".join(output_buffer)
            grade, explanation = grade_response(topic, llama_msg, output_text)
            transcript.append({
                "step": max_steps, "action": "timeout_submit",
                "output": output_text, "grade": grade,
                "explanation": explanation[:80]
            })

    return {"variant": "B_mixed", "topic": topic, "transcript": transcript,
            "trace": trace, "steps": len(trace)}


# ═══════════════════════════════════════════════════════════════
# VARIANT C: Minimal — content tokens only, implicit control
# ═══════════════════════════════════════════════════════════════

def run_variant_c(wm, an, textgen, topic: str, llama_msg: str,
                  output_len: int = 12) -> dict:
    """Minimal: AN just picks tokens. No explicit control actions.

    WM is pre-loaded with llama's message. AN picks output_len tokens
    one at a time. Context updates each step to include what's been
    written so far, so WM state evolves naturally.
    """
    llama_tokens = _tokenize(llama_msg)
    output_buffer = []
    trace = []

    # Pre-absorb llama's message (always — no choice needed)
    wm.observe_sequence(llama_tokens)

    # Seed context with conversation framing
    base_context = ["conversation:", topic.split()[0].lower()] + llama_tokens[:10]

    for step in range(output_len):
        # Context = base + what we've written so far
        context = list(base_context)
        if output_buffer:
            context += ["response:"] + output_buffer[-6:]

        # All options are content tokens — no control layer
        tg_cands = get_textgen_candidates(
            textgen, output_buffer or _tokenize(topic)[:2], 3)
        wm_cands = get_wm_content_candidates(
            wm, context, output_buffer[-3:] if output_buffer else [], 4)

        options = list(dict.fromkeys(tg_cands + wm_cands))[:5]
        while len(options) < 5:
            for fb in ["the", "is", "and", "a", "to", "in", "of", "that"]:
                if fb not in options:
                    options.append(fb)
                    break
            else:
                break

        wm.observe_tokens(context, read_only=True)
        ctx_t, opt_t = wm.get_compact_state_structured(
            [[o] for o in options], context_tokens=context)
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)
            action = probs.argmax().item()

        chosen = options[min(action, len(options) - 1)]
        output_buffer.append(chosen)

        trace.append({
            "step": step, "options": options, "chosen": chosen,
            "probs": [f"{p:.2f}" for p in probs.squeeze().tolist()],
            "buffer": list(output_buffer)
        })

    # Grade the full output
    output_text = " ".join(output_buffer)
    grade, explanation = grade_response(topic, llama_msg, output_text)

    return {
        "variant": "C_minimal", "topic": topic,
        "output": output_text, "grade": grade,
        "explanation": explanation[:80],
        "trace": trace, "steps": len(trace),
        "tokens_from_wm": sum(1 for t in trace
                               if t["chosen"] not in ["the", "is", "and", "a", "to",
                                                        "in", "of", "that", "for", "it"]),
    }


# ═══════════════════════════════════════════════════════════════
# Main — run comparison
# ═══════════════════════════════════════════════════════════════

def load_model():
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "checkpoints", "leading_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"No checkpoint at {ckpt_path}")
        sys.exit(1)

    result = load_checkpoint(ckpt_path)
    wm = result["wm"]
    an = result["an"]

    # Load TextGen
    textgen = TextGenTool()
    corpus_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "data", "text_corpus", "corpus.json")
    if os.path.exists(corpus_path):
        with open(corpus_path) as f:
            corpus = json.load(f)
        if corpus.get("sequences"):
            textgen.train(corpus["sequences"], epochs=3, verbose=False)

    return wm, an, textgen


def store_llama_response(llama_msg: str, topic: str):
    """Append Llama's response tokens to the TextGen corpus."""
    corpus_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "data", "text_corpus", "corpus.json")
    tokens = _tokenize(llama_msg)
    if len(tokens) < 5:
        return

    corpus = {"sequences": [], "sources": {}, "total_tokens": 0}
    if os.path.exists(corpus_path):
        with open(corpus_path) as f:
            corpus = json.load(f)

    corpus["sequences"].append(tokens)
    corpus["total_tokens"] = sum(len(s) for s in corpus["sequences"])
    src_count = corpus.get("sources", {})
    src_count["llama"] = src_count.get("llama", 0) + 1
    corpus["sources"] = src_count

    with open(corpus_path, "w") as f:
        json.dump(corpus, f)


def run_test(variant: str, episodes: int = 2, store_responses: bool = True):
    print(f"\n{'═' * 70}")
    print(f"  VARIANT {variant.upper()}")
    print(f"{'═' * 70}\n")

    wm_base, an, textgen = load_model()

    for ep in range(episodes):
        # Fresh WM copy per episode (don't cross-contaminate)
        wm = TokenGraphWorldModel(
            node_dim=wm_base.node_dim,
            max_window_nodes=wm_base.max_window_nodes)
        wm.load_state_dict(wm_base.state_dict())

        topic = TOPICS[ep % len(TOPICS)]
        print(f"  Episode {ep + 1}: {topic}")

        # Get Llama's opening
        llama_msg = call_llama(topic, max_tokens=150)
        if not llama_msg:
            print("    [Llama unavailable, skipping]")
            continue

        print(f"    Llama: {llama_msg[:100]}...")
        if store_responses:
            store_llama_response(llama_msg, topic)

        wm_before = wm.get_diagnostics()["total_nodes"]
        t0 = time.time()

        if variant == "a":
            result = run_variant_a(wm, an, textgen, topic, llama_msg)
        elif variant == "b":
            result = run_variant_b(wm, an, textgen, topic, llama_msg)
        elif variant == "c":
            result = run_variant_c(wm, an, textgen, topic, llama_msg)
        else:
            print(f"    Unknown variant: {variant}")
            continue

        wm_after = wm.get_diagnostics()["total_nodes"]
        elapsed = time.time() - t0

        print(f"    Time: {elapsed:.1f}s | WM: {wm_before}→{wm_after} nodes")

        # Print variant-specific results
        if variant == "a":
            for t in result["transcript"]:
                if t.get("action") == "respond":
                    print(f"    Output: {t['output'][:80]}")
                    print(f"    AN prompt picks: {t.get('prompt_tokens_chosen', [])}")
                    print(f"    Grade: {t['grade']}/5 — {t.get('explanation', '')[:60]}")
                elif t.get("action") == "absorb":
                    print(f"    Absorbed {t['tokens']} tokens")

        elif variant == "b":
            actions = [t["action"] for t in result["transcript"]]
            action_seq = " → ".join(actions)
            print(f"    Action sequence: {action_seq}")
            submit = next((t for t in result["transcript"]
                           if t.get("action") in ("submit", "timeout_submit")), None)
            if submit:
                print(f"    Output: {submit.get('output', '')[:80]}")
                print(f"    Grade: {submit.get('grade', '?')}/5 — "
                      f"{submit.get('explanation', '')[:60]}")
            # Show what tokens were written
            written = [t["token"] for t in result["transcript"]
                       if t.get("action") == "write"]
            if written:
                print(f"    Tokens written by AN: {written}")

        elif variant == "c":
            print(f"    Output: {result['output'][:80]}")
            print(f"    Grade: {result['grade']}/5 — {result.get('explanation', '')[:60]}")
            print(f"    Tokens from WM (non-fallback): {result['tokens_from_wm']}/{result['steps']}")

        # Show detailed trace
        print(f"\n    --- Action Trace ---")
        for t in result["trace"][:15]:  # cap at 15 entries
            step_info = f"    step {t.get('step', t.get('exchange', '?'))}"
            if "phase" in t:
                step_info += f" ({t['phase']})"
            step_info += f": options={t['options']}"
            step_info += f" → {t['chosen']}"
            step_info += f"  probs={t['probs']}"
            print(step_info)
        if len(result["trace"]) > 15:
            print(f"    ... ({len(result['trace']) - 15} more steps)")
        print()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=None,
                        help="Which variant to test: a, b, c")
    parser.add_argument("--all", action="store_true",
                        help="Run all three variants")
    parser.add_argument("--episodes", type=int, default=2,
                        help="Episodes per variant")
    parser.add_argument("--no-store", action="store_true",
                        help="Don't store Llama responses to corpus")
    args = parser.parse_args()

    # Check Llama
    test = call_llama("Say ok", max_tokens=5)
    if not test:
        print("Llama not available at localhost:11434. Start ollama first.")
        sys.exit(1)
    print(f"Llama connected.\n")

    variants = []
    if args.all:
        variants = ["a", "b", "c"]
    elif args.variant:
        variants = [args.variant.lower()]
    else:
        variants = ["a", "b", "c"]

    for v in variants:
        run_test(v, episodes=args.episodes, store_responses=not args.no_store)

    print(f"\n{'═' * 70}")
    print(f"  COMPARISON COMPLETE")
    print(f"{'═' * 70}")
    print(f"  Variants tested: {', '.join(v.upper() for v in variants)}")
    print(f"  Episodes each: {args.episodes}")
    print(f"  Llama responses {'stored' if not args.no_store else 'NOT stored'} to corpus")


if __name__ == "__main__":
    main()
