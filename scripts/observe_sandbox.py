"""
Observe the leading model in the sandbox environment.

Loads checkpoint, runs sandbox with zero reward, reports behavior.
Runs both GREEDY (argmax) and STOCHASTIC (sampled) policies.
No seeds — we observe the model's actual behavior.

Usage:
    python3 -u scripts/observe_sandbox.py
    python3 -u scripts/observe_sandbox.py --steps 500
"""

import argparse
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.checkpoint import load_checkpoint
from src.environments.sandbox import SandboxEnv, PAGE_TYPES
from src.tools.text_gen import TextGenTool
from src.tools.text_corpus import load_corpus, corpus_stats


def load_textgen(wm, checkpoint_tg=None):
    """Load TextGen from checkpoint or train from corpus. Returns None if neither available."""
    if checkpoint_tg is not None and checkpoint_tg._trained:
        print(f"TextGen loaded from checkpoint (vocab={len(checkpoint_tg.token_to_id)})",
              flush=True)
        return checkpoint_tg

    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    if not sequences:
        return None

    stats = corpus_stats(corpus)
    print(f"TextGen corpus: {stats['sequences']} seqs, {stats['total_tokens']} tokens",
          flush=True)

    tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
    tg.build_vocab(sequences)
    for token in wm.vocab:
        if token not in tg.token_to_id:
            tg.token_to_id[token] = len(tg.token_to_id)
    tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}
    print(f"TextGen vocab: {len(tg.token_to_id)} tokens — training...", flush=True)
    train_stats = tg.train(sequences, epochs=50, lr=1e-3, batch_size=64,
                            max_seq_len=50, verbose=False)
    print(f"TextGen trained: loss={train_stats['final_loss']:.4f}", flush=True)
    return tg


def run_sandbox(wm, an, steps=200, time_limit=60, textgen=None, greedy=False):
    """Run sandbox observation. greedy=True uses argmax, False uses sampling."""
    sandbox = SandboxEnv(max_steps=steps, wm=wm, textgen=textgen)
    sandbox.reset(); wm.reset_memory()
    done = False; start = time.time()

    ctx_tokens = sandbox.get_initial_context()
    if ctx_tokens:
        wm.activate_context(ctx_tokens)

    while not done:
        if time.time() - start > time_limit:
            print(f"  (time limit {time_limit}s reached)", flush=True)
            break
        tokens = sandbox.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        wm.step_decay_activation()
        ctx_t, opt_t = wm.get_compact_state_activated(
            sandbox.get_option_tokens())
        with torch.no_grad():
            logits, _ = an((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)
            if greedy:
                action = probs.argmax().item()
            else:
                action = torch.distributions.Categorical(probs).sample().item()
        obs, reward, done, info = sandbox.step(action)
        if "absorb_tokens" in info:
            wm.observe_sequence(info["absorb_tokens"])

    summary = info.get("summary", {})
    action_log = info.get("action_log", [])
    total = summary.get("total_steps", len(action_log))
    pv = summary.get("page_visits", {})
    elapsed = time.time() - start

    return {
        "unique_pages": len(set(e["page"] for e in action_log)),
        "unique_actions": len(set(e["chosen"] for e in action_log)),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "tokens_written": summary.get("tokens_written", 0),
        "chapters_absorbed": summary.get("chapters_absorbed", 0),
        "game_scores": summary.get("game_scores", {}),
        "nav_actions": summary.get("nav_actions", 0),
        "total_steps": total,
        "elapsed_sec": round(elapsed, 1),
        "activity_pct": {p: round(pv.get(p, 0) / max(total, 1) * 100, 1)
                         for p in PAGE_TYPES},
        "action_log": action_log,
        "writing_output": summary.get("writing_output", ""),
    }


def print_results(sb, label):
    print(f"\n{'═' * 50}")
    print(f"  SANDBOX — {label}")
    print(f"{'═' * 50}")
    print(f"  Pages visited:   {sb['unique_pages']}/5")
    print(f"  Unique actions:  {sb['unique_actions']}")
    print(f"  Total steps:     {sb['total_steps']}")
    print(f"  Nav actions:     {sb['nav_actions']}")
    print(f"  Absorptions:     {sb['absorptions']}")
    print(f"  Game attempts:   {sb['game_attempts']}")
    print(f"  Tokens written:  {sb['tokens_written']}")
    if sb.get("chapters_absorbed", 0) > 0:
        print(f"  Chapters read:   {sb['chapters_absorbed']}")
    print(f"  Time:            {sb['elapsed_sec']}s")
    print(f"\n  Page activity:")
    for page in PAGE_TYPES:
        pct = sb["activity_pct"].get(page, 0)
        bar = "#" * int(pct / 2)
        print(f"    {page:<12} {pct:>5.1f}% {bar}")
    if sb.get("game_scores"):
        print(f"\n  Game scores:")
        for game, stats in sb["game_scores"].items():
            print(f"    {game:<12} {stats['correct']}/{stats['played']} "
                  f"({stats['accuracy']:.0%})")
    if sb["tokens_written"] > 0:
        written = [e.get("wrote") for e in sb["action_log"] if e.get("wrote")]
        print(f"\n  Writing output: \"{' '.join(written)}\"")
    print(f"{'═' * 50}")


def main(args):
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print(f"Train first: python3 -u scripts/train_leading_model.py")
        sys.exit(1)

    print(f"Loading {ckpt_path}...", flush=True)
    result = load_checkpoint(ckpt_path)
    an = result["an"]
    meta = result["metadata"]

    # Load full leading WM for sandbox observation (training checkpoint has minimal WM)
    import torch as _torch
    from src.world_model.token_graph_world_model import TokenGraphWorldModel
    leading_wm_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                    "checkpoints", "leading_wm.pt")
    if os.path.exists(leading_wm_path):
        state = _torch.load(leading_wm_path, weights_only=False, map_location="cpu")
        cfg = state["wm_config"]
        wm = TokenGraphWorldModel(
            node_dim=cfg["node_dim"],
            max_window_nodes=cfg["max_window_nodes"],
        )
        wm.load_state_dict(state["world_model"])
        print(f"Leading WM loaded", flush=True)
    else:
        wm = result["wm"]
        print(f"No leading WM found, using checkpoint WM", flush=True)

    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges", flush=True)
    if meta:
        print(f"Trained: {meta.get('eps_per_domain', '?')} eps/domain, "
              f"{meta.get('num_domains', '?')} domains", flush=True)
        if "domain_names" in meta:
            print(f"Domains: {', '.join(meta['domain_names'])}", flush=True)

    # Load TextGen from checkpoint or train from corpus
    textgen = load_textgen(wm, checkpoint_tg=result.get("textgen"))
    if textgen:
        print(f"TextGen loaded — writing page will use contextual tokens", flush=True)
    else:
        print(f"No TextGen corpus — writing page uses fallback vocab", flush=True)

    # Run GREEDY observation
    print(f"\nGreedy sandbox ({args.steps} steps)...", flush=True)
    sb_greedy = run_sandbox(wm, an, steps=args.steps, time_limit=args.time_limit,
                            textgen=textgen, greedy=True)
    print_results(sb_greedy, "GREEDY (argmax)")

    # Run STOCHASTIC observation
    print(f"\nStochastic sandbox ({args.steps} steps)...", flush=True)
    sb_stoch = run_sandbox(wm, an, steps=args.steps, time_limit=args.time_limit,
                           textgen=textgen, greedy=False)
    print_results(sb_stoch, "STOCHASTIC (sampled)")

    # Convergence check
    print(f"\n{'─' * 50}")
    print(f"  CONVERGENCE CHECK")
    print(f"{'─' * 50}")
    for page in PAGE_TYPES:
        g = sb_greedy["activity_pct"].get(page, 0)
        s = sb_stoch["activity_pct"].get(page, 0)
        delta = abs(g - s)
        marker = "  ✓" if delta < 5.0 else ""
        print(f"    {page:<12} greedy={g:>5.1f}%  stoch={s:>5.1f}%  Δ={delta:>5.1f}%{marker}")
    total_delta = sum(abs(sb_greedy["activity_pct"].get(p, 0) - sb_stoch["activity_pct"].get(p, 0))
                      for p in PAGE_TYPES)
    print(f"    {'Total Δ':<12} {total_delta:.1f}%")
    if total_delta < 20:
        print(f"    Policies are CONVERGING")
    else:
        print(f"    Policies are DIVERGENT — stochastic exploration differs from greedy")
    print(f"{'─' * 50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/leading_model.pt")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--time_limit", type=int, default=60)
    args = parser.parse_args()
    main(args)
