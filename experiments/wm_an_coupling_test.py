"""
WM-AN Coupling Isolation Test — P11 Focus.

Measures precisely how WM content and AN training affect sandbox behavior.

Experiment 1 — WM Impact (AN fixed):
  Train one AN on all domains, then run sandbox with different WM levels:
  A) Facts-only WM (baseline teaching)
  B) Facts + books WM (enriched)
  C) Facts + books + sandbox vocab WM (enriched + familiar sandbox tokens)
  Compare activity profiles across identical AN.

Experiment 2 — AN Training Impact (WM fixed):
  Build one enriched WM, then train different ANs:
  A) FactsQA only
  B) FactsQA + TokenMath
  C) FactsQA + RoomNav
  D) FactsQA + NoveltySearch
  E) All four combined
  Compare which training domain produces the most behavioral diversity.

Usage:
    python3 -u -m experiments.wm_an_coupling_test
    python3 -u -m experiments.wm_an_coupling_test --pretrain 200 --steps 200
"""

import argparse
import copy
import json
import os
import random
import re
import subprocess
import sys
import torch
import torch.nn.functional as F
from datetime import datetime
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.environments.sandbox import SandboxEnv, PAGE_TYPES
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.room_navigation import RoomNavigationEnv, ROOMS
from src.environments.novelty_search import NoveltySearchEnv
from src.data_generators.facts_generator import facts_starter_library


# ── Book helpers (reused from book_absorption.py) ──

BOOK_CATALOG = [
    {"key": "alice", "title": "Alice in Wonderland",
     "url": "https://www.gutenberg.org/cache/epub/11/pg11.txt"},
    {"key": "grimm", "title": "Grimms' Fairy Tales",
     "url": "https://www.gutenberg.org/cache/epub/2591/pg2591.txt"},
    {"key": "sherlock", "title": "Sherlock Holmes",
     "url": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt"},
]


def download_book(book: dict) -> str:
    cache_path = f"/tmp/gutenberg_{book['key']}.txt"
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return f.read()
    try:
        result = subprocess.run(
            ["curl", "-s", "-L", book["url"]],
            capture_output=True, text=True, timeout=60)
        text = result.stdout
    except Exception:
        return ""
    if text:
        with open(cache_path, "w") as f:
            f.write(text)
    return text


def extract_body(raw: str) -> str:
    for marker in ["*** START OF THE PROJECT GUTENBERG EBOOK",
                   "*** START OF THIS PROJECT GUTENBERG EBOOK"]:
        idx = raw.find(marker)
        if idx != -1:
            start = raw.index("\n", idx) + 1
            break
    else:
        start = 0
    for marker in ["*** END OF THE PROJECT GUTENBERG EBOOK",
                   "*** END OF THIS PROJECT GUTENBERG EBOOK"]:
        idx = raw.find(marker)
        if idx != -1:
            end = idx
            break
    else:
        end = len(raw)
    return raw[start:end].strip()


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return [t.strip("'") for t in text.split() if t.strip("'")]


def absorb_books(wm, books, max_seqs=500):
    """Absorb books into WM, return stats."""
    for book in books:
        raw = download_book(book)
        if not raw:
            continue
        tokens = tokenize(extract_body(raw))
        seqs = []
        for i in range(0, len(tokens) - 10 + 1, 5):
            seqs.append(tokens[i:i + 10])
            if len(seqs) >= max_seqs:
                break
        for seq in seqs:
            wm.observe_sequence(seq)


SANDBOX_VOCAB_SEQS = [
    ["sandbox", "home", "welcome", "choose"],
    ["reading", "absorb", "next_article", "go_home"],
    ["game", "answer", "solve", "attempt"],
    ["converse", "absorb", "next_convo", "respond"],
    ["writing", "go_home", "clear", "write"],
    ["go_home", "go_game", "go_reading", "go_converse"],
    ["reading", "library", "books", "knowledge"],
    ["stay", "explore", "navigate", "discover"],
]


def build_wm_level(level: str, books=None) -> TokenGraphWorldModel:
    """Build a WM at a specified content level."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    if level == "empty":
        # Minimal — just enough for the AN to have valid state
        pass
    elif level == "facts":
        seqs = facts_starter_library()
        wm.pre_teach(seqs * 3, verbose=False)
    elif level == "facts_books":
        seqs = facts_starter_library()
        wm.pre_teach(seqs * 3, verbose=False)
        absorb_books(wm, books or BOOK_CATALOG[:3])
    elif level == "facts_books_vocab":
        seqs = facts_starter_library()
        wm.pre_teach(seqs * 3, verbose=False)
        absorb_books(wm, books or BOOK_CATALOG[:3])
        for seq in SANDBOX_VOCAB_SEQS * 2:
            wm.observe_sequence(seq)
        for room_name, room_data in ROOMS.items():
            wm.observe_sequence([room_name] + room_data["tokens"])

    return wm


def build_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def pretrain_on_env(wm, an, env, episodes, absorb_info_key=None):
    """Pre-train AN via PPO. No logging for speed."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for update_i in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            states, actions, lps, vals, rews = [], [], [], [], []
            env.reset()
            wm.reset_memory()
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                context = env.get_context_tokens()
                options = env.get_option_tokens()
                state = wm.get_compact_state_tensor(
                    options, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())

                obs, reward, done, info = env.step(action.item())
                rews.append(reward)

                if absorb_info_key and info.get(absorb_info_key):
                    wm.observe_sequence(info[absorb_info_key])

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
            logits, vals = an(st)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(at)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def run_sandbox(wm, an, steps=200, use_stochastic=True):
    """Run sandbox, return summary dict."""
    sandbox = SandboxEnv(max_steps=steps)
    sandbox.reset()
    wm.reset_memory()
    done = False

    while not done:
        tokens = sandbox.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        context = sandbox.get_context_tokens()
        options = sandbox.get_option_tokens()
        state = wm.get_compact_state_tensor(options, context_tokens=context)

        with torch.no_grad():
            logits, _ = an(state)
            if use_stochastic:
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()
            else:
                action = logits.argmax().item()

        obs, reward, done, info = sandbox.step(action)
        if "absorb_tokens" in info:
            wm.observe_sequence(info["absorb_tokens"])

    summary = info.get("summary", {})
    action_log = info.get("action_log", [])

    # Compute metrics
    total = summary.get("total_steps", len(action_log))
    page_visits = summary.get("page_visits", {})
    activity_pct = {}
    for page in PAGE_TYPES:
        count = page_visits.get(page, 0)
        activity_pct[page] = round((count / total * 100) if total > 0 else 0, 1)

    all_actions = [e["chosen"] for e in action_log]
    unique_pages = len(set(e["page"] for e in action_log))
    unique_actions = len(set(all_actions))
    repeats = sum(1 for i in range(1, len(all_actions))
                  if all_actions[i] == all_actions[i-1]) if len(all_actions) > 1 else 0

    return {
        "activity_pct": activity_pct,
        "unique_pages": unique_pages,
        "unique_actions": unique_actions,
        "repetition_rate": round(repeats / max(len(all_actions) - 1, 1), 3),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "tokens_written": summary.get("tokens_written", 0),
        "nav_actions": summary.get("nav_actions", 0),
        "action_log": action_log,
    }


def behavioral_distance(r1: dict, r2: dict) -> float:
    """Compute behavioral distance between two session results.

    Euclidean distance over activity percentages + interaction counts.
    """
    dims = []
    for page in PAGE_TYPES:
        dims.append(r1["activity_pct"].get(page, 0) - r2["activity_pct"].get(page, 0))
    dims.append((r1["absorptions"] - r2["absorptions"]) / 2)
    dims.append((r1["game_attempts"] - r2["game_attempts"]) / 2)
    dims.append((r1["tokens_written"] - r2["tokens_written"]) / 2)
    dims.append((r1["unique_pages"] - r2["unique_pages"]) * 10)
    return sum(d**2 for d in dims) ** 0.5


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  WM-AN COUPLING ISOLATION TEST — P11")
    log("  Measuring how WM content and AN training affect sandbox behavior")
    log("=" * 70)

    # ══════════════════════════════════════════════════════════════
    # EXPERIMENT 1: WM Impact (AN fixed)
    # ══════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log("  EXPERIMENT 1: WM Content Impact (AN held fixed)")
    log(f"{'=' * 70}")

    # Build the AN on a full WM (facts + books + vocab)
    log(f"\n  Building reference WM and training AN ({args.pretrain} eps/domain)...")
    ref_wm = build_wm_level("facts_books_vocab", BOOK_CATALOG[:3])
    ref_diag = ref_wm.get_diagnostics()
    log(f"  Reference WM: {ref_diag['total_nodes']} nodes, {ref_diag['total_edges']} edges")

    an_ref = build_an(ref_wm)

    # Train AN on all domains
    pretrain_on_env(ref_wm, an_ref, FactsQAEnv(difficulty=3), args.pretrain)
    log(f"    FactsQA done")
    pretrain_on_env(ref_wm, an_ref, TokenMathEnv(), args.pretrain)
    log(f"    TokenMath done")
    pretrain_on_env(ref_wm, an_ref, RoomNavigationEnv(), args.pretrain)
    log(f"    RoomNav done")
    novelty_env = NoveltySearchEnv()
    novelty_env.set_wm(ref_wm)
    pretrain_on_env(ref_wm, an_ref, novelty_env, args.pretrain,
                    absorb_info_key="page_tokens")
    log(f"    NoveltySearch done")

    # Save AN weights to reuse across WM conditions
    an_state = copy.deepcopy(an_ref.state_dict())

    # Test with different WM levels
    wm_levels = [
        ("facts", "Facts only"),
        ("facts_books", "Facts + 3 books"),
        ("facts_books_vocab", "Facts + books + sandbox vocab"),
    ]

    wm_results = {}
    for level_key, level_name in wm_levels:
        log(f"\n  --- WM Level: {level_name} ---")
        wm = build_wm_level(level_key, BOOK_CATALOG[:3])
        diag = wm.get_diagnostics()
        log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

        # Load same AN weights
        an = build_an(wm)
        an.load_state_dict(an_state)

        # Run 2 sandbox sessions (greedy + stochastic)
        results = []
        for policy in ["greedy", "stochastic"]:
            random.seed(args.seed + hash(level_key + policy) % 10000)
            r = run_sandbox(wm, an, steps=args.steps,
                           use_stochastic=(policy == "stochastic"))
            r["policy"] = policy
            results.append(r)

            log(f"    {policy}: pages={r['unique_pages']}/5"
                f" absorb={r['absorptions']}"
                f" game={r['game_attempts']}"
                f" write={r['tokens_written']}"
                f" nav={r['nav_actions']}"
                f" repeat={r['repetition_rate']:.0%}"
                f" actions={r['unique_actions']}")

        wm_results[level_key] = {"name": level_name, "results": results,
                                  "nodes": diag['total_nodes']}

    # WM Impact Summary
    log(f"\n  WM IMPACT SUMMARY:")
    log(f"  {'WM Level':<30} {'Policy':<12} {'Pages':>6} {'Absorb':>7}"
        f" {'Game':>6} {'Write':>6} {'Actions':>8}")
    log(f"  {'─' * 77}")
    for key, data in wm_results.items():
        for r in data["results"]:
            log(f"  {data['name']:<30} {r['policy']:<12} {r['unique_pages']:>6}"
                f" {r['absorptions']:>7} {r['game_attempts']:>6}"
                f" {r['tokens_written']:>6} {r['unique_actions']:>8}")

    # Activity percentage breakdown
    log(f"\n  Activity Percentages by WM Level:")
    header = f"  {'WM Level':<30} {'Policy':<12}"
    for p in PAGE_TYPES:
        header += f" {p:>10}"
    log(header)
    log(f"  {'─' * (42 + 10 * len(PAGE_TYPES))}")
    for key, data in wm_results.items():
        for r in data["results"]:
            row = f"  {data['name']:<30} {r['policy']:<12}"
            for p in PAGE_TYPES:
                row += f" {r['activity_pct'].get(p, 0):>9.1f}%"
            log(row)

    # Behavioral distances between WM levels
    log(f"\n  Behavioral Distance (greedy policy):")
    greedy_results = {k: d["results"][0] for k, d in wm_results.items()}
    keys = list(greedy_results.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            dist = behavioral_distance(greedy_results[keys[i]],
                                        greedy_results[keys[j]])
            log(f"    {wm_results[keys[i]]['name']} ↔ {wm_results[keys[j]]['name']}"
                f": {dist:.1f}")

    # ══════════════════════════════════════════════════════════════
    # EXPERIMENT 2: AN Training Impact (WM fixed)
    # ══════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log("  EXPERIMENT 2: AN Training Domain Impact (WM held fixed)")
    log(f"{'=' * 70}")

    # Build one enriched WM for all conditions
    shared_wm = build_wm_level("facts_books_vocab", BOOK_CATALOG[:3])
    shared_diag = shared_wm.get_diagnostics()
    log(f"\n  Shared WM: {shared_diag['total_nodes']} nodes,"
        f" {shared_diag['total_edges']} edges")

    an_conditions = [
        ("facts_only", "FactsQA only", ["facts"]),
        ("facts_math", "Facts + Math", ["facts", "math"]),
        ("facts_nav", "Facts + RoomNav", ["facts", "nav"]),
        ("facts_novelty", "Facts + Novelty", ["facts", "novelty"]),
        ("all", "All four domains", ["facts", "math", "nav", "novelty"]),
    ]

    an_results = {}
    for cond_key, cond_name, domains in an_conditions:
        log(f"\n  --- AN Condition: {cond_name} ({args.pretrain} eps/domain) ---")
        random.seed(args.seed)
        torch.manual_seed(args.seed)

        # Fresh AN for each condition
        an = build_an(shared_wm)

        # Train on specified domains
        if "facts" in domains:
            pretrain_on_env(shared_wm, an, FactsQAEnv(difficulty=3), args.pretrain)
        if "math" in domains:
            pretrain_on_env(shared_wm, an, TokenMathEnv(), args.pretrain)
        if "nav" in domains:
            pretrain_on_env(shared_wm, an, RoomNavigationEnv(), args.pretrain)
        if "novelty" in domains:
            nov = NoveltySearchEnv()
            nov.set_wm(shared_wm)
            pretrain_on_env(shared_wm, an, nov, args.pretrain,
                           absorb_info_key="page_tokens")
        log(f"    Training complete")

        # Run sandbox (stochastic — more informative)
        results = []
        for policy in ["greedy", "stochastic"]:
            random.seed(args.seed + hash(cond_key + policy) % 10000)
            r = run_sandbox(shared_wm, an, steps=args.steps,
                           use_stochastic=(policy == "stochastic"))
            r["policy"] = policy
            results.append(r)

            log(f"    {policy}: pages={r['unique_pages']}/5"
                f" absorb={r['absorptions']}"
                f" game={r['game_attempts']}"
                f" write={r['tokens_written']}"
                f" nav={r['nav_actions']}"
                f" repeat={r['repetition_rate']:.0%}"
                f" actions={r['unique_actions']}")

        an_results[cond_key] = {"name": cond_name, "results": results}

    # AN Impact Summary
    log(f"\n  AN TRAINING IMPACT SUMMARY:")
    log(f"  {'AN Training':<25} {'Policy':<12} {'Pages':>6} {'Absorb':>7}"
        f" {'Game':>6} {'Write':>6} {'Nav':>5} {'Actions':>8} {'Repeat':>7}")
    log(f"  {'─' * 84}")
    for key, data in an_results.items():
        for r in data["results"]:
            log(f"  {data['name']:<25} {r['policy']:<12} {r['unique_pages']:>6}"
                f" {r['absorptions']:>7} {r['game_attempts']:>6}"
                f" {r['tokens_written']:>6} {r['nav_actions']:>5}"
                f" {r['unique_actions']:>8} {r['repetition_rate']:>6.0%}")

    # Activity percentages
    log(f"\n  Activity Percentages by AN Training:")
    header = f"  {'AN Training':<25} {'Policy':<12}"
    for p in PAGE_TYPES:
        header += f" {p:>10}"
    log(header)
    log(f"  {'─' * (37 + 10 * len(PAGE_TYPES))}")
    for key, data in an_results.items():
        for r in data["results"]:
            row = f"  {data['name']:<25} {r['policy']:<12}"
            for p in PAGE_TYPES:
                row += f" {r['activity_pct'].get(p, 0):>9.1f}%"
            log(row)

    # Behavioral distances between AN conditions
    log(f"\n  Behavioral Distance (stochastic policy):")
    stoch_results = {k: d["results"][1] for k, d in an_results.items()}
    keys = list(stoch_results.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            dist = behavioral_distance(stoch_results[keys[i]],
                                        stoch_results[keys[j]])
            log(f"    {an_results[keys[i]]['name']:<25} ↔"
                f" {an_results[keys[j]]['name']:<25}: {dist:.1f}")

    # ══════════════════════════════════════════════════════════════
    # OVERALL CONCLUSION
    # ══════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log("  CONCLUSION")
    log(f"{'=' * 70}")

    # Which has more impact — WM or AN?
    wm_greedy = [d["results"][0] for d in wm_results.values()]
    an_stoch = [d["results"][1] for d in an_results.values()]

    wm_spread = max(behavioral_distance(wm_greedy[i], wm_greedy[j])
                    for i in range(len(wm_greedy))
                    for j in range(i+1, len(wm_greedy))) if len(wm_greedy) > 1 else 0

    an_spread = max(behavioral_distance(an_stoch[i], an_stoch[j])
                    for i in range(len(an_stoch))
                    for j in range(i+1, len(an_stoch))) if len(an_stoch) > 1 else 0

    log(f"\n  Max behavioral spread from WM variation: {wm_spread:.1f}")
    log(f"  Max behavioral spread from AN variation: {an_spread:.1f}")
    if an_spread > wm_spread:
        log(f"  → AN training has {an_spread/max(wm_spread,0.1):.1f}x more impact"
            f" than WM content on sandbox behavior")
    elif wm_spread > an_spread:
        log(f"  → WM content has {wm_spread/max(an_spread,0.1):.1f}x more impact"
            f" than AN training on sandbox behavior")
    else:
        log(f"  → WM and AN have similar impact on sandbox behavior")

    log(f"\n{'=' * 70}")

    # Save results
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_coupling.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"coupling_{ts}.txt"), "w") as f:
        f.write(text)

    # Save structured results
    save_data = {
        "timestamp": ts,
        "config": {"pretrain": args.pretrain, "steps": args.steps, "seed": args.seed},
        "wm_impact": {k: {"name": d["name"], "nodes": d.get("nodes"),
                          "greedy": {p: d["results"][0]["activity_pct"].get(p, 0) for p in PAGE_TYPES},
                          "stochastic": {p: d["results"][1]["activity_pct"].get(p, 0) for p in PAGE_TYPES}}
                      for k, d in wm_results.items()},
        "an_impact": {k: {"name": d["name"],
                          "greedy": {p: d["results"][0]["activity_pct"].get(p, 0) for p in PAGE_TYPES},
                          "stochastic": {p: d["results"][1]["activity_pct"].get(p, 0) for p in PAGE_TYPES}}
                      for k, d in an_results.items()},
        "wm_spread": wm_spread,
        "an_spread": an_spread,
    }
    with open(os.path.join(transcript_dir, f"coupling_data_{ts}.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    log(f"  Saved to experiments/transcripts/latest_coupling.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=int, default=100,
                        help="Pre-training episodes per domain")
    parser.add_argument("--steps", type=int, default=200,
                        help="Steps per sandbox session")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
