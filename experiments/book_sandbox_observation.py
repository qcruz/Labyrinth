"""
Book-Enriched Sandbox Observation — P5/P11 Integration.

Absorbs open-access books into the WM, pre-trains the agent on
standard environments, then runs sandbox observation sessions with
detailed behavioral logging.

Saves per-session records: activity percentages, full action logs,
writing output, and WM growth metrics.

Usage:
    python3 -u -m experiments.book_sandbox_observation
    python3 -u -m experiments.book_sandbox_observation --books 5 --pretrain 200
"""

import argparse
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


# ── Book catalog (Project Gutenberg, all public domain) ──

BOOK_CATALOG = [
    {
        "key": "alice",
        "title": "Alice's Adventures in Wonderland",
        "author": "Lewis Carroll",
        "genre": "fiction",
        "url": "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    },
    {
        "key": "grimm",
        "title": "Grimms' Fairy Tales",
        "author": "Brothers Grimm",
        "genre": "fairy_tales",
        "url": "https://www.gutenberg.org/cache/epub/2591/pg2591.txt",
    },
    {
        "key": "sherlock",
        "title": "The Adventures of Sherlock Holmes",
        "author": "Arthur Conan Doyle",
        "genre": "detective",
        "url": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
    },
    {
        "key": "frankenstein",
        "title": "Frankenstein",
        "author": "Mary Shelley",
        "genre": "gothic",
        "url": "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    },
    {
        "key": "pride",
        "title": "Pride and Prejudice",
        "author": "Jane Austen",
        "genre": "romance",
        "url": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    },
    {
        "key": "odyssey",
        "title": "The Odyssey",
        "author": "Homer (Butler translation)",
        "genre": "epic",
        "url": "https://www.gutenberg.org/cache/epub/1727/pg1727.txt",
    },
    {
        "key": "darwin",
        "title": "On the Origin of Species",
        "author": "Charles Darwin",
        "genre": "science",
        "url": "https://www.gutenberg.org/cache/epub/1228/pg1228.txt",
    },
    {
        "key": "moby",
        "title": "Moby Dick",
        "author": "Herman Melville",
        "genre": "adventure",
        "url": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
    },
    {
        "key": "war_of_worlds",
        "title": "The War of the Worlds",
        "author": "H.G. Wells",
        "genre": "scifi",
        "url": "https://www.gutenberg.org/cache/epub/36/pg36.txt",
    },
    {
        "key": "dracula",
        "title": "Dracula",
        "author": "Bram Stoker",
        "genre": "gothic",
        "url": "https://www.gutenberg.org/cache/epub/345/pg345.txt",
    },
]


def download_book(book: dict, cache_dir: str = "/tmp") -> str:
    """Download book text, cache locally."""
    cache_path = os.path.join(cache_dir, f"gutenberg_{book['key']}.txt")
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return f.read()
    url = book["url"]
    try:
        result = subprocess.run(
            ["curl", "-s", "-L", url],
            capture_output=True, text=True, timeout=60)
        text = result.stdout
    except Exception as e:
        print(f"    Download failed: {e}", flush=True)
        return ""
    if text:
        with open(cache_path, "w") as f:
            f.write(text)
    return text


def extract_body(raw_text: str) -> str:
    """Strip Gutenberg header/footer."""
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    alt_start = "*** START OF THIS PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    alt_end = "*** END OF THIS PROJECT GUTENBERG EBOOK"

    start = raw_text.find(start_marker)
    if start == -1:
        start = raw_text.find(alt_start)
    if start != -1:
        start = raw_text.index("\n", start) + 1
    else:
        start = 0

    end = raw_text.find(end_marker)
    if end == -1:
        end = raw_text.find(alt_end)
    if end == -1:
        end = len(raw_text)

    return raw_text[start:end].strip()


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer. Lowercase, strip punctuation."""
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    tokens = [t.strip("'") for t in text.split() if t.strip("'")]
    return tokens


def build_sequences(tokens: list[str], source_tag: str,
                    window_size: int = 10, stride: int = 5,
                    max_sequences: int = 2000) -> list[list[str]]:
    """Build WM absorption sequences from token stream."""
    sequences = []
    for i in range(0, len(tokens) - window_size + 1, stride):
        window = tokens[i:i + window_size]
        sequences.append(window)
        if len(sequences) >= max_sequences:
            break
    # Source-tagged samples
    for i in range(0, len(tokens) - window_size + 1, stride * 4):
        window = tokens[i:i + window_size - 1]
        sequences.append([source_tag] + window)
        if len(sequences) >= max_sequences * 1.2:
            break
    return sequences


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    seqs = facts_starter_library()
    wm.pre_teach(seqs * 3, verbose=False)
    return wm


def build_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def pretrain_on_env(wm, an, env, episodes, label="", log_fn=None,
                    absorb_info_key=None):
    """Pre-train AN on a standard environment using PPO."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for update_i in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        last_info = {}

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

                last_info = info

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

        ep_num = (update_i + 1) * batch_size
        if log_fn and ep_num % 100 == 0:
            acc = last_info.get("accuracy", 0)
            log_fn(f"    {label} ep {ep_num}: acc={acc:.0%}")


def run_sandbox_session(wm, an, env, use_stochastic=False):
    """Run agent through sandbox. No rewards. Pure observation."""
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
            logits, _ = an(state)
            if use_stochastic:
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()
            else:
                action = logits.argmax().item()

        obs, reward, done, info = env.step(action)

        if "absorb_tokens" in info:
            wm.observe_sequence(info["absorb_tokens"])

    return info.get("summary", {}), info.get("action_log", [])


def compute_session_record(summary, action_log, session_label, wm_diag):
    """Build a detailed session record dict for saving."""
    total_steps = summary.get("total_steps", len(action_log))

    # Activity percentages
    page_visits = summary.get("page_visits", {})
    activity_pct = {}
    for page in PAGE_TYPES:
        count = page_visits.get(page, 0)
        pct = (count / total_steps * 100) if total_steps > 0 else 0.0
        activity_pct[page] = round(pct, 1)

    # Action breakdown
    all_actions = [e["chosen"] for e in action_log]
    action_counts = dict(Counter(all_actions).most_common())

    # Per-page action breakdown
    page_action_breakdown = {}
    for page in PAGE_TYPES:
        entries = [e for e in action_log if e["page"] == page]
        if entries:
            counts = dict(Counter(e["chosen"] for e in entries).most_common())
            page_action_breakdown[page] = counts

    # Unique pages and actions
    unique_pages = list(set(e["page"] for e in action_log))
    unique_actions = list(set(all_actions))

    # Repetition rate
    repeats = 0
    if len(all_actions) > 1:
        repeats = sum(1 for i in range(1, len(all_actions))
                      if all_actions[i] == all_actions[i-1])

    # Page transition sequences
    page_sequence = [action_log[0]["page"]] if action_log else []
    for entry in action_log[1:]:
        if entry["page"] != page_sequence[-1]:
            page_sequence.append(entry["page"])

    return {
        "session_label": session_label,
        "total_steps": total_steps,
        "activity_percentages": activity_pct,
        "page_visits": page_visits,
        "action_counts": action_counts,
        "page_action_breakdown": page_action_breakdown,
        "unique_pages": unique_pages,
        "unique_actions": unique_actions,
        "unique_page_count": len(unique_pages),
        "unique_action_count": len(unique_actions),
        "repetition_rate": round(repeats / max(len(all_actions) - 1, 1), 3),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "tokens_written": summary.get("tokens_written", 0),
        "nav_actions": summary.get("nav_actions", 0),
        "writing_output": summary.get("writing_output", ""),
        "page_transition_sequence": page_sequence,
        "wm_nodes": wm_diag["total_nodes"],
        "wm_edges": wm_diag["total_edges"],
        "full_action_log": action_log,
    }


def print_session_analysis(record, log_fn):
    """Print formatted session analysis."""
    log_fn(f"\n  Session: {record['session_label']}")
    log_fn(f"  Steps: {record['total_steps']}")

    log_fn(f"\n  Activity Breakdown:")
    for page in PAGE_TYPES:
        pct = record["activity_percentages"].get(page, 0)
        visits = record["page_visits"].get(page, 0)
        bar = "█" * int(pct / 2.5)
        log_fn(f"    {page:<12} {pct:>5.1f}%  ({visits:>3} steps)  {bar}")

    log_fn(f"\n  Interactions:")
    log_fn(f"    Absorptions:  {record['absorptions']}")
    log_fn(f"    Game attempts: {record['game_attempts']}")
    log_fn(f"    Tokens written: {record['tokens_written']}")
    log_fn(f"    Navigation:   {record['nav_actions']}")

    log_fn(f"\n  Diversity:")
    log_fn(f"    Unique pages:  {record['unique_page_count']}/{len(PAGE_TYPES)}")
    log_fn(f"    Unique actions: {record['unique_action_count']}")
    log_fn(f"    Repetition rate: {record['repetition_rate']:.1%}")

    log_fn(f"\n  Page Transitions: {' → '.join(record['page_transition_sequence'][:20])}")

    log_fn(f"\n  Per-Page Actions:")
    for page, counts in record["page_action_breakdown"].items():
        top3 = list(counts.items())[:3]
        top_str = ", ".join(f"{a}={c}" for a, c in top3)
        log_fn(f"    {page:<12} {top_str}")

    if record["writing_output"]:
        log_fn(f"\n  Writing Output: \"{record['writing_output'][:200]}\"")

    log_fn(f"\n  WM: {record['wm_nodes']} nodes, {record['wm_edges']} edges")

    # First 20 steps
    log_fn(f"\n  First 20 steps:")
    for entry in record["full_action_log"][:20]:
        ctx_preview = " ".join(entry["context"][:4])
        flags = []
        if entry.get("absorbed"):
            flags.append("ABSORBED")
        if entry.get("game_answer"):
            flags.append(f"ANS:{entry['game_answer']}")
        if entry.get("wrote"):
            flags.append(f"WROTE:{entry['wrote']}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        log_fn(f"    {entry['step']:>3}: [{entry['page']:<10}]"
               f" {ctx_preview:<25} → {entry['chosen']}{flag_str}")


def save_session_record(record, session_dir):
    """Save a session record to its own file."""
    label = record["session_label"].replace(" ", "_").lower()
    filepath = os.path.join(session_dir, f"{label}.json")
    # Remove full action log from JSON (save separately for readability)
    record_summary = {k: v for k, v in record.items() if k != "full_action_log"}
    with open(filepath, "w") as f:
        json.dump(record_summary, f, indent=2)

    # Save full action log as readable text
    log_path = os.path.join(session_dir, f"{label}_actions.txt")
    with open(log_path, "w") as f:
        f.write(f"Session: {record['session_label']}\n")
        f.write(f"Steps: {record['total_steps']}\n\n")
        for entry in record["full_action_log"]:
            ctx = " ".join(entry["context"][:5])
            flags = []
            if entry.get("absorbed"):
                flags.append("ABSORBED")
            if entry.get("game_answer"):
                flags.append(f"ANS:{entry['game_answer']}")
            if entry.get("wrote"):
                flags.append(f"WROTE:{entry['wrote']}")
            flag_str = f"  [{', '.join(flags)}]" if flags else ""
            f.write(f"{entry['step']:>4}: [{entry['page']:<10}]"
                    f" opts={entry['options']}"
                    f" → {entry['chosen']}{flag_str}\n")

    return filepath, log_path


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    log("=" * 65)
    log("  BOOK-ENRICHED SANDBOX OBSERVATION — P5/P11")
    log("  Absorb books → Pre-train → Observe free behavior")
    log("=" * 65)

    # ── Phase 1: Build WM and absorb books ──
    log(f"\n{'─' * 65}")
    log(f"  PHASE 1: Book Absorption ({args.books} books)")
    log(f"{'─' * 65}")

    wm = build_wm()
    diag_base = wm.get_diagnostics()
    log(f"  Baseline WM: {diag_base['total_nodes']} nodes, {diag_base['total_edges']} edges")

    books = BOOK_CATALOG[:args.books]
    book_stats = []

    for book in books:
        log(f"\n  Absorbing: {book['title']}...")
        raw = download_book(book)
        if not raw:
            log(f"    Skipped (download failed)")
            continue

        body = extract_body(raw)
        tokens = tokenize(body)
        sequences = build_sequences(
            tokens, source_tag=book["key"],
            max_sequences=args.max_seqs)

        diag_pre = wm.get_diagnostics()
        for rep in range(args.reps):
            batch = list(sequences)
            random.shuffle(batch)
            for seq in batch:
                wm.observe_sequence(seq)

        diag_post = wm.get_diagnostics()
        nodes_added = diag_post['total_nodes'] - diag_pre['total_nodes']
        edges_added = diag_post['total_edges'] - diag_pre['total_edges']
        log(f"    {len(tokens):,} tokens, {len(sequences)} seqs"
            f" → +{nodes_added} nodes, +{edges_added} edges")

        book_stats.append({
            "title": book["title"],
            "genre": book["genre"],
            "tokens": len(tokens),
            "nodes_added": nodes_added,
            "edges_added": edges_added,
        })

    diag_absorbed = wm.get_diagnostics()
    total_book_tokens = sum(s["tokens"] for s in book_stats)
    log(f"\n  Books absorbed: {len(book_stats)}")
    log(f"  Total tokens: {total_book_tokens:,}")
    log(f"  WM after absorption: {diag_absorbed['total_nodes']} nodes,"
        f" {diag_absorbed['total_edges']} edges")

    # Fact check after absorption
    fact_queries = [
        (["France", "has_capital"], "Paris"),
        (["Japan", "is_in"], "Asia"),
        (["cat", "is_a"], "mammal"),
        (["oxygen", "has_symbol"], "O"),
    ]
    correct = 0
    for context, expected in fact_queries:
        wm.reset_memory()
        wm.observe_tokens(context + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(context, k=5)
        top = pivots[0][0] if pivots else "(none)"
        if top == expected:
            correct += 1
    log(f"  Fact check after absorption: {correct}/{len(fact_queries)}")

    # ── Phase 2: Pre-train agent ──
    log(f"\n{'─' * 65}")
    log(f"  PHASE 2: Agent Pre-training ({args.pretrain} eps each)")
    log(f"{'─' * 65}")

    an = build_an(wm)

    log(f"  Training FactsQA...")
    pretrain_on_env(wm, an, FactsQAEnv(difficulty=3), args.pretrain,
                    label="FactsQA", log_fn=log)

    log(f"  Training TokenMath...")
    pretrain_on_env(wm, an, TokenMathEnv(), args.pretrain,
                    label="TokenMath", log_fn=log)

    # Teach room vocabulary
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])

    log(f"  Training RoomNavigation...")
    pretrain_on_env(wm, an, RoomNavigationEnv(), args.pretrain,
                    label="RoomNav", log_fn=log)

    novelty_env = NoveltySearchEnv()
    novelty_env.set_wm(wm)
    log(f"  Training NoveltySearch...")
    pretrain_on_env(wm, an, novelty_env, args.pretrain,
                    label="Novelty", log_fn=log,
                    absorb_info_key="page_tokens")

    # Teach sandbox vocabulary
    sandbox_vocab_seqs = [
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "solve", "attempt"],
        ["converse", "absorb", "next_convo", "respond"],
        ["writing", "go_home", "clear", "write"],
        ["go_home", "go_game", "go_reading", "go_converse"],
        ["reading", "library", "books", "knowledge"],
        ["stay", "explore", "navigate", "discover"],
    ]
    for seq in sandbox_vocab_seqs * 2:
        wm.observe_sequence(seq)

    diag_pretrain = wm.get_diagnostics()
    log(f"  Post-training WM: {diag_pretrain['total_nodes']} nodes,"
        f" {diag_pretrain['total_edges']} edges")

    # ── Phase 3: Sandbox observation ──
    log(f"\n{'─' * 65}")
    log(f"  PHASE 3: Sandbox Observation ({args.sessions} sessions,"
        f" {args.steps} steps each)")
    log(f"{'─' * 65}")

    # Create session output directory
    session_dir = os.path.join(
        os.path.dirname(__file__), "transcripts", f"sandbox_sessions_{ts}")
    os.makedirs(session_dir, exist_ok=True)

    all_records = []
    sandbox = SandboxEnv(max_steps=args.steps)

    for sess_i in range(args.sessions):
        use_stochastic = (sess_i % 2 == 1)  # Alternate greedy/stochastic
        policy = "stochastic" if use_stochastic else "greedy"
        label = f"Session {sess_i + 1} ({policy})"

        log(f"\n  --- {label} ---")
        random.seed(args.seed + sess_i * 100)

        summary, action_log = run_sandbox_session(
            wm, an, sandbox, use_stochastic=use_stochastic)

        wm_diag = wm.get_diagnostics()
        record = compute_session_record(summary, action_log, label, wm_diag)
        all_records.append(record)

        # Print analysis
        print_session_analysis(record, log)

        # Save session files
        json_path, log_path = save_session_record(record, session_dir)
        log(f"\n  Saved: {os.path.basename(json_path)}")
        log(f"  Saved: {os.path.basename(log_path)}")

    # ── Phase 4: Cross-session comparison ──
    log(f"\n{'=' * 65}")
    log("  CROSS-SESSION COMPARISON")
    log(f"{'=' * 65}")

    log(f"\n  {'Session':<30} {'Pages':>6} {'Absorb':>7} {'Games':>6}"
        f" {'Write':>6} {'Nav':>5} {'Repeat':>7}")
    log(f"  {'─' * 69}")
    for r in all_records:
        log(f"  {r['session_label']:<30} {r['unique_page_count']:>6}"
            f" {r['absorptions']:>7} {r['game_attempts']:>6}"
            f" {r['tokens_written']:>6} {r['nav_actions']:>5}"
            f" {r['repetition_rate']:>6.0%}")

    # Activity percentage comparison
    log(f"\n  Activity Percentages:")
    header = f"  {'Session':<30}"
    for page in PAGE_TYPES:
        header += f" {page:>10}"
    log(header)
    log(f"  {'─' * (30 + 10 * len(PAGE_TYPES))}")
    for r in all_records:
        row = f"  {r['session_label']:<30}"
        for page in PAGE_TYPES:
            pct = r["activity_percentages"].get(page, 0)
            row += f" {pct:>9.1f}%"
        log(row)

    # WM growth across sessions
    log(f"\n  WM Growth:")
    log(f"    Pre-sandbox:   {diag_pretrain['total_nodes']} nodes,"
        f" {diag_pretrain['total_edges']} edges")
    for r in all_records:
        log(f"    After {r['session_label']:<20}: {r['wm_nodes']} nodes,"
            f" {r['wm_edges']} edges")

    # Book absorption summary
    log(f"\n  Books Absorbed:")
    for s in book_stats:
        log(f"    {s['title']:<35} {s['tokens']:>8,} tokens"
            f"  +{s['nodes_added']} nodes  +{s['edges_added']} edges")

    log(f"\n{'=' * 65}")

    # Save master summary
    master_summary = {
        "timestamp": ts,
        "config": {
            "books": args.books,
            "pretrain_eps": args.pretrain,
            "sandbox_steps": args.steps,
            "sessions": args.sessions,
            "max_seqs": args.max_seqs,
            "reps": args.reps,
            "seed": args.seed,
        },
        "book_absorption": {
            "books_absorbed": len(book_stats),
            "total_tokens": total_book_tokens,
            "wm_after_absorption": {
                "nodes": diag_absorbed["total_nodes"],
                "edges": diag_absorbed["total_edges"],
            },
            "fact_check": f"{correct}/{len(fact_queries)}",
            "per_book": book_stats,
        },
        "sessions": [
            {k: v for k, v in r.items() if k != "full_action_log"}
            for r in all_records
        ],
    }
    summary_path = os.path.join(session_dir, "master_summary.json")
    with open(summary_path, "w") as f:
        json.dump(master_summary, f, indent=2)

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    text = "\n".join(transcript)
    with open(os.path.join(transcript_dir, "latest_book_sandbox.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"book_sandbox_{ts}.txt"), "w") as f:
        f.write(text)

    log(f"  Session files saved to: experiments/transcripts/sandbox_sessions_{ts}/")
    log(f"  Transcript saved to: experiments/transcripts/latest_book_sandbox.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--books", type=int, default=5,
                        help="Number of books to absorb (from catalog)")
    parser.add_argument("--reps", type=int, default=2,
                        help="Absorption repetitions per book")
    parser.add_argument("--max-seqs", type=int, default=2000,
                        help="Max sequences per book")
    parser.add_argument("--pretrain", type=int, default=200,
                        help="Pre-training episodes per environment")
    parser.add_argument("--steps", type=int, default=200,
                        help="Steps per sandbox session")
    parser.add_argument("--sessions", type=int, default=4,
                        help="Number of sandbox sessions (alternates greedy/stochastic)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
