"""Read-only behavior report for complete, applied automatic sessions."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]


def summarize(sessions):
    counts = Counter()
    pages = defaultdict(Counter)
    games = defaultdict(Counter)
    documents, passages = set(), set()
    epochs, delta = [], []
    for session in sessions:
        epoch = session["epoch"]
        epochs.append(epoch)
        summary = session["summary"]
        delta.append(summary["comparison"]["delta_pp"])
        for key,rows in summary["comparison"].get("reading",{}).items():
            for before,after in rows.values():
                counts[key+"_n"] += 1
                counts[key+"_pre"] += int(before)
                counts[key+"_post"] += int(after)
        counts["targets"] += summary.get("value_rate_samples",0)
        visits, failures, types, seen = set(), {}, {}, {}
        for step in session["steps"]:
            io = step.get("io") or {}
            action, page, visit = step["executed"], step["page"], step["round"]
            status = step.get("tool_status")
            row = pages[page]
            row["actions"] += 1
            counts["actions"] += 1
            if visit not in visits:
                row["visits"] += 1
                visits.add(visit)
            if "game_type" in io:
                types[visit] = io["game_type"]
            if io.get("forced"):
                key = "forced"
            elif action=="submit":
                key = "voluntary"
            elif action=="skip":
                key = "skips"
            else:
                key = None
            if key:
                row[key] += 1
                counts[key] += 1
            counts["substituted"] += int(bool(step.get("substituted")))
            if page in ("wikipedia","gallery") or io.get("route") or io.get("lookup"):
                counts["study_events"] += 1
            if io.get("route"):
                counts["routes_observed"] += 1
                counts["named"] += int(io["route"]=="named")
            if io.get("game_result"):
                kind = types.get(visit,"unknown")
                group = "forced" if io.get("forced") else "chosen"
                for target in (games[kind],counts):
                    target[group+"_games"] += 1
                    target[group+"_correct"] += int(io["game_result"]=="correct")
            if io.get("absorption")=="saved":
                counts["absorbed"] += 1
            if io.get("note")=="saved" and not io.get("forced"):
                counts["notes"] += 1
                counts["words"] += len(step.get("text_output","").split())
                counts["revisions"] += int(bool(io.get("changed")))
            if io.get("lookup") in ("results","miss"):
                counts["searches"] += 1
                counts["hits"] += int(io["lookup"]=="results")
            if io.get("match") in ("win","draw","loss"):
                counts["matches"] += 1
                counts["wins"] += int(io["match"]=="win")
            if io.get("lookup")=="opened":
                counts["opened"] += 1
            if io.get("network")=="unavailable":
                counts["offline"] += 1
            if io.get("document"):
                doc = io["document"]
                documents.add(doc)
                passages.add((doc,io.get("passage_start",0)))
            if "passage_start" in io:
                pos = io["passage_start"]
                counts["advances"] += int(pos>seen.get(visit,0))
                seen[visit] = pos
            if action=="webNext" and "offset" in io:
                counts["web_next"] += 1
            if status=="ollama_ok":
                counts["replies"] += 1
                counts["followups"] += int(bool(io.get("follow_up")))
            elif status and status.startswith("ollama_"):
                counts["chat_failed"] += 1
            if status in ("image_generated","audio_generated"):
                counts[status] += 1
            if (page=="python" and action=="submit" or action=="runPython") and status and not io.get("forced"):
                counts["runs"] += 1
                if status=="ok":
                    counts["ok"] += 1
                    if io.get("response","").strip() and io.get("response")!=io.get("request"):
                        counts["non_echo"] += 1
                    if visit in failures and failures.pop(visit)!=io.get("request"):
                        counts["recovered"] += 1
                elif status!="empty":
                    failures[visit] = io.get("request")
                    counts["errors"] += 1
    counts.update(documents=len(documents),passages=len(passages))
    return dict(epochs=epochs,delta_pp=sum(delta)/len(delta) if delta else None,
                counts=dict(counts),pages=dict(pages),games=dict(games))


def windows(root=ROOT, end=None, size=5):
    folder = root/"data/sandbox_snapshots"
    chosen = []
    skipped = 0
    index = json.loads((folder/"index.json").read_text())
    eligible = [e for e in index if end is None or e["epoch"]<=end]
    for entry in reversed(eligible[-2*size:]):
        try:
            name = entry["filename"]
            if Path(name).name!=name:
                raise ValueError
            d = json.loads((folder/name).read_text())
            summary = d["summary"]
            c = summary.get("comparison") or {}
            if not c.get("applied"):
                continue
            if (c.get("n")!=100 or summary.get("timed_out") or
                    len(d["steps"])!=c.get("planned_actions",320) or not summary.get("updates")
                    or any("io" not in s or "executed" not in s for s in d["steps"])):
                raise ValueError
            chosen.append(d)
            if len(chosen)==2*size:
                break
        except (KeyError,TypeError,OSError,ValueError):
            skipped += 1
    return dict(recent=summarize(chosen[:size][::-1]),previous=summarize(chosen[size:][::-1]),
                skipped=skipped)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end",type=int)
    parser.add_argument("--size",type=int,choices=range(1,26),default=5)
    args = parser.parse_args()
    print(json.dumps(windows(end=args.end,size=args.size),indent=2))
