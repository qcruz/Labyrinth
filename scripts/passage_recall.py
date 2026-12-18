"""Evaluation only. Identify next words from passages actually opened in the sandbox."""
from pathlib import Path
import hashlib
import json
import re


def question(words):
    for end in range(min(len(words),15)-1,5,-1):
        answer = words[end]
        context = words[:end]
        if re.fullmatch(r"[^\W\d_]{4,}",answer) and answer.casefold() not in {word.casefold() for word in context}:
            key = hashlib.sha256(" ".join(words[:end+1]).encode()).hexdigest()[:20]
            return dict(id=key,context_tokens=context,answer=answer,q_type="passage_recall")
    return None


def panel(steps):
    opened = {}
    for step in steps:
        io = step.get("io",{})
        if io.get("lookup")=="opened" and io.get("document"):
            q = question(io.get("response","").split())
            if q:
                opened.setdefault(q["id"],q)
    return list(opened.values())[:4]


def previous(root,epoch,interval):
    folder = Path(root)/"data/sandbox_snapshots"
    if not (folder/"index.json").exists():
        return [],{}
    index = json.loads((folder/"index.json").read_text())
    if not index or index[-1]["epoch"]!=epoch-interval:
        return [],{}
    name = index[-1]["filename"]
    if Path(name).name!=name:
        return [],{}
    prior = json.loads((folder/name).read_text())
    comparison = prior["summary"]["comparison"]
    scores = comparison.get("reading",{}).get("opened",{})
    if not comparison.get("applied") or not scores:
        return [],{}
    return [q for q in panel(prior["steps"]) if q["id"] in scores], scores


def measure(steps,root,epoch,interval,baseline,adapted):
    current = panel(steps)
    old,scores = previous(root,epoch,interval)
    result = {}
    if not current and not old:
        return result
    from src.tools.corpus_sources import passages
    # These comparison excerpts may have appeared during ordinary corpus training.
    controls = {}
    seen = {q["id"] for s in steps if (q:=question(s.get("io",{}).get("response","").split()))}
    if current:
        for row in passages():
            if row.get("source")=="wikipedia":
                q = question(row["tokens"])
                if q and q["id"] not in seen:
                    controls[q["id"]] = q
                    if len(controls)==len(current):
                        break
    now = current+list(controls.values())
    pre = baseline(list({q["id"]:q for q in now+old}.values()))
    post = adapted(now) if now else {}
    for name, group in (("opened",current),("comparison",controls.values())):
        result[name] = {q["id"]:[bool(pre[q["id"]][3]),bool(post[q["id"]][3])] for q in group}
    result["delayed"] = {q["id"]:[scores[q["id"]][1],bool(pre[q["id"]][3])] for q in old}
    return result
