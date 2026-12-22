"""Read-only TextProd review. Print Markdown for the latest complete blocks."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

if __package__:
    from . import transfer_kpi
else:
    import transfer_kpi

ROOT = Path(__file__).resolve().parents[1]


def transfer_report(root):
    rows = transfer_kpi.read_history(root)
    stats = transfer_kpi.summarize(rows)
    print("\n## Primary KPI · Sandbox transfer across checkpoints")
    print(f"\nEvery {transfer_kpi.INTERVAL} epochs. After minus before on the same 100 questions, in percentage points.")
    if stats:
        last = stats["latest"]
        retention = f"{stats['retention']:.1%}" if stats["retention"] is not None else "unavailable"
        print(f"\nLatest complete E{last['epoch']} · {last['before']} → {last['after']} / 100 "
              f"({last['delta']:+d} pp). Last {min(stats['count'],5)} mean {stats['rolling']:+.2f} pp. "
              f"All-session mean {stats['mean']:+.2f} pp. Improved {stats['wins']}/{stats['count']}. "
              f"Pooled retention {retention}.")
    else:
        print("\nNo complete learning sessions recorded.")
    if rows:
        print("\nPartial sessions are excluded from aggregates. Frozen observations are tracked separately.")
        print("\n| Panel | Epoch | Before | After | Δ pp | Gained | Lost | Retained | Actions | Updates | Status |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in reversed(rows):
            kept = f"{r['retained']/r['before']:.1%}" if r['before'] else "—"
            print(f"| {r['panel_id'][:10]} | {r['epoch']} | {r['before']} | {r['after']} | {r['delta']:+d} | "
                  f"{r['gained']} | {r['lost']} | {kept} | {r['actions']} | {r['updates']} | "
                  f"{'complete' if r['complete'] else 'partial'} |")



def blocks(history, end=None):
    if not history:
        raise ValueError("No complete history yet")
    end = end if end is not None else history[-1]["epoch"] // 10 * 10
    if end % 10 or end < 20:
        raise ValueError("Need two complete ten-epoch blocks")
    rows = [r for r in history if max(1, end-49) <= r["epoch"] <= end]
    if [r["epoch"] for r in rows] != list(range(max(1, end-49), end+1)):
        raise ValueError("Missing or duplicate epochs. Check checkpoint lineage.")
    for r in rows:
        if (r["head_target"] != "direction_fingerprint_v1" or r["reward_target"] != "immediate_environment_step_v1"
                or set(r["controls"]) != {"TextProd"} or r["control_counts_scope"] != "block"
                or r["head_alignment"]["value_target"] != "forward_net_per_action_64_256_v1"
                or any(r[k] != rows[-1][k] for k in ("head_inputs", "head_target", "reward_target"))):
            raise ValueError("Check domain, counter scope and target versions before comparing")
    return rows


def summary(rows):
    data = [r | r["head_alignment"] | r["behavior"] for r in rows]
    for d in data:
        d["attempts"] = d["n_correct"] + d["n_wrong"]
        d["work"] = d["n_transitions"] - d["attempts"]
        # One TextProd collection per epoch. Apply clipping before averaging.
        d["growth_bonus_estimate"] = .1 * max(0, d["wm_growth_rate"]-.5)
        d.setdefault("value_baseline_samples", 0)
        d["direction_reward_estimate"] = (d["mean_intrinsic_reward"] - d["growth_bonus_estimate"]
                                          if d.get("mean_intrinsic_reward") is not None else None)
    def total(k):
        return sum(d[k] for d in data)
    def avg(k, weight=None):
        pairs = [(d[k], d[weight] if weight else 1) for d in data if d.get(k) is not None]
        n = sum(w for _, w in pairs)
        return sum(x*w for x,w in pairs)/n if n else None
    values = {}
    for weight, keys in [
        ("n_transitions", "conf_verification_acc conf_baseline conf_up_rate conf_actual_up_rate perplexity conf_mse conf_context_mse nov_mae nov_mse nov_context_mse nov_target_mean step_reward_mae net_per_action mean_intrinsic_reward novelty_skill_shadow growth_bonus_estimate direction_reward_estimate"),
        ("work", "nonterminal_reward_mae"),
        ("value_baseline_samples", "rate_model_mae rate_baseline_mae"),
        ("value_rate_samples", "value_mae"),
        ("n_correct", "conf_correct nov_correct rew_correct"),
        ("n_wrong", "conf_wrong nov_wrong rew_wrong"),
        (None, "reward_mae reward_corr value_explained_var policy_entropy top_action_probability control_diversity unique_outputs buffer_hit_rate steps_per_round intrinsic_blend wm_growth_rate epoch_time_s")
    ]:
        for k in keys.split():
            values[k] = avg(k, weight)
    for k in "n_transitions attempts n_correct n_wrong n_first_correct exact_matches forced_submits empty_submits output_chars extra_chars value_baseline_samples".split():
        values[k] = total(k)
    values["accuracy"] = total("n_correct") / total("attempts") if total("attempts") else None
    values["positive_epochs"] = sum(d.get("mean_intrinsic_reward", 0) > 0 for d in data)
    values["correlation_epochs"] = sum(d.get("reward_corr") is not None for d in data)
    values["value_wins"] = sum(d["rate_model_mae"] < d["rate_baseline_mae"] for d in data if d.get("rate_baseline_mae") is not None)
    for k in ("wm_nodes", "wm_edges", "collapse_streak", "rate_64", "rate_256", "rate_trend", "predicted_trend"):
        values[k] = data[-1].get(k)
    return values


def show(x):
    if x is None:
        return "—"
    return f"{x:.5f}" if isinstance(x,float) else str(x)


def controls(rows, previous=None):
    """Undo cumulative counters across arbitrary trainer restarts and window cuts."""
    counts = Counter()
    for row in rows:
        epoch = row["epoch"]
        expected = row["head_alignment"]["n_transitions"]
        current = Counter(row["controls"]["TextProd"])
        if any(type(n) is not int or n < 0 for n in current.values()):
            raise ValueError(f"E{epoch}: invalid control count")
        # A fresh block contains exactly one epoch, even if the total increased.
        if sum(current.values()) != expected:
            if (not previous or previous["epoch"] != epoch - 1
                    or previous.get("control_counts_scope") != "block"
                    or set(previous.get("controls", {})) != {"TextProd"}):
                raise ValueError(f"E{epoch}: missing preceding control counters")
            # Counter subtraction with '-' silently discards negative differences.
            current.subtract(previous["controls"]["TextProd"])
        if min(current.values(), default=0) < 0 or sum(current.values()) != expected:
            raise ValueError(f"E{epoch}: controls disagree with transition totals")
        for name, count in current.items():
            counts[name.strip("«»")] += count
        previous = row
    return counts


def report(history, end=None):
    if end is None and (not history or history[-1]["epoch"] < 20):
        transfer_report(ROOT)
        print("\nWaiting for two complete blocks to compare training metrics.")
        return
    selected = [r for r in history if end is None or r["epoch"] <= end]
    if selected and selected[-1].get("head_alignment", {}).get("value_target") in ("lifetime_self_test_accuracy_v1", "average_earned_reward_v1"):
        # Cumulative snapshots already include earlier samples. Never average them.
        latest = selected[-1]
        sample = latest["head_alignment"]["byte_self_test"]
        print(f"# Predictive learning · E{latest['epoch']}")
        for key in ("tests", "correct", "accuracy", "value", "delta", "value_mae",
                    "forecasts", "forecast_accuracy", "confidence", "expected", "novelty",
                    "raw_brier", "brier", "confidence_hit", "confidence_reward", "reward_hit"):
            print(f"- {key} {show(sample.get(key))}")
        if "average_reward" in sample:
            for key in ("average_reward", "earned", "boosted", "payout_mse", "value_samples"):
                print(f"- {key} {show(sample[key])}")
        print("Samples by source", sample["by_source"])
        transfer_report(ROOT)
        # Preserve the full control, behavior and graph report below once both
        # comparison blocks use the new target.
        current = [r for r in selected if r.get("head_target") == latest["head_target"] and r.get("reward_target") == latest["reward_target"]]
        if len(current) < 20:
            return
        rows = current[-50:]
    else:
        rows = blocks(history,end)
    last = rows[-1]
    e = last["epoch"]
    a, b = summary(rows[-20:-10]), summary(rows[-10:])
    print(f"# TextProd progress · epochs {e-19}–{e}")
    transfer_report(ROOT)
    print(f"\nLineage starts at Unix time {history[0]['timestamp']}. D{last['domain_levels']['TextProd']} at close. Open text production with containment and exact-match tracking.")
    print("\nTargets and inputs", ", ".join(last[k] for k in ("head_target","head_inputs","reward_target")), last["head_alignment"]["value_target"])
    costs = [(r["epoch"],r.get("extra_char_cost")) for r in rows[-20:]]
    if any(v is not None for _,v in costs):
        print("\nExcess character cost by effective epoch", ", ".join(
            f"E{ep} {v if v is not None else 'unrecorded'}" for i,(ep,v) in enumerate(costs)
            if not i or v!=costs[i-1][1]))
    versions = [(r["epoch"],r.get("reward_inputs","encoded_v1")) for r in rows[-20:]]
    if any(v != "encoded_v1" for _,v in versions):
        print("\nReward inputs by effective epoch", ", ".join(
            f"E{ep} {v}" for i,(ep,v) in enumerate(versions) if not i or v!=versions[i-1][1]))
        if len(set(v for _,v in versions)) > 1:
            print("\nInput change within the comparison. Treat trends as descriptive.")
    print("\nTransition metrics use action counts. Outcome averages use class counts. Rate errors use matured samples. Correlation and explained variance are means of defined epoch statistics. Dashes indicate unavailable data.")
    def table(title, fields):
        print(f"\n## {title}\n\n| Measure | E{e-19}–{e-10} | E{e-9}–{e} | Change |\n|---|---:|---:|---:|")
        for key in fields.split():
            x,y = a[key],b[key]
            change = y-x if None not in (x,y) else None
            print(f"| {key} | {show(x)} | {show(y)} | {show(change)} |")
    if last["head_alignment"]["value_target"] in ("lifetime_self_test_accuracy_v1", "average_earned_reward_v1"):
        table("1. Action diagnostics", "n_transitions nov_mae nov_target_mean policy_entropy top_action_probability")
    else:
        table("1. Prediction heads and policy", """
            n_transitions conf_verification_acc conf_baseline conf_up_rate conf_actual_up_rate
            perplexity conf_mse conf_context_mse conf_correct conf_wrong
            nov_mae nov_target_mean nov_mse nov_context_mse nov_correct nov_wrong
            step_reward_mae nonterminal_reward_mae reward_mae reward_corr correlation_epochs
            rew_correct rew_wrong value_mae rate_model_mae rate_baseline_mae value_baseline_samples
            value_wins value_explained_var policy_entropy top_action_probability""")
        print("\nPerplexity here is confidence MAE. Reward MAE and correlation without a step prefix describe submits. Value wins count epochs beating the trailing rate baseline.")
        table("2. Intrinsic feedback", "net_per_action rate_64 rate_256 rate_trend predicted_trend mean_intrinsic_reward novelty_skill_shadow growth_bonus_estimate direction_reward_estimate positive_epochs intrinsic_blend wm_growth_rate")
        print("\nGrowth and direction components are estimates from rounded per-epoch growth and intrinsic means, using the current TextProd formula. Novelty skill is an unblended diagnostic against the context baseline.")
        print("\n| Epochs | Growth | Actions | Estimated direction reward / action |\n|---|---|---:|---:|")
        for window in (rows[-20:-10],rows[-10:]):
            for growing in (False,True):
                group = [r for r in window if (r["head_alignment"]["wm_growth_rate"]>.5)==growing]
                stats = summary(group) if group else {}
                tag = "> 0.5" if growing else "≤ 0.5"
                print(f"| E{window[0]['epoch']}–{window[-1]['epoch']} | {tag} | {stats.get('n_transitions',0)} | {show(stats.get('direction_reward_estimate'))} |")
        print("\nReview confidence above both 70% and baseline, reward correlation above 0.30, sustained matched value improvement, positive intrinsic reward and growth above 0.5. No automatic blend change.")
    table("3. Composite scores", "accuracy")
    print("\nTextProd is the only domain. Chance, PI and multiple-choice escalation are inapplicable. MSI and CLS require separate runs.")
    previous = next((r for r in history if r["epoch"] == rows[0]["epoch"] - 1), None)
    counts = controls(rows, previous)
    enabled = next(ast.literal_eval(node.value) for node in ast.parse((ROOT/'scripts/train_incremental.py').read_text()).body
                   if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)=='ENABLED_CONTROLS')
    for token in sorted(enabled):
        counts.setdefault(token.strip("«»"),0)
    print(f"\n## 4. Controls · E{rows[0]['epoch']}–{e}\n\n| Control | Count | Share | Group |\n|---|---:|---:|---|")
    for name,n in counts.most_common():
        group = ("Query" if name.startswith("query") or name in ("decompose","rephrase") else
                 "Buffer" if name.startswith(("read","write")) or name in ("appendText","clearText","rewind") else
                 "Workflow" if name.startswith(("absorb","generate")) or name in ("submit","optionState") else "Activation")
        print(f"| {name} | {n} | {n/counts.total():.3%} | {group} |")
    print("\nBelow 0.1% of actions including currently configured controls with no observations. Availability may vary within this window.")
    print(", ".join(k for k,v in counts.items() if v < counts.total()/1000) or "None")
    recent = controls(rows[-10:], rows[-11])
    if recent["submit"]:
        queries = sum(n for k,n in recent.items() if k.startswith("query") or k in ("decompose","rephrase"))
        print(f"\nLatest ten epochs per explicit submit · optionState {recent['optionState']/recent['submit']:.3f}, queries {queries/recent['submit']:.3f}, actions {recent.total()/recent['submit']:.3f}. Forced outcomes are separate.")
    log = ROOT/"logs/auto_train.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    chunk = re.split(rf"(?m)^ +ep +{e}:",text)
    segment = re.split(r"(?m)^ +ep +\d+:",chunk[-1])[0] if len(chunk)>1 else ""
    combos = re.findall(r"(?m)^ +(\d+) +(.*«submit»)$",segment.partition("Top 10 control combos:")[2])[:5]
    print("\nTop logged sequences, including bare submits. Log matches by epoch only. Verify lineage after a reset.\n")
    if not combos:
        print("Unavailable")
    for n,seq in combos:
        print(f"- {seq} × {n} ({int(n)/b['attempts']:.2%} of outcomes)")
    table("5. TextProd", "attempts n_correct n_wrong n_first_correct exact_matches accuracy")
    print(f"\nFinal running average {last['running_avgs']['TextProd']:.2%}, logged episode counter {last['episode_counts']['TextProd']}.")
    table("6. Behavior", "steps_per_round buffer_hit_rate control_diversity unique_outputs empty_submits forced_submits output_chars extra_chars collapse_streak")
    table("7. World model", "wm_nodes wm_edges wm_growth_rate epoch_time_s")
    table("8. Decision metrics", "accuracy conf_verification_acc conf_baseline nov_mae step_reward_mae reward_corr rate_model_mae rate_baseline_mae net_per_action steps_per_round wm_growth_rate")
    print("\n### Paired sandbox exposure\n\nEach comparison uses the same prompts before and after exposure. Online sessions draw a fresh random sample and update a model copy. Earlier frozen observations are labeled separately.\n")
    path = ROOT/"logs/sandbox_comparisons.jsonl"
    panels = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            p = json.loads(line)
        except json.JSONDecodeError:
            continue
        if history[0]["timestamp"] <= p["timestamp"] and p["epoch"] <= e:
            panels[p["epoch"],p["greedy"]] = p
    frozen = [ep for (ep,_),row in panels.items() if row.get("protocol") != transfer_kpi.PROTOCOL]
    first_online = (max(frozen, default=0)//transfer_kpi.INTERVAL+1)*transfer_kpi.INTERVAL
    due = set(range(first_online,e+1,transfer_kpi.INTERVAL))
    for epoch in sorted(due | {key[0] for key in panels}):
        online = panels.get((epoch,False),{})
        if online.get("protocol") == "reward_head_online_v1":
            fields = ("n","pre","post","delta_pp","pre_exact","post_exact","gained","lost",
                      "retention","actions","updates","timed_out","absorption_count","generated_per_action",
                      "net_reward_mae","value_mae","value_rate_samples","conf_mae","nov_mae")
            print(f"- E{epoch} online learning · panel {online['panel_id'][:12]} · "+
                  ", ".join(k+" "+show(online.get(k)) for k in fields))
            check = online.get("precision")
            if check:
                pre, post = check["before"], check["after"]
                print(f"  - Matched alternatives n={pre['eligible']}, adjusted change {show(check['adjusted_delta_pp'])} pp. " +
                      ", ".join(f"{k} {show(pre[k])} → {show(post[k])}" for k in
                                ("matched","swapped","prefix","mean_chars","distinct_digits")))
            continue
        if (epoch,True) not in panels and not online:
            print(f"- E{epoch} online session pending or unavailable")
            continue
        common = []
        for mode in (True,False):
            p = panels.get((epoch,mode))
            name = "greedy" if mode else "sampled"
            if not p:
                print(f"- E{epoch} {name} unavailable")
                continue
            common.append(set(p["ids"]))
            keys = "n pre post delta_pp gained lost retention newly_available newly_used buffer_before buffer_after mean_intrinsic_reward conf_mae nov_mae"
            print(f"- E{epoch} {name} · "+", ".join(k+" "+show(p.get(k)) for k in keys.split()))
            if p.get("panel_id"):
                print(f"  - Panel {p['panel_id'][:12]}, actions {p.get('actions')}, external reward MAE {show(p.get('external_reward_mae'))}, net reward MAE {show(p.get('net_reward_mae'))}")
        if len(common)==2:
            print(f"- E{epoch} panel overlap {len(common[0]&common[1])} IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=int, help="Last completed epoch, divisible by ten")
    args = parser.parse_args()
    report(json.loads((ROOT/"checkpoints/training_history.json").read_text()), args.end)
