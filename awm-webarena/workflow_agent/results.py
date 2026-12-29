"""Saved results: loading, summary table, and comparison of AWM with the baseline."""
import json
import math
from pathlib import Path

RESULTS = Path("results")


def load_runs(folder):
    path = folder / "tasks.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report():
    print(f"\n{'run':<24}{'tasks':>6}{'success':>9}{'steps':>7}{'sec/task':>10}{'judge right':>13}")
    for folder in sorted(p.parent for p in RESULTS.glob("*/tasks.jsonl")):
        runs = load_runs(folder)
        if not runs:
            continue
        n = len(runs)
        judged = [r["judged"] == (r["reward"] > 0) for r in runs if r["judged"] is not None]
        right = f"{100 * sum(judged) / len(judged):.0f}%" if judged else "-"
        print(
            f"{folder.name:<24}{n:>6}{100 * sum(r['reward'] for r in runs) / n:>8.1f}%"
            f"{sum(len(r['steps']) for r in runs) / n:>7.1f}{sum(r['seconds'] for r in runs) / n:>10.1f}{right:>13}"
        )
    save_comparisons()


def compare(base_runs, awm_runs):
    """Gain of AWM over the baseline, on the tasks that both runs finished."""
    base, awm = ({r["task_id"]: r for r in runs} for runs in (base_runs, awm_runs))
    ids = [i for i in awm if i in base]
    if not ids:
        return None
    n = len(ids)
    won = [i for i in ids if awm[i]["reward"] > 0 and not base[i]["reward"] > 0]
    lost = [i for i in ids if base[i]["reward"] > 0 and not awm[i]["reward"] > 0]
    both = [i for i in ids if awm[i]["reward"] > 0 and base[i]["reward"] > 0]
    before = 100 * sum(base[i]["reward"] for i in ids) / n
    after = 100 * sum(awm[i]["reward"] for i in ids) / n
    # Exact McNemar test: could this many wins and losses be a coin flip?
    different = len(won) + len(lost)
    tail = sum(math.comb(different, k) for k in range(min(len(won), len(lost)) + 1))

    def gain_after(k):
        return round(100 * sum(awm[i]["reward"] - base[i]["reward"] for i in ids[:k]) / k, 1)

    return {
        "tasks_compared": n,
        "tasks_in_only_one_run": len(base.keys() ^ awm.keys()),
        "success_baseline": round(before, 1),
        "success_awm": round(after, 1),
        "gain_points": round(after - before, 1),
        "gain_relative_percent": round(100 * (after - before) / before, 1) if before else None,
        "p_value": round(min(1, 2 * tail / 2**different), 4),
        "tasks_won": won,
        "tasks_lost": lost,
        "steps_when_both_succeed": {
            name: round(sum(len(r[i]["steps"]) for i in both) / len(both), 2) if both else None
            for name, r in (("baseline", base), ("awm", awm))
        },
        "gain_after_n_tasks": {k: gain_after(k) for k in [*range(10, n, 10), n]},
    }


def save_comparisons():
    """Compare every AWM run with each baseline made with the same settings."""
    configs = {f.parent: json.loads(f.read_text()) for f in sorted(RESULTS.glob("*/config.json"))}
    same = ("model", "website", "max_steps", "think")
    results = {}
    for base, b in configs.items():
        for awm, a in configs.items():
            if b["memory"] == "none" != a["memory"] and all(a[k] == b[k] for k in same):
                if result := compare(load_runs(base), load_runs(awm)):
                    results[f"{awm.name} vs {base.name}"] = result
    for name, r in results.items():
        print(
            f"\n{name} ({r['tasks_compared']} common tasks): {r['success_baseline']}% -> {r['success_awm']}%, "
            f"gain {r['gain_points']:+} points, {len(r['tasks_won'])} won, {len(r['tasks_lost'])} lost, p = {r['p_value']}"
        )
        if r["tasks_in_only_one_run"]:
            print(f"  Warning: {r['tasks_in_only_one_run']} tasks are in only one of the two runs and were left out.")
    if results:
        (RESULTS / "comparison.json").write_text(json.dumps(results, indent=2))
        print(f"\nSaved in {RESULTS / 'comparison.json'}")
