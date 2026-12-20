"""Step 2: success per instruction condition on LIBERO-Goal, paired with the baseline.

Usage: python scripts/analysis/collect_instructions.py      (after outputs/fetch_remote.sh, from the repo root)

- Copies outputs/eval/goal_<cond>_n50/eval_info.json to results/runs/goal_<cond>_n50.json (and the wrong-task
  named-goal log), so results/runs/ holds every per-episode result.
- Prints a per-condition table (success, 95% CI, difference to the baseline, exact McNemar test, Holm) and a
  condition x task table. Writes results/instructions.csv.
- Wrong task: how often the goal of the task that was *named* was reached (named-goal log).

Pairing: every condition uses the same seed, batch size and fixed initial states as the baseline, so episode j of
task i starts from the same scene in every run (checked: the named-goal log has initial states 0-49, each once).

Holm family (fixed before the results of the conditions it contains): each condition vs the baseline, for
empty, wrongtask, it, de, para1, para2, para3. "original" is a sanity check of the instruction swap, not a test:
it must reproduce the baseline episode for episode.
"""

import csv
import json
import shutil
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

RUNS, EVAL, LOGS = Path("results/runs"), Path("outputs/eval"), Path("outputs/logs/remote")
CONDITIONS = ["original", "empty", "wrongtask", "para1", "para2", "para3", "de", "it"]
FAMILY = ["empty", "wrongtask", "para1", "para2", "para3", "de", "it"]


# mcnemar and holm: same tests as the first study (pusht-vla, scripts/stats.py)
def mcnemar(a, b):
    """Exact McNemar test for two runs on the same starts; Wald-style interval for the paired difference."""
    a_only, b_only = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n, k = a_only + b_only, min(a_only, b_only)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    d = (a_only - b_only) / len(a)
    se = np.sqrt(max(a_only + b_only - (a_only - b_only) ** 2 / len(a), 0)) / len(a)
    return d, d - 1.96 * se, d + 1.96 * se, p, f"{a_only} vs {b_only} discordant"


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def load(name):
    """Per-task success arrays (task id -> array of 50) for results/runs/<name>.json, or None."""
    path = RUNS / f"{name}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return {int(t["task_id"]): np.array(t["metrics"]["successes"], dtype=float) for t in d["per_task"]}


def fetch():
    for cond in CONDITIONS:
        src = EVAL / f"goal_{cond}_n50/eval_info.json"
        if src.exists():
            shutil.copy(src, RUNS / f"goal_{cond}_n50.json")
    named = LOGS / "goal_wrongtask_n50.named.jsonl"
    if named.exists() and (RUNS / "goal_wrongtask_n50.json").exists():  # copy only once the run is complete
        shutil.copy(named, RUNS / named.name)


def main():
    fetch()
    base = load("baseline_goal_n50")
    tasks = sorted(base)
    flat = lambda r: np.concatenate([r[t] for t in tasks])  # noqa: E731
    b = flat(base)

    rows = []
    for cond in CONDITIONS:
        run = load(f"goal_{cond}_n50")
        if run is None:
            print(f"missing: {cond}")
            continue
        a = flat(run)
        d, lo, hi, p, note = mcnemar(a, b)
        k, n = int(a.sum()), len(a)
        rows.append({"condition": cond, "success_pct": round(100 * a.mean(), 1), "n_success": k, "n": n,
                     "ci95": "[{:.1f}, {:.1f}]".format(*wilson(k, n)), "diff_pct": round(100 * d, 1),
                     "diff_ci95": f"[{100 * lo:+.1f}, {100 * hi:+.1f}]", "p": p, "discordant": note,
                     "same_episodes_as_baseline": int((a == b).sum()),
                     **{f"task{t}": round(100 * run[t].mean()) for t in tasks}})
    fam = [r for r in rows if r["condition"] in FAMILY]
    holm(fam)
    for r in rows:
        r.setdefault("p_holm", float("nan"))

    print(f"baseline: {100 * b.mean():.1f}% ({int(b.sum())}/{len(b)})\n")
    print(f"{'condition':10s} {'success':>8s} {'95% CI':>14s} {'vs base':>8s} {'diff 95% CI':>16s} "
          f"{'p':>8s} {'Holm':>8s}  same eps")
    for r in rows:
        print(f"{r['condition']:10s} {r['success_pct']:7.1f}% {r['ci95']:>14s} {r['diff_pct']:+7.1f} "
              f"{r['diff_ci95']:>16s} {r['p']:8.2g} {r['p_holm']:8.2g}  {r['same_episodes_as_baseline']}/500")

    print("\nper task (% success):")
    print(f"{'condition':10s} " + " ".join(f"{t:>4d}" for t in tasks))
    print(f"{'baseline':10s} " + " ".join(f"{round(100 * base[t].mean()):4d}" for t in tasks))
    for r in rows:
        print(f"{r['condition']:10s} " + " ".join(f"{r[f'task{t}']:4d}" for t in tasks))

    with open("results/instructions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({**r, "p": f"{r['p']:.3g}", "p_holm": f"{r['p_holm']:.3g}"} for r in rows)

    named = RUNS / "goal_wrongtask_n50.named.jsonl"
    if not named.exists():
        named = LOGS / "goal_wrongtask_n50.named.jsonl"  # partial, while the run is going
    if named.exists():
        hits = [json.loads(line) for line in named.read_text().splitlines()]
        per = defaultdict(list)
        for h in hits:
            per[(h["task_id"], h["named_task_id"])].append(h["step"])
        print(f"\nwrong task: named goal reached ({named.parent.name}/{named.name}, {len(hits)} hits)")
        print("task <- named   reached   first step (min / median)")
        for (t, nt), steps in sorted(per.items()):
            print(f"{t:4d} <- {nt:2d}    {len(steps):3d}/50     {min(steps):3d} / {int(np.median(steps)):3d}")


if __name__ == "__main__":
    main()
