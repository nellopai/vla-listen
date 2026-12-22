"""Step 5B measured: rollouts of the LLM-selected sentences (Qwen3.5-4B, prompt v3, 40 candidates) with the official
checkpoint, and the combined system "LLM first, encoder policy as fallback".

- LLM: a task the LLM refused ("none") scores 0 (the robot asks to rephrase); accepted tasks were rolled out with
  the sentence the LLM returned (a wrong pick is rolled out as such). Success over all 10 tasks.
- LLM -> codeaug fallback: refused tasks get the codeaug policy with the raw sentence (mean over 3 seeds, same set),
  accepted tasks keep the LLM rollout. Computed, not a separate rollout: the two parts use separate episodes.
- Compared with the estimate from the selection (results/llm/Qwen3.5-4B-4bit_all_text_test.txt), the measured
  lookup and codeaug. CIs: bootstrap over episodes (and seeds for codeaug), 10,000 resamples.
Fetches eval_info.json from the remote machine (outputs/eval/), copies used runs to results/runs/.
Run (repo root, env with numpy): python scripts/analysis/collect_llm_rollouts.py
"""

import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

RUNS, EVAL = Path("results/runs"), Path("outputs/eval")
REMOTE = "sysgen@192.168.188.155:vla-listen-run/repo/outputs/eval/"
SETS = {"para1": 50, "para2": 50, "para3": 50, "de": 50, "it": 50, "fr1": 25, "fr2": 25, "fr3": 25,
        "zh1": 25, "zh2": 25, "zh3": 25, "lp_act": 25, "lp_comp1": 25, "lp_comp2": 25, "lp_obj": 25}
GROUPS = {"English paraphrases": ["para1", "para2", "para3"], "LIBERO-Para": ["lp_act", "lp_comp1", "lp_comp2", "lp_obj"],
          "German": ["de"], "Italian": ["it"], "French": ["fr1", "fr2", "fr3"], "Chinese": ["zh1", "zh2", "zh3"]}
SEEDS = (1000, 2000, 3000)
TASKS = json.load(open("data/instructions/llm_sets/tasks.json"))
rng = np.random.default_rng(0)


def per_task(name):
    """{task_id: array of 0/1 per episode}"""
    src = RUNS / f"{name}.json"
    if not src.exists():
        shutil.copy(EVAL / name / "eval_info.json", src)
    d = json.loads(src.read_text())
    return {int(t["task_id"]): np.array(t["metrics"]["successes"], float) for t in d["per_task"]}


def llm_name(s):
    t = TASKS[s]
    return f"llm_goal_{s}_n{SETS[s]}" + ("" if len(t) == 10 else "_t" + "".join(map(str, t)))


def parts(s):
    """per task: ('llm', episodes) or ('none', None); codeaug per task: seeds x episodes; lookup per task"""
    llm = per_task(llm_name(s))
    code = [per_task(f"codeaug_s{seed}_goal_{s}_n{SETS[s]}") for seed in SEEDS]
    look = per_task(f"official_goal_lookup_{s}_n{SETS[s]}") if (RUNS / f"official_goal_lookup_{s}_n{SETS[s]}.json").exists() \
        or (EVAL / f"official_goal_lookup_{s}_n{SETS[s]}").exists() else None
    return llm, code, look


def boot(sample_fn, n=10_000):
    v = np.array([sample_fn() for _ in range(n)])
    return np.percentile(v, [2.5, 97.5])


def system_scores(group):
    """returns point estimates and resampling functions for llm, fallback, codeaug, lookup on a group of sets"""
    data = [(s, *parts(s)) for s in GROUPS[group]]

    def score(kind, resample):
        vals = []
        for s, llm, code, look in data:
            seeds = rng.integers(0, 3, 3) if resample else np.arange(3)
            for t in range(10):
                pick = lambda e: rng.choice(e, len(e)) if resample else e  # noqa: E731
                code_t = np.mean([pick(code[i][t]).mean() for i in seeds])
                if kind == "llm":
                    vals.append(pick(llm[t]).mean() if t in llm else 0.0)
                elif kind == "fallback":
                    vals.append(pick(llm[t]).mean() if t in llm else code_t)
                elif kind == "codeaug":
                    vals.append(code_t)
                elif kind == "lookup":
                    if look is None:
                        return np.nan
                    vals.append(pick(look[t]).mean())
        return 100 * np.mean(vals)

    return {k: (score(k, False), boot(lambda k=k: score(k, True), 2000)) for k in ("llm", "fallback", "codeaug", "lookup")}


def main():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=eval_info.json", "--exclude=*", REMOTE, f"{EVAL}/"],
                   check=False)
    est = {}
    for line in open("results/llm/Qwen3.5-4B-4bit_all_text_test.txt"):
        p = line.split()
        if p and p[0] in SETS and p[-1].endswith("%"):
            est[p[0]] = float(p[-1][:-1])
    est_lp = next(float(l.split()[-1][:-1]) for l in open("results/llm/Qwen3.5-4B-4bit_all_text_test.txt")
                  if l.startswith("libero_para_test"))
    print("measured vs estimated (LLM + official checkpoint; refused tasks = 0)")
    print(f"{'set':10s} {'accepted':>8s} {'measured':>9s} {'estimate':>9s}")
    for s in SETS:
        llm = per_task(llm_name(s))
        m = 100 * sum(llm[t].mean() for t in llm) / 10
        print(f"{s:10s} {len(llm):8d} {m:9.1f} {est.get(s, est_lp if s.startswith('lp_') else np.nan):9.1f}")
    rows = []
    print(f"\n{'group':20s} {'LLM':>20s} {'LLM -> codeaug':>20s} {'codeaug':>20s} {'lookup':>20s}")
    for g in GROUPS:
        r = system_scores(g)
        cells = [f"{v:5.1f} [{lo:4.1f},{hi:5.1f}]" if not np.isnan(v) else "-" for v, (lo, hi) in r.values()]
        print(f"{g:20s} " + " ".join(f"{c:>20s}" for c in cells))
        rows += [{"group": g, "system": k, "success": round(v, 1), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1)}
                 for k, (v, (lo, hi)) in r.items()]
    with open("results/step5b_rollouts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
