"""Step 9: other suites, noisy input, goal tracking; plus the two step-7 cells filled on 2026-12-23 (lookup front-end
and translation-trained models on French/Chinese).

Usage: python scripts/analysis/collect_step9.py [--no-fetch]      (from the repo root)

Run names in files: official = original model, aug = paraphrase-trained, codeaug = encoder model (LaBSE code input),
multi = translation-trained (German/Italian), lookup = lookup front-end + original model.
The tests were not fixed before the results (notes/09 fixed only the runs and the author's predictions), so they are
reported as post hoc: hierarchical paired bootstrap over seeds and episodes (same starts), Holm within each family.
  suites: encoder - paraphrase-trained on Spatial (de+fr+zh pooled); on Object (de+fr+zh pooled)
  noise:  encoder - paraphrase-trained, encoder - original, paraphrase-trained - original, on noise1-3 pooled
Tracking: share of failed episodes (encoder model, seed 1000, eight foreign Goal sets) in which another task's goal
was reached (first hit after step 2), and the most frequent (named task -> reached task) pairs.
Writes results/step9_runs.csv, results/step9.csv, results/step9_track.csv.
"""

import argparse
import collections
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from collect_step4 import bootstrap, holm  # noqa: E402

RUNS, EVAL, TRACK = Path("results/runs"), Path("outputs/eval"), Path("results/runs/track")
REMOTE = "sysgen@192.168.188.155:vla-listen-run/repo/outputs/"
SEEDS = ("s1000", "s2000", "s3000")
LANGS = ("de", "fr", "zh")
NOISE = ("noise1", "noise2", "noise3")
FOREIGN_GOAL = ("de", "it", "fr1", "fr2", "fr3", "zh1", "zh2", "zh3")
ARMS = {"official": ("official",), "aug": tuple(f"aug_{s}" for s in SEEDS),
        "codeaug": tuple(f"codeaug_{s}" for s in SEEDS), "multi": tuple(f"multi_{s}" for s in SEEDS)}
PLAIN = {"official": "original model", "aug": "paraphrase-trained", "codeaug": "encoder model",
         "multi": "translation-trained", "lookup": "lookup front-end"}


def tag(run, suite, cond):
    return f"{run}_{suite}_{cond}_n25"


def all_tags():
    t = [tag("official", s, "empty") for s in ("spatial", "object")]
    for arm, runs in ARMS.items():
        if arm == "multi":
            t += [tag(r, "goal", c) for r in runs for c in ("fr1", "fr2", "fr3", "zh1", "zh2", "zh3")]
            continue
        for r in runs:
            t += [tag(r, "spatial", "original")] + [tag(r, s, l) for s in ("spatial", "object") for l in LANGS]
            t += [tag(r, "goal", n) for n in NOISE]
    t += [tag("official_goal_lookup", "", c).replace("__", "_") for c in ("fr1", "fr2", "fr3", "zh1", "zh2", "zh3")]
    t += [tag("codeaug_s1000_track", "goal", c) for c in FOREIGN_GOAL]
    # step 8 (copied here, reported descriptively in RESULTS.md): encoder variants on Goal, LIBERO-Object no-harm check
    n = {"original": 50, "para1": 50, "para2": 50, "para3": 50, "de": 50, "it": 50}
    n |= {c: 25 for c in ("fr1", "fr2", "fr3", "zh1", "zh2", "zh3")}
    t += [f"{a}_{s}_goal_{c}_n{k}" for a in ("codehyb", "codee5") for s in SEEDS for c, k in n.items()]
    t += ["object_original_n50"] + [f"{a}_{s}_object_original_n50" for a in ("aug", "codeaug") for s in SEEDS]
    return t


def fetch():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=eval_info.json", "--exclude=*", REMOTE + "eval/",
                    f"{EVAL}/"], check=True)
    TRACK.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", REMOTE + "logs/codeaug_s1000_track_goal_*.named.jsonl", f"{TRACK}/"], check=True)
    for t in all_tags():
        if (EVAL / t / "eval_info.json").exists():
            shutil.copy(EVAL / t / "eval_info.json", RUNS / f"{t}.json")


def load(t):
    d = json.loads((RUNS / f"{t}.json").read_text())
    per = sorted(d["per_task"], key=lambda x: int(x["task_id"]))
    return np.array([x["metrics"]["successes"] for x in per], dtype=float)  # tasks x episodes


def pc(t):
    return 100 * load(t).mean() if (RUNS / f"{t}.json").exists() else None


def flat(runs, suite, conds):
    """seeds x all episodes of the pooled sets (same episode order for every run)"""
    return np.stack([np.concatenate([load(tag(r, suite, c)).ravel() for c in conds]) for r in runs])


def track():
    fails, other, pairs, succ_other = 0, 0, collections.Counter(), 0
    for c in FOREIGN_GOAL:
        t = tag("codeaug_s1000_track", "goal", c)
        hits = collections.defaultdict(set)
        for line in open(TRACK / f"{t}.named.jsonl"):
            r = json.loads(line)
            if r["step"] > 2:  # a goal already true at the start is not "doing" that task
                hits[(r["task_id"], r["episode"])].add(r["named_task_id"])
        for task, row in enumerate(load(t)):
            for ep, ok in enumerate(row):
                h = hits.get((task, ep), set())
                if ok:
                    succ_other += bool(h)
                    continue
                fails += 1
                other += bool(h)
                pairs.update((task, j) for j in h)
    return fails, other, succ_other, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    if not ap.parse_args().no_fetch:
        fetch()

    rows = []
    for t in all_tags():
        if "track" not in t and "_n25" in t:
            v = pc(t)
            rows.append({"run": t, "pc_success": "" if v is None else round(v, 1)})
    with open("results/step9_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "pc_success"])
        w.writeheader()
        w.writerows(rows)

    def mean(arm, suite, conds):
        v = [pc(tag(r, suite, c)) for r in ARMS[arm] for c in conds]
        return None if None in v else sum(v) / len(v)

    print("Other suites (mean over seeds; empty instruction: original model)")
    print(f"  empty: spatial {pc(tag('official', 'spatial', 'empty')):.1f}, object {pc(tag('official', 'object', 'empty')):.1f}")
    for suite in ("spatial", "object"):
        for arm in ("official", "aug", "codeaug"):
            cells = [mean(arm, suite, (c,)) for c in (("original",) if suite == "spatial" else ()) + LANGS]
            print(f"  {suite:8s} {PLAIN[arm]:20s}", " ".join(f"{x:5.1f}" for x in cells if x is not None))
    print("Noise on Goal: noise1 typos, noise2 speech style, noise3 both")
    for arm in ("official", "aug", "codeaug"):
        print(f"  {PLAIN[arm]:20s}", " ".join(f"{mean(arm, 'goal', (n,)):5.1f}" for n in NOISE))
    print("French / Chinese, filled cells")
    lk = [pc(f"official_goal_lookup_{c}_n25") for c in ("fr1", "fr2", "fr3", "zh1", "zh2", "zh3")]
    print(f"  lookup front-end      fr {np.mean(lk[:3]):5.1f}  zh {np.mean(lk[3:]):5.1f}")
    print(f"  translation-trained   fr {mean('multi', 'goal', ('fr1', 'fr2', 'fr3')):5.1f}  "
          f"zh {mean('multi', 'goal', ('zh1', 'zh2', 'zh3')):5.1f}")

    tests = []
    for fam, comps in (("suites", [("codeaug", "aug", s, LANGS) for s in ("spatial", "object")]),
                       ("noise", [(a, b, "goal", NOISE) for a, b in
                                  (("codeaug", "aug"), ("codeaug", "official"), ("aug", "official"))])):
        fr = []
        for a, b, suite, conds in comps:
            d, lo, hi, p = bootstrap(flat(ARMS[a], suite, conds), flat(ARMS[b], suite, conds))
            fr.append({"family": fam, "comparison": f"{PLAIN[a]} - {PLAIN[b]}", "suite": suite,
                       "sets": "+".join(conds), "diff": round(100 * d, 1), "ci_lo": round(100 * lo, 1),
                       "ci_hi": round(100 * hi, 1), "p": p})
        holm(fr)
        tests += fr
    print("Tests (post hoc; hierarchical paired bootstrap, Holm within family)")
    for r in tests:
        print(f"  {r['family']:6s} {r['comparison']:42s} {r['suite']:8s} {r['diff']:+6.1f} "
              f"[{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]  p_holm {r['p_holm']:.4f}")
    with open("results/step9.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        w.writerows(tests)

    fails, other, succ_other, pairs = track()
    print(f"Tracking: {other}/{fails} failed episodes ({100 * other / fails:.1f}%) reached another task's goal; "
          f"successful episodes that also did: {succ_other}")
    top = pairs.most_common(5)
    print("  most frequent (named -> reached):", ", ".join(f"{a}->{b}: {n}" for (a, b), n in top),
          f"(top 3 = {sum(n for _, n in top[:3])} of {sum(pairs.values())})")
    with open("results/step9_track.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["named_task", "reached_task", "episodes"])
        w.writerows([a, b, n] for (a, b), n in pairs.most_common())


if __name__ == "__main__":
    main()
