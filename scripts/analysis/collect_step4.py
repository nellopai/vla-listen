"""Step 4: fine-tuning on paraphrases (aug) vs the same training without them (ctrl), 3 seeds each.

Usage: python scripts/analysis/collect_step4.py      (after outputs/fetch_remote.sh, from the repo root)

- Copies outputs/eval/<arm>_s<seed>_goal_<cond>_n50/eval_info.json to results/runs/, so results/runs/ holds every
  per-episode result. Writes results/step4.csv (tests) and results/step4_runs.csv (success per run and set).
- Tests, fixed in notes/04-paraphrase-training.md before the results:
  - primary: aug vs ctrl on para1-3 pooled (1500 paired episodes per run);
  - secondary: aug vs ctrl on de, it and original; Holm over these four;
  - descriptive (no correction): ctrl vs the official checkpoint on original, and both arms vs the official
    checkpoint on para1-3 pooled.
  Hierarchical paired bootstrap as in pusht-vla (scripts/stats.py): each replicate resamples the training seeds
  of each arm and one shared set of episodes (keeps the pairing: episode j of task i starts from the same scene in
  every run).
- Exploratory, added after the results (not a test): per test sentence, how close it is to the training sentences
  of its task (original + 8 paraphrases, word-set Jaccard as in check_train_paraphrases.py), and how many of its
  words never occur in them; set against the success of the two arms.
"""

import csv
import json
import re
import shutil
from pathlib import Path

import numpy as np

RUNS, EVAL = Path("results/runs"), Path("outputs/eval")
SEEDS = (1000, 2000, 3000)
CONDITIONS = ["original", "para1", "para2", "para3", "de", "it"]
PARA = ["para1", "para2", "para3"]
N_BOOT = 10_000
rng = np.random.default_rng(0)
FILLER = {"please", "can", "could", "you", "the", "a", "i", "it", "is"}  # as check_train_paraphrases.py


def load(name):
    """Flat success array (10 tasks x 50 episodes, task order) for results/runs/<name>.json, or None."""
    path = RUNS / f"{name}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    per = sorted(d["per_task"], key=lambda t: int(t["task_id"]))
    return np.concatenate([np.array(t["metrics"]["successes"], dtype=float) for t in per])


def arm(name, conds):
    """Matrix seeds x episodes; several conditions are concatenated (same order in every run, so still paired)."""
    return np.stack([np.concatenate([load(f"{name}_s{s}_goal_{c}_n50") for c in conds]) for s in SEEDS])


def official(conds):
    return np.concatenate([load(f"goal_{c}_n50") for c in conds])[None, :]


def bootstrap(a, b):
    """Hierarchical paired bootstrap of mean(a) - mean(b); a, b: seeds x episodes on the same starts."""
    n_ep = a.shape[1]
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ep = rng.integers(0, n_ep, n_ep)
        sa = a[rng.integers(0, len(a), len(a))][:, ep]
        sb = b[rng.integers(0, len(b), len(b))][:, ep]
        diffs[i] = sa.mean() - sb.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return a.mean() - b.mean(), lo, hi, max(p, 1 / N_BOOT)


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running


def words(s):
    return set(re.findall(r"[a-z']+", s.lower())) - FILLER


def jaccard(a, b):
    return len(a & b) / len(a | b)


def spearman(x, y):
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))  # ties: arbitrary order, fine for a sketch
    return np.corrcoef(rx, ry)[0, 1]


def fetch():
    for name in ("aug", "ctrl"):
        for s in SEEDS:
            for c in CONDITIONS:
                src = EVAL / f"{name}_s{s}_goal_{c}_n50/eval_info.json"
                if src.exists():
                    shutil.copy(src, RUNS / f"{name}_s{s}_goal_{c}_n50.json")


def main():
    fetch()

    # success per run and set
    table = []
    for name in ("official", "ctrl", "aug"):
        for s in (None,) if name == "official" else SEEDS:
            prefix = "" if s is None else f"{name}_s{s}_"
            row = {"run": name if s is None else f"{name}_s{s}"}
            for c in CONDITIONS:
                row[c] = round(100 * load(f"{prefix}goal_{c}_n50").mean(), 1)
            row["para_mean"] = round(np.mean([row[c] for c in PARA]), 1)
            table.append(row)
    print(f"{'run':12s} " + " ".join(f"{c:>8s}" for c in CONDITIONS + ['para_mean']))
    for r in table:
        print(f"{r['run']:12s} " + " ".join(f"{r[c]:8.1f}" for c in CONDITIONS + ["para_mean"]))
    with open("results/step4_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # tests
    tests = [("primary", "aug - ctrl", "para1-3", arm("aug", PARA), arm("ctrl", PARA))]
    for c in ("de", "it", "original"):
        tests.append(("secondary", "aug - ctrl", c, arm("aug", [c]), arm("ctrl", [c])))
    tests += [("descriptive", "ctrl - official", "original", arm("ctrl", ["original"]), official(["original"])),
              ("descriptive", "ctrl - official", "para1-3", arm("ctrl", PARA), official(PARA)),
              ("descriptive", "aug - official", "para1-3", arm("aug", PARA), official(PARA))]
    rows = []
    for kind, comp, cond, a, b in tests:
        d, lo, hi, p = bootstrap(a, b)
        rows.append({"kind": kind, "comparison": comp, "instructions": cond, "a_pct": round(100 * a.mean(), 1),
                     "b_pct": round(100 * b.mean(), 1), "diff_pct": round(100 * d, 1),
                     "ci95": f"[{100 * lo:+.1f}, {100 * hi:+.1f}]", "p": p})
    holm([r for r in rows if r["kind"] != "descriptive"])
    for r in rows:
        r.setdefault("p_holm", float("nan"))
    print(f"\n{'kind':12s} {'comparison':16s} {'set':9s} {'a':>6s} {'b':>6s} {'diff':>6s} {'95% CI':>16s} "
          f"{'p':>7s} {'Holm':>7s}")
    for r in rows:
        print(f"{r['kind']:12s} {r['comparison']:16s} {r['instructions']:9s} {r['a_pct']:6.1f} {r['b_pct']:6.1f} "
              f"{r['diff_pct']:+6.1f} {r['ci95']:>16s} {r['p']:7.2g} {r['p_holm']:7.2g}")
    print(f"(bootstrap p has a floor of 1/{N_BOOT})")
    with open("results/step4.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({**r, "p": f"{r['p']:.3g}", "p_holm": f"{r['p_holm']:.3g}"} for r in rows)

    # exploratory: closeness of each test sentence to the training sentences of its task
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    pools = json.loads(Path("data/instructions/train_paraphrases.json").read_text())
    aug_t = {c: arm("aug", [c]).reshape(3, 10, 50).mean(axis=(0, 2)) for c in PARA}
    ctrl_t = {c: arm("ctrl", [c]).reshape(3, 10, 50).mean(axis=(0, 2)) for c in PARA}
    sent = []
    for c in PARA:
        for tid, test in json.loads(Path(f"data/instructions/sets/{c}.json").read_text()).items():
            t = int(tid)
            orig, pool = goal[t], pools[goal[t]]
            tw = words(test)
            vocab = set().union(*(words(p) for p in [orig] + pool))
            sent.append({"set": c, "task": t, "sentence": test, "j_orig": jaccard(tw, words(orig)),
                         "j_train": max(jaccard(tw, words(p)) for p in [orig] + pool),
                         "new_words": sorted(tw - vocab), "ctrl": 100 * ctrl_t[c][t], "aug": 100 * aug_t[c][t]})
    print("\nexploratory (post hoc): test sentences by success of aug; j_orig / j_train = word overlap with the")
    print("original / with the closest training sentence (original or paraphrase); new = words in no training sentence")
    print(f"{'set':5s} {'task':>4s} {'j_orig':>6s} {'j_train':>7s} {'ctrl':>5s} {'aug':>5s}  sentence  [new words]")
    for r in sorted(sent, key=lambda r: r["aug"]):
        print(f"{r['set']:5s} {r['task']:4d} {r['j_orig']:6.2f} {r['j_train']:7.2f} {r['ctrl']:5.0f} {r['aug']:5.0f}"
              f"  {r['sentence']!r}  {r['new_words']}")
    x = lambda k: np.array([r[k] for r in sent], dtype=float)  # noqa: E731
    n_new = np.array([len(r["new_words"]) for r in sent], dtype=float)
    print(f"\nSpearman over the 30 sentences: aug ~ j_train {spearman(x('j_train'), x('aug')):+.2f}, "
          f"aug ~ new words {spearman(n_new, x('aug')):+.2f}, ctrl ~ j_orig {spearman(x('j_orig'), x('ctrl')):+.2f}")
    for k in range(int(n_new.max()) + 1):
        sel = n_new == k
        if sel.any():
            print(f"  {k} new words: {int(sel.sum()):2d} sentences, ctrl {x('ctrl')[sel].mean():5.1f}%, "
                  f"aug {x('aug')[sel].mean():5.1f}%")


if __name__ == "__main__":
    main()
