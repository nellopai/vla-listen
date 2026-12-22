"""Step 7: held-out languages (French, Chinese) and the English-encoder ablation (codeen).

Usage: python scripts/analysis/collect_step7.py [--no-fetch]      (from the repo root)

Analyses fixed in notes/07-new-languages.md before the results:
  - primary: codeaug - aug on French + Chinese pooled (hierarchical paired bootstrap over seeds and episodes);
  - secondary (Holm with the primary): codeaug - aug on French; on Chinese;
  - sentence level: per-sentence success of codeaug, and a bootstrap that also resamples sentences (per task the
    3 sets' sentences are drawn with replacement) for codeaug - aug per language;
  - ablation (when available): primary codeaug - codeen on de + it + fr + zh pooled; secondary codeen - aug and
    codeaug - codeen on English paraphrases (Holm within the ablation family).
Missing runs are skipped (a family is tested only when all its runs exist). Writes results/step7*.csv.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from collect_step4 import bootstrap, holm  # noqa: E402

RUNS, EVAL = Path("results/runs"), Path("outputs/eval")
REMOTE = "sysgen@192.168.188.155:vla-listen-run/repo/outputs/eval/"
SEEDS = (1000, 2000, 3000)
FR, ZH = ["fr1", "fr2", "fr3"], ["zh1", "zh2", "zh3"]
N = {c: 25 for c in FR + ZH} | {c: 50 for c in ("original", "para1", "para2", "para3", "de", "it")}
rng = np.random.default_rng(0)


def name(arm, seed, cond):
    if arm == "official":
        return f"official_goal_{cond}_n{N[cond]}" if cond in FR + ZH else f"goal_{cond}_n50"
    return f"{arm}_s{seed}_goal_{cond}_n{N[cond]}"


def fetch():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=eval_info.json", "--exclude=*", REMOTE, f"{EVAL}/"],
                   check=True)
    for arm in ("official", "aug", "codeaug", "codeen", "multi"):
        for s in (None,) if arm == "official" else SEEDS:
            for c in N:
                n = name(arm, s, c)
                src = EVAL / n / "eval_info.json"
                if src.exists():
                    shutil.copy(src, RUNS / f"{n}.json")


def have(arm, conds):
    seeds = (None,) if arm == "official" else SEEDS
    return all((RUNS / f"{name(arm, s, c)}.json").exists() for s in seeds for c in conds)


def load(n):
    d = json.loads((RUNS / f"{n}.json").read_text())
    per = sorted(d["per_task"], key=lambda t: int(t["task_id"]))
    return np.array([t["metrics"]["successes"] for t in per], dtype=float)  # tasks x episodes


def cube(arm, conds):
    """seeds x sets x tasks x episodes"""
    seeds = (None,) if arm == "official" else SEEDS
    return np.stack([np.stack([load(name(arm, s, c)) for c in conds]) for s in seeds])


def flat(arm, conds):
    """seeds x all episodes; sets may differ in episodes per task (50 for de/it, 25 for fr/zh)"""
    seeds = (None,) if arm == "official" else SEEDS
    return np.stack([np.concatenate([load(name(arm, s, c)).ravel() for c in conds]) for s in seeds])


def sentence_bootstrap(a, b, n_boot=10_000):
    """a, b: seeds x 3 sets x 10 tasks x episodes. Resample seeds (per arm), per task the sets (sentences), episodes."""
    _, ns, nt, ne = a.shape
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = a[rng.integers(0, len(a), len(a))]
        sb = b[rng.integers(0, len(b), len(b))]
        sets = rng.integers(0, ns, (ns, nt))          # per task, which set's sentence fills each of the 3 draws
        ep = rng.integers(0, ne, ne)
        ta = np.stack([sa[:, sets[:, t], t][:, :, ep] for t in range(nt)])
        tb = np.stack([sb[:, sets[:, t], t][:, :, ep] for t in range(nt)])
        diffs[i] = ta.mean() - tb.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return a.mean() - b.mean(), lo, hi


def test_rows(family, tests):
    rows = []
    for kind, comp, label, ea, eb in tests:
        d, lo, hi, p = bootstrap(ea, eb)
        rows.append({"family": family, "kind": kind, "comparison": comp, "instructions": label,
                     "a_pct": round(100 * ea.mean(), 1), "b_pct": round(100 * eb.mean(), 1),
                     "diff_pct": round(100 * d, 1), "ci95": f"[{100 * lo:+.1f}, {100 * hi:+.1f}]", "p": p})
    holm(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    if not args.no_fetch:
        fetch()

    print("success % per run (French, Chinese sets; 250 episodes each)")
    print(f"{'run':15s} " + " ".join(f"{c:>6s}" for c in FR + ZH) + f" {'fr':>6s} {'zh':>6s}")
    table = []
    for arm in ("official", "aug", "codeaug", "codeen", "multi"):
        for s in (None,) if arm == "official" else SEEDS:
            row = {"run": arm if s is None else f"{arm}_s{s}"}
            for c in FR + ZH:
                p = RUNS / f"{name(arm, s, c)}.json"
                row[c] = round(100 * load(name(arm, s, c)).mean(), 1) if p.exists() else None
            for lang, cs in (("fr", FR), ("zh", ZH)):
                v = [row[c] for c in cs]
                row[lang] = round(np.mean(v), 1) if None not in v else None
            if any(row[c] is not None for c in FR + ZH):
                table.append(row)
                print(f"{row['run']:15s} " + " ".join(f"{'-' if row[c] is None else row[c]:>6}" for c in FR + ZH + ["fr", "zh"]))
    with open("results/step7_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run"] + FR + ZH + ["fr", "zh"])
        w.writeheader()
        w.writerows(table)

    rows = []
    if have("codeaug", FR + ZH) and have("aug", FR + ZH):
        rows += test_rows("step7", [
            ("primary", "codeaug - aug", "fr+zh", flat("codeaug", FR + ZH), flat("aug", FR + ZH)),
            ("secondary", "codeaug - aug", "fr", flat("codeaug", FR), flat("aug", FR)),
            ("secondary", "codeaug - aug", "zh", flat("codeaug", ZH), flat("aug", ZH))])
    elif have("codeaug", FR) and have("aug", FR):
        print("\n(Chinese incomplete: French only, descriptive, no Holm family yet)")
        rows += test_rows("step7-partial", [("secondary", "codeaug - aug", "fr", flat("codeaug", FR), flat("aug", FR))])
    lang4 = ["de", "it"] + FR + ZH
    if have("codeen", lang4 + ["para1", "para2", "para3"]):
        rows += test_rows("ablation", [
            ("primary", "codeaug - codeen", "de+it+fr+zh", flat("codeaug", lang4), flat("codeen", lang4)),
            ("secondary", "codeen - aug", "para1-3", flat("codeen", ["para1", "para2", "para3"]),
             flat("aug", ["para1", "para2", "para3"])),
            ("secondary", "codeaug - codeen", "para1-3", flat("codeaug", ["para1", "para2", "para3"]),
             flat("codeen", ["para1", "para2", "para3"]))])
    if rows:
        print(f"\n{'family':13s} {'kind':10s} {'comparison':17s} {'set':12s} {'a':>6s} {'b':>6s} {'diff':>6s} {'95% CI':>16s} {'Holm p':>8s}")
        for r in rows:
            print(f"{r['family']:13s} {r['kind']:10s} {r['comparison']:17s} {r['instructions']:12s} {r['a_pct']:6.1f} "
                  f"{r['b_pct']:6.1f} {r['diff_pct']:+6.1f} {r['ci95']:>16s} {r['p_holm']:8.2g}")
        with open("results/step7.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({**r, "p": f"{r['p']:.3g}", "p_holm": f"{r['p_holm']:.3g}"} for r in rows)

    for lang, cs in (("French", FR), ("Chinese", ZH)):
        if not (have("codeaug", cs) and have("aug", cs)):
            continue
        a, b = cube("codeaug", cs), cube("aug", cs)
        d, lo, hi = sentence_bootstrap(a, b)
        per = 100 * a.mean(axis=(0, 3))  # sets x tasks: per-sentence codeaug success, mean over seeds
        sents = {c: json.loads(Path(f"data/instructions/sets/{c}.json").read_text()) for c in cs}
        print(f"\n{lang}: codeaug - aug {100 * d:+.1f}, 95% CI resampling seeds, sentences and episodes "
              f"[{100 * lo:+.1f}, {100 * hi:+.1f}]")
        print(f"  codeaug per sentence (30): median {np.median(per):.0f}%, range {per.min():.0f}-{per.max():.0f}%, "
              f"{int((per < 20).sum())} below 20%")
        worst = sorted((per[i, t], cs[i], t) for i in range(len(cs)) for t in range(10))[:4]
        for v, c, t in worst:
            print(f"    {v:5.0f}%  {c} task {t}: {sents[c][str(t)]!r}")


if __name__ == "__main__":
    main()
