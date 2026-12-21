"""Steps 5 and 6: translated training (multi, C), measured lookup (A), multilingual code input (codeaug).

Usage: python scripts/analysis/collect_step5.py [--no-fetch]      (from the repo root; laptop, needs ssh to the
remote for the fetch)

- Fetches eval_info.json of all runs from the remote machine to outputs/eval/ and copies the ones used here to
  results/runs/ (per-episode results).
- Writes results/step5_runs.csv (success per run and set), results/step5.csv (tests), results/step5_lookup.csv (A).
- Tests, fixed before the results (notes/05-remaining-experiments.md, notes/06-code-input.md), same hierarchical
  paired bootstrap as collect_step4.py, Holm within each family:
  - C:      primary multi - ctrl on de+it; secondary multi - ctrl on original, multi - aug on para1-3.
  - step 6: primary codeaug - aug on de+it; secondary codeaug - aug on para1-3, on original, on the four
            LIBERO-Para rollout sets (lp_act task 6 left out, leak, notes/05), codeaug - multi on de+it.
- A (no test): measured lookup success (official checkpoint rolled out with the sentence the lookup returns,
  MiniLM, 40 candidates, no reject) against the estimate (correct match = the `original` episodes of that task,
  wrong match = 0). On correctly matched tasks the two must agree episode by episode (pipeline check). Lookup +
  reject: the step-3 thresholds (best >= 0.72, gap >= 0.04), a refused sentence scores 0.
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
ARMS = ("ctrl", "aug", "multi", "codeaug")
STEP2 = ["original", "para1", "para2", "para3", "de", "it"]
LP = ["lp_act", "lp_comp1", "lp_comp2", "lp_obj"]
N = {c: 50 for c in STEP2} | {c: 25 for c in LP}
T_REJECT = (0.72, 0.04)  # step 3, multilingual MiniLM, 40 candidates, chosen on dev


def run_name(arm, seed, cond):
    if arm == "official":
        return f"goal_{cond}_n50" if N[cond] == 50 else f"official_goal_{cond}_n25"
    return f"{arm}_s{seed}_goal_{cond}_n{N[cond]}"


def fetch():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=eval_info.json", "--exclude=*", REMOTE, f"{EVAL}/"],
                   check=True)
    names = [run_name(a, s, c) for a in ARMS for s in SEEDS for c in STEP2 + LP]
    names += [run_name("official", None, c) for c in LP]
    names += [f"official_goal_lookup_{c}_n{N[c]}" for c in STEP2[1:] + LP]
    missing = []
    for n in names:
        src = EVAL / n / "eval_info.json"
        if src.exists():
            shutil.copy(src, RUNS / f"{n}.json")
        elif not (RUNS / f"{n}.json").exists():
            missing.append(n)
    if missing:
        print(f"missing ({len(missing)}): {', '.join(missing)}")


def load(name, per_task=False):
    """Success array, task order; per_task=True gives tasks x episodes."""
    d = json.loads((RUNS / f"{name}.json").read_text())
    per = sorted(d["per_task"], key=lambda t: int(t["task_id"]))
    m = np.array([t["metrics"]["successes"] for t in per], dtype=float)
    return m if per_task else m.ravel()


def episodes(arm, cond, drop_leak=False):
    """Seeds x episodes; for official a single row."""
    seeds = (None,) if arm == "official" else SEEDS
    rows = []
    for s in seeds:
        m = load(run_name(arm, s, cond), per_task=True)
        if drop_leak and cond == "lp_act":
            m = np.delete(m, 6, axis=0)
        rows.append(m.ravel())
    return np.stack(rows)


def pooled(arm, conds, drop_leak=False):
    return np.concatenate([episodes(arm, c, drop_leak) for c in conds], axis=1)


def lookup_part():
    """A: measured vs estimated lookup success per set, and lookup + reject from the measured episodes."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    sys.path.insert(0, "scripts/text_fixes")
    from lookup import lookup

    mapping = json.loads(Path("data/instructions/lookup_sets/mapping.json").read_text())
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    cands = [s for suite in train.values() for s in suite]
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    orig = load("goal_original_n50", per_task=True)

    rows, agree_all, wrong_all = [], [], []
    print("\nA: lookup, official checkpoint (success %, per set)")
    print(f"{'set':9s} {'none':>6s} {'estimate':>9s} {'measured':>9s} {'agree on correct':>17s} "
          f"{'wrong-task success':>19s} {'w/ reject':>10s}")
    for cond in STEP2[1:] + LP:
        n = N[cond]
        meas = load(f"official_goal_lookup_{cond}_n{n}", per_task=True)
        none = load(run_name("official", None, cond), per_task=True)
        m = sorted(mapping[cond], key=lambda x: x["task"])
        correct = np.array([x["correct"] for x in m])
        est = np.where(correct[:, None], orig[:, :n], 0.0)
        agree = (meas[correct] == orig[correct, :n]).mean()
        agree_all.append((meas[correct] == orig[correct, :n]).ravel())
        wrong = meas[~correct]
        wrong_all.append(wrong.ravel())
        _, top2 = lookup([x["test"] for x in m], cands, tok, model, device)
        acc = np.array([b >= T_REJECT[0] and b - s >= T_REJECT[1] for b, s in top2])
        rej = (meas * acc[:, None]).mean()
        row = {"set": cond, "none": 100 * none.mean(), "estimate": 100 * est.mean(), "measured": 100 * meas.mean(),
               "agree_correct": 100 * agree, "n_wrong_tasks": int((~correct).sum()),
               "wrong_task_success": 100 * wrong.mean() if wrong.size else float("nan"),
               "accepted_tasks": int(acc.sum()), "with_reject": 100 * rej}
        rows.append(row)
        ws = f"{row['wrong_task_success']:5.1f}% ({row['n_wrong_tasks']})" if wrong.size else "-"
        print(f"{cond:9s} {row['none']:5.1f}% {row['estimate']:8.1f}% {row['measured']:8.1f}% "
              f"{row['agree_correct']:16.1f}% {ws:>19s} {row['with_reject']:9.1f}%")
    w = np.concatenate(wrong_all)
    print(f"pooled: episodes identical on correct matches {100 * np.concatenate(agree_all).mean():.1f}%; "
          f"success on wrongly matched tasks {100 * w.mean():.1f}% ({int(w.sum())}/{w.size})")
    with open("results/step5_lookup.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    if not args.no_fetch:
        fetch()

    conds = STEP2 + LP
    table = []
    for arm in ("official",) + ARMS:
        for s in (None,) if arm == "official" else SEEDS:
            row = {"run": arm if s is None else f"{arm}_s{s}"}
            for c in conds:
                row[c] = round(100 * load(run_name(arm, s, c)).mean(), 1)
            row["para"] = round(np.mean([row[c] for c in ("para1", "para2", "para3")]), 1)
            row["de_it"] = round(np.mean([row["de"], row["it"]]), 1)
            row["lp"] = round(np.mean([row[c] for c in LP]), 1)
            table.append(row)
    cols = conds + ["para", "de_it", "lp"]
    print(f"{'run':14s} " + " ".join(f"{c[:8]:>8s}" for c in cols))
    for r in table:
        print(f"{r['run']:14s} " + " ".join(f"{r[c]:8.1f}" for c in cols))
    for arm in ARMS:
        rs = [r for r in table if r["run"].startswith(arm + "_")]
        print(f"{arm + ' mean':14s} " + " ".join(f"{np.mean([r[c] for r in rs]):8.1f}" for c in cols))
    with open("results/step5_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    PARA, DEIT = ["para1", "para2", "para3"], ["de", "it"]
    families = {
        "C": [("primary", "multi", "ctrl", "de+it", DEIT, False),
              ("secondary", "multi", "ctrl", "original", ["original"], False),
              ("secondary", "multi", "aug", "para1-3", PARA, False)],
        "step6": [("primary", "codeaug", "aug", "de+it", DEIT, False),
                  ("secondary", "codeaug", "aug", "para1-3", PARA, False),
                  ("secondary", "codeaug", "aug", "original", ["original"], False),
                  ("secondary", "codeaug", "aug", "LIBERO-Para*", LP, True),
                  ("secondary", "codeaug", "multi", "de+it", DEIT, False)],
    }
    rows = []
    for fam, tests in families.items():
        fr = []
        for kind, a, b, label, cs, leak in tests:
            ea, eb = pooled(a, cs, leak), pooled(b, cs, leak)
            d, lo, hi, p = bootstrap(ea, eb)
            fr.append({"family": fam, "kind": kind, "comparison": f"{a} - {b}", "instructions": label,
                       "a_pct": round(100 * ea.mean(), 1), "b_pct": round(100 * eb.mean(), 1),
                       "diff_pct": round(100 * d, 1), "ci95": f"[{100 * lo:+.1f}, {100 * hi:+.1f}]", "p": p})
        holm(fr)
        rows += fr
    print(f"\n{'fam':6s} {'kind':10s} {'comparison':16s} {'set':13s} {'a':>6s} {'b':>6s} {'diff':>6s} "
          f"{'95% CI':>16s} {'p':>7s} {'Holm':>7s}")
    for r in rows:
        print(f"{r['family']:6s} {r['kind']:10s} {r['comparison']:16s} {r['instructions']:13s} {r['a_pct']:6.1f} "
              f"{r['b_pct']:6.1f} {r['diff_pct']:+6.1f} {r['ci95']:>16s} {r['p']:7.2g} {r['p_holm']:7.2g}")
    print("* lp_act task 6 left out (leak, notes/05). Bootstrap p has a floor of 1e-4.")
    with open("results/step5.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({**r, "p": f"{r['p']:.3g}", "p_holm": f"{r['p_holm']:.3g}"} for r in rows)

    lookup_part()


if __name__ == "__main__":
    main()
