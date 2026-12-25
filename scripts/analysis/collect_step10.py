"""Step 10: noise collapse over three random draws; LLM and lookup front-ends on noisy input and Spatial/Object.

Usage: python scripts/analysis/collect_step10.py [--no-fetch]      (from the repo root)

Run names in files: official = original model, aug = paraphrase-trained, codeaug = encoder model,
official_llm / official_lookup = the original model on the sentence the LLM / lookup front-end returned (a task the
LLM refused is not rolled out and scores 0).
Tests (post hoc, as in step 9): hierarchical paired bootstrap over seeds and episodes on all nine noisy sets pooled
(3 types x 3 draws), Holm: encoder - paraphrase-trained, encoder - original, paraphrase-trained - original.
Writes results/step10_runs.csv and results/step10.csv.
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
SEEDS = ("s1000", "s2000", "s3000")
NOISY = [f"noise{k}{d}" for k in (1, 2, 3) for d in ("", "_d2", "_d3")]
ARMS = {"original model": ("official",), "paraphrase-trained": tuple(f"aug_{s}" for s in SEEDS),
        "encoder model": tuple(f"codeaug_{s}" for s in SEEDS)}
SUITE_SETS = [f"{s}_{s}_{lang}" for s in ("spatial", "object") for lang in ("de", "fr", "zh")]


def fetch():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=eval_info.json", "--exclude=*", REMOTE, f"{EVAL}/"],
                   check=True)
    for d in EVAL.iterdir():
        if any(k in d.name for k in ("noise", "official_llm_", "official_lookup_")) and (d / "eval_info.json").exists():
            shutil.copy(d / "eval_info.json", RUNS / f"{d.name}.json")


def find(prefix):
    """The run file for prefix (with or without a _t<task ids> suffix for refused tasks)."""
    hits = sorted(RUNS.glob(f"{prefix}_n25.json")) + sorted(RUNS.glob(f"{prefix}_n25_t*.json"))
    return hits[0] if hits else None


def episodes(prefix):
    """10 tasks x 25 episodes; tasks not rolled out (refused) are all 0."""
    a = np.zeros((10, 25))
    for t in json.loads(find(prefix).read_text())["per_task"]:
        a[int(t["task_id"])] = t["metrics"]["successes"]
    return a


def pc(prefix):
    return 100 * episodes(prefix).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    if not ap.parse_args().no_fetch:
        fetch()

    rows = []
    print("Noise on Goal, mean over seeds; three draws per type (step-9 draw / draw 2 / draw 3 = mean)")
    for arm, runs in ARMS.items():
        cells = []
        for k in (1, 2, 3):
            per = [np.mean([pc(f"{r}_goal_noise{k}{d}") for r in runs]) for d in ("", "_d2", "_d3")]
            cells.append(" / ".join(f"{x:4.1f}" for x in per) + f" = {np.mean(per):4.1f}")
            rows += [{"policy": arm, "set": f"noise{k}{d}", "pc_success": round(x, 1)} for d, x in zip(("", "_d2", "_d3"), per)]
        print(f"  {arm:19s}", " | ".join(cells))

    print("Front-ends with the original model (noise: mean of 3 draws)")
    for fe in ("llm", "lookup"):
        noise = [np.mean([pc(f"official_{fe}_goal_noise{k}{d}") for d in ("", "_d2", "_d3")]) for k in (1, 2, 3)]
        suites = [pc(f"official_{fe}_{s}") for s in SUITE_SETS]
        rows += [{"policy": f"{fe} front-end", "set": f"noise{k}", "pc_success": round(x, 1)} for k, x in zip((1, 2, 3), noise)]
        rows += [{"policy": f"{fe} front-end", "set": s.split("_", 1)[1], "pc_success": round(x, 1)} for s, x in zip(SUITE_SETS, suites)]
        print(f"  {fe:6s} noise1-3 {' '.join(f'{x:5.1f}' for x in noise)} | Spatial de/fr/zh "
              f"{' '.join(f'{x:5.1f}' for x in suites[:3])} | Object de/fr/zh {' '.join(f'{x:5.1f}' for x in suites[3:])}")
    with open("results/step10_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "set", "pc_success"])
        w.writeheader()
        w.writerows(rows)

    def flat(runs):
        return np.stack([np.concatenate([episodes(f"{r}_goal_{s}").ravel() for s in NOISY]) for r in runs])

    tests = []
    for a, b in (("encoder model", "paraphrase-trained"), ("encoder model", "original model"),
                 ("paraphrase-trained", "original model")):
        d, lo, hi, p = bootstrap(flat(ARMS[a]), flat(ARMS[b]))
        tests.append({"comparison": f"{a} - {b}", "sets": "9 noisy sets", "diff": round(100 * d, 1),
                      "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1), "p": p})
    holm(tests)
    print("Tests on all nine noisy sets (post hoc; hierarchical paired bootstrap, Holm)")
    for r in tests:
        print(f"  {r['comparison']:40s} {r['diff']:+6.1f} [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]  p_holm {r['p_holm']:.4f}")
    with open("results/step10.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        w.writerows(tests)


if __name__ == "__main__":
    main()
