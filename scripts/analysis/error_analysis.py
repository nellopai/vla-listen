"""Step 7 error analysis: do the sentences on which the code-input policy fails already confuse the frozen encoder?

For every test sentence (para1-3, de, it, fr1-3, zh1-3; 10 each) we compute in LaBSE space
    margin = cos(sentence, its task's training sentence) - max over the 9 other tasks cos(sentence, training sentence)
(the encoder "confuses" the sentence when the margin is small or negative) and compare it with the success of
codeaug (mean over 3 seeds) on that sentence. Same for the English-only encoder (codeen) as a contrast.
Output: Spearman correlation per encoder, the weakest sentences with their margins, results/step7_errors.csv.
Run (repo root, env with transformers): python scripts/analysis/error_analysis.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_input"))
import encoders  # noqa: E402

SETS = {"para1": 50, "para2": 50, "para3": 50, "de": 50, "it": 50,
        "fr1": 25, "fr2": 25, "fr3": 25, "zh1": 25, "zh2": 25, "zh3": 25}
SEEDS = (1000, 2000, 3000)
TRAIN = json.load(open("data/instructions/libero_train.json"))["libero_goal"]


def spearmanr(a, b, n_perm=10_000, seed=0):
    """Spearman rho with a two-sided permutation p-value (no scipy in the env)"""
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b, kind="stable")).astype(float)
    # average ranks for ties in b (success rates repeat)
    for v in np.unique(b):
        rb[b == v] = rb[b == v].mean()
    r = np.corrcoef(ra, rb)[0, 1]
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(n_perm)])
    return r, (np.sum(np.abs(perm) >= abs(r)) + 1) / (n_perm + 1)


def success(arm, s, n):
    """success rate per task (10,), mean over seeds"""
    out = []
    for seed in SEEDS:
        d = json.load(open(f"results/runs/{arm}_s{seed}_goal_{s}_n{n}.json"))
        per = sorted(d["per_task"], key=lambda t: int(t["task_id"]))
        out.append([np.mean(t["metrics"]["successes"]) for t in per])
    return 100 * np.mean(out, axis=0)


def margins(enc, sentences, device):
    e = encoders.encode(enc, sentences, device).float()
    t = encoders.encode(enc, TRAIN, device).float()
    sim = e @ t.T  # (n, 10), task of sentence i is i % 10
    own = sim[torch.arange(len(sentences)), torch.arange(len(sentences)) % 10]
    other = sim.clone()
    other[torch.arange(len(sentences)), torch.arange(len(sentences)) % 10] = -2
    best, arg = other.max(1)
    return (own - best).cpu().numpy(), arg.cpu().numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, sentences = [], []
    for s, n in SETS.items():
        d = json.load(open(f"data/instructions/sets/{s}.json"))
        sentences += [d[str(i)] for i in range(10)]
        for arm in ("codeaug", "codeen"):
            for i, v in enumerate(success(arm, s, n)):
                rows.append((arm, s, i, v))
    succ = {(a, s, i): v for a, s, i, v in rows}
    out = []
    for arm, enc in (("codeaug", "labse"), ("codeen", "mpnet-en")):
        m, confuser = margins(enc, sentences, device)
        keys = [(s, i) for s in SETS for i in range(10)]
        y = np.array([succ[(arm, s, i)] for s, i in keys])
        for group, sel in (("all", lambda s: True), ("foreign", lambda s: not s.startswith("para")),
                           ("english", lambda s: s.startswith("para"))):
            idx = [k for k, (s, _) in enumerate(keys) if sel(s)]
            r, p = spearmanr(m[idx], y[idx])
            print(f"{arm:8s} ({enc:8s}) {group:8s} n={len(idx):3d}  Spearman rho={r:+.2f}  p={p:.1e}  "
                  f"margin<0: {np.mean(m[idx] < 0) * 100:.0f}% of sentences")
        for k, (s, i) in enumerate(keys):
            out.append({"arm": arm, "encoder": enc, "set": s, "task": i, "sentence": sentences[k],
                        "margin": round(float(m[k]), 4), "nearest_other_task": int(confuser[k]),
                        "success": round(float(y[k]), 1)})
    print("\ncodeaug, 12 weakest sentences (success, margin, task the encoder puts nearest among the others):")
    weak = sorted([o for o in out if o["arm"] == "codeaug"], key=lambda o: o["success"])[:12]
    for o in weak:
        print(f"  {o['success']:5.1f}%  margin {o['margin']:+.3f}  {o['set']:5s} task {o['task']} "
              f"(nearest other: {o['nearest_other_task']})  {o['sentence']!r}")
    with open("results/step7_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
