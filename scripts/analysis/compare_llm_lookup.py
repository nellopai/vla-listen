"""Step 5B analysis: LLM selection vs lookup, paired per test sentence (plan in notes/05-remaining-experiments.md).

Usage: python scripts/analysis/compare_llm_lookup.py [--llm results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl]

Lookup = step 3 (multilingual MiniLM, 40 candidates), without and with the reject option (best >= 0.72, gap >= 0.04).
Per set: correct / wrong task / none for each method; exact McNemar test on "correct" (LLM vs lookup without
reject, the comparison fixed in the plan), Holm over the sets. Writes results/step5b.csv.
"""

import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "scripts/text_fixes")
from lookup import lookup  # noqa: E402

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
T_REJECT = (0.72, 0.04)


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired booleans a, b."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p), n01, n10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.llm)]
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    cands = [s for suite in train.values() for s in suite]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()

    out = []
    sets = [s for s in dict.fromkeys(r["set"] for r in rows) if s != "invalid"]
    for name in sets:
        rs = [r for r in rows if r["set"] == name]
        task = np.array([r["task"] for r in rs])
        llm_ok = np.array([r["chosen_goal_task"] == r["task"] for r in rs])
        llm_none = np.array([r["chosen"] is None for r in rs])
        idx, top2 = lookup([r["text"] for r in rs], cands, tok, model, device)
        lk = np.array([goal.index(cands[j]) if cands[j] in goal else -1 for j in idx])
        lk_ok = lk == task
        acc = np.array([b >= T_REJECT[0] and b - s >= T_REJECT[1] for b, s in top2])
        p, n01, n10 = mcnemar(lk_ok, llm_ok)
        out.append({"set": name, "n": len(rs),
                    "llm_correct": 100 * llm_ok.mean(), "llm_wrong": 100 * (~llm_ok & ~llm_none).mean(),
                    "llm_none": 100 * llm_none.mean(),
                    "lookup_correct": 100 * lk_ok.mean(), "lookup_wrong": 100 * (~lk_ok).mean(),
                    "reject_correct": 100 * (acc & lk_ok).mean(), "reject_wrong": 100 * (acc & ~lk_ok).mean(),
                    "reject_none": 100 * (~acc).mean(),
                    "only_llm_right": n01, "only_lookup_right": n10, "p": p})
    order = sorted(range(len(out)), key=lambda i: out[i]["p"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(out) - rank) * out[i]["p"]))
        out[i]["p_holm"] = run

    print("correct / wrong task / none (%); McNemar on correct: LLM vs lookup without reject, Holm over sets")
    print(f"{'set':17s} {'n':>5s} {'LLM':>17s} {'lookup':>13s} {'lookup+reject':>17s} {'only LLM / only lookup':>23s} {'Holm p':>8s}")
    for r in out:
        print(f"{r['set']:17s} {r['n']:5d} {r['llm_correct']:5.1f}/{r['llm_wrong']:4.1f}/{r['llm_none']:4.1f}  "
              f"{r['lookup_correct']:5.1f}/{r['lookup_wrong']:4.1f}  "
              f"{r['reject_correct']:5.1f}/{r['reject_wrong']:4.1f}/{r['reject_none']:4.1f}  "
              f"{r['only_llm_right']:10d} / {r['only_lookup_right']:<10d} {r['p_holm']:8.2g}")
    with open("results/step5b.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in out)

    inv = [r for r in rows if r["set"] == "invalid"]
    print("\nLLM on invalid requests, accepted ones:")
    for r in inv:
        if r["chosen"] is not None:
            print(f"  {r['group']:12s} {r['text']!r} -> {r['chosen']!r}")


if __name__ == "__main__":
    main()
