"""Step 3b: lookup with a reject option ("please rephrase"), thresholds tuned on dev, then applied to the tests.

Usage: python scripts/text_fixes/lookup_reject.py [--candidates goal|all] [--cost 5]

Two reject rules on the cosine similarities of the lookup (scripts/text_fixes/lookup.py):
  - best < T_ABS:            the sentence is not close to any known instruction (unknown or out-of-scope request)
  - best - second < T_GAP:   two known instructions are about equally close (ambiguous between tasks)
The robot asks to rephrase if either rule fires.

Thresholds are chosen on dev only (data/instructions/libero_para/dev.json, 120 English sentences, plus the 30
German and 30 Italian translations in dev_translations.json): grid search maximising
  correct accepted - COST x wrong accepted
i.e. a wrong action counts COST times as bad as a rejection (default 5; the author prefers that the robot asks).
Then the fixed thresholds are applied to the test sets: para1-3, de, it (step 2) and the LIBERO-Para test split.

Expected task success uses step 2: a correct match reproduces the `original` episode, so it scores the baseline
success of that task; a rejection or a wrong match scores 0 (wrong match: the robot does another task).

Also reports plain retrieval accuracy (no reject) on the LIBERO-Para test split per paraphrase type, for the
English-only and the multilingual model.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from lookup import embed  # noqa: E402

MULTI = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENGLISH = "sentence-transformers/all-MiniLM-L6-v2"
BASELINE = [1.00, 1.00, 0.88, 0.74, 0.98, 0.94, 0.58, 1.00, 0.96, 0.76]  # step 2, per LIBERO-Goal task
PARA = Path("data/instructions/libero_para")


def scores(texts, cands, goal, tok, model, device):
    """Per text: chosen LIBERO-Goal task id (-1 if a non-Goal candidate), best and second-best similarity."""
    q, c = embed(texts, tok, model, device), embed(cands, tok, model, device)
    top = torch.topk(q @ c.T, k=2, dim=1)
    chosen = [goal.index(cands[j]) if cands[j] in goal else -1 for j in top.indices[:, 0].tolist()]
    v = top.values.cpu().numpy()
    return np.array(chosen), v[:, 0], v[:, 0] - v[:, 1]


def outcome(task, chosen, best, gap, t_abs, t_gap):
    acc = (best >= t_abs) & (gap >= t_gap)
    ok = acc & (chosen == task)
    return acc, ok, acc & ~ok


def load_sets(goal):
    sets = {}
    for name in ("para1", "para2", "para3", "de", "it"):
        s = json.loads(Path(f"data/instructions/sets/{name}.json").read_text())
        sets[name] = ([int(k) for k in s], list(s.values()))
    t = json.loads((PARA / "test.json").read_text())
    sets["libero_para_test"] = ([r["task"] for r in t], [r["text"] for r in t])
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", choices=["goal", "all"], default="all")
    ap.add_argument("--cost", type=float, default=5.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    cands = goal if args.candidates == "goal" else [s for suite in train.values() for s in suite]
    sets = load_sets(goal)
    test_types = [r["type"] for r in json.loads((PARA / "test.json").read_text())]

    # 1. plain retrieval accuracy on the LIBERO-Para test split, both models
    print(f"{len(cands)} candidates\n\nLIBERO-Para test split ({len(test_types)} sentences), top-1 retrieval accuracy:")
    models = {}
    for name in (ENGLISH, MULTI):
        tok = AutoTokenizer.from_pretrained(name)
        models[name] = (tok, AutoModel.from_pretrained(name).to(args.device).eval())
        task, texts = sets["libero_para_test"]
        chosen, _, _ = scores(texts, cands, goal, *models[name], args.device)
        ok = chosen == np.array(task)
        by = defaultdict(list)
        for typ, o in zip(test_types, ok):
            by[typ.split("_")[0]].append(o)
            by[typ].append(o)
        print(f"  {name.split('/')[1]:40s} all {100 * ok.mean():5.1f}%   " +
              "   ".join(f"{f} {100 * np.mean(by[f]):5.1f}%" for f in ("obj", "act", "comp")))
        if name == MULTI:
            worst = sorted((np.mean(v), k) for k, v in by.items() if "_" in k)[:6]
            print("    hardest types (multilingual): " + ", ".join(f"{k} {100 * a:.0f}%" for a, k in worst))

    # 2. thresholds on dev, multilingual model
    tok, model = models[MULTI]
    dev = json.loads((PARA / "dev.json").read_text())
    tr = json.loads((PARA / "dev_translations.json").read_text())["items"]
    d_task = np.array([r["task"] for r in dev] + [r["task"] for r in tr] * 2)
    d_text = [r["text"] for r in dev] + [r["de"] for r in tr] + [r["it"] for r in tr]
    d_chosen, d_best, d_gap = scores(d_text, cands, goal, tok, model, args.device)
    print(f"\ndev ({len(dev)} en + {len(tr)} de + {len(tr)} it), multilingual, no reject: "
          f"{100 * (d_chosen == d_task).mean():.1f}% correct")
    best_u, pick = -1e9, None
    for t_abs in np.arange(0.0, 0.95, 0.01):
        for t_gap in np.arange(0.0, 0.30, 0.005):
            acc, ok, bad = outcome(d_task, d_chosen, d_best, d_gap, t_abs, t_gap)
            u = ok.sum() - args.cost * bad.sum()
            if u > best_u + 1e-9:
                best_u, pick = u, (round(t_abs, 3), round(t_gap, 3))
    t_abs, t_gap = pick
    print(f"chosen on dev (cost {args.cost:g}): T_ABS = {t_abs}, T_GAP = {t_gap}")
    print(f"\n{'set':18s} {'n':>5s} {'accepted':>9s} {'correct':>8s} {'wrong':>6s} {'rejected':>9s}  "
          f"{'success no reject':>17s} {'success w/ reject':>17s}")

    def report(name, task, chosen, best, gap):
        task = np.array(task)
        n = len(task)
        acc, ok, bad = outcome(task, chosen, best, gap, t_abs, t_gap)
        base = np.array([BASELINE[t] for t in task])
        s0 = 100 * (base * (chosen == task)).mean()
        s1 = 100 * (base * ok).mean()
        print(f"{name:18s} {n:5d} {100 * acc.mean():8.1f}% {100 * ok.mean():7.1f}% {100 * bad.mean():5.1f}% "
              f"{100 * (~acc).mean():8.1f}%  {s0:16.1f}% {s1:16.1f}%")

    report("dev (all)", d_task, d_chosen, d_best, d_gap)
    for name, (task, texts) in sets.items():
        report(name, task, *scores(texts, cands, goal, tok, model, args.device))
    print("\ncorrect / wrong = accepted and right / accepted and wrong task, as % of all sentences.")
    print("success = expected task success from the step-2 per-task baseline (rejected and wrong count 0).")


if __name__ == "__main__":
    main()
