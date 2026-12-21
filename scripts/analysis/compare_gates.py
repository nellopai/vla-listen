"""Refusing invalid requests: LLM selection (+ empty-instruction rule) vs the similarity gates, paired per item.

Usage: python scripts/analysis/compare_gates.py

All methods with the scene's 10 LIBERO-Goal tasks as candidates, on the same test items:
  - LLM: results/llm/Qwen3.5-4B-4bit_goal_text_test.jsonl (prompt v3), plus the rule "empty or whitespace-only
    instruction -> refuse" (added after the test run, post hoc; it changes only the empty items).
  - gates (scripts/text_fixes/gate.py, thresholds chosen on dev): LaBSE T_ABS 0.63, T_GAP 0.035; MiniLM 0.71, 0.055.
Reports, per group, refusal rates with Wilson 95% intervals; for valid sentences (para1-3, de, it, fr1-3, zh1-3)
the share wrongly refused and accepted as the wrong task. Tests (LLM+rule vs each gate): exact McNemar on refusal
of invalid items and on "valid sentence handled correctly", Holm over the four; plus a cluster bootstrap over the
20 invalid items (each item in 3 languages is one cluster, the translations are not independent).
Writes results/step5b_gates.csv.
"""

import csv
import json
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts/code_input")
from encoders import encode  # noqa: E402

GATES = {"labse": (0.63, 0.035), "minilm": (0.71, 0.055)}
VALID = ["para1", "para2", "para3", "de", "it", "fr1", "fr2", "fr3", "zh1", "zh2", "zh3"]
rng = np.random.default_rng(0)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2**n)


def main():
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    rows = [json.loads(l) for l in open("results/llm/Qwen3.5-4B-4bit_goal_text_test.jsonl")]
    inv = [r for r in rows if r["set"] == "invalid"]
    val = [r for r in rows if r["set"] in VALID]
    item = np.repeat(np.arange(len(inv) // 3), 3)  # nonsense.json: each item in en, de, it, consecutive
    group = np.array([r["group"] for r in inv])

    def llm_refuse(r):
        return r["text"].strip() == "" or r["chosen"] is None

    dec = {"LLM": np.array([llm_refuse(r) for r in inv]),
           "LLM, no rule": np.array([r["chosen"] is None for r in inv])}
    vok = {"LLM": np.array([(not llm_refuse(r)) and r["chosen_goal_task"] == r["task"] for r in val])}
    vref = {"LLM": np.array([llm_refuse(r) for r in val])}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, (ta, tg) in GATES.items():
        g = encode(name, goal, device)
        for texts, key in (([r["text"] for r in inv], "inv"), ([r["text"] for r in val], "val")):
            top = torch.topk(encode(name, texts, device) @ g.T, k=2, dim=1)
            v = top.values.cpu().numpy()
            acc = (v[:, 0] >= ta) & (v[:, 0] - v[:, 1] >= tg)
            if key == "inv":
                dec[f"gate {name}"] = ~acc
            else:
                vref[f"gate {name}"] = ~acc
                vok[f"gate {name}"] = acc & (top.indices[:, 0].cpu().numpy() == np.array([r["task"] for r in val]))

    print("Invalid test requests refused, % [Wilson 95%]:")
    print(f"{'method':14s} " + " ".join(f"{g:>22s}" for g in ("not_in_scene", "nonsense", "ambiguous", "all (60)")))
    for m, d in dec.items():
        cells = []
        for g in ("not_in_scene", "nonsense", "ambiguous", None):
            s = d if g is None else d[group == g]
            lo, hi = wilson(s.sum(), len(s))
            cells.append(f"{100 * s.mean():5.0f} [{lo:3.0f}, {hi:3.0f}] (n={len(s)})")
        print(f"{m:14s} " + " ".join(f"{c:>22s}" for c in cells))
    print(f"\nValid test sentences ({len(val)}: our paraphrases, de, it, fr, zh): handled correctly / wrongly refused:")
    for m in vok:
        print(f"  {m:14s} {100 * vok[m].mean():5.1f}% / {100 * vref[m].mean():5.1f}%")

    tests = []
    for gname in ("gate labse", "gate minilm"):
        tests.append({"comparison": f"LLM - {gname}", "measure": "invalid refused",
                      "a": 100 * dec["LLM"].mean(), "b": 100 * dec[gname].mean(), "p": mcnemar(dec[gname], dec["LLM"])})
        tests.append({"comparison": f"LLM - {gname}", "measure": "valid handled correctly",
                      "a": 100 * vok["LLM"].mean(), "b": 100 * vok[gname].mean(), "p": mcnemar(vok[gname], vok["LLM"])})
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(tests) - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = run
    n_items = item.max() + 1
    for t in tests:
        if t["measure"] == "invalid refused":
            gname = t["comparison"].split(" - ")[1]
            diff = (dec["LLM"].astype(float) - dec[gname].astype(float))
            per_item = np.array([diff[item == i].mean() for i in range(n_items)])
            boots = [per_item[rng.integers(0, n_items, n_items)].mean() for _ in range(10_000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            t["ci95_cluster"] = f"[{100 * lo:+.0f}, {100 * hi:+.0f}]"
        else:
            t["ci95_cluster"] = ""
    print(f"\n{'comparison':20s} {'measure':24s} {'LLM':>6s} {'gate':>6s} {'diff':>6s} {'95% CI (items)':>15s} {'Holm p':>8s}")
    for t in tests:
        print(f"{t['comparison']:20s} {t['measure']:24s} {t['a']:6.1f} {t['b']:6.1f} {t['a'] - t['b']:+6.1f} "
              f"{t['ci95_cluster']:>15s} {t['p_holm']:8.2g}")
    with open("results/step5b_gates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()} for t in tests)


if __name__ == "__main__":
    main()
