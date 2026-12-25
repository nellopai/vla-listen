"""Step 10: cascade front-end. The lookup front-end answers when it is confident; otherwise the LLM front-end decides.

Usage: python scripts/text_fixes/cascade.py [--llm results/llm/<run>_test.jsonl]      (env lerobot; laptop, no simulator)

Nothing is tuned here: the lookup's confidence rule is the step-3 reject option, fixed on dev (multilingual MiniLM,
40 candidates: best similarity >= 0.72 and gap to the second best >= 0.04, notes/03). The LLM answers come from the
existing test run (Qwen3.5-4B 4-bit, prompt v3, 40 candidates: results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl), so
the cascade is computed per sentence, not rerun. Expected success as in steps 3/5 (correct = per-task baseline of
the original model, wrong or none = 0; measured rollouts matched this estimate within 2 points in step 5).
Cost: the share of requests that reach the LLM; latency = lookup (~10 ms) + that share x LLM latency.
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
from lookup_reject import BASELINE, MULTI, scores  # noqa: E402

T_ABS, T_GAP = 0.72, 0.04
LLM_RUN = Path("results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl")
LATENCY_MS = {"LLM 4B, laptop GPU": 1145, "LLM 4B, laptop CPU (cache)": 4198, "LLM 2B, laptop CPU (cache)": 1775}
GROUPS = {"English paraphrases": ("para1", "para2", "para3"), "LIBERO-Para": ("libero_para_test",),
          "German / Italian": ("de", "it"), "French / Chinese": ("fr1", "fr2", "fr3", "zh1", "zh2", "zh3")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=str(LLM_RUN), help="per-sentence LLM test run (jsonl from llm_select.py)")
    llm_run = Path(ap.parse_args().llm)
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    cands = [s for suite in train.values() for s in suite]
    rows = [json.loads(line) for line in open(llm_run)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = AutoTokenizer.from_pretrained(MULTI), AutoModel.from_pretrained(MULTI).to(dev).eval()
    chosen, best, gap = scores([r["text"] or " " for r in rows], cands, goal, tok, model, dev)
    sure = (best >= T_ABS) & (gap >= T_GAP)

    by = defaultdict(list)
    for r, c, s in zip(rows, chosen, sure):
        llm = r["chosen_goal_task"]  # None = refused, -1 = a non-Goal sentence
        by[r["set"]].append({"task": r["task"], "lookup": int(c), "llm": llm, "sure": bool(s),
                             "cascade": int(c) if s else llm})

    def stats(items, key):
        ok = np.array([i[key] == i["task"] for i in items])
        none = np.array([i[key] is None for i in items])
        succ = 100 * np.mean([BASELINE[i["task"]] * o for i, o in zip(items, ok)])
        return 100 * ok.mean(), 100 * (~ok & ~none).mean(), succ

    print(f"{'':22s} {'lookup':>20s} {'LLM':>20s} {'cascade':>20s}  to LLM")
    print(f"{'':22s} {'correct wrong succ':>20s} {'correct wrong succ':>20s} {'correct wrong succ':>20s}")
    shares = []
    for g, names in GROUPS.items():
        items = [i for n in names for i in by[n]]
        cells = [stats(items, k) for k in ("lookup", "llm", "cascade")]
        share = 100 * np.mean([not i["sure"] for i in items])
        shares.append(share)
        print(f"{g:22s}", " ".join(f"{a:7.1f} {b:5.1f} {c:5.1f}" for a, b, c in cells), f"{share:6.1f}%")
    inv = by["invalid"]
    print(f"\ninvalid requests (60): refused by LLM {100 * np.mean([i['llm'] is None for i in inv]):.0f}%, "
          f"executed by the lookup without asking the LLM {100 * np.mean([i['sure'] for i in inv]):.0f}%")
    print("\nmean latency per request (lookup 10 ms + share to LLM x LLM latency):")
    for name, ms in LATENCY_MS.items():
        print(f"  {name:28s}", "  ".join(f"{g.split()[0]} {10 + s / 100 * ms:5.0f} ms" for g, s in zip(GROUPS, shares)))


if __name__ == "__main__":
    main()
