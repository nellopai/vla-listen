"""Step 12: do the front-ends hold up with more candidate sentences? 40 (the training sentences) vs 112 (plus the
LIBERO-90 sentences, data/instructions/libero90.json).

Usage: python scripts/text_fixes/scale_candidates.py      (env lerobot; CPU is enough)

Lookup (multilingual MiniLM, no reject) is computed here for both candidate lists. The LLM front-end (Qwen3.5-4B,
prompt v3) comes from the test runs: results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl (40) and
results/llm/Qwen3.5-4B-4bit_libero_text_test.jsonl (112, if present). Per set group: correct training sentence
picked, wrong, and (LLM) refused; invalid requests refused.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from lookup_reject import MULTI, scores  # noqa: E402

GROUPS = {"English paraphrases": ("para1", "para2", "para3"), "LIBERO-Para": ("libero_para_test",),
          "German / Italian": ("de", "it"), "French / Chinese": ("fr1", "fr2", "fr3", "zh1", "zh2", "zh3")}
LLM = {40: Path("results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl"),
       112: Path("results/llm/Qwen3.5-4B-4bit_libero_text_test.jsonl")}


def main():
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    c40 = [s for suite in train.values() for s in suite]
    c112 = c40 + [s for s in dict.fromkeys(json.loads(Path("data/instructions/libero90.json").read_text())) if s not in c40]
    rows = [json.loads(line) for line in open(LLM[40]) if json.loads(line)["set"] != "invalid"]
    tok, model = AutoTokenizer.from_pretrained(MULTI), AutoModel.from_pretrained(MULTI).eval()
    look = {n: scores([r["text"] for r in rows], c, goal, tok, model, "cpu")[0] for n, c in ((40, c40), (112, c112))}
    raw = {n: [json.loads(line) for line in open(f)] for n, f in LLM.items() if f.exists()}
    llm = {n: {(r["set"], r["text"]): r for r in v} for n, v in raw.items()}

    print(f"{len(c40)} vs {len(c112)} candidates; correct % (wrong %)")
    print(f"{'':22s} {'lookup 40':>13s} {'lookup 112':>13s} {'LLM 40':>13s} {'LLM 112':>13s}")
    for g, names in GROUPS.items():
        idx = [i for i, r in enumerate(rows) if r["set"] in names]
        task = np.array([rows[i]["task"] for i in idx])
        cells = []
        for n in (40, 112):
            ch = look[n][idx]
            cells.append(f"{100 * (ch == task).mean():5.1f} ({100 * (ch != task).mean():4.1f})")
        for n in (40, 112):
            if n not in llm:
                cells.append(f"{'-':>13s}")
                continue
            ch = [llm[n][(rows[i]["set"], rows[i]["text"])]["chosen_goal_task"] for i in idx]
            ok = np.array([c == t for c, t in zip(ch, task)])
            wrong = np.array([c is not None and c != t for c, t in zip(ch, task)])
            cells.append(f"{100 * ok.mean():5.1f} ({100 * wrong.mean():4.1f})")
        print(f"{g:22s} " + " ".join(f"{c:>13s}" for c in cells))
    for n, v in raw.items():
        inv = [r for r in v if r["set"] == "invalid"]
        print(f"LLM {n}: invalid requests refused {100 * np.mean([r['chosen'] is None for r in inv]):.0f}% (n={len(inv)})")


if __name__ == "__main__":
    main()
