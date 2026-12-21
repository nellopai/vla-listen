"""Latency of the lookup / gate per instruction (laptop), for comparison with the LLM selection (llm_select.py).

Usage: python scripts/text_fixes/latency_lookup.py [--device cuda|cpu]

The candidates (40 LIBERO instructions) are embedded once at start; per instruction the cost is one encoder pass
plus a 40-way dot product and argmax. Warm, 100 calls, median and p95 in ms; appended to results/llm/latency.csv in
the same format as llm_select.py --latency (tag, device, load s, median ms, p95 ms).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "code_input"))
from encoders import encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    cands = [s for suite in train.values() for s in suite]
    req = "metti la scodella sul piano cottura"
    out = Path("results/llm/latency.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in ("minilm", "labse"):
        t0 = time.perf_counter()
        c = encode(name, cands, args.device)
        load_s = time.perf_counter() - t0
        for _ in range(5):
            (encode(name, [req], args.device) @ c.T).argmax()
        ts = []
        for _ in range(100):
            if args.device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            int((encode(name, [req], args.device) @ c.T).argmax())
            if args.device == "cuda":
                torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t))
        med, p95 = np.median(ts), np.percentile(ts, 95)
        print(f"lookup {name} ({args.device}): load + embed candidates {load_s:.1f} s, median {med:.1f} ms, p95 {p95:.1f} ms")
        with open(out, "a") as f:
            f.write(f"lookup-{name},{args.device},{load_s:.1f},{med:.1f},{p95:.1f}\n")


if __name__ == "__main__":
    main()
