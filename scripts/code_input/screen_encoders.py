"""Step 6: choose the frozen encoder for the code input, on dev sentences only (test sets untouched).

Usage: python scripts/code_input/screen_encoders.py [--encoders minilm,labse,...]

A good encoder for the code input puts a sentence close to its own task in every language and far from the other
tasks. Measured on dev data only:
  - EN dev: LIBERO-Para dev split (120 sentences); DE dev, IT dev: the 30 + 30 dev translations.
  - acc: nearest of the 10 LIBERO-Goal training sentences is the right task (as the lookup, 10 candidates).
  - margin: cosine to the own task's training sentence minus the best cosine to another task's (mean; higher is
    better, negative = closer to a wrong task).
  - task sep: mean cosine between different LIBERO-Goal training sentences (lower = tasks easier to tell apart).
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from encoders import ENCODERS, encode  # noqa: E402

PARA = Path("data/instructions/libero_para")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    dev = json.loads((PARA / "dev.json").read_text())
    tr = json.loads((PARA / "dev_translations.json").read_text())["items"]
    sets = {"EN dev": ([r["task"] for r in dev], [r["text"] for r in dev]),
            "DE dev": ([r["task"] for r in tr], [r["de"] for r in tr]),
            "IT dev": ([r["task"] for r in tr], [r["it"] for r in tr])}
    print(f"{'encoder':9s} " + " ".join(f"{s + ' acc':>11s} {s + ' margin':>14s}" for s in sets) + "   task sep")
    for name in args.encoders.split(","):
        g = encode(name, goal, device)
        sep = (g @ g.T)[~torch.eye(10, dtype=torch.bool, device=g.device)].mean().item()
        cells = []
        for task, texts in sets.values():
            sim = encode(name, texts, device) @ g.T
            t = torch.tensor(task, device=sim.device)
            own = sim[torch.arange(len(t)), t]
            other = sim.clone()
            other[torch.arange(len(t)), t] = -2
            acc = (sim.argmax(1) == t).float().mean().item()
            cells.append(f"{100 * acc:10.0f}% {(own - other.max(1).values).mean().item():+14.3f}")
        print(f"{name:9s} " + " ".join(cells) + f"   {sep:8.2f}")


if __name__ == "__main__":
    main()
