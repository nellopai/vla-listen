"""Step 5A: instruction files with the sentence the lookup returns, for measured (not estimated) lookup success.

Usage: python scripts/text_fixes/make_lookup_sets.py      -> data/instructions/lookup_sets/lookup_<set>.json

For each evaluated set (para1-3, de, it, fr1-3, zh1-3 (added 2026-12-23), and the four LIBERO-Para rollout sets) every test sentence is replaced by
the nearest of the 40 LIBERO training instructions (multilingual model, no reject), exactly what the robot would
receive. Rolling these out with the official checkpoint measures lookup success; a correct match must reproduce
the `original` episodes, a wrong match shows what the robot does with another task's sentence (from LIBERO-Goal or
from another suite). Also writes lookup_sets/mapping.json (test sentence -> chosen sentence, correct or not).
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from lookup import lookup  # noqa: E402

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SETS = {name: Path(f"data/instructions/sets/{name}.json") for name in ("para1", "para2", "para3", "de", "it",
                                                                     "fr1", "fr2", "fr3", "zh1", "zh2", "zh3")}
SETS |= {f.stem: f for f in sorted(Path("data/instructions/libero_para/rollout_sets").glob("lp_*.json"))}
OUT = Path("data/instructions/lookup_sets")


def main():
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    cands = [s for suite in train.values() for s in suite]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for name, path in SETS.items():
        s = json.loads(path.read_text())
        ids = sorted(s, key=int)
        idx, _ = lookup([s[i] for i in ids], cands, tok, model, device)
        chosen = {i: cands[j] for i, j in zip(ids, idx)}
        (OUT / f"lookup_{name}.json").write_text(json.dumps(chosen, indent=1, ensure_ascii=False) + "\n")
        mapping[name] = [{"task": int(i), "test": s[i], "chosen": chosen[i], "correct": chosen[i] == goal[int(i)],
                          "chosen_suite": next(k for k, v in train.items() if chosen[i] in v)} for i in ids]
        wrong = [m for m in mapping[name] if not m["correct"]]
        print(f"{name:9s} {10 - len(wrong)}/10 correct" +
              "".join(f"\n   {m['task']}: {m['test']!r} -> {m['chosen']!r} ({m['chosen_suite']})" for m in wrong))
    (OUT / "mapping.json").write_text(json.dumps(mapping, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
