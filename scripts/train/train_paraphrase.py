"""lerobot-train with instruction augmentation: LIBERO-Goal samples get a random paraphrase of their instruction.

Usage: python scripts/train/train_paraphrase.py [lerobot-train args...]     (normally via scripts/train/train.sh)
Environment:
  P_ORIG       probability of keeping the training sentence (default 0.5); 1.0 = control run, nothing replaced
  PARAPHRASES  pool file (default data/instructions/train_paraphrases.json): {training sentence: [paraphrases]}

Why: step 2 showed that SmolVLA reacts to its 40 training strings, not to their meaning. Seeing several phrasings
per task in training should make the text side map them together. Only tasks with a pool (the 10 LIBERO-Goal tasks)
are changed; the other 30 LIBERO tasks keep their sentence. The test sentences (data/instructions/sets/) are never
used here (checked by scripts/train/check_train_paraphrases.py).

How: lerobot-train passes every batch through _preprocess_dataset_batch (LeRobot 0.7, lerobot/scripts/lerobot_train.py)
before the tokenizer reads batch["task"]; we replace entries of that list there. Runs in the main process, so
dataloader workers are not affected. Same mechanism as the prompt augmentation in pusht-vla.
"""

import json
import os
import random
import sys
from collections import Counter

import lerobot.scripts.lerobot_train as lerobot_train

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code_input"))
import code_smolvla  # noqa: E402,F401  (step 6: installs the code input if CODE_INPUT=1, otherwise does nothing)

P_ORIG = float(os.environ.get("P_ORIG", "0.5"))
POOLS = {k: v for k, v in json.load(open(os.environ.get("PARAPHRASES", "data/instructions/train_paraphrases.json"))).items()
         if not k.startswith("_")}
SEED = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--seed=")), 1000)
rng = random.Random(SEED)
stats = Counter()
_orig = lerobot_train._preprocess_dataset_batch


def _augment(batch, *args, **kwargs):
    if "task" in batch and P_ORIG < 1.0:
        new = []
        for t in batch["task"]:
            if t in POOLS and rng.random() >= P_ORIG:
                new.append(rng.choice(POOLS[t]))
                stats["replaced"] += 1
            else:
                new.append(t)
                stats["goal kept" if t in POOLS else "other suites"] += 1
        batch["task"] = new
        stats["batches"] += 1
        if stats["batches"] in (1, 100, 1000):  # shows the augmentation is active and how often it fires
            print(f"[paraphrase-aug] after {stats['batches']} batches: {dict(stats)}; e.g. {new[:3]}", flush=True)
    return _orig(batch, *args, **kwargs)


lerobot_train._preprocess_dataset_batch = _augment

if __name__ == "__main__":
    n = sum(map(len, POOLS.values()))
    print(f"[paraphrase-aug] P_ORIG={P_ORIG}, {len(POOLS)} tasks with pools, {n} paraphrases, seed {SEED}", flush=True)
    lerobot_train.main()
