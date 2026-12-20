"""Check that the step-4 training paraphrases do not leak test sentences.

Usage: python scripts/train/check_train_paraphrases.py      (exit code 1 if a pair is too close)

For every test sentence (data/instructions/sets/*.json) and every training paraphrase of the same task, compare the
sets of words after dropping politeness and filler words (Jaccard). A paraphrase leaks if it is close (>= THRESHOLD)
AND closer to the test sentence than the original training sentence already is: some test sentences are nearly the
original ("please put the bowl on top of the cabinet"), and the original is in training anyway. Also checks that
every key is a LIBERO-Goal training sentence and that the pools have no duplicates.
"""

import json
import re
import sys
from pathlib import Path

THRESHOLD = 0.75
FILLER = {"please", "can", "could", "you", "the", "a", "i", "it", "is"}


def words(s):
    return set(re.findall(r"[a-z']+", s.lower())) - FILLER


def jaccard(a, b):
    a, b = words(a), words(b)
    return len(a & b) / len(a | b)


def main():
    pools = {k: v for k, v in json.loads(Path("data/instructions/train_paraphrases.json").read_text()).items()
             if not k.startswith("_")}
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    bad = 0
    assert set(pools) == set(goal), "keys must be exactly the 10 LIBERO-Goal sentences"
    for k, v in pools.items():
        assert len(v) == len(set(v)) and k not in v, f"duplicate or original in pool: {k}"
    print(f"{'set':6s} {'task':>4s}  original  closest  closest training paraphrase ~ test sentence")
    for f in sorted(Path("data/instructions/sets").glob("*.json")):
        if f.stem in ("de", "it"):
            continue  # other languages: no English word overlap to check
        for tid, test in json.loads(f.read_text()).items():
            pool = pools[goal[int(tid)]]
            base = jaccard(test, goal[int(tid)])
            score, near = max((jaccard(test, p), p) for p in pool)
            flag = "  <-- leaks" if score >= THRESHOLD and score > base else ""
            bad += bool(flag)
            print(f"{f.stem:6s} {tid:>4s}  {base:.2f}      {score:.2f}     {near!r} ~ {test!r}{flag}")
    print(f"\n{sum(map(len, pools.values()))} training paraphrases, {bad} leaking a test sentence")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
