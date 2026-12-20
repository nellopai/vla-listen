"""Check that a training pool (step 4 / step 5) does not leak an evaluated sentence.

Usage: python scripts/train/check_train_paraphrases.py [--pool data/instructions/train_paraphrases.json]
       (exit code 1 if a pair is too close)

Evaluated sentences: data/instructions/sets/*.json (para1-3, de, it) and the LIBERO-Para rollout sets
(data/instructions/libero_para/rollout_sets/*.json). For every evaluated sentence and every training sentence of the
same task in the same language, compare the sets of words after dropping politeness and filler words (Jaccard). A
training sentence leaks if it is close (>= THRESHOLD) AND closer to the evaluated sentence than the original
training sentence already is: some test sentences are nearly the original ("please put the bowl on top of the
cabinet"), and the original is in training anyway. German and Italian are compared only with training sentences in
the same language (detected by their filler words), with the original's closeness taken as 0.
Also checks that every key is a LIBERO-Goal training sentence and that the pools have no duplicates.
"""

import argparse
import json
import re
import sys
from pathlib import Path

THRESHOLD = 0.75
FILLER = {
    "en": {"please", "can", "could", "you", "the", "a", "i", "it", "is"},
    "de": {"bitte", "die", "der", "das", "den", "dem", "des", "ein", "eine", "du", "kannst", "könntest", "es"},
    "it": {"per", "favore", "il", "la", "lo", "le", "i", "gli", "l", "un", "una", "puoi", "potresti", "di", "del",
           "della", "al", "sul", "nel", "nella"},
}
MARKERS = {"de": {"die", "der", "den", "dem", "und", "auf", "ein", "mach", "stell", "leg", "öffne", "schalt"},
           "it": {"il", "la", "metti", "apri", "accendi", "sul", "nel", "della", "di", "va", "posa", "appoggia",
                  "del", "dei", "uno", "puoi", "accendere", "fornelli", "cottura"}}


ENGLISH = {"the", "put", "open", "turn", "push", "place", "set", "on", "of", "and", "to", "into", "inside",
           "bowl", "stove", "plate", "drawer", "cabinet", "bottle", "rack", "cheese"}


def lang(s):
    w = set(re.findall(r"[a-zà-ÿ']+", s.lower()))
    if w & ENGLISH:
        return "en"
    scores = {k: len(w & v) for k, v in MARKERS.items()}
    return max(scores, key=scores.get)


def words(s, lg):
    return set(re.findall(r"[a-zà-ÿ']+", s.lower().replace("'", " ' "))) - FILLER[lg] - {"'"}


def jaccard(a, b, lg):
    a, b = words(a, lg), words(b, lg)
    return len(a & b) / len(a | b) if a | b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/instructions/train_paraphrases.json")
    args = ap.parse_args()
    pools = {k: v for k, v in json.loads(Path(args.pool).read_text()).items() if not k.startswith("_")}
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    assert set(pools) == set(goal), "keys must be exactly the 10 LIBERO-Goal sentences"
    for k, v in pools.items():
        assert len(v) == len(set(v)) and k not in v, f"duplicate or original in pool: {k}"
    files = sorted(Path("data/instructions/sets").glob("*.json"))
    files += sorted(Path("data/instructions/libero_para/rollout_sets").glob("*.json"))
    bad, closest = 0, []
    for f in files:
        for tid, test in json.loads(f.read_text()).items():
            lg = lang(test)
            pool = [p for p in pools[goal[int(tid)]] if lang(p) == lg]
            if not pool:
                continue
            base = jaccard(test, goal[int(tid)], lg) if lg == "en" else 0.0
            score, near = max((jaccard(test, p, lg), p) for p in pool)
            leak = score >= THRESHOLD and score > base
            bad += leak
            closest.append((score, f.stem, tid, base, near, test, leak))
    print(f"pool {args.pool}: closest pairs (set, task, original ~ test, closest ~ test)")
    for score, stem, tid, base, near, test, leak in sorted(closest, reverse=True)[:15]:
        print(f"  {stem:9s} {tid}  {base:.2f}  {score:.2f}  {near!r} ~ {test!r}" + ("  <-- leaks" if leak else ""))
    n = sum(map(len, pools.values()))
    by_lang = {lg: sum(lang(p) == lg for v in pools.values() for p in v) for lg in ("en", "de", "it")}
    print(f"\n{n} training sentences {by_lang}, {bad} leaking an evaluated sentence")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
