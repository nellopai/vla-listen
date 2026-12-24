"""Step 9: noisy versions of the ten LIBERO-Goal training sentences, as a speech recogniser or a hurried user would
produce them. Rule-based and seeded (reproducible), no review needed: the meaning is unchanged by construction.

  noise1  typos: in each word of 4+ letters, with probability 0.3 one character edit (swap two neighbours, drop,
          double, or replace by a keyboard neighbour); at least one edit per sentence
  noise2  speech style: lower case, no articles ("the", "a"), and fillers/hesitations ("uh", "um, please") inserted
  noise3  both: noise2, then the typos of noise1
Writes data/instructions/sets/noise1-3.json ({task_id: sentence}); draws 2 and 3 (new seeds, step 10) as
noise1-3_d2.json and noise1-3_d3.json.
"""

import json
import random

KEYS = "qwertyuiop asdfghjkl zxcvbnm".split()
NEIGH = {}
for r, row in enumerate(KEYS):
    for c, ch in enumerate(row):
        n = [row[c + d] for d in (-1, 1) if 0 <= c + d < len(row)]
        n += [KEYS[r + d][c] for d in (-1, 1) if 0 <= r + d < 3 and c < len(KEYS[r + d])]
        NEIGH[ch] = n


def typo(word, rng):
    i = rng.randrange(1, len(word) - 1)  # keep the first letter, as most real typos do
    op = rng.choice(["swap", "drop", "double", "neighbour"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    ch = word[i].lower()
    return word[:i] + (rng.choice(NEIGH[ch]) if ch in NEIGH else ch) + word[i + 1:]


def typos(s, rng, p=0.3):
    words = s.split()
    long_ = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    hit = [i for i in long_ if rng.random() < p] or [rng.choice(long_)]
    return " ".join(typo(w, rng) if i in hit else w for i, w in enumerate(words))


def speech(s, rng):
    words = [w for w in s.lower().split() if w not in ("the", "a")]
    filler = rng.choice(["uh", "um", "uhm", "um, please"])
    words.insert(rng.randrange(0, len(words)), filler)
    if rng.random() < 0.5:
        words.insert(rng.randrange(1, len(words) + 1), rng.choice(["uh", "like"]))
    return " ".join(words)


def main():
    train = json.load(open("data/instructions/libero_train.json"))["libero_goal"]
    for d in (1, 2, 3):  # draw 1 = the step-9 sets; draws 2-3 (added 2026-12-24) = new random draws, same rules
        make(train, d)


def make(train, d):
    sfx, o = ("" if d == 1 else f"_d{d}"), 10000 * (d - 1)
    sets = {f"noise1{sfx}": {}, f"noise2{sfx}": {}, f"noise3{sfx}": {}}
    for i, s in enumerate(train):
        sets[f"noise1{sfx}"][str(i)] = typos(s, random.Random(o + 1000 + i))
        sets[f"noise2{sfx}"][str(i)] = speech(s, random.Random(o + 2000 + i))
        sets[f"noise3{sfx}"][str(i)] = typos(speech(s, random.Random(o + 2000 + i)), random.Random(o + 3000 + i))
    for k, v in sets.items():
        json.dump(v, open(f"data/instructions/sets/{k}.json", "w"), ensure_ascii=False, indent=1)
        print(k)
        for i, s in v.items():
            print(f"  {i}: {s}")


if __name__ == "__main__":
    main()
