"""Extract the LIBERO-Para instructions and split them into a dev set and an external test set.

Usage: python scripts/text_fixes/extract_libero_para.py      (after downloading HAI-Lab/LIBERO-Para, see below)

LIBERO-Para (Kim et al., arXiv 2603.28301, MIT license, https://huggingface.co/datasets/HAI-Lab/LIBERO-Para):
4092 English paraphrases of the 10 LIBERO-Goal instructions, one per .bddl task file, typed by what changes
(object reference, action expression, both). Download to outputs/external/LIBERO-Para with
  huggingface_hub.snapshot_download("HAI-Lab/LIBERO-Para", repo_type="dataset", local_dir=...)

- Task: matched by the (:goal ...) block of each file against the 10 original LIBERO-Goal .bddl files, not by the
  eval index in the file name (checked here that both agree, and reported).
- Removes sentences equal (case and punctuation ignored) to a training instruction or to one of our test
  sentences (data/instructions/sets/para1-3).
- Dev set: DEV_PER_TASK sentences per task, drawn with a fixed seed, stratified over the three type families
  (obj_, act_, comp_) so dev covers each kind. Used to tune the lookup's reject thresholds only.
- External test set: everything else. Written to data/instructions/libero_para/{dev,test}.json as a list of
  {"task": id, "type": ..., "text": ...}.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import libero.libero as libero_pkg

SRC = Path("outputs/external/LIBERO-Para/bddl_files")
OUT = Path("data/instructions/libero_para")
DEV_PER_TASK = 12
SEED = 0


def field(text, name):
    m = re.search(rf"\(:{name}\s+(.*?)\)\s*$", text, re.M)
    return m.group(1).strip() if m else None


def goal_block(text):
    """The (:goal ...) s-expression, whitespace-normalised."""
    i = text.index("(:goal")
    depth = 0
    for j in range(i, len(text)):
        depth += {"(": 1, ")": -1}.get(text[j], 0)
        if depth == 0:
            return " ".join(text[i:j + 1].lower().split())
    raise ValueError("unbalanced goal")


def norm(s):
    return " ".join(re.findall(r"[a-z']+", s.lower()))


def main():
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    bddl_dir = Path(libero_pkg.__file__).parent / "bddl_files" / "libero_goal"
    orig_goal = {}
    for f in bddl_dir.glob("*.bddl"):
        # the (:language ...) inside these files differs from the task string LIBERO uses ("Open the middle layer
        # of the drawer"); the file name is the task string
        orig_goal[goal_block(f.read_text())] = goal.index(f.stem.replace("_", " "))
    assert len(orig_goal) == 10, f"expected 10 distinct goals, got {len(orig_goal)}"

    excluded = {norm(g) for g in goal}
    for name in ("para1", "para2", "para3"):
        excluded |= {norm(s) for s in json.loads(Path(f"data/instructions/sets/{name}.json").read_text()).values()}

    rows, dropped, idx_agree, seen = [], Counter(), Counter(), set()
    for f in sorted(SRC.glob("*.bddl")):
        t = f.read_text()
        text = field(t, "language")
        task = orig_goal[goal_block(t)]
        typ, ev = re.match(r"(.*)_eval(\d+)_ver\d+\.bddl", f.name).groups()
        idx_agree[int(ev) == task] += 1
        if norm(text) in excluded:
            dropped["equal to a training or test sentence"] += 1
            continue
        if norm(text) in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(norm(text))
        rows.append({"task": task, "type": typ, "text": text})

    rng = random.Random(SEED)
    dev, test = [], []
    for task in range(10):
        by_fam = defaultdict(list)
        for r in (r for r in rows if r["task"] == task):
            by_fam[r["type"].split("_")[0]].append(r)
        for fam in by_fam.values():
            rng.shuffle(fam)
        picked, fams = [], sorted(by_fam)
        while len(picked) < DEV_PER_TASK:  # round-robin over obj / act / comp
            for fam in fams:
                if by_fam[fam] and len(picked) < DEV_PER_TASK:
                    picked.append(by_fam[fam].pop())
        dev += picked
        test += [r for fam in fams for r in by_fam[fam]]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("dev", dev), ("test", test)):
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(list(SRC.glob('*.bddl')))} files, eval index == task: {idx_agree[True]} yes / {idx_agree[False]} no")
    print(f"dropped: {dict(dropped)}; kept {len(rows)}: dev {len(dev)}, test {len(test)}")
    print("per task (kept):", dict(sorted(Counter(r["task"] for r in rows).items())))
    for r in dev[:: DEV_PER_TASK // 2]:
        print(f"  dev  task {r['task']}  {r['type']:55s} {r['text']}")


if __name__ == "__main__":
    main()
