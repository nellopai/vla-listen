"""Instruction sets for rollouts on LIBERO-Para: one sentence per task, drawn from the LIBERO-Para test split.

Usage: python scripts/text_fixes/make_lp_rollout_sets.py      -> data/instructions/libero_para/rollout_sets/lp_*.json

Four sets (task id -> text, the format of scripts/eval/run_instructions.sh): lp_obj (object reference changed),
lp_act (action expression changed), lp_comp1 and lp_comp2 (both changed; the largest and hardest family).
Fixed seed; drawn before any rollout on them. Purpose: check the step-4 result (paraphrase training) on
paraphrases not written by us, and measure the no-fix baseline on LIBERO-Para.
"""

import json
import random
from pathlib import Path

PARA = Path("data/instructions/libero_para")
SEED = 1


def main():
    test = json.loads((PARA / "test.json").read_text())
    rng = random.Random(SEED)
    out = PARA / "rollout_sets"
    out.mkdir(exist_ok=True)
    plan = {"lp_obj": "obj", "lp_act": "act", "lp_comp1": "comp", "lp_comp2": "comp"}
    used = set()
    for name, fam in plan.items():
        s = {}
        for task in range(10):
            pool = [r["text"] for r in test if r["task"] == task and r["type"].startswith(fam + "_")
                    and r["text"] not in used]
            s[str(task)] = rng.choice(pool)
            used.add(s[str(task)])
        (out / f"{name}.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
        print(name)
        for k, v in s.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
