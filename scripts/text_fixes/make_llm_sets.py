"""Step 5B rollouts: instruction files with the sentence the LLM selected, for measured (not estimated) success.

Usage: python scripts/text_fixes/make_llm_sets.py      (env llm; laptop GPU)

For every evaluated set (para1-3, de, it, fr1-3, zh1-3 from results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl, and
the four LIBERO-Para rollout sets, selected here with the same model and prompt v3, 40 candidates) writes
data/instructions/llm_sets/llm_<set>.json = {task id: selected sentence} for the tasks where the LLM selected a
sentence. Refused tasks ("none") are left out: the robot does not move, success 0, no rollout needed.
Also writes llm_sets/tasks.json = {set: [accepted task ids]} for the run queue.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import llm_select as L  # noqa: E402

OUT = Path("data/instructions/llm_sets")


def main():
    L.ANSWER, L.SYSTEM_TEXT = "text", L.SYSTEM_TEXT_V3
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    cands = [s for suite in train.values() for s in suite]
    OUT.mkdir(parents=True, exist_ok=True)
    picks = {}
    for line in open("results/llm/Qwen3.5-4B-4bit_all_text_test.jsonl"):
        r = json.loads(line)
        if r["set"] in ("libero_para_test", "invalid"):
            continue
        picks.setdefault(r["set"], {})[str(r["task"])] = r["chosen"]
    tok, model = L.load("Qwen/Qwen3.5-4B", "4bit", "cuda")
    for f in sorted(Path("data/instructions/libero_para/rollout_sets").glob("lp_*.json")):
        s = json.loads(f.read_text())
        picks[f.stem] = {}
        for k, text in s.items():
            idx, _ = L.parse(L.answer(tok, model, cands, text), len(cands), cands)
            picks[f.stem][k] = None if idx is None else cands[idx]
    tasks = {}
    for name, p in picks.items():
        acc = {k: v for k, v in sorted(p.items(), key=lambda kv: int(kv[0])) if v is not None}
        (OUT / f"llm_{name}.json").write_text(json.dumps(acc, indent=1, ensure_ascii=False) + "\n")
        tasks[name] = [int(k) for k in acc]
        print(f"{name:9s} {len(acc)}/10 accepted")
    (OUT / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n")


if __name__ == "__main__":
    main()
