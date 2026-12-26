"""Step 10: the two front-ends (LLM front-end, lookup front-end) on the step-9 sets, for measured rollouts.

Usage: python scripts/text_fixes/make_frontend_sets.py [--sets de2 de3 it2 it3]      (env llm or the remote llmvenv)
  --sets: only these sets (step 11: the new German/Italian Goal sets); tasks.json and mapping.json are merged, not
  overwritten.

Sets: noisy Goal instructions (noise1-3, three draws each: typos, speech style, both) and the Spatial/Object
translations (spatial_/object_ de, fr, zh). Front-ends exactly as in steps 5A/5B, all 40 LIBERO training sentences
as candidates:
  lookup  nearest training sentence, paraphrase-multilingual-MiniLM-L12-v2, no reject (make_lookup_sets.py)
  llm     Qwen3.5-4B 4-bit, prompt v3, copy answer (llm_select.py); "none" = refused, task not rolled out (success 0)
Writes data/instructions/frontend_sets/<front-end>_<set>.json = {task id: sentence the robot receives} (accepted
tasks only), tasks.json = {<front-end>_<set>: [accepted task ids]} for the run queue, and mapping.json (per
sentence: chosen sentence, correct = the target task's own training sentence of that suite).
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import llm_select as L  # noqa: E402
from lookup import lookup  # noqa: E402

SETS = {f"noise{k}{d}": "libero_goal" for k in (1, 2, 3) for d in ("", "_d2", "_d3")}
SETS |= {f"{s}_{lang}": f"libero_{s}" for s in ("spatial", "object") for lang in ("de", "fr", "zh")}
LOOKUP_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OUT = Path("data/instructions/frontend_sets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", help="set names in data/instructions/sets (default: the step-10 sets)")
    names = ap.parse_args().sets
    sets = {n: ("libero_" + n.split("_")[0] if n.startswith(("spatial_", "object_")) else "libero_goal")
            for n in names} if names else SETS
    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    cands = [s for suite in train.values() for s in suite]
    data = {n: json.loads(Path(f"data/instructions/sets/{n}.json").read_text()) for n in sets}
    picks = {}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = AutoTokenizer.from_pretrained(LOOKUP_MODEL), AutoModel.from_pretrained(LOOKUP_MODEL).to(dev).eval()
    for n, s in data.items():
        ids = sorted(s, key=int)
        idx, _ = lookup([s[i] for i in ids], cands, tok, model, dev)
        picks[f"lookup_{n}"] = {i: cands[j] for i, j in zip(ids, idx)}
    del model
    torch.cuda.empty_cache()

    L.ANSWER, L.SYSTEM_TEXT = "text", L.SYSTEM_TEXT_V3
    tok, model = L.load("Qwen/Qwen3.5-4B", "4bit", "cuda")
    for n, s in data.items():
        picks[f"llm_{n}"] = {}
        for i in sorted(s, key=int):
            idx, _ = L.parse(L.answer(tok, model, cands, s[i]), len(cands), cands)
            picks[f"llm_{n}"][i] = None if idx is None else cands[idx]

    OUT.mkdir(parents=True, exist_ok=True)
    old = lambda f: json.loads((OUT / f).read_text()) if names and (OUT / f).exists() else {}  # noqa: E731
    tasks, mapping = old("tasks.json"), old("mapping.json")
    for key, p in picks.items():
        n = key.split("_", 1)[1]
        target = train[sets[n]]
        acc = {i: v for i, v in sorted(p.items(), key=lambda kv: int(kv[0])) if v is not None}
        (OUT / f"{key}.json").write_text(json.dumps(acc, indent=1, ensure_ascii=False) + "\n")
        tasks[key] = [int(i) for i in acc]
        mapping[key] = [{"task": int(i), "test": data[n][i], "chosen": v, "correct": v == target[int(i)]}
                        for i, v in sorted(p.items(), key=lambda kv: int(kv[0]))]
        ok = sum(m["correct"] for m in mapping[key])
        print(f"{key:22s} correct {ok}/10, refused {10 - len(acc)}/10" + "".join(
            f"\n   {m['task']}: {m['test']!r} -> {m['chosen']!r}" for m in mapping[key] if not m["correct"]))
    (OUT / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n")
    (OUT / "mapping.json").write_text(json.dumps(mapping, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
