"""Step 13: test sentences that neither we nor an LLM like ours wrote. LIBERO-Para (independent authors, written by
Gemini 2.5 Pro, human-checked sample) machine-translated with OPUS-MT (Helsinki-NLP Marian models trained on
parallel corpora; not an LLM) into German, Italian, French and Chinese.

Usage: python scripts/text_fixes/make_mt_sets.py [--device cuda]      (any env with transformers + sentencepiece)

Writes
  data/instructions/mt/libero_para_test_<lang>.json   [{task, type, text}] for the 3762 test paraphrases
  data/instructions/sets/mt_<lp set>_<lang>.json      {task id: sentence} for the four LIBERO-Para rollout sets
Greedy decoding, no post-editing, no review (the point is that nobody on our side touched the text).
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

LANGS = ("de", "it", "fr", "zh")
PARA = Path("data/instructions/libero_para")


def translate(texts, lang, device, bs=64):
    name = f"Helsinki-NLP/opus-mt-en-{lang}"
    tok, model = MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        batch = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            gen = model.generate(**batch, num_beams=1, max_new_tokens=128)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    dev = ap.parse_args().device
    test = json.loads((PARA / "test.json").read_text())
    rsets = {f.stem: json.loads(f.read_text()) for f in sorted((PARA / "rollout_sets").glob("lp_*.json"))}
    Path("data/instructions/mt").mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        tr = translate([r["text"] for r in test], lang, dev)
        rows = [{"task": r["task"], "type": r["type"], "text": t} for r, t in zip(test, tr)]
        Path(f"data/instructions/mt/libero_para_test_{lang}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=0) + "\n")
        for name, s in rsets.items():
            ids = sorted(s, key=int)
            t = translate([s[i] for i in ids], lang, dev)
            Path(f"data/instructions/sets/mt_{name}_{lang}.json").write_text(
                json.dumps(dict(zip(ids, t)), ensure_ascii=False, indent=1) + "\n")
        print(lang, "done; e.g.", rows[0]["text"])


if __name__ == "__main__":
    main()
