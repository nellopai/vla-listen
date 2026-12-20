"""Step 3a: nearest-training-instruction lookup. Retrieval accuracy per instruction set (laptop, no simulator).

Usage: python scripts/text_fixes/lookup.py --model sentence-transformers/all-MiniLM-L6-v2 [--candidates goal|all] [--device cuda]

For every instruction in data/instructions/sets/*.json (task id -> text), find the most similar training
instruction (cosine similarity of sentence embeddings) and check whether it is the training instruction of the
same LIBERO-Goal task. A correct match gives the policy exactly its training string, i.e. the `original` episode
(step 2: identical to the baseline), so lookup success ~= baseline success x retrieval accuracy.

Candidates: --candidates goal  -> the 10 LIBERO-Goal sentences (uses knowledge of the evaluation suite)
            --candidates all   -> all 40 LIBERO sentences the checkpoint was trained on (deployment setting)
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

SETS = ["para1", "para2", "para3", "de", "it"]


@torch.no_grad()
def embed(texts, tok, model, device):
    """Return one L2-normalised embedding per text, shape (len(texts), dim).

    Mean pooling over real tokens only (Sentence-BERT): padding positions enter neither the sum nor the count,
    otherwise a short sentence padded to the batch's longest one would be pulled towards the padding vectors.
    """
    batch = tok(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    hidden = model(**batch).last_hidden_state  # (batch, tokens, dim)
    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # (batch, tokens, 1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return torch.nn.functional.normalize(pooled, dim=-1)


def lookup(queries, cands, tok, model, device):
    """Index into cands of the nearest candidate for each query, and the best and second-best similarity.

    The gap between the top-2 similarities is what a reject option would threshold later.
    """
    sim = embed(queries, tok, model, device) @ embed(cands, tok, model, device).T  # cosine, queries x cands
    top = torch.topk(sim, k=2, dim=1)
    return top.indices[:, 0].tolist(), top.values.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--candidates", choices=["goal", "all"], default="goal")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    cands = goal if args.candidates == "goal" else [s for suite in train.values() for s in suite]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(args.device).eval()

    print(f"model {args.model}, {len(cands)} candidates, device {args.device}\n")
    print(f"{'set':6s} {'correct':>8s}   wrong matches (task: query -> chosen)")
    for name in SETS:
        s = json.loads(Path(f"data/instructions/sets/{name}.json").read_text())
        ids = sorted(int(k) for k in s)
        queries = [s[str(i)] for i in ids]
        idx, top2 = lookup(queries, cands, tok, model, args.device)
        hits = [cands[j] == goal[i] for i, j in zip(ids, idx)]
        print(f"{name:6s} {sum(hits):4d}/{len(ids)}")
        for i, j, h, q, (s1, s2) in zip(ids, idx, hits, queries, top2):
            if not h:
                print(f"         {i}: {q!r} -> {cands[j]!r}  (sim {s1:.2f}, 2nd {s2:.2f})")


if __name__ == "__main__":
    main()
