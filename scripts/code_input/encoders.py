"""Frozen multilingual sentence encoders for the code input, each with its own pooling, using transformers only.

The pooling follows each model's published sentence-transformers configuration (checked on the model cards):
  - mean pooling:  paraphrase-multilingual-MiniLM-L12-v2, paraphrase-multilingual-mpnet-base-v2
  - mean pooling with the "query: " prefix:  intfloat/multilingual-e5-small, intfloat/multilingual-e5-base
  - CLS pooling:  BAAI/bge-m3 (dense embedding)
  - CLS pooling + Dense(768->768, tanh), the model's 2_Dense layer:  sentence-transformers/LaBSE
  - mean pooling, English only (control):  sentence-transformers/all-mpnet-base-v2
All outputs are L2-normalised, so a dot product is the cosine similarity.
"""

import torch
from torch import nn

ENCODERS = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "mean", ""),
    "mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "mean", ""),
    "e5-small": ("intfloat/multilingual-e5-small", "mean", "query: "),
    "e5-base": ("intfloat/multilingual-e5-base", "mean", "query: "),
    "bge-m3": ("BAAI/bge-m3", "cls", ""),
    "labse": ("sentence-transformers/LaBSE", "cls_dense", ""),
    # English-only control for the mechanism ablation (step 7): same output size as LaBSE, not multilingual
    "mpnet-en": ("sentence-transformers/all-mpnet-base-v2", "mean", ""),
}
_cache = {}


def _load(name, device):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    repo, pooling, prefix = ENCODERS[name]
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(device).eval()
    dense = None
    if pooling == "cls_dense":
        w = load_file(hf_hub_download(repo, "2_Dense/model.safetensors"))
        dense = nn.Linear(w["linear.weight"].shape[1], w["linear.weight"].shape[0])
        dense.load_state_dict({"weight": w["linear.weight"], "bias": w["linear.bias"]})
        dense = dense.to(device).eval()
    for m in (model, dense):
        if m is not None:
            for p in m.parameters():
                p.requires_grad_(False)
    return tok, model, dense, pooling, prefix


def dim(name):
    return {"minilm": 384, "mpnet": 768, "e5-small": 384, "e5-base": 768, "bge-m3": 1024, "labse": 768, "mpnet-en": 768}[name]


@torch.no_grad()
def encode(name, texts, device, batch=64):
    if (name, device) not in _cache:
        _cache[(name, device)] = _load(name, device)
    tok, model, dense, pooling, prefix = _cache[(name, device)]
    out = []
    for i in range(0, len(texts), batch):
        b = tok([prefix + t for t in texts[i:i + batch]], padding=True, truncation=True, max_length=128,
                return_tensors="pt").to(device)
        h = model(**b).last_hidden_state
        if pooling == "mean":
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        else:
            e = h[:, 0]
            if dense is not None:
                e = torch.tanh(dense(e))
        out.append(nn.functional.normalize(e, dim=-1).float())
    return torch.cat(out)
