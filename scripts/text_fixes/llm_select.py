"""Step 5B: a small local LLM selects the intended training instruction (or "none"); laptop, no simulator.

Usage:
  python scripts/text_fixes/llm_select.py --model Qwen/Qwen3.5-4B --quant 4bit --split dev     # prompt tuning
  python scripts/text_fixes/llm_select.py --model Qwen/Qwen3.5-4B --quant 4bit --split test    # once, fixed prompt
  python scripts/text_fixes/llm_select.py --model ... --latency [--device cpu]                 # 100 warm calls
  python scripts/text_fixes/llm_select.py --backend llamacpp --server http://127.0.0.1:8080 --latency [--no-cache]
      CPU comparison (2026-12-23): same prompt text (HF chat template), model run by a local llama-server
      (llama.cpp, 4-bit GGUF converted from the same checkpoint); see notes/05 and scripts/text_fixes/llamacpp_cpu.sh.

Plan fixed in notes/05-remaining-experiments.md (B): prompt = the numbered list of candidate instructions + the
user's instruction; answer = a number or "none"; greedy decoding, thinking off; the answer is parsed strictly
(anything but a valid number or "none" counts as "none", and is counted separately as "invalid").

Candidates: --candidates all (the 40 LIBERO instructions the checkpoint was trained on; deployment setting, as the
lookup) or goal (the scene's 10 LIBERO-Goal tasks; for the comparison with the language gate of step 6).

Sets: dev = LIBERO-Para dev (120 EN) + DE/IT dev translations (30 + 30) + nonsense dev (10 x 3 languages);
test = para1-3, de, it, fr1-3, zh1-3, LIBERO-Para test (3762), nonsense test (20 x 3 languages).
Per sentence results go to results/llm/<model>_<candidates>_<split>.jsonl; the summary uses the step-2 per-task
baseline for the expected success (correct = baseline success of that task, none or wrong = 0), as the lookup.
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASELINE = [1.00, 1.00, 0.88, 0.74, 0.98, 0.94, 0.58, 1.00, 0.96, 0.76]  # step 2, per LIBERO-Goal task
PARA = Path("data/instructions/libero_para")
OUT = Path("results/llm")

SYSTEM_TEXT_V3 = (  # version 3 (dev): v1 refused renamed objects; v2 refused when similar tasks existed
    "You translate a user's request into a command for a kitchen robot. The robot can only do the tasks listed "
    "below, exactly as written. The request may be in any language. It may be polite, indirect or a question, and "
    "it may call an object by another name, a synonym or a more specific description; that is still the same "
    "object. Choose the one task the user most likely means and answer by copying it word for word. Answer none "
    "only if the request is not a task, clearly asks for an object or action that appears in none of the tasks "
    "(not just another word for one of them), or does not say which object or place is meant. If several tasks "
    "look similar, pick the closest one. Answer with the copied task or "
    "the word none only."
)

SYSTEM_TEXT_V4 = (  # version 4 (post hoc, tuned on dev incl. ambiguous_dev.json): explicit rule for vague requests
    SYSTEM_TEXT_V3.replace(" Answer with the copied task or the word none only.", "")
    + " A request is vague, and the answer is none, when it uses words like it, this, that, there or the other one "
    "without naming the object, when it names an object but not where it should go, or when it could mean two or "
    "more different tasks (for example a drawer without saying which one). Answer with the copied task or the "
    "word none only."
)
SYSTEM_TEXT = SYSTEM_TEXT_V3

SYSTEM = (
    "You translate a user's request into a command for a kitchen robot. The robot can only do the numbered tasks "
    "listed below, exactly as written. The request may be in any language and may use other words. Answer with "
    "the number of the task the user wants. If the request does not ask for exactly one of these tasks (another "
    "object, an impossible action, not a task, or unclear which task), answer none. Answer with the number or "
    "the word none only."
)


ANSWER = "number"  # set from --answer: "number" (plan) or "text" (copy the task; chosen on dev, see notes/05)


def prompt(cands, request):
    if ANSWER == "text":
        tasks = "\n".join(f"- {c}" for c in cands)
        return [{"role": "system", "content": SYSTEM_TEXT},
                {"role": "user", "content": f"Tasks:\n{tasks}\n\nRequest: {request}"}]
    tasks = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(cands))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Tasks:\n{tasks}\n\nRequest: {request}"}]


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower().strip("\"'`-* ").rstrip("."))


def parse(text, n, cands=None):
    t = text.strip().lower().rstrip(".")
    if ANSWER == "text":
        if norm(text) == "none":
            return None, False
        hits = [i for i, c in enumerate(cands) if norm(c) == norm(text)]
        return (hits[0], False) if hits else (None, True)  # only an exact copy counts
    if t == "none":
        return None, False
    if re.fullmatch(r"\d+", t) and 1 <= int(t) <= n:
        return int(t) - 1, False
    return None, True  # invalid answer -> treated as none


def load(model_name, quant, device):
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = {"dtype": torch.bfloat16 if device == "cuda" else torch.float32}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device, **kw).eval()
    return tok, model


class LlamaServer:
    """Stand-in for the HF model: sends the already formatted prompt text to llama-server's /completion."""
    device = torch.device("cpu")

    def __init__(self, url, cache):
        self.url, self.cache = url.rstrip("/") + "/completion", cache

    def complete(self, text, n_predict):
        body = {"prompt": text, "n_predict": n_predict, "temperature": 0, "top_k": 1, "cache_prompt": self.cache}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())["content"]


@torch.no_grad()
def answer(tok, model, cands, request):
    text = tok.apply_chat_template(prompt(cands, request), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    if isinstance(model, LlamaServer):
        return model.complete(text, 6 if ANSWER == "number" else 32)
    ids = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=6 if ANSWER == "number" else 32, do_sample=False, temperature=None, top_p=None, top_k=None)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def sets(split, goal):
    """name -> list of (task or None for invalid items, text, group)."""
    s = {}
    if split == "dev":
        dev = json.loads((PARA / "dev.json").read_text())
        tr = json.loads((PARA / "dev_translations.json").read_text())["items"]
        s["dev_en"] = [(r["task"], r["text"], "valid") for r in dev]
        s["dev_de"] = [(r["task"], r["de"], "valid") for r in tr]
        s["dev_it"] = [(r["task"], r["it"], "valid") for r in tr]
        inv = json.loads(Path("data/instructions/nonsense.json").read_text())["dev"]
        inv += json.loads(Path("data/instructions/ambiguous_dev.json").read_text())["dev"]  # prompt v4 tuning
    elif split == "mt":  # step 13: LIBERO-Para test, machine-translated with OPUS-MT (make_mt_sets.py)
        for lang in ("de", "it", "fr", "zh"):
            rows = json.loads(Path(f"data/instructions/mt/libero_para_test_{lang}.json").read_text())
            s[f"mt_lp_{lang}"] = [(r["task"], r["text"], "valid") for r in rows]
        inv = json.loads(Path("data/instructions/nonsense.json").read_text())["test"]
    else:
        for name in ("para1", "para2", "para3", "de", "it", "fr1", "fr2", "fr3", "zh1", "zh2", "zh3"):
            d = json.loads(Path(f"data/instructions/sets/{name}.json").read_text())
            s[name] = [(int(k), v, "valid") for k, v in d.items()]
        t = json.loads((PARA / "test.json").read_text())
        s["libero_para_test"] = [(r["task"], r["text"], "valid") for r in t]
        inv = json.loads(Path("data/instructions/nonsense.json").read_text())["test"]
    s["invalid"] = [(None, r[lang], r["group"]) for r in inv for lang in ("en", "de", "it")]
    return s


def latency(tok, model, cands, n=100):
    req = "metti la scodella sul piano cottura"
    reqs = [req] * n
    if isinstance(model, LlamaServer):  # prompt cache: a repeated request would be fully cached; use distinct ones
        tr = json.loads((PARA / "dev_translations.json").read_text())["items"]
        mix = [r["text"] for r in json.loads((PARA / "dev.json").read_text())] + [r[k] for r in tr for k in ("de", "it")]
        reqs = np.random.default_rng(0).permutation(mix)[:n].tolist()
    for _ in range(5):
        answer(tok, model, cands, req)
    ts = []
    for req in reqs:
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        answer(tok, model, cands, req)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return np.median(ts), np.percentile(ts, 95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--candidates", choices=["all", "goal", "libero"], default="all",
                    help="all: the 40 training sentences; goal: the scene's 10; libero (step 12): the 40 plus the "
                         "LIBERO-90 sentences, 112 distinct")
    ap.add_argument("--split", choices=["dev", "test", "mt"], default="dev")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--answer", choices=["number", "text"], default="number")
    ap.add_argument("--prompt", choices=["v3", "v4"], default="v3", help="copy-answer prompt version")
    ap.add_argument("--skip", default="", help="comma-separated sets to leave out, e.g. libero_para_test")
    ap.add_argument("--backend", choices=["hf", "llamacpp"], default="hf")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="llama-server URL (--backend llamacpp)")
    ap.add_argument("--no-cache", action="store_true", help="llamacpp: no prompt (prefix) cache reuse")
    ap.add_argument("--tag", default="", help="llamacpp: name of the run, e.g. q4km-cpu-t6")
    ap.add_argument("--limit", type=int, default=0, help="first N sentences per set (smoke test)")
    args = ap.parse_args()
    global ANSWER, SYSTEM_TEXT
    ANSWER = args.answer
    SYSTEM_TEXT = SYSTEM_TEXT_V4 if args.prompt == "v4" else SYSTEM_TEXT_V3

    train = json.loads(Path("data/instructions/libero_train.json").read_text())
    goal = train["libero_goal"]
    cands = goal if args.candidates == "goal" else [s for suite in train.values() for s in suite]
    if args.candidates == "libero":  # step 12: more candidates (LIBERO-90 sentences not among the 40)
        cands += [s for s in dict.fromkeys(json.loads(Path("data/instructions/libero90.json").read_text())) if s not in cands]
    t0 = time.perf_counter()
    if args.backend == "llamacpp":  # the server holds the model; load time not measured here
        tok, model, args.device = AutoTokenizer.from_pretrained(args.model), LlamaServer(args.server, not args.no_cache), "cpu"
    else:
        tok, model = load(args.model, args.quant, args.device)
    load_s = time.perf_counter() - t0
    mem = torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else float("nan")
    tag = f"{args.model.split('/')[-1]}{'-4bit' if args.quant == '4bit' else ''}_{args.candidates}_{args.answer}{'_v4' if args.prompt == 'v4' else ''}"
    if args.backend == "llamacpp":
        tag = f"{args.model.split('/')[-1]}-llamacpp-{args.tag or 'q4km'}{'-nocache' if args.no_cache else ''}_{args.candidates}_{args.answer}{'_v4' if args.prompt == 'v4' else ''}"
    print(f"{tag}: load {load_s:.1f} s, GPU memory {mem:.2f} GB, device {args.device}")

    if args.latency:
        med, p95 = latency(tok, model, cands)
        print(f"latency per instruction ({args.device}, warm, 100 calls): median {med:.0f} ms, p95 {p95:.0f} ms")
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "latency.csv", "a") as f:
            f.write(f"{tag},{args.device},{load_s:.1f},{med:.1f},{p95:.1f}\n")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, items in sets(args.split, goal).items():
        if name in args.skip.split(","):
            continue
        for task, text, group in items[: args.limit or None]:
            raw = answer(tok, model, cands, text)
            idx, invalid = parse(raw, len(cands), cands)
            chosen = goal.index(cands[idx]) if idx is not None and cands[idx] in goal else (-1 if idx is not None else None)
            rows.append({"set": name, "group": group, "task": task, "text": text, "raw": raw, "invalid": invalid,
                         "chosen_goal_task": chosen, "chosen": None if idx is None else cands[idx]})
    (OUT / f"{tag}_{args.split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    print(f"\n{'set':18s} {'n':>5s} {'correct':>8s} {'wrong':>6s} {'none':>6s} {'invalid':>8s}  {'exp. success':>12s}")
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    for name, rs in by.items():
        if name == "invalid":
            continue
        ok = np.array([r["chosen_goal_task"] == r["task"] for r in rs])
        none = np.array([r["chosen"] is None for r in rs])
        succ = 100 * np.mean([BASELINE[r["task"]] * o for r, o in zip(rs, ok)])
        print(f"{name:18s} {len(rs):5d} {100 * ok.mean():7.1f}% {100 * (~ok & ~none).mean():5.1f}% "
              f"{100 * none.mean():5.1f}% {100 * np.mean([r['invalid'] for r in rs]):7.1f}%  {succ:11.1f}%")
    inv = by["invalid"]
    print("\ninvalid requests refused (answered none):")
    for g in ("not_in_scene", "nonsense", "ambiguous"):
        rs = [r for r in inv if r["group"] == g]
        print(f"  {g:13s} {100 * np.mean([r['chosen'] is None for r in rs]):5.0f}% (n={len(rs)})")
    print(f"  {'all':13s} {100 * np.mean([r['chosen'] is None for r in inv]):5.0f}% (n={len(inv)})")


if __name__ == "__main__":
    main()
