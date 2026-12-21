"""Step 6: language gate. Refuses an instruction before inference when it does not name a task of this scene.

Usage: python scripts/text_fixes/gate.py [--encoder labse|minilm] [--cost 5]

No training: the gate embeds the instruction with a frozen multilingual encoder (scripts/code_input/encoders.py)
and compares it with the scene's task list (the 10 LIBERO-Goal training sentences). It refuses ("please rephrase")
when either rule fires, the same two rules as the step-3 reject option (scripts/text_fixes/lookup_reject.py):
  - best < T_ABS:            not close to any task of this scene (out of scope, nonsense)
  - best - second < T_GAP:   two tasks about equally close (ambiguous)
An accepted instruction is mapped to its nearest task, so the gate is also the lookup: the policy then receives
the training sentence of that task.

Thresholds are chosen on dev only: valid dev sentences (LIBERO-Para dev, 120 EN, plus 30 DE and 30 IT
translations) and the dev part of data/instructions/nonsense.json (10 items x EN/DE/IT). Grid search maximising
  correct accepted - COST x (valid sentence accepted as the wrong task + invalid sentence accepted)
i.e. any action the user did not ask for counts COST times as bad as a refusal (default 5, as in step 3).
Then the fixed thresholds are applied once to the test sets: the nonsense test part (20 items x 3 languages, by
group and language) and the valid test sets para1-3, de, it (step 2) and the LIBERO-Para test split.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "code_input"))
from encoders import encode  # noqa: E402

BASELINE = [1.00, 1.00, 0.88, 0.74, 0.98, 0.94, 0.58, 1.00, 0.96, 0.76]  # step 2, per LIBERO-Goal task
PARA = Path("data/instructions/libero_para")
LANGS = ("en", "de", "it")


def scores(texts, goal_emb, encoder, device):
    """Per text: nearest task id, best similarity, gap to the second best."""
    top = torch.topk(encode(encoder, texts, device) @ goal_emb.T, k=2, dim=1)
    v = top.values.cpu().numpy()
    return top.indices[:, 0].cpu().numpy(), v[:, 0], v[:, 0] - v[:, 1]


def accepted(best, gap, t):
    return (best >= t[0]) & (gap >= t[1])


def valid_sets():
    sets = {}
    for name in ("para1", "para2", "para3", "de", "it"):
        s = json.loads(Path(f"data/instructions/sets/{name}.json").read_text())
        sets[name] = ([int(k) for k in s], list(s.values()))
    t = json.loads((PARA / "test.json").read_text())
    sets["libero_para_test"] = ([r["task"] for r in t], [r["text"] for r in t])
    return sets


def invalid(split):
    items = json.loads(Path("data/instructions/nonsense.json").read_text())[split]
    return [(r["group"], r["kind"], lang, r[lang]) for r in items for lang in LANGS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="labse")
    ap.add_argument("--cost", type=float, default=5.0)
    ap.add_argument("--show", action="store_true", help="print every invalid test item and the gate's decision")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    goal = json.loads(Path("data/instructions/libero_train.json").read_text())["libero_goal"]
    g = encode(args.encoder, goal, device)

    # dev: valid and invalid
    dev = json.loads((PARA / "dev.json").read_text())
    tr = json.loads((PARA / "dev_translations.json").read_text())["items"]
    v_task = np.array([r["task"] for r in dev] + [r["task"] for r in tr] * 2)
    v = scores([r["text"] for r in dev] + [r["de"] for r in tr] + [r["it"] for r in tr], g, args.encoder, device)
    inv_dev = invalid("dev")
    i = scores([x[3] for x in inv_dev], g, args.encoder, device)

    best_u, t = -1e9, None
    for t_abs in np.arange(0.0, 0.95, 0.01):
        for t_gap in np.arange(0.0, 0.30, 0.005):
            tt = (t_abs, t_gap)
            va, ia = accepted(v[1], v[2], tt), accepted(i[1], i[2], tt)
            ok = va & (v[0] == v_task)
            u = ok.sum() - args.cost * ((va & ~ok).sum() + ia.sum())
            if u > best_u + 1e-9:
                best_u, t = u, (round(t_abs, 3), round(t_gap, 3))
    print(f"encoder {args.encoder}, 10 candidates (LIBERO-Goal), cost {args.cost:g}")
    print(f"chosen on dev: T_ABS = {t[0]}, T_GAP = {t[1]}")
    va, ia = accepted(v[1], v[2], t), accepted(i[1], i[2], t)
    print(f"dev: valid refused {100 * (~va).mean():.1f}% (n={len(va)}), "
          f"valid accepted as wrong task {100 * (va & (v[0] != v_task)).mean():.1f}%, "
          f"invalid refused {100 * (~ia).mean():.1f}% (n={len(ia)})")

    # test: invalid, by group and language
    inv = invalid("test")
    task, best, gap = scores([x[3] for x in inv], g, args.encoder, device)
    ref = ~accepted(best, gap, t)
    by = defaultdict(list)
    for (grp, _, lang, _), r in zip(inv, ref):
        by[(grp, lang)].append(r)
        by[(grp, "all")].append(r)
        by[("all", lang)].append(r)
        by[("all", "all")].append(r)
    print(f"\nInvalid test items refused (n per cell = items in that group x language):")
    print(f"{'group':14s} " + " ".join(f"{c:>12s}" for c in (*LANGS, "all")))
    for grp in ("not_in_scene", "nonsense", "ambiguous", "all"):
        print(f"{grp:14s} " + " ".join(
            f"{100 * np.mean(by[(grp, c)]):6.0f}% ({len(by[(grp, c)]):2d})" for c in (*LANGS, "all")))
    if args.show:
        print()
        for (grp, kind, lang, text), r, k, b, d in zip(inv, ref, task, best, gap):
            print(f"  {'REFUSED ' if r else 'accepted'} {grp:12s} {lang} sim {b:.2f} gap {d:.2f}  "
                  f"{text!r}" + ("" if r else f" -> {goal[k]!r}"))

    # test: valid sets
    print(f"\nValid test sets:")
    print(f"{'set':18s} {'n':>5s} {'refused':>8s} {'correct':>8s} {'wrong':>6s}  {'exp. success':>12s}")
    for name, (tasks, texts) in valid_sets().items():
        tasks = np.array(tasks)
        k, b, d = scores(texts, g, args.encoder, device)
        acc = accepted(b, d, t)
        ok = acc & (k == tasks)
        succ = 100 * (np.array([BASELINE[x] for x in tasks]) * ok).mean()
        print(f"{name:18s} {len(tasks):5d} {100 * (~acc).mean():7.1f}% {100 * ok.mean():7.1f}% "
              f"{100 * (acc & ~ok).mean():5.1f}%  {succ:11.1f}%")
    print("\ncorrect / wrong = accepted as the right / a wrong task, % of all sentences; exp. success = step-2 "
          "per-task baseline when correct, 0 when refused or wrong.")


if __name__ == "__main__":
    main()
