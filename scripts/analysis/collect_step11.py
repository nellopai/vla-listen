"""Step 11: two more policies (SmolVLA trained on LIBERO-Plus, pi0.5) and more German/Italian sentences.

Usage: python scripts/analysis/collect_step11.py [--no-fetch]      (from the repo root)

Run names in files: lplus = lerobot/smolvla_libero_plus, pi05 = lerobot/pi05-libero, official = original model,
aug = paraphrase-trained, codeaug = encoder model, multi = translation-trained; <policy>_llm / official_lookup = the
policy on the sentence the LLM / lookup front-end returned (refused tasks are not rolled out and score 0).
German and Italian now have three sets each (de/it from step 2 with 50 episodes per task, de2/de3/it2/it3 with 25);
a language's value is the mean of its three sets. Tests (post hoc): per policy, LLM front-end - the policy alone on
all non-English sets pooled (paraphrases, 4 languages, 9 noisy sets; same episodes), paired bootstrap over episodes
(one checkpoint), Holm over the two policies.
Writes results/step11_runs.csv and results/step11.csv.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from collect_step4 import bootstrap, holm  # noqa: E402

RUNS, EVAL = Path("results/runs"), Path("outputs/eval")
REMOTE = "sysgen@192.168.188.155:vla-listen-run/repo/outputs/eval/"
GROUPS = {"training sentence": ["original"], "empty": ["empty"], "English paraphrases": ["para1", "para2", "para3"],
          "German": ["de", "de2", "de3"], "Italian": ["it", "it2", "it3"], "French": ["fr1", "fr2", "fr3"],
          "Chinese": ["zh1", "zh2", "zh3"], "typos": ["noise1", "noise1_d2", "noise1_d3"],
          "speech style": ["noise2", "noise2_d2", "noise2_d3"], "both": ["noise3", "noise3_d2", "noise3_d3"]}
NON_EN = [s for g in ("English paraphrases", "German", "Italian", "French", "Chinese", "typos", "speech style", "both")
          for s in GROUPS[g]]
POLICIES = {"lplus": "SmolVLA, LIBERO-Plus", "pi05": "pi0.5"}
SEEDS = (1000, 2000, 3000)


def fetch():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=eval_info.json", "--exclude=*", REMOTE, f"{EVAL}/"],
                   check=True)
    for d in EVAL.iterdir():
        new = d.name.startswith(("lplus", "pi05")) or any(f"_goal_{s}_" in d.name for s in ("de2", "de3", "it2", "it3"))
        if new and "smoke" not in d.name and (d / "eval_info.json").exists():
            shutil.copy(d / "eval_info.json", RUNS / f"{d.name}.json")


def find(prefix, cond):
    for n in (25, 50):
        hits = sorted(RUNS.glob(f"{prefix}_goal_{cond}_n{n}.json")) + sorted(RUNS.glob(f"{prefix}_goal_{cond}_n{n}_t*.json"))
        if hits:
            return hits[0]
    if prefix == "official" and (RUNS / f"goal_{cond}_n50.json").exists():  # step-2 naming of the original model
        return RUNS / f"goal_{cond}_n50.json"
    return None


def episodes(prefix, cond, n=25):
    """10 tasks x the first n episodes (25: comparable across sets); refused tasks are 0."""
    f = find(prefix, cond)
    if f is None:
        return None
    a = np.zeros((10, n))
    for t in json.loads(f.read_text())["per_task"]:
        a[int(t["task_id"])] = t["metrics"]["successes"][:n]
    return a


def pc(prefix, cond):
    """success over all episodes of the run (50 per task for the step-2 sets), refused tasks 0"""
    f = find(prefix, cond)
    if f is None:
        return None
    per = json.loads(f.read_text())["per_task"]
    n = len(per[0]["metrics"]["successes"])
    return 100 * sum(sum(t["metrics"]["successes"]) for t in per) / (10 * n)


def group(prefixes, sets):
    v = [pc(p, s) for p in prefixes for s in sets]
    return None if None in v else float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    if not ap.parse_args().no_fetch:
        fetch()

    rows = []
    print(f"{'':26s}" + "".join(f"{g[:8]:>9s}" for g in GROUPS))
    for p, name in list(POLICIES.items()) + [(f"{p}_llm", f"{n} + LLM front-end") for p, n in POLICIES.items()]:
        cells = [group([p], s) for s in GROUPS.values()]
        rows += [{"policy": name, "set": g, "pc_success": "" if c is None else round(c, 1)} for g, c in zip(GROUPS, cells)]
        print(f"{name:26s}" + "".join(f"{'-':>9s}" if c is None else f"{c:9.1f}" for c in cells))

    print("\nGerman / Italian with three sets each (set 1 / set 2 / set 3 = mean)")
    arms = {"original model": ["official"], "paraphrase-trained": [f"aug_s{s}" for s in SEEDS],
            "encoder model": [f"codeaug_s{s}" for s in SEEDS], "translation-trained": [f"multi_s{s}" for s in SEEDS],
            "LLM front-end": ["official_llm"], "lookup front-end": ["official_lookup"],
            "SmolVLA, LIBERO-Plus": ["lplus"], "pi0.5": ["pi05"]}
    old_fe = {"LLM front-end": {"de": 88.4, "it": 75.0}, "lookup front-end": {"de": 40.4, "it": 51.8}}  # step 5
    for name, pre in arms.items():
        out = []
        for lang in ("de", "it"):
            per = [old_fe[name][lang] if name in old_fe and s == lang else group(pre, [s])
                   for s in (lang, f"{lang}2", f"{lang}3")]
            out.append(" / ".join(f"{x:4.1f}" for x in per) + f" = {np.mean(per):4.1f}")
            rows.append({"policy": name, "set": {"de": "German (3 sets)", "it": "Italian (3 sets)"}[lang],
                         "pc_success": round(float(np.mean(per)), 1)})
        print(f"  {name:22s} DE {out[0]} | IT {out[1]}")
    with open("results/step11_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "set", "pc_success"])
        w.writeheader()
        w.writerows(rows)

    tests = []
    for p, name in POLICIES.items():
        a = np.concatenate([episodes(f"{p}_llm", s).ravel() for s in NON_EN])[None]
        b = np.concatenate([episodes(p, s).ravel() for s in NON_EN])[None]
        d, lo, hi, pv = bootstrap(a, b)
        tests.append({"policy": name, "comparison": "LLM front-end - policy alone", "sets": "paraphrases, 4 languages, "
                      "9 noisy sets", "diff": round(100 * d, 1), "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1),
                      "p": pv})
    holm(tests)
    print("\nTests (post hoc, paired bootstrap over episodes, Holm)")
    for t in tests:
        print(f"  {t['policy']:22s} {t['comparison']}: {t['diff']:+.1f} [{t['ci_lo']:+.1f}, {t['ci_hi']:+.1f}] "
              f"p_holm {t['p_holm']:.4f}")
    with open("results/step11.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        w.writerows(tests)


if __name__ == "__main__":
    main()
