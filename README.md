# vla-listen

**Making a small VLA robust to how you phrase the task.** Small vision-language-action (VLA) policies such as
SmolVLA fail when the instruction is reworded (recent work: 72% to 4.5% success under paraphrases on LIBERO). We
keep the policy fixed and work on the text side: we compare cheap fixes (nearest-training-instruction lookup with a
sentence-embedding model, a small local LLM that rewrites the instruction, and fine-tuning on paraphrased
instructions) on paraphrased and multilingual instructions, with several training seeds, paired tests and the
latency each fix adds on a laptop GPU.

Follow-up to [pusht-vla](https://github.com/nellopai/pusht-vla)
([arXiv:2612.05650](https://arxiv.org/abs/2612.05650)), which found that SmolVLA fine-tuned on PushT collapses
without its training instruction (0% success with an empty instruction) even though the task has a single, fixed
instruction.

## Results so far

SmolVLA fine-tuned on LIBERO (official checkpoint `lerobot/smolvla_libero`), LIBERO-Goal, 10 tasks x 50 episodes
per condition, fixed initial states (episodes paired across conditions), one checkpoint. Only the instruction text
changes.

| instruction | success | 95% CI |
|---|---|---|
| training instruction (baseline) | 88.4% | [85.3, 90.9] |
| English paraphrases (3 sets) | 40.2% / 25.0% / 21.0% | [36.0, 44.6] / [21.4, 29.0] / [17.7, 24.8] |
| German | 0.4% | [0.1, 1.4] |
| Italian | 0.2% | [0.0, 1.1] |
| empty | 0.0% | [0.0, 0.8] |
| another task's instruction | 0.0% on the episode's task; **the named task is done in 90.2%** | |

All drops are significant (exact McNemar test against the baseline, Holm-corrected, p < 1e-56). The policy does
what a training sentence says, even the wrong one, but one changed word can break it: "please put the bowl on top
of the cabinet" drops that task from 98% to 22%. Details and per-task results: `notes/02-instructions.md`,
per-episode data in `results/runs/`.

**Fine-tuning on paraphrases** (step 4): the official checkpoint trained 5000 more steps with 8 English paraphrases
per LIBERO-Goal task mixed in (`aug`) vs the same training with the original sentences only (`ctrl`), 3 seeds each.

| instruction | ctrl | aug | aug - ctrl, 95% CI |
|---|---|---|---|
| English paraphrases (3 sets pooled, unseen) | 31.0% | 55.6% | **+24.6** [+21.8, +27.4] |
| training instruction | 87.9% | 84.8% | -3.1 [-6.1, -0.1], n.s. after Holm |
| German | 0.0% | 0.4% | +0.4 [+0.0, +1.0] |
| Italian | 0.3% | 2.1% | +1.8 [+0.7, +2.9] |

Hierarchical paired bootstrap over seeds and episodes; primary p < 1e-3 after Holm. Paraphrase training nearly
doubles success on unseen paraphrases but leaves a large gap, and does not transfer to other languages. The
remaining failures are not about unknown words: "turn the stove on, please" reaches 25% although "please turn on the
stove" was trained. Details: `notes/04-paraphrase-training.md`.

**Instruction lookup** (step 3, no rollouts needed): a sentence-embedding model maps the user's instruction to the
nearest training instruction. A correct match gives the policy exactly its training sentence, so expected success
follows from step 2; with a reject option the robot asks to rephrase when unsure (thresholds tuned on separate dev
sentences). Multilingual model `paraphrase-multilingual-MiniLM-L12-v2`, all 40 LIBERO instructions as candidates:

| instruction set | correct match | wrong task, no reject | wrong task, with reject | asks to rephrase |
|---|---|---|---|---|
| our English paraphrases (30) | 100% | 0% | 0% | 3% |
| [LIBERO-Para](https://huggingface.co/datasets/HAI-Lab/LIBERO-Para) test split (3762) | 79% | 21% | 1.3% | 43% |
| German (10) | 50% | 50% | 0% | 80% |
| Italian (10) | 60% | 40% | 10% | 50% |

Rewording the action is almost free for the lookup (98% on LIBERO-Para); renamed objects ("vessel", "hob") are
what breaks it. Details: `notes/03-test-time-fixes.md`.

**Multilingual code input** (plan step 5): a frozen multilingual sentence encoder (LaBSE) turns the instruction into 4
"code tokens" that replace SmolVLA's word embeddings; only a small adapter is trained, with the same English data
and recipe as `aug`. Compared with training on German/Italian translations (`multi`). 3 seeds per arm:

| instruction | ctrl | aug (EN paraphrases) | multi (DE/IT translations) | **codeaug** (code input, EN only) |
|---|---|---|---|---|
| training instruction | 87.9% | 84.8% | 78.9% | 80.3% |
| English paraphrases (ours) | 31.0% | 55.6% | 32.6% | **72.9%** |
| German / Italian | 0.0 / 0.3% | 0.4 / 2.1% | 43.0 / 19.0% | **63.2 / 57.3%** |
| LIBERO-Para (4 rollout sets) | 16.7% | 38.1% | 22.6% | **51.5%** |

codeaug - aug on German + Italian: **+59.0** [+55.8, +62.1] (primary, Holm p < 1e-3); on English paraphrases +17.3,
on LIBERO-Para +13.9, on the training sentence -4.5 [-8.0, -1.2]. Trained on English only, the policy follows
German and Italian instructions zero-shot. The measured lookup (official checkpoint rolled out with the sentence
the lookup returns) matches its estimate on every set, and a wrong match never succeeded (0/650 episodes). A
training-free language gate on the same encoder refuses gibberish and ambiguous requests but not sensible requests
about objects that are not in the scene. Details: `notes/05-remaining-experiments.md`, `notes/06-code-input.md`.

## Setup

**Model:** SmolVLA (`lerobot/smolvla_base`, 450M parameters), fine-tuned with [LeRobot](https://huggingface.co/docs/lerobot); steps 2 and 4 start from the official LIBERO checkpoint `lerobot/smolvla_libero`.
**Benchmark:** LIBERO-Goal (one scene, several tasks: only the instruction says which); PushT results from the first study as a single-task reference.
**Hardware:** everything fits on an NVIDIA RTX 4060 Laptop GPU (8 GB; the policy needs ~1 GB), checked with short
runs on the laptop. On the laptop under WSL the simulator renders on the CPU, which makes rollouts slow (~13 s per
episode with 8 parallel environments), so the full rollouts run on an NVIDIA GPU with 48 GB (~2 s per episode).
Latency of the text-side fixes is measured on the laptop.

## Plan

| Step | What | Status |
|---|---|---|
| 0 | Literature: what is known about VLA robustness to instruction changes; find the open angle | done (`notes/00-literature.md`) |
| 1 | LIBERO-Goal: setup, reproduce the SmolVLA baseline, check it runs on the laptop GPU (8 GB) (go/no-go) | done: 88.4% (`notes/01-libero-setup.md`) |
| 2 | Instruction sets: paraphrases, German, Italian, plus empty and wrong-task instructions as a short reproduction | done: paraphrases 21-40%, German/Italian ~0%, wrong task: named task done in 90% (`notes/02-instructions.md`) |
| 3 | Test-time fixes: nearest-instruction lookup (with a reject option) and a small local LLM that selects the intended instruction; success and added latency | lookup done and measured in rollouts (`notes/03-test-time-fixes.md`, `notes/05-remaining-experiments.md`); LLM selection and latency next |
| 4 | Training fix: fine-tune on paraphrased instructions, 3 seeds per arm | done: paraphrases 31% -> 56%, no transfer to German/Italian (`notes/04-paraphrase-training.md`); translated instructions: German/Italian 31% (`notes/05-remaining-experiments.md`) |
| 5 | Multilingual code input: a frozen multilingual encoder (LaBSE) feeds 4 code tokens into SmolVLA in place of the word embeddings, trained on English only; plus a language gate that refuses nonsense before inference | done: German/Italian 1% -> 60% zero-shot, paraphrases 56% -> 73%; gate evaluated (`notes/06-code-input.md`) |
| 6 | Write-up | |

Evaluation follows the first study: fixed start positions, three training seeds for headline configurations,
paired significance tests with Holm correction.

## Repository layout

```
data/instructions/      training sentences (libero_train.json), step-4 training paraphrases, test sets (sets/),
                        LIBERO-Para dev/test split, German/Italian dev translations, rollout sets (libero_para/)
scripts/eval/           rollouts: baseline, instruction conditions, LIBERO-Para sets (remote GPU)
scripts/train/          step 4: paraphrase fine-tuning, run queue, unattended start, leak check
scripts/text_fixes/     lookup, reject thresholds, language gate, LIBERO-Para extraction (laptop, no simulator)
scripts/code_input/     step 6: multilingual encoders, code-input patch for SmolVLA, encoder screening
scripts/analysis/       results tables and significance tests from results/runs/
results/                per-episode results (runs/) and summary tables (*.csv)
notes/                  one note per step: plan, decisions, predictions, results
```

## Reproduce

Environment: conda env with Python 3.12 and LeRobot 0.7.0 with the `libero` and `smolvla` extras; exact versions in
`requirements-lock.txt`. Run everything from the repository root. Rollout scripts take a GPU index and write to
`outputs/` (not committed); the analysis scripts read the copies in `results/runs/`.

1. Baseline and instruction conditions (step 2): `bash scripts/eval/run_baseline.sh`,
   `bash scripts/eval/run_instructions.sh <condition>`, then `python scripts/analysis/collect_instructions.py`.
2. Paraphrase fine-tuning (step 4): `python scripts/train/check_train_paraphrases.py`, then
   `GPU=0 bash scripts/train/run_step4.sh aug_s1000 ctrl_s1000 ...` (trains and evaluates each run), then
   `python scripts/analysis/collect_step4.py`.
3. Lookup (step 3): `python scripts/text_fixes/extract_libero_para.py` (after downloading LIBERO-Para, see the
   script), `python scripts/text_fixes/lookup.py --model <model> --candidates all`,
   `python scripts/text_fixes/lookup_reject.py`.
4. Translated training, measured lookup, code input (steps 5-6): `CONDA_SH=... bash scripts/train/start_step5.sh` on
   the GPU machine, then `python scripts/analysis/collect_step5.py`; language gate:
   `python scripts/text_fixes/gate.py --encoder labse`.

## License

Code and our instruction sets: MIT (`LICENSE`). Sentences from LIBERO-Para (`data/instructions/libero_para/`): MIT,
by their authors (see the LICENSE file in that folder).
