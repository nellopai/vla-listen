# vla-listen

**Does a small robot policy understand the instruction, or only recognise it?** We test SmolVLA, a 450M
vision-language-action model, on LIBERO-Goal: one kitchen scene, ten tasks, and only the sentence says which. We
compare cheap fixes on the text side, with three training seeds and paired significance tests.

![Same Italian instruction, same start: left, SmolVLA fine-tuned on English paraphrases times out; right, with a frozen multilingual sentence encoder it puts the bowl on the stove](media/it_side_by_side.gif)

## Key findings

- **SmolVLA recognises sentences, it does not understand them.** 88% with the training sentence, 21-40% when it is
  reworded, 0% in German or Italian; given another task's sentence, it does that task (90%).
- **Training on paraphrases helps English only:** 31% -> 56% on unseen English paraphrases, still ~1% in German
  and Italian. Training on German and Italian translations reaches 31% there.
- **Looking up the nearest training sentence** (no training, a sentence-embedding model) is the best fix for
  English rewording, but maps 40-50% of the German and Italian sentences to the wrong task.
- **A small local LLM that picks the intended training sentence** (Qwen3.5-4B, 4-bit, 3 GB) handles German,
  Italian, French and Chinese almost perfectly and refuses most requests about objects that are not in the scene,
  but costs ~1 s per instruction and says "I don't know" more often on English rewording. **Combined with the
  code-input policy as fallback it is the best system on every set** (LIBERO-Para 80%).
- **A frozen multilingual sentence encoder as the language input** (LaBSE, a small adapter trained on the same
  English data): **German, Italian, French and Chinese 0% -> 54-66% zero-shot**, English paraphrases 73%, at -4.5
  points on the training sentence. French and Chinese played no part in choosing the encoder.
- **The multilingual training of the encoder is the cause:** the same setup with an English-only encoder stays at
  ~1% in all four languages, while it does as well on English paraphrases.
- **It carries over to other suites:** on LIBERO-Object German/French/Chinese reach 84-85% (English 89%), on
  LIBERO-Spatial 47-74%, while the original and paraphrase-trained models stay at 1-30%. Both suites fail without
  the instruction (0-2%), so they do test language.
- **A single typo breaks SmolVLA:** one misspelled word per sentence drops it from 88% to 16%, typos plus speech
  style to 4-6% (three random draws). The encoder input keeps 44-46% (+38 points); the LLM front-end restores
  87-90%. Training on German/Italian translations does not transfer to French/Chinese (~4%); the encoder input
  does (54-66%).
- **The problem is not specific to one checkpoint:** SmolVLA trained on LIBERO-Plus (varied instructions) is as
  brittle (0-1% in other languages, 21% on paraphrases), and pi0.5 (~3B) is more robust to typos but still 5-10%
  in other languages. The same LLM front-end, untouched, brings both to 82-95%.
- **A cascade keeps the LLM's accuracy at about half the cost:** the lookup answers when it is confident, the LLM
  only otherwise. As good as the LLM alone on every set, better on LIBERO-Para (78% vs 69% correct). Smaller LLMs
  (2B, 0.8B) do not work: 4B is the minimum.

## Main results

Success (%), LIBERO-Goal, 500 episodes per set (250 for LIBERO-Para sets); trained rows are means over 3 seeds.

| fix | training sentence | English paraphrases | [LIBERO-Para](https://huggingface.co/datasets/HAI-Lab/LIBERO-Para) | German | Italian | French | Chinese |
|---|---|---|---|---|---|---|---|
| none (official checkpoint) | 88.4 | 28.7 | 14.8 | 0.4 | 0.2 | 0.4 | 0.1 |
| paraphrase training (English) | 84.8 | 55.6 | 38.1 | 0.4 | 2.1 | 1.4 | 0.7 |
| training on translations (German, Italian) | 78.9 | 32.6 | 22.6 | 43.0 | 19.0 | 4.4 | 3.5 |
| lookup: nearest training sentence | 88.4* | 88.4 | 70.9 | 40.4 | 51.8 | 70.4 | 90.4 |
| LLM picks the training sentence (Qwen3.5-4B, local)† | 88.4* | 85.4 | 69.0 | **88.4** | **75.0** | **90.5** | **90.4** |
| LLM, and the code-input policy when the LLM is unsure‡ | 88.4* | 88.1 | **80.0** | **88.4** | **75.0** | **90.5** | **90.4** |
| **multilingual code input** (English training only) | 80.3 | 72.9 | 51.5 | **63.2** | **57.3** | **54.3** | **66.3** |
| code input with an English-only encoder (ablation) | 79.5 | 75.4 | – | 1.6 | 0.5 | 2.0 | 1.3 |

\* the training sentence maps to itself. † official checkpoint on the sentence the LLM returns; a refused request
scores 0; ~1.1 s per instruction on the laptop GPU. ‡ computed from the same rollouts: when the LLM answers "none",
the raw sentence goes to the code-input policy (best success, but it also acts on requests the LLM would refuse). English paraphrases: our 3 sets of 10 (the lookup matches all 30, so this
column flatters it); LIBERO-Para: 4 sets of an independent paraphrase benchmark. Code input vs paraphrase training
on German + Italian: +59.0 points [95% CI +55.8, +62.1]; on the held-out French + Chinese: +59.2 [+56.6, +61.8];
multilingual vs English-only encoder on all four languages: +58.9 [+56.7, +60.9]; all Holm p < 0.001. French and
Chinese: 30 sentences each, 250 episodes per set. All tables, tests, the language gate and
the lookup with a reject option: **[RESULTS.md](RESULTS.md)**.

Follow-up to [pusht-vla](https://github.com/nellopai/pusht-vla) ([arXiv:2612.05650](https://arxiv.org/abs/2612.05650)),
where SmolVLA on PushT collapsed without its training instruction although the task never changes.

## Setup

**Model:** SmolVLA (`lerobot/smolvla_base`, 450M parameters), fine-tuned with [LeRobot](https://huggingface.co/docs/lerobot); steps 2 and 4 start from the official LIBERO checkpoint `lerobot/smolvla_libero`.
**Benchmark:** LIBERO-Goal (one scene, several tasks: only the instruction says which); PushT results from the first study as a single-task reference.
**Hardware:** everything fits on an NVIDIA RTX 4060 Laptop GPU (8 GB; the policy needs ~1 GB), checked with short
runs on the laptop. On the laptop under WSL the simulator renders on the CPU, which makes rollouts slow (~13 s per
episode with 8 parallel environments), so the full rollouts run on an NVIDIA GPU with 48 GB (~2 s per episode).
Latency of the text-side fixes is measured on the laptop.

## Status

- **Done:** diagnosis (step 2), lookup with reject option (step 3), paraphrase training (step 4), training on
  translations, measured lookup and a small local LLM that selects the instruction (step 5), multilingual code input
  and language gate (step 6), held-out languages French and Chinese and the English-only encoder ablation (step 7).
- **Also done:** encoder variants and LIBERO-Object (step 8); other suites, noisy input and what the robot does instead
  (step 9); LLM on the laptop CPU.
- **Also done:** step 10, noise over three draws, front-ends on noise and other suites, cascade, smaller LLMs.
- **Also done:** step 11, two more policies (SmolVLA LIBERO-Plus, pi0.5) and three sentence sets for German and Italian.
- **Next:** write-up.

Literature and how this work relates to it: `notes/00-literature.md`. Plans, predictions and decisions per step:
`notes/`.

## Repository layout

```
data/instructions/      training sentences (libero_train.json), step-4 training paraphrases, test sets (sets/),
                        LIBERO-Para dev/test split, German/Italian dev translations, rollout sets (libero_para/)
scripts/eval/           rollouts: baseline, instruction conditions, LIBERO-Para sets (remote GPU)
scripts/train/          step 4: paraphrase fine-tuning, run queue, unattended start, leak check
scripts/text_fixes/     lookup, reject thresholds, language gate, LIBERO-Para extraction (laptop, no simulator)
scripts/code_input/     multilingual encoders, code-input patch for SmolVLA, encoder screening
scripts/analysis/       results tables and significance tests from results/runs/
results/                per-episode results (runs/) and summary tables (*.csv)
media/                  GIF in this README (made with scripts/analysis/make_it_gif.py)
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
