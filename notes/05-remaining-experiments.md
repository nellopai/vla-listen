# Step 5: remaining experiments before the write-up (plan, 2026-12-20)

**Status: plan.** Analyses below are fixed before any of these results. Order: A and B first (complete step 3),
then C and D together on the next day. Running at the time of writing: rollouts of the official checkpoint and
the six step-4 models on four LIBERO-Para sets (`scripts/eval/run_lp_rollouts.sh`, see step 3).

The paper's main table, which these experiments fill:

| fix | English paraphrases (ours) | LIBERO-Para (independent) | German | Italian | wrong actions | added latency | cost |
|---|---|---|---|---|---|---|---|
| none | step 2 | running | step 2 | step 2 | - | 0 | 0 |
| paraphrase training (EN) | step 4 | running | step 4 | step 4 | - | 0 | 6 GPU-h per seed |
| translated training (DE/IT) | C | C | C | C | - | 0 | 6 GPU-h per seed |
| diverse paraphrase training | D | D | D | D | - | 0 | 6 GPU-h per seed |
| lookup | **A** (estimate now) | **A** | **A** | **A** | A | B | none |
| lookup + reject | A | A | A | A | A | B | none |
| LLM selection | **B** | B | B | B | B | B | none |

## A. Measured lookup success (remote, ~3 h, no training)

Why: lookup success is now an estimate (correct match = the `original` episode; wrong match assumed 0%). The
assumption is tested in step 2 only for LIBERO-Goal sentences; with 40 candidates a wrong match can be a sentence
from another suite ("pick up the milk and place it in the basket"), never run in this scene.

How: for each test set (para1-3, de, it, and the four LIBERO-Para rollout sets) write the sentence the lookup
returns (multilingual model, 40 candidates, no reject) as an instruction file and roll out the official checkpoint
with it, same seeds and initial states as before (50 episodes per task for the step-2 sets, 25 for LIBERO-Para).

Analysis: measured vs estimated success per set (they must agree exactly on correctly matched tasks; this is a
check of the pipeline); success of wrongly matched tasks (expected ~0%). Lookup + reject is then computed from the
measured episodes (rejected = 0 success, no action).

## B. LLM selection (laptop for the small model and latency; remote for a larger one; no simulator)

Why: the lookup fails on renamed objects ("vessel", "hob"); an LLM can reason that a vessel in this scene is
probably the bowl. Selection (pick one of the known instructions, or "none") keeps the policy on its training
strings and has a built-in reject option.

How: prompt = list of the 40 LIBERO instructions (numbered) + the user's instruction; answer = a number or "none";
greedy decoding, output parsed strictly (anything else = "none"). Models (IDs and licences to check on the Hub
before use): one 3-4B multilingual instruct model on the laptop (candidates: Qwen3.5-4B, Gemma 3 4B, SmolLM3-3B),
and one 7-9B model of the same family on the remote GPU for the size effect. Prompt tuned on the dev sentences only
(LIBERO-Para dev, German and Italian dev translations).

Measurements: accuracy, wrong-task rate and "none" rate on all test sets (as for the lookup); latency on the laptop,
GPU and CPU, warm, median and p95 over 100 calls, model load time separately; also for the lookup.

Analysis: paired per sentence against the lookup (exact McNemar on correct vs not, per set; Holm over the sets).

## C. Training with translated instructions (remote, 3 runs, ~11 h together with D)

Why: the lookup handles German and Italian; does training do the same? Without this arm the comparison
"training vs lookup on other languages" is unfair to training (step 4 trained English only).

How: as step 4 (`aug`), but the replacement pool per LIBERO-Goal task is 4 German + 4 Italian translations of the
training sentence (written by Claude; Italian reviewed by the author; German not reviewed unless a speaker is
found), P_ORIG 0.5, seeds 1000/2000/3000. Leak check against the German and Italian test sets (same rule as
`check_train_paraphrases.py`, word sets within each language). Evaluated on original, para1-3, de, it and the
LIBERO-Para rollout sets.

Analysis (fixed now): primary `multi` vs `ctrl` on de and it pooled (hierarchical paired bootstrap); secondary with
Holm: `multi` vs `ctrl` on original, `multi` vs `aug` on para1-3 (does training on languages cost English
robustness?).

## D. More varied paraphrases in training (replaced by step 6, not run)

**Not run:** on 2026-12-20 the author replaced D with the code-input runs of step 6 (`notes/06-code-input.md`); the
pool `train_paraphrases_diverse.json` stays in the repo. Original plan kept below for the record.

Why: step 4 left half of the paraphrases failing, and the failures were not unknown words but unseen sentence
forms ("turn the stove on, please" 25% although "please turn on the stove" was trained). The author's hypothesis:
8 paraphrases per task cover too narrow a range of forms.

How: as step 4, with 32 paraphrases per task covering a fixed list of forms written down before drafting them
(imperative with synonyms, word-order variants, questions, need statements, indirect statements, two-step
descriptions, polite add-ons at the start and end), English only. Not taken from LIBERO-Para (it is a test set);
leak check against our test sets and the LIBERO-Para test split (no training sentence within Jaccard 0.75 of a test
sentence unless the original already is).

Analysis (fixed now): primary `div` vs `aug` on para1-3 pooled plus the LIBERO-Para rollout sets (does diversity
help beyond the number of training sentences?); secondary with Holm: `div` vs `aug` on original, de, it.
Caveat to state: 32 vs 8 confounds diversity with quantity; a cleaner design (32 near-duplicates of 8 forms) is not
planned.

## Predictions (author, before any result)

| experiment | question | prediction |
|---|---|---|
| A | measured lookup success vs estimate on LIBERO-Para | |
| A | success when the lookup picks a sentence from another suite | |
| B | LLM selection vs lookup on LIBERO-Para (renamed objects) | better on English, worse on the other languages |
| B | LLM latency on the laptop GPU, per instruction | slower than the lookup |
| B | LLM refuses requests about objects not in the scene ("ketchup in the fridge") | yes |
| C | translated training on German/Italian (ctrl ~0%) | |
| D | diverse training on our paraphrases (aug 56%) and on LIBERO-Para | |

## Schedule

- 2026-12-20 evening: A on the remote after the running LIBERO-Para queue (~18:30); B on the laptop.
- 2026-12-20: training data for C (translations) and D (32 paraphrases per task) written and leak-checked; the
  Italian translations reviewed by the author before C starts.
- C and D together, 6 runs on the two GPUs, started automatically right after A (~20:15 on 2026-12-20, author's
  decision: no waiting for the next day) by `scripts/train/start_step5.sh`. Per run ~4.8 h (training ~1.2 h, six
  step-2 sets ~2.5 h, four LIBERO-Para sets ~1.1 h), three runs per GPU: done around 10:00 on 2026-12-21 if nothing
  waits. Final queue order (D replaced by step 6, translated runs first): GPU 0 multi_s1000, multi_s3000,
  codeaug_s2000; GPU 1 multi_s2000, codeaug_s1000, codeaug_s3000; done around 15:00 on 2026-12-21. The
  `multi` runs wait (up to 16 h) until the Italian translations in `train_translations.json` are marked as
  reviewed; the first one is due around 01:00, so an unreviewed file delays GPU 1. The machine is shared: the start
  check (30 GB free per GPU) stays, and other users' jobs can delay the queue.
- A (2026-12-20): starts automatically when the LIBERO-Para queue has finished (~18:30), ~1.6 h on two GPUs.

## Leak check of all pools against all evaluated sets (2026-12-20, before any step-5 result)

`scripts/train/check_train_paraphrases.py --pool ...` now covers para1-3, de, it and the four LIBERO-Para rollout
sets, with German and Italian compared within their language. Results: translations 0 of 80 leak; diverse pool 0 of
320 after replacing 3 sentences; the step-4 pool (written before LIBERO-Para was used here) overlaps by chance with
one LIBERO-Para rollout sentence: "cream cheese in the bowl" ~ "The cream cheese belongs in the bowl" (lp_act,
task 6). **Fixed now:** comparisons of `aug` with any arm on the LIBERO-Para sets are reported without lp_act task 6
(and with it, as a sensitivity check).

## Results C and A (2026-12-21, `scripts/analysis/collect_step5.py`)

**C (multi, 3 seeds):** de 43.0%, it 19.0% (ctrl 0.0 / 0.3). Primary multi - ctrl on de+it +30.9 [+28.3, +33.5],
Holm p 3e-4. Costs: original -8.9 vs ctrl [-12.7, -5.3]; para1-3 -23.0 vs aug (multi saw no English paraphrases,
32.6% = ctrl level). The author predicted ~35% on de/it: measured 31%. German > Italian although the Italian
translations were reviewed by a native speaker (not investigated yet).

**A (measured lookup, official checkpoint, MiniLM, 40 candidates):** measured success equals the estimate within
2.4 points on every set (para1-3 88.4%, de 40.4%, it 51.8%, LIBERO-Para sets 51-90%). Wrongly matched tasks: 0/650
episodes successful, also when the chosen sentence came from another suite. Lookup + reject (step-3 thresholds):
de 15.6%, it 35.4%, LIBERO-Para sets 36-90%.
Pipeline check not exact: on correctly matched tasks 96.0% of episodes are identical to the `original` run (100% on
para1-3, 90-93% elsewhere), so rollouts are not bit-reproducible across runs with a different set of sentences;
the means agree. Cause (checked 2026-12-21): the run is seeded once, and SmolVLA draws its flow-matching noise
from the global RNG, so a task's episodes depend on how many random numbers the earlier tasks used (episode lengths
differ between success and failure). On de and it, every correctly matched task before the first wrong match is
100% identical to `original`, every later one differs (78-96%; tasks that always succeed agree anyway). The
LIBERO-Para sets (25 episodes) are compared with the first 25 of a 50-episode run, so the stream differs from the
second task on. Consequence: episodes are paired by initial state, not by noise; the paired bootstrap stays valid
(the noise adds variance, no bias), but per-episode identity is only expected for identical runs.

B predictions given by the author on 2026-12-21 at ~10:45, before any LLM output was seen.
