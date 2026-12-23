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

## B: LLM selection, prompt chosen on dev (2026-12-21)

Script `scripts/text_fixes/llm_select.py`, env `llm` (clone of `lerobot` + bitsandbytes, flash-linear-attention;
`causal-conv1d` did not build, so Qwen3.5's convolution runs a slower reference kernel: latency is pessimistic).
Models (Hub checked 2026-12-21, Apache-2.0, 201 languages): Qwen3.5-2B (bf16, 3.5 GB) and Qwen3.5-4B (4-bit NF4,
3.1 GB) on the laptop; Qwen3.5-9B on the remote GPU still to do. 40 candidates, greedy, thinking off.

**Deviation from the plan:** the plan asked for a task number. On dev the models confused list positions (2B:
"put the bowl on the stove" = no. 22 answered as "2", a LIBERO-Spatial task; 27% wrong tasks on English). Changed
before any test run to copying the chosen task word for word; only an exact copy (case and punctuation ignored)
counts, anything else = none ("invalid"). Same strictness, the output is still one of the 40 training sentences.

Dev results (correct / wrong / none, %; invalid requests refused):

| model, prompt | EN dev (120) | DE dev (30) | IT dev (30) | invalid refused (30) |
|---|---|---|---|---|
| 2B, number, v1 | 32 / 27 / 41 | 27 / 30 / 43 | 30 / 27 / 43 | 70% |
| 2B, copy, v1 | 34 / 8 / 58 | 23 / 20 / 57 | 40 / 33 / 27 | 60% |
| 4B, number, v1 | 40 / 3 / 58 | 77 / 0 / 23 | 63 / 17 / 20 | 87% |
| 4B, copy, v1 | 55 / 2 / 43 | 73 / 7 / 20 | 73 / 10 / 17 | 73% |
| 4B, copy, v2 (synonyms are the same object) | 58 / 0 / 43 | 87 / 3 / 10 | 77 / 7 / 17 | 73% |
| **4B, copy, v3 (final)** | **67 / 0 / 33** | **87 / 3 / 10** | **77 / 7 / 17** | **73%** |

v1 refused renamed objects ("put the basin on top of the cupboard") as "another object"; v2 says that synonyms and
more specific descriptions are the same object (no example words, to avoid giving the model LIBERO-Para's
vocabulary); v3 drops "fits several tasks equally" (it fired on near-duplicates from other suites, "pick up the
bowl and put it on the stove" -> none) for "does not say which object or place". Three prompt versions in total,
all on dev; the test split is run once with v3 and the 4B model.

## B results (2026-12-21, test split run once, Qwen3.5-4B 4-bit, prompt v3, `results/step5b.csv`)

Selection with 40 candidates, correct / wrong task / none (%), paired with the lookup (MiniLM, 40 candidates):

| set | LLM | lookup | lookup + reject |
|---|---|---|---|
| para1-3 (30) | 97 / 0 / 3 | 100 / 0 | 97 / 0 / 3 |
| German (10) | 100 / 0 / 0 | 50 / 50 | 20 / 0 / 80 |
| Italian (10) | 80 / 20 / 0 | 60 / 40 | 40 / 10 / 50 |
| French fr1-3 (30) | 100 / 0 / 0 | 80 / 20 | 20 / 0 / 80 |
| Chinese zh1-3 (30) | 100 / 0 / 0 | 100 / 0 | 77 / 0 / 23 |
| LIBERO-Para test (3762) | 69.4 / 3.6 / 27.0 | 79.3 / 20.7 | 55.4 / 1.3 / 43.3 |

Exact McNemar on "correct", LLM vs lookup without reject, Holm over 12 sets: only LIBERO-Para significant (lookup
right and LLM not: 749 sentences; the reverse: 379; Holm p 2e-27), mostly because the LLM says "none" where the
lookup guesses right. The small sets (10 sentences) cannot reach significance. Against the lookup with reject (the
fair "may refuse" comparison): more correct (69 vs 55%) at a similar wrong rate (3.6 vs 1.3%).

Expected success (step-2 per-task baseline; the estimate matched rollouts for the lookup, see A): our paraphrases
85.1%, German 88.4%, Italian 75.0%, French and Chinese 88.4%, LIBERO-Para 4 rollout sets 69.5% (lookup 69.3%
estimated), LIBERO-Para test 62.3% (lookup 69.6%, lookup + reject 49.1%).

Invalid requests refused: with 40 candidates 73% (milk/basket and moka-pot requests are real tasks of other LIBERO
suites, so accepting them is right in that setting); **with the scene's 10 tasks: not_in_scene 87%, nonsense 79%,
ambiguous 58%, all 77%** (LaBSE gate 7 / 82 / 100%, 67%). The LLM accepts the empty instruction (picks a task) and
some impossible ones ("piega il fornello" -> turn on the stove); an empty-string rule would fix the first.

Latency on the laptop (warm, 100 calls, per instruction): Qwen3.5-4B 4-bit 1145 ms median (p95 1262), Qwen3.5-2B
817 ms; lookup MiniLM 8 ms (GPU) / 9 ms (CPU), LaBSE 7 / 19 ms. The LLM runs once per instruction, not per control
step, so 1 s is a pause before the robot moves, not a slower control loop. Pessimistic: causal-conv1d kernel missing.

Against the author's predictions: "better on English, worse on the other languages" -> the reverse: on LIBERO-Para
fewer correct (69 vs 79%) but far fewer wrong tasks (3.6 vs 20.7%), on other languages clearly better (German
100 vs 50%). "Slower": yes, ~1.1 s vs ~10 ms. "Refuses ketchup in the fridge": yes (in both candidate settings).

## B: empty-instruction rule and refusal statistics (2026-12-21, post hoc, `scripts/analysis/compare_gates.py`)

Rule added after the test run (post hoc, deterministic, no tuning): an empty or whitespace-only instruction is
refused without calling the LLM. It changes only the 3 empty test items. All methods with the scene's 10 tasks:

| method | not_in_scene (15) | nonsense (33) | ambiguous (12) | all invalid (60) | valid handled correctly (110) | valid wrongly refused |
|---|---|---|---|---|---|---|
| LLM + rule | 87 [62, 96] | 88 [73, 95] | 58 [32, 81] | 82 [70, 89] | 99.1 | 0.0 |
| LLM, no rule | 87 | 79 | 58 | 77 | 99.1 | 0.0 |
| LaBSE gate | 7 [1, 30] | 82 [66, 91] | 100 [76, 100] | 67 [54, 77] | 89.1 | 10.9 |
| MiniLM gate | 100 [80, 100] | 94 [80, 98] | 92 [65, 99] | 95 [86, 98] | 54.5 | 44.5 |

(% refused, Wilson 95% intervals; valid = our paraphrases, de, it, fr1-3, zh1-3.) Exact McNemar, Holm over four:
on valid sentences the LLM is better than both gates (+10.0 vs LaBSE, p 0.003; +44.5 vs MiniLM, p 2e-13); on
invalid refusals the differences are not significant with 60 items (vs LaBSE +15, cluster-bootstrap CI over the
20 items [-7, +37], p 0.09; vs MiniLM -13, [-25, -2], p 0.08). Reading: the MiniLM gate refuses more invalid
requests only because it refuses almost half of the valid ones; the LLM is the only method that accepts nearly all
valid sentences and still refuses most invalid ones, with its weak spot on ambiguous requests (58%).

## B: prompt v4 for ambiguous requests (2026-12-21, post hoc, decided before the v4 test run)

v3 refused only 58% of ambiguous test requests, and the dev set had only 6 ambiguous items, so a new dev set was
written (`data/instructions/ambiguous_dev.json`, 10 items x EN/DE/IT, distinct from the test items). v4 adds an
explicit rule for vague requests (pronouns without an object, object without a place, could mean several tasks).
Dev, 10 candidates (correct / wrong / none on valid; refused on invalid):

| prompt | EN dev | DE dev | IT dev | ambiguous (36) | all invalid (60) | utility (correct - 5 x (wrong + invalid accepted)) |
|---|---|---|---|---|---|---|
| v3 | 85 / 1 / 14 | 97 / 0 / 3 | 93 / 0 / 7 | 53% | 65% | 49 |
| v4 | 70 / 1 / 29 | 90 / 3 / 7 | 87 / 0 / 13 | 72% | 77% | 57 |

Decision rule (the gate's, cost 5) picks v4. v4 is run once on the test split (10 and 40 candidates). Reporting:
v3 stays the pre-specified result; v4 is reported as a post-hoc second run, with the trade-off stated (v4 refuses
more vague requests and more valid English rewordings, like a stricter gate threshold).

**v4 test results (2026-12-21, the declared second run):**

| | v3 (pre-specified) | v4 (post hoc) |
|---|---|---|
| 10 candidates: ambiguous / all invalid refused | 58 / 77% (82% with empty rule) | **100 / 85%** |
| 10 candidates: valid sentences correct (110) | 99.1% | 98.2% |
| 40 candidates: LIBERO-Para test correct / wrong / none | 69.4 / 3.6 / 27.0 | 62.8 / 3.5 / 33.7 |
| 40 candidates: ambiguous / all invalid refused | 67 / 73% | 75 / 75% |

v4 behaves like a stricter threshold: it refuses every ambiguous request in the scene setting, at the price of
6.6 points fewer accepted LIBERO-Para rewordings (more "none", wrong tasks unchanged). Paper: v3 is the main
result; v4 shows that the LLM's refusal behaviour can be steered by the prompt, with the same trade-off as a gate.

LLM on the laptop CPU (2026-12-21, Qwen3.5-2B, fp32, env lerobot without the GPU kernels, warm, 100 calls): median
6615 ms per instruction (p95 6761). The 4-bit 4B model cannot run on the CPU (bitsandbytes). This CPU number is
pessimistic (PyTorch fp32, reference kernels, no quantization); an optimised CPU runtime (llama.cpp, 4-bit) is
measured below. The lookup and the code input run on the CPU in 9-19 ms.

## B measured: rollouts of the LLM-selected sentences (2026-12-22, `scripts/analysis/collect_llm_rollouts.py`)

Official checkpoint, sentence returned by Qwen3.5-4B (prompt v3, 40 candidates); refused tasks score 0.
Measured = estimate within 2 points on every set (LIBERO-Para mean 69.0 vs 69.5 estimated): the per-task baseline
transfers, as for the lookup. Combined system "LLM first; if it answers none, the raw sentence goes to codeaug"
(computed from the two rollout sets, separate episodes):

| | LLM | LLM -> codeaug | codeaug | lookup |
|---|---|---|---|---|
| English paraphrases | 85.4 | 88.1 | 72.9 | 88.4 |
| LIBERO-Para | 69.0 | **80.0** [78.3, 81.8] | 51.5 | 70.9 |
| German / Italian | 88.4 / 75.0 | 88.4 / 75.0 | 63.2 / 57.3 | 40.4 / 51.8 |
| French / Chinese | 90.5 / 90.4 | 90.5 / 90.4 | 54.3 / 66.3 | - |

The fallback is the best system on every set, but it gives up the LLM's refusals: an invalid request the LLM refuses
would be executed by codeaug. Two operating points: LLM alone (safe, asks to rephrase) or LLM -> codeaug (most
successes). Behind the LLM the official checkpoint is the right policy (88.4 on the training sentence vs 80.3).
Post hoc: the fallback was decided after the rollouts, from data already collected.

## B: LLM on the laptop CPU with llama.cpp (2026-12-23, `scripts/text_fixes/llamacpp_cpu.sh`)

Fair CPU number instead of PyTorch fp32. llama.cpp (CPU build, commit 15dd768), checkpoints converted from the same
HF snapshots and quantized to Q4_K_M; same prompt text (HF chat template, v3, copy answer). Intel Core Ultra 7 155H,
14 threads (best of 6/8/14/22 in llama-bench), WSL2, on mains power, Windows power plan "Balanced". 100 warm calls
with 100 distinct dev requests (EN/DE/IT), so the prompt cache can only reuse the fixed task list. A first run was
discarded (laptop slept, then ran on battery: ~25% slower).

| model (Q4_K_M, CPU) | 40 candidates, no cache | 40 candidates, prompt cache | 10 scene candidates, cache |
|---|---|---|---|
| Qwen3.5-4B | 5925 ms (p95 6399) | 4198 ms (p95 4570) | 2677 ms (p95 2979) |
| Qwen3.5-2B | 2385 ms (p95 2862) | 1775 ms (p95 2090) | 1030 ms (p95 1128) |
| *PyTorch fp32 2B (before)* | *6615 ms* | | |

Time is mostly prompt reading (~110 tokens/s for the 4B, 733-token prompt); the answer (~7 tokens) adds ~0.5 s.
The cache saves only ~30%: Qwen3.5 is a hybrid (linear-attention layers), and llama.cpp restores the recurrent
state only from a checkpoint (~225 tokens into the prompt), so the rest of the task list is recomputed.

Does the quantization change the answers? 4B Q4_K_M on the test sets without LIBERO-Para (110 valid, 60 invalid),
compared sentence by sentence with the bitsandbytes 4-bit run: same choice on 94.5% of valid and 85% of invalid
sentences; valid correct 93.6% vs 97.3%, invalid refused 83% vs 73%. Q4_K_M is a little stricter (more "none"),
like a slightly higher gate threshold. Valid sentences correct in only one run: 5 GPU-only, 1 CPU-only (exact
McNemar p = 0.22, small sample: not a significant difference). 2B accuracy not rerun here (dev: worse than 4B, see above).

Conclusion: "needs a GPU" was too strong. On a laptop CPU the 4B selects in 2.7-4.2 s, the 2B in 1.0-1.8 s: a
pause before the robot moves, not a control-rate cost. Shortening the prompt (scene candidates) helps more than the
cache. The code input and the lookup stay ~100x cheaper (9-19 ms).
