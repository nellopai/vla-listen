# Detailed results

All numbers: SmolVLA on LIBERO-Goal, fixed initial states (episodes paired across conditions); success in %.
Statistics: exact McNemar tests (one checkpoint) or a hierarchical paired bootstrap over training seeds and
episodes (3 seeds), Holm correction within each family of tests fixed before the results. Per-episode data in
`results/runs/`, test tables in `results/*.csv`, plans, predictions and decisions in `notes/`.

## Diagnosis: the official checkpoint under changed instructions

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

## Fine-tuning on paraphrases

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

## Instruction lookup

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

**Measured lookup** (official checkpoint rolled out with the sentence the lookup returns, no reject; success %):

| set | no fix | lookup, estimated | lookup, measured | lookup + reject, measured |
|---|---|---|---|---|
| our English paraphrases (3 sets) | 21-40 | 88.4 | 88.4 | 78.4-88.4 |
| German / Italian | 0.4 / 0.2 | 40.4 / 52.4 | 40.4 / 51.8 | 15.6 / 35.4 |
| LIBERO-Para, 4 rollout sets | 2-38 | 50-89 | 51-90 | 36-90 |

A wrongly matched instruction never led to success (0/650 episodes), also when it came from another LIBERO suite.

## LLM selection

A local LLM (Qwen3.5-4B, 4-bit, 3.1 GB GPU memory) reads the 40 training instructions and the request and copies
the one meant, or answers none (prompt chosen on dev sentences, test run once). Correct / wrong task / none (%):

| set | LLM | lookup | lookup + reject |
|---|---|---|---|
| our English paraphrases (30) | 97 / 0 / 3 | 100 / 0 | 97 / 0 / 3 |
| German / Italian (10 each) | 100 / 0 / 0, 80 / 20 / 0 | 50 / 50, 60 / 40 | 20 / 0 / 80, 40 / 10 / 50 |
| French (30) | 100 / 0 / 0 | 80 / 20 | 20 / 0 / 80 |
| Chinese (30) | 100 / 0 / 0 | 100 / 0 | 77 / 0 / 23 |
| LIBERO-Para test (3762) | 69.4 / 3.6 / 27.0 | 79.3 / 20.7 | 55.4 / 1.3 / 43.3 |

With only the scene's 10 tasks as candidates, plus a rule that refuses an empty instruction (added after the test
run), % refused with Wilson 95% intervals:

| method | objects not in scene (15) | nonsense (33) | ambiguous (12) | valid handled correctly (110) |
|---|---|---|---|---|
| LLM + empty rule | 87 [62, 96] | 88 [73, 95] | 58 [32, 81] | **99.1%** |
| LaBSE gate | 7 [1, 30] | 82 [66, 91] | 100 [76, 100] | 89.1% |
| MiniLM gate | 100 [80, 100] | 94 [80, 98] | 92 [65, 99] | 54.5% |

A stricter prompt (v4, tuned afterwards on extra ambiguous dev requests, test run once more) refuses 100% of the
ambiguous test requests (85% of all invalid ones), but accepts 6.6 points fewer LIBERO-Para rewordings.

On valid sentences the LLM (v3) beats both gates (exact McNemar, Holm p 0.003 and 2e-13); the differences on invalid
requests are not significant with 60 items. The MiniLM gate refuses more invalid requests only because it also
refuses 45% of the valid ones. Latency per instruction (laptop, warm,
median): LLM 1145 ms (4B) / 817 ms (2B), lookup 7-19 ms. Details: `notes/05-remaining-experiments.md`.

## Multilingual code input and training on translations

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

## Held-out languages: French and Chinese (step 7)

Same policies, 30 sentences per language (3 sets of 10, checked by back-translation), 25 episodes per task,
3 seeds. French and Chinese were not used to choose the encoder.

| | French | Chinese |
|---|---|---|
| official checkpoint | 0.4 | 0.1 |
| paraphrase training (`aug`) | 1.4 | 0.7 |
| multilingual code input (`codeaug`) | 54.3 | 66.3 |
| English-only encoder (`codeen`) | 2.0 | 1.3 |

- `codeaug` - `aug` on French + Chinese (planned primary test): +59.2 points [95% CI +56.6, +61.8], Holm p < 0.001.
  Resampling seeds, sentences and episodes: French [+43.2, +62.0], Chinese [+59.5, +71.2].
- Per sentence the code input varies: French median 60% (0-95%), Chinese median 80% (7-95%). Weakest: "put the bowl
  on top of the cabinet" in French, "push the plate to the front of the stove" in Chinese.

## Mechanism: English-only encoder (step 7 ablation)

`codeen` is `codeaug` with `sentence-transformers/all-mpnet-base-v2` (English only, same 768-d output) in place of
LaBSE; everything else is identical (data, adapter, 4 code tokens, seeds).

| | training sentence | English paraphrases | German | Italian | French | Chinese |
|---|---|---|---|---|---|---|
| `codeaug` (LaBSE) | 80.3 | 72.9 | 63.2 | 57.3 | 54.3 | 66.3 |
| `codeen` (English-only) | 79.5 | 75.4 | 1.6 | 0.5 | 2.0 | 1.3 |

`codeaug` - `codeen` on the four languages: +58.9 [+56.7, +60.9]; on English paraphrases -2.5 [-5.2, +0.0]
(p = 0.055). The gain in other languages comes from the encoder's multilingual training, not from the adapter or
the code tokens.

**Error analysis.** LaBSE ranks the right task first for 96% of the foreign sentences, and its margin does not
predict the policy's success (Spearman +0.08, p 0.45): the failures are not encoder confusions. Tasks 3 and 6 fail
in every language, the training sentence included (59%, 43%): motor difficulty. Task 5 ("push the plate to the front
of the stove") is the language-specific failure: 69-72% in English, 20% in other languages, with task 1 ("put the
bowl on the stove") as the nearest wrong task. Details: `notes/07-new-languages.md`, `results/step7_errors.csv`.

## LLM selection, measured, and the combined system

Rollouts with the official checkpoint on the sentence the 4B LLM returns (prompt v3, 40 candidates; refused = 0)
match the estimate within 2 points on every set. "LLM -> codeaug" sends the raw sentence to the code-input policy
when the LLM answers "none" (computed from the same rollouts; post hoc).

| | LLM | LLM -> codeaug | codeaug | lookup |
|---|---|---|---|---|
| English paraphrases | 85.4 | 88.1 | 72.9 | 88.4 |
| LIBERO-Para | 69.0 | **80.0** [78.3, 81.8] | 51.5 | 70.9 |
| German / Italian | 88.4 / 75.0 | 88.4 / 75.0 | 63.2 / 57.3 | 40.4 / 51.8 |
| French / Chinese | 90.5 / 90.4 | 90.5 / 90.4 | 54.3 / 66.3 | - |

The fallback trades the LLM's refusals for successes: an invalid request the LLM refuses would be executed.

## LLM size: Qwen3.5-9B

Prompt v3, 4-bit, 40 candidates (estimates from the selection, as for the 4B):

| | 4B | 9B |
|---|---|---|
| LIBERO-Para correct / wrong / "none" | 69.4 / 3.6 / 27.0 | 80.2 / 9.5 / 10.3 |
| German, Italian, French, Chinese correct | 80-100 | 90-100 |
| invalid requests refused (10 candidates) | 77 | 88 |
| latency per instruction (warm, median) | 1145 ms | 870 ms |

The 9B model accepts more rewordings but also picks the wrong task more often: another operating point, not a
strict improvement.

## Language gate

**Language gate** (no training): the instruction is refused before inference when it is not close enough to one of
the scene's 10 tasks (two thresholds on the encoder's cosine similarities, tuned on dev). Test: 20 invalid requests
x 3 languages and the valid test sets.

| refused | LaBSE | MiniLM |
|---|---|---|
| sensible request, objects not in the scene (15) | 7% | 100% |
| nonsense: not a task, impossible, gibberish, empty (33) | 82% | 94% |
| ambiguous (12) | 100% | 92% |
| valid: our paraphrases / German / Italian | 7 / 10 / 10% | 3 / 80 / 40% |
| valid: LIBERO-Para test (3762) | 50% | 43% |

A similarity threshold sees the form of a sentence, not whether its objects exist: "put the ketchup in the fridge"
is accepted as "put the cream cheese in the bowl". Details: `notes/06-code-input.md`.
