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

## Encoder variants (step 8)

Two variants of the multilingual code input, trained like it (3 seeds, English sentences and paraphrases only),
LIBERO-Goal (descriptive; no test planned):

| policy | training sentence | English paraphrases | German | Italian | French | Chinese |
|---|---|---|---|---|---|---|
| code input, LaBSE, replaces the words (main) | 80.3 | 72.9 | 63.2 | 57.3 | 54.3 | 66.3 |
| code tokens **added** to the words (hybrid) | 82.9 | 62.9 | 1.7 | 6.1 | 3.1 | 2.9 |
| code input with multilingual-E5 instead of LaBSE | 75.5 | 68.1 | 16.0 | 22.9 | 22.7 | 24.3 |

With the words still present, the policy ignores the code tokens: it learns the shortcut through the English words
(all training sentences are English) and fails in every other language. Replacing the words is what forces the
policy to use the encoder. E5 transfers far less than LaBSE, as the encoder screening of step 6 predicted
(LaBSE maps translations to the right training sentence more often).

LIBERO-Object, original English instructions, 500 episodes (no-harm check): original model 92.0, paraphrase-trained
91.7 (89.6 / 93.8 / 91.6), code input 88.8 (88.0 / 88.0 / 90.4). The code input costs ~3 points here, about as on
the Goal training sentence.

## Other suites: LIBERO-Spatial and LIBERO-Object (step 9)

The checkpoints were trained on all four LIBERO suites with English sentences (paraphrases only for Goal). German,
French and Chinese translations of the 20 sentences, checked by back-translation before the runs
(`data/instructions/checks/`). 25 episodes per task (250 per set); trained rows: mean of 3 seeds.

**Can these suites test language?** Original model with an empty instruction: Spatial 0.0%, Object 2.0%. Without
the sentence, the robot does not know which bowl (Spatial) or which product (Object) to take: both suites need
the instruction.

| suite | policy | English | German | French | Chinese |
|---|---|---|---|---|---|
| Spatial | original model | 83.6 | 0.8 | 2.8 | 2.8 |
| Spatial | paraphrase-trained | 86.1 | 4.9 | 7.3 | 1.1 |
| Spatial | **code input** | 83.1 | **58.4** | **74.3** | **46.9** |
| Object | original model | 92.0* | 12.8 | 18.4 | 3.2 |
| Object | paraphrase-trained | 91.7* | 30.4 | 26.3 | 5.7 |
| Object | **code input** | 88.8* | **84.5** | **83.5** | **85.3** |

\* 500 episodes (step 8). Post hoc tests (hierarchical paired bootstrap, Holm): code input - paraphrase-trained on
German + French + Chinese pooled, Spatial **+55.4** [+48.2, +63.6], Object **+63.6** [+59.5, +68.0], both p < 0.001.
On Object the code input reaches the English level in all three languages; Spatial (where only a place phrase like
"next to the ramekin" separates the tasks) transfers less. The original and paraphrase-trained models get some
Object tasks in German/French, probably from product names that are the same or similar across languages
(Ketchup, Butter; not checked per task).

## Noisy input (step 9)

The ten Goal training sentences with rule-based noise (`scripts/text_fixes/make_noise_sets.py`, seeded): typos
(one character edit in ~30% of the longer words, at least one per sentence), speech style (lower case, no articles,
fillers "uh", "um, please"), and both. Example: "put the bowl on the sotve"; "put bol uh on stove".

| policy | clean | typos | speech style | both |
|---|---|---|---|---|
| original model | 88.4 | **16.0** | 33.6 | **6.0** |
| paraphrase-trained | 84.8 | 28.0 | 51.7 | 21.3 |
| code input | 80.3 | **46.9** | **71.9** | **46.1** |

A single typo per sentence drops the original model from 88% to 16%. Post hoc tests on the three noise sets pooled
(Holm): code input - paraphrase-trained **+21.3** [+16.4, +26.2], code input - original **+36.4** [+31.7, +41.2],
paraphrase-trained - original +15.2 [+11.9, +18.5], all p < 0.001.

## What does the robot do when it fails? (step 9)

Code input (seed 1000) on the eight foreign Goal sets, every other task's goal tracked during each episode: of 763
failed episodes, **87 (11.4%) complete another task**; most failures do nothing useful. The wrong tasks are
systematic: 69 of the 87 are three pairs, each with the right object and the wrong place: "push the plate to the
front of the stove" -> bowl on the stove (33), bowl on top of the cabinet -> bowl on the plate (22), wine bottle on
top of the cabinet -> wine bottle on the rack (14). Objects transfer across languages better than places and
actions (consistent with Object > Spatial above). `results/step9_track.csv`.

## French and Chinese: lookup and training on translations

Filled on 2026-12-23 (25 episodes per task, as the other French/Chinese rows):

| | German | Italian | French | Chinese |
|---|---|---|---|---|
| training on translations (German, Italian; 3 seeds) | 43.0 | 19.0 | **4.4** | **3.5** |
| lookup front-end (MiniLM, nearest training sentence) | 40.4 | 51.8 | 70.4 | 90.4 |

Training on German and Italian does not carry over to French or Chinese: the policy learns the languages it saw.
The lookup maps all 30 Chinese sentences and 24 of 30 French ones to the right training sentence; its German
failures all contain "Herd" (stove), mapped to "pick up the milk ...": one badly embedded word fails a task.

## LLM selection on the laptop CPU

llama.cpp, Q4_K_M, 14 threads, laptop CPU (Intel Core Ultra 7 155H, WSL2, mains power), median of 100 distinct
requests: Qwen3.5-4B 5.9 s (40 candidates), 4.2 s (with prompt cache), 2.7 s (10 scene candidates); Qwen3.5-2B
2.4 / 1.8 / 1.0 s. Same choices as the GPU 4-bit model on 94.5% of the valid test sentences (McNemar p = 0.22).
Details: `notes/05-remaining-experiments.md`.

## Noise over three draws, front-ends on noise and other suites, smaller LLMs (step 10)

Two more random draws of each noise type (same rules): mean of the three draws, typos / speech style / both:
original model 14.7 / 30.5 / 3.5, paraphrase-trained 27.3 / 49.9 / 18.4, encoder model 48.3 / 69.6 / 44.4. Nine
noisy sets pooled (post hoc, Holm): encoder - paraphrase-trained +22.3 [+17.9, +26.9], encoder - original +37.9
[+33.8, +42.4], both p < 0.001. Per draw: `notes/10-cheaper-llm-and-noise.md`.

Measured rollouts of the original model on the sentence each front-end returns:

| | typos | speech style | both | Spatial DE / FR / ZH | Object DE / FR / ZH |
|---|---|---|---|---|---|
| LLM front-end (Qwen3.5-4B) | **90.4** | **90.4** | **87.2** | **83.6 / 83.6 / 83.6** | **90.4 / 90.4** / 82.0 |
| lookup front-end (MiniLM) | 54.3 | 90.4 | 50.5 | 35.2 / 50.8 / 61.6 | 90.4 / 90.4 / 73.6 |
| encoder model (3 seeds) | 48.3 | 69.6 | 44.4 | 58.4 / 74.3 / 46.9 | 84.5 / 83.5 / **85.3** |

The LLM front-end gives the clean English result on every noisy and translated set (the original model reaches
90.4 on these Goal episodes and 83.6 on Spatial in English); its one loss is Chinese 番茄酱 (ketchup) read as
tomato sauce. The lookup survives speech style but not typos, and fails on Spatial.

**Cascade** (lookup when it is confident by the step-3 rule fixed on dev, else the LLM; `scripts/text_fixes/cascade.py`,
per sentence, correct training sentence picked): English paraphrases 100%, LIBERO-Para 78.2% (LLM alone 69.4,
lookup alone 79.3 with 20.7% wrong tasks; cascade 4.1% wrong), German/Italian 90%, French/Chinese 100%, with 3-65%
of the requests reaching the LLM. Mean latency with the 4B on the laptop GPU: 48 ms (English) to 754 ms
(German/Italian). Weakness: 18% of invalid requests pass the lookup's rule and never reach the LLM.

**Smaller LLMs** (same prompt, unchanged): correct on LIBERO-Para 4B 69.4%, 2B 39.2%, 0.8B 17.2%; German/Italian
90 / 45 / 15%. The 4B is the smallest that works; in the cascade the 2B reaches 65.8% on LIBERO-Para and 50% on
German/Italian.

## Two more policies and more German/Italian sentences (step 11)

**Other policies** (no training; LIBERO-Goal, 25 episodes per task; languages and noise: mean of 3 sets):
`lerobot/smolvla_libero_plus` (SmolVLA trained on LIBERO-Plus, a LIBERO variant that perturbs, among other things,
the instructions) and `lerobot/pi05-libero` (pi0.5, ~3B parameters, PaliGemma backbone).

| policy | training sentence | empty | English paraphrases | German | Italian | French | Chinese | typos | speech style | both |
|---|---|---|---|---|---|---|---|---|---|---|
| SmolVLA, LIBERO-Plus | 87.2 | 0.4 | 21.5 | 0.5 | 0.0 | 0.0 | 0.3 | 12.9 | 11.2 | 1.1 |
| + LLM front-end | | | **84.7** | **83.7** | **82.1** | **87.2** | **87.2** | **87.2** | **87.2** | **83.7** |
| pi0.5 | 95.2 | 9.2 | 40.3 | 5.1 | 10.1 | 9.5 | 7.9 | 64.0 | 79.6 | 45.9 |
| + LLM front-end | | | **92.1** | **91.6** | **91.9** | **95.2** | **94.9** | **95.2** | **94.9** | **91.3** |

Training on LIBERO-Plus does not make SmolVLA follow reworded, foreign or noisy instructions (it is as brittle as
the original checkpoint). pi0.5 is more robust to noise (typos 64%, speech style 80%) and somewhat better on
English paraphrases (40%), but still near 0-10% in other languages. The LLM front-end, unchanged, brings both
policies to within 0-5 points of their training-sentence level on every set. Post hoc paired bootstrap over all
non-English and noisy sets pooled, Holm: LIBERO-Plus model +79.4 [+78.4, +80.5], pi0.5 +60.6 [+59.3, +62.0],
both p < 0.001. (The encoder input needs training per policy and was not tried on these two.)

**German and Italian with three sentence sets each** (set 1 = step 2, 50 episodes per task; sets 2 and 3 = polite
forms and other wording, 25 episodes per task; mean of the three sets):

| | German | Italian |
|---|---|---|
| original model | 0.1 | 0.3 |
| paraphrase-trained (3 seeds) | 0.4 | 3.6 |
| **code input** (3 seeds) | **61.4** (63.2 / 65.2 / 55.7) | **57.9** (57.3 / 61.3 / 55.2) |
| training on German/Italian translations (3 seeds) | 38.5 | 27.4 |
| LLM front-end | 86.4 | 85.3 |
| lookup front-end | 41.2 | 70.1 |

The step-2 sentences were representative: the code input stays at ~60% on the new sets, and it beats training on
the translations of these very languages. Per-set values: `results/step11_runs.csv`, notes/11.
