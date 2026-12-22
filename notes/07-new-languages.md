# Step 7: held-out languages (French, Chinese)

Status: plan (2026-12-21). Sets written, leak-checked; back-translation checks done; rollouts started 2026-12-21 10:25 (French first, then Chinese).

## Why

Step 6 showed codeaug (frozen LaBSE code input, English-only training) at ~60% on German and Italian, zero-shot.
Two weaknesses a reviewer can raise:
1. **Selection:** LaBSE was chosen on German and Italian dev sentences (encoder screening, notes/06). The test
   sentences were untouched, but the languages helped pick the encoder.
2. **Few sentences:** 10 test sentences per language, one per task; the bootstrap resamples seeds and episodes, not
   sentences, and per-sentence success ranges from 0% to 98%.

A language that played no role so far answers (1); more sentences per language answer (2). French is a close,
held-out language; Chinese has another script and no shared words with English, so success cannot come from
overlapping tokens.

## Sets (`data/instructions/sets/fr1-3.json`, `zh1-3.json`)

3 sets x 10 tasks per language, 30 sentences per language, styles as para1-3: set 1 close to a direct translation,
set 2 polite forms and questions, set 3 other words and structures (e.g. "开火", "le bol va sur la cuisinière").
Written by an LLM (Claude) on 2026-12-21; no native-speaker review (the author speaks neither language). Checked by
independent machine back-translation into English, done by the author before any rollout: French 2026-12-21, all
30 sentences name the intended task (none changed); Chinese 2026-12-21, all 30 name the intended task (none
changed; "开火" comes back as "turn on the heat"). Leak check: the English and DE/IT training pools
contain none of them (only the known lp_act task 6 leak, unchanged).

## Runs (`scripts/eval/run_new_languages.sh`, remote, no training)

25 episodes per task (one batch, same seed and initial states as the LIBERO-Para sets), 6 sets per run:
official, aug_s1000-3000, codeaug_s1000-3000 (42 evaluations, ~14 min each, ~5 h on two GPUs); multi_s1000-3000
last in the queue if time allows (does German/Italian training help French?).

## Analyses fixed before results

- **Primary:** codeaug - aug on French + Chinese pooled (6 sets), hierarchical paired bootstrap over seeds and
  episodes, as in steps 4-6.
- **Secondary (Holm with the primary):** codeaug - aug on French; on Chinese.
- **Sentence-level (new, answers weakness 2):** codeaug success per sentence (30 per language, mean over seeds);
  report the spread, and a bootstrap that also resamples sentences (tasks fixed, sentence drawn among the 3 sets
  of that task) for the codeaug - aug difference on each language. Applied to de/it as well is not possible (one
  sentence per task).
- Descriptive: codeaug on French/Chinese vs its level on German/Italian (60%) and on English paraphrases (73%).
- Lookup and gate (laptop, no rollouts): LaBSE lookup accuracy and gate refusals on the new sets, with the
  thresholds fixed in step 6.

## Predictions (author, before results)

| question | prediction |
|---|---|
| codeaug on French | no clue |
| codeaug on Chinese | no clue |
| aug (English word embeddings) on French / Chinese | no clue |
| multi (DE/IT training) on French | |

## Mechanism ablation: English-only encoder (`codeen`, planned 2026-12-21)

Question: is the multilingual transfer of codeaug caused by the multilingual encoder, or by the code-token input
itself (fewer tokens, an adapter, a pooled sentence vector)? `codeen` = codeaug with `all-mpnet-base-v2` (English
only, same 768-d output as LaBSE) instead of LaBSE; same data (step-4 English pool, P_ORIG 0.5), recipe (5000 steps)
and seeds 1000/2000/3000. Evaluated on original, para1-3, de, it (50 episodes per task) and fr1-3, zh1-3 (25).
LIBERO-Para sets skipped (the question is about languages). Start: `scripts/train/start_step7.sh` (smoke test,
then each GPU starts after its language evaluations; done around 01:00 on 2026-12-22).

Analyses fixed before results:
- **Primary:** codeaug - codeen on de + it + fr + zh pooled (hierarchical paired bootstrap; the four languages
  concatenated per run). If the encoder is the cause, codeen should fall towards aug (~1%).
- **Secondary (Holm with the primary):** codeen - aug on English paraphrases (does the code input alone help
  English robustness?); codeaug - codeen on English paraphrases.
- Caveat to state: all-mpnet-base-v2 differs from LaBSE in more than language coverage (training data, size,
  pooling), so this isolates "multilingual encoder vs English encoder", not language coverage alone.

| question | author's prediction |
|---|---|
| codeen on German/Italian/French/Chinese | no clue |
| codeen on English paraphrases (codeaug 73%, aug 56%) | no clue |

Predictions above given by the author on 2026-12-21 at ~10:45 ("no clue"), before any step-7 result was shown.

## Results (2026-12-22, all seeds; `scripts/analysis/collect_step7.py`, `results/step7*.csv`)

| | official | aug | codeaug | codeen (English-only encoder) |
|---|---|---|---|---|
| French | 0.4 | 1.4 | 54.3 | 2.0 |
| Chinese | 0.1 | 0.7 | 66.3 | 1.3 |
| English paraphrases | | 55.6 | 72.9 | 75.4 |
| original sentence | | 84.8 | 80.3 | 79.5 |

- Primary step 7: codeaug - aug on fr+zh +59.2 [+56.6, +61.8], Holm p 0.0003. Sentence bootstrap: fr [+43.2, +62.0], zh [+59.5, +71.2].
- Primary ablation: codeaug - codeen on de+it+fr+zh +58.9 [+56.7, +60.9]. The gain comes from the encoder's
  multilingual training, not from the adapter or the code tokens. On English paraphrases codeen is slightly better
  (-2.5, [-5.2, +0.0], p 0.055).
- Weakest sentences: task 4/2 (on top of the cabinet) in French, task 5 (push the plate) in Chinese.
- Author's prediction was "no clue" for both.

## Qwen3.5-9B selection (2026-12-21, prompt v3, `results/llm/llm9b_*.txt`)

LIBERO-Para (40 candidates): correct 80.2%, wrong 9.5%, none 10.3% (4B: 69.4 / 3.6 / 27.0). Foreign sets 90-100%
correct. Invalid refused (10 candidates) 88%, ambiguous 100%. Latency 870 ms median (4B 1145 ms). Bigger model
accepts more and also picks the wrong task more often: another operating point, not a strict improvement.

LLM rollouts of the 20:00 queue failed (GPU 1 out of memory next to the ablation training); rerun 2026-12-22 09:14 on
both GPUs (`start_evening.sh` with SETS and ROLLOUTS_ONLY).

## Error analysis (2026-12-22, `scripts/analysis/error_analysis.py`, `results/step7_errors.csv`)

Question: do the sentences on which codeaug fails already confuse the frozen encoder? Margin per sentence = cosine
to its own training sentence minus the best cosine to another task's training sentence.

- LaBSE puts 96% of the 80 foreign sentences closest to the right task, and the margin does not predict codeaug's
  success (Spearman rho +0.08, permutation p 0.45). The failures are not encoder confusions.
- Contrast: the English-only encoder puts 89% of the foreign sentences closer to a wrong task, and its margin does
  predict codeen's success (rho +0.74 over all 110 sentences).
- Per task (codeaug, mean over seeds):

| task | original | English paraphrases | foreign (de, it, fr, zh) |
|---|---|---|---|
| 3 open top drawer, bowl inside | 59 | 43 | 40 |
| 5 push the plate to the front of the stove | 69 | 72 | **20** |
| 6 cream cheese in the bowl | 43 | 32 | 27 |
| others | 75-97 | 70-90 | 60-90 |

  Two kinds of failure: tasks 3 and 6 are hard for the policy whatever the sentence (motor difficulty), task 5 is
  language-specific: fine in English, 20% in other languages, although the encoder still ranks the right task first.
  For task 5 the nearest wrong task is almost always task 1 ("put the bowl on the stove"): the foreign sentences
  land between the two in embedding space, and the adapter, trained on English only, reads them as task 1 often
  enough. Testable later with the named-goal tracking (does the robot put the bowl on the stove?).
