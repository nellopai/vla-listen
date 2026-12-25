# Step 10: strengthen the noise result, front-ends on noise and other suites, a cheaper LLM front-end (2026-12-24)

Names: original model (official checkpoint), paraphrase-trained (aug), encoder model (codeaug, LaBSE code input),
LLM front-end (Qwen3.5 picks a training sentence for the original model), lookup front-end (MiniLM nearest
training sentence).

## Rollouts (remote, `scripts/eval/start_step10.sh`, 72 evaluations, no training)

1. Two more random draws of each noise type (`noise1-3_d2`, `_d3`) for the original, paraphrase-trained (x3) and
   encoder (x3) models: is the collapse under typos specific to the step-9 draw?
2. The original model on the sentences the two front-ends return for the noisy sets (3 draws) and Spatial/Object
   DE/FR/ZH (`scripts/text_fixes/make_frontend_sets.py`; selection results in notes/09).

## A cheaper LLM front-end (user question: can we keep the LLM's accuracy at a lower cost?)

Three ways: a smaller model, a cascade (lookup first, LLM only when the lookup is unsure), a shorter prompt (scene
candidates; already measured: 2x faster on CPU).

**Cascade** (`scripts/text_fixes/cascade.py`): nothing tuned; the lookup's confidence rule is the step-3 reject
option fixed on dev (best >= 0.72, gap >= 0.04, 40 candidates); the LLM answers are the existing 4B test run. Per
sentence, test sets (correct training sentence picked, %; wrong in brackets):

| | lookup | LLM 4B | cascade | share sent to the LLM |
|---|---|---|---|---|
| English paraphrases (30) | 100 | 96.7 | 100 | 3% |
| LIBERO-Para test (3762) | 79.3 (20.7) | 69.4 (3.6) | **78.2 (4.1)** | 43% |
| German / Italian (20) | 55 (45) | 90 (10) | 90 (10) | 65% |
| French / Chinese (60) | 90 (10) | 100 | 100 | 52% |

The cascade is at least as good as the LLM alone on every set and much better on LIBERO-Para (the lookup's correct
English matches without its wrong ones), with about half of the LLM calls. Mean latency with the 2B on the laptop
CPU (1.8 s per call): ~70 ms English, ~0.8 s LIBERO-Para, ~1.2 s German/Italian. Weakness: 18% of the invalid test
requests pass the lookup's confidence rule and are executed without the LLM (which refuses 73% of them).

**Smaller models** (remote GPU, started 2026-12-24 19:45): Qwen3.5-2B and 0.8B, 4-bit, prompt v3, 40 candidates, on
the same test sets (`llm_select.py --split test`). Prompt v3 was tuned on dev with the 4B; the small models get it
unchanged (no new tuning on test). Then the cascade with each.

## Results (2026-12-25)

**Smaller LLMs** (same test sets, prompt v3 unchanged, 40 candidates; correct training sentence picked, %):

| | 4B | 2B | 0.8B |
|---|---|---|---|
| English paraphrases | 96.7 | 66.7 | 50.0 |
| LIBERO-Para test | 69.4 | 39.2 | 17.2 |
| German / Italian | 90 | 45 | 15 |
| French / Chinese | 100 | 73.3 | 38.3 |
| answers that are not an exact copy of a candidate (LIBERO-Para) | - | 11.9% | 69.3% |

The 4B is the smallest that works. The small models often answer with a reworded task instead of copying it (the
strict parser counts that as "none"), and the 2B also picks wrong tasks (14.7% on LIBERO-Para). In the cascade the
2B reaches 65.8% on LIBERO-Para (4B cascade 78.2), German/Italian 50% (4B 90%): the lookup's confident share is
fine, but the hard sentences that reach the small LLM are exactly the ones it gets wrong. Not tried (post hoc):
mapping the small model's free answer to the nearest candidate, a prompt tuned for the small models.

**Noise over three draws** (`scripts/analysis/collect_step10.py`; step-9 draw / draw 2 / draw 3 = mean):

| | typos | speech style | both |
|---|---|---|---|
| original model | 16.0 / 20.4 / 7.6 = 14.7 | 33.6 / 25.2 / 32.8 = 30.5 | 6.0 / 0.4 / 4.0 = 3.5 |
| paraphrase-trained | 28.0 / 33.1 / 20.8 = 27.3 | 51.7 / 48.9 / 48.9 = 49.9 | 21.3 / 13.6 / 20.3 = 18.4 |
| encoder model | 46.9 / 47.3 / 50.7 = 48.3 | 71.9 / 65.6 / 71.2 = 69.6 | 46.1 / 45.2 / 42.0 = 44.4 |

The collapse is not specific to one draw. Nine noisy sets pooled (post hoc, Holm): encoder - paraphrase-trained
+22.3 [+17.9, +26.9], encoder - original +37.9 [+33.8, +42.4], paraphrase-trained - original +15.6 [+13.6, +17.7],
all p < 0.001.

**Front-ends, measured rollouts with the original model** (noise: mean of 3 draws):

| | typos | speech style | both | Spatial DE / FR / ZH | Object DE / FR / ZH |
|---|---|---|---|---|---|
| LLM front-end (4B) | 90.4 | 90.4 | 87.2 | 83.6 / 83.6 / 83.6 | 90.4 / 90.4 / 82.0 |
| lookup front-end | 54.3 | 90.4 | 50.5 | 35.2 / 50.8 / 61.6 | 90.4 / 90.4 / 73.6 |
| encoder model (for comparison) | 48.3 | 69.6 | 44.4 | 58.4 / 74.3 / 46.9 | 84.5 / 83.5 / 85.3 |

The LLM front-end restores the clean English level (90.4 = the original model's own result on these episodes;
Spatial English 83.6) on every noisy and translated set; its only loss is Chinese 番茄酱 read as tomato sauce.
The lookup handles speech style but not typos (a typo moves the MiniLM embedding to another sentence) and fails on
Spatial, where tasks differ only in a place phrase.
