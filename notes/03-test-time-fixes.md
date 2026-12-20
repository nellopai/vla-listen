# Step 3: test-time fixes in front of a frozen SmolVLA

**Status (2026-12-20): lookup done (3a: retrieval accuracy, 3b: LIBERO-Para and reject option, results at the
end); rollouts on LIBERO-Para sets running; LLM selection and latency next.** The plan below was written
before any result (2026-12-11); decisions marked **[decide]** were taken as recorded in the result sections.

## Idea

The policy reads the instruction once per episode (the same string every step). A fix that rewrites the
instruction therefore costs its latency **once per episode**, not per control step: compare it with the episode
length (up to 300 steps at 10 Hz = 30 s) and with the time to the first action, not with the 100 ms control period.

Two fixes, from cheap to expensive:

1. **Nearest-instruction lookup.** Embed the known training instructions once with a sentence-embedding model;
   at test time embed the user's instruction and send the policy the training instruction with the highest
   cosine similarity. No generation, a few ms. Prior use: Harness Compilation (2610.11231, appendix G.2, MiniLM, on
   LIBERO-plus tags), Paraphrase Consensus (2610.19438, appendix M, retrieval accuracy only, no rollouts).
2. **Small local LLM rewriter.** A 1-4B instruct model gets the user's instruction (and possibly the list of
   known instructions) and outputs an instruction the policy understands. Prior use: Rephrase Before You Act
   (2610.10526) with large or cloud models and a 9B local model.

## Key point to think about before any rollout

If the lookup returns the correct training sentence, the policy receives exactly the `original` string, so the
episode is the `original` episode (same seed, same initial state). Question for you: what does that mean for how
many rollouts step 3 needs, and what can be measured on the laptop alone?

## Decisions

- **[decide] Candidate set for the lookup:** the 10 LIBERO-Goal instructions, or all 40 LIBERO training
  instructions the checkpoint saw? 10 uses knowledge of the evaluation suite; 40 is the honest deployment setting
  (the robot does not know which suite it is in) but some LIBERO-Spatial/Object/Long sentences are close to Goal
  ones.
- **[decide] Embedding model:** English-only (e.g. `sentence-transformers/all-MiniLM-L6-v2`) vs multilingual
  (e.g. `paraphrase-multilingual-MiniLM-L12-v2`, `intfloat/multilingual-e5-small`, `LaBSE`). Prediction to make:
  what happens to German and Italian with the English-only model? IDs to check on the Hub before use.
- **[decide] Rewriter mode:** free rewrite ("make this clearer") vs selection ("which of these instructions
  means the same?"). Selection is a classifier, so it competes directly with the lookup; free rewrite can produce
  sentences the policy never saw. Model: pick 1-2 current small instruct models that fit 8 GB (fp16 or 4-bit);
  check what is current on the Hub.
- **[decide] Reject option:** should a fix be allowed to say "I don't know" (similarity below a threshold) instead
  of guessing? A wrong guess makes the robot do another task (see the wrongtask result).
- **Dev / test split (needed for honesty):** para1-3, de and it are the test sets. Prompts, thresholds and model
  choice must be tuned on separate dev instructions, e.g. a small extra set written for this purpose. **[decide]**
  who writes it, and in which languages.

## Predictions for step 3a (before running `scripts/text_fixes/lookup.py`)

Retrieval accuracy, top-1, 10 Goal candidates (chance: 10%):

| model | para1-3 (30 sentences) | de (10) | it (10) |
|---|---|---|---|
| English-only (`all-MiniLM-L6-v2`) | 21-26 (70-87%) | ~chance (~1) | ~chance (~1) |
| multilingual (`paraphrase-multilingual-MiniLM-L12-v2`) | | 6-8 | 6-8 |

With all 40 candidates: better, the same or worse, and which tasks get confused? Author: "I do not know".

Predictions recorded 2026-12-17, after the step-4 results and before seeing any lookup output (multiple choice;
the author did not predict the multilingual model on English paraphrases). Break-even with paraphrase training
(56%): lookup success ~ 88% x retrieval accuracy, so ~64% retrieval accuracy.

Overall prediction (2026-12-11): of multilingual lookup, translate-then-lookup and a small LLM rewriter, the
multilingual lookup is both the most robust and the one to deploy on a CPU budget. Risks: confident wrong
matches between similar tasks (bowl on stove / plate / cabinet) and instructions outside the task set.

## Measurements

- Retrieval or selection accuracy on every instruction set (laptop, no simulator).
- Rollout success with each fix (remote machine), only where needed (see the key point above).
- Latency on the laptop: GPU and CPU, model load time separately, median and p95 over 100 calls, warm.

## Reading before step 3

- Rephrase Before You Act (2610.10526): method and latency sections.
- Harness Compilation (2610.11231): appendix G.2 only.
- Paraphrase Consensus (2610.19438): appendix M only.
- Sentence-BERT (Reimers, Gurevych, arXiv 1908.10084): why cosine similarity of pooled embeddings works for
  paraphrase retrieval; and the multilingual follow-up (Reimers, Gurevych, arXiv 2004.09813, knowledge
  distillation into a multilingual student). IDs to check before citing.

## Results step 3a: lookup retrieval accuracy (2026-12-17, laptop GPU, no simulator)

`scripts/text_fixes/lookup.py` (embed/lookup written by Claude at the author's request, mean pooling with the attention mask
as in Sentence-BERT, cosine similarity, top-1). Correct matches out of the sentences per set:

| model | candidates | para1-3 (30) | de (10) | it (10) |
|---|---|---|---|---|
| English-only `all-MiniLM-L6-v2` | 10 Goal | 30 | 2 | 3 |
| English-only `all-MiniLM-L6-v2` | all 40 | 30 | 1 | 3 |
| multilingual `paraphrase-multilingual-MiniLM-L12-v2` | 10 Goal | 30 | 6 | 7 |
| multilingual `paraphrase-multilingual-MiniLM-L12-v2` | all 40 | 30 | 5 | 6 |

Against the predictions: English paraphrases better than predicted (30/30 vs 21-26); English-only on German and
Italian near chance as predicted (similarities 0.05-0.24, i.e. noise); multilingual 6-7/10 as predicted (6-8).
40 candidates: English unchanged, one more mistake each in German and Italian (to "pick up the milk and place it in
the basket", "put the yellow and white mug in the microwave and close it", "turn on the stove and put the moka pot
on it").

Multilingual mistakes are confident and close calls at the same time: "stell die Weinflasche oben auf den Schrank"
-> "put the wine bottle on the rack" (0.91 vs 0.90 for the correct one), "apri il cassetto più in alto e metti la
scodella dentro" -> "open the middle drawer of the cabinet" (0.74 vs 0.72). A threshold on the best similarity
would not reject them; the gap to the second best is small, so a gap threshold might, at the cost of rejecting
correct matches (to be checked on dev data, not on these test sets).

Expected task success without rollouts: a correct match gives exactly the `original` episode (step 2), so success
is the baseline success of the correctly matched tasks; a wrong match names another task, which in step 2
(`wrongtask`) gave 0% on the episode's task (assumed 0 here; for sentences from other suites not tested).
Baseline per task: 100, 100, 88, 74, 98, 94, 58, 100, 96, 76.

| fix | English paraphrases | German | Italian |
|---|---|---|---|
| none (official checkpoint) | 28.7% | 0.4% | 0.2% |
| paraphrase training (step 4, 3 seeds) | 55.6% | 0.4% | 2.1% |
| multilingual lookup, 10 Goal candidates | 88.4% | 50.4% | 62.4% |
| multilingual lookup, all 40 candidates | 88.4% | 40.4% | 52.4% |

Caveats: 10 sentences per language and 30 English paraphrases, so retrieval accuracy has wide intervals (6/10:
95% Wilson CI [31, 83]%); the English test paraphrases may be easier for a sentence-embedding model than for the
policy (they keep the task's key nouns); the lookup can only ever return one of the known tasks, so it cannot
handle a new task and will execute a wrong one on a confident mistake.

## Step 3b: external paraphrases and a reject option (2026-12-17)

Decisions (author): the robot should ask "please rephrase" rather than guess; both reject rules make sense
(best similarity = "close to any known task at all?", gap to the second best = "ambiguous between two tasks?");
dev data from public sources, not written by us.

Data:
- English: LIBERO-Para (Kim et al., arXiv 2603.28301, MIT license), 4092 paraphrases of the 10 LIBERO-Goal
  instructions, typed by what changes (object reference, action expression, both). `scripts/text_fixes/extract_libero_para.py`
  maps each file to its task by the BDDL goal (the eval index in the file names is not the task), drops 207
  duplicates and 3 sentences equal to a training or test sentence, and splits 120 dev (12 per task, stratified over
  obj / act / comp) and 3762 test. `data/instructions/libero_para/`. Some source sentences are odd or garbled
  ("put the wine of wine on the stand", "Is there anything on top of the cabinet right now?"); kept as published.
- German and Italian: no released LIBERO translation in either language was found (2606.11906 and 2606.15714 cover
  other languages and release no data; ALLMAN's German LIBERO is not released). The first 3 dev sentences per task
  (30) were translated by an LLM (Claude); Italian reviewed by the author (8 of 30 changed), German not reviewed
  (`dev_translations.json`). The papers that translate LIBERO also use machine translation.

Retrieval accuracy on the LIBERO-Para test split (3762 sentences, no reject):

| model | candidates | all | object changed | action changed | both |
|---|---|---|---|---|---|
| English-only `all-MiniLM-L6-v2` | 10 Goal | 87.5% | 91.0% | 99.1% | 84.1% |
| multilingual `paraphrase-multilingual-MiniLM-L12-v2` | 10 Goal | 84.0% | 87.2% | 98.4% | 79.9% |
| English-only | all 40 | 82.1% | 88.8% | 98.6% | 77.1% |
| multilingual | all 40 | 79.3% | 85.6% | 98.4% | 73.6% |

So our 30/30 on para1-3 was optimistic: on a large, systematic set the lookup is right 79-88% of the time. Changed
action wording is almost free (98-99%); a changed object name is what breaks it ("vessel", "receptacle", "hob"),
worst when combined with a question or a hint (51-67%). The multilingual model costs 3-4 points on English.

Reject option (`scripts/text_fixes/lookup_reject.py`, multilingual model): thresholds by grid search on dev only, maximising
correct accepted - 5 x wrong accepted (a wrong action counts 5 rejections). Chosen: best similarity >= 0.72 and
gap >= 0.04 (40 candidates) / >= 0.67 and >= 0.055 (10 candidates). Applied unchanged to the tests, 40 candidates:

| set | n | accepted | wrong task | rejected | expected success, no reject | with reject |
|---|---|---|---|---|---|---|
| para1 / para2 / para3 | 10 each | 100 / 100 / 90% | 0% | 0 / 0 / 10% | 88.4% | 88.4 / 88.4 / 78.4% |
| de | 10 | 20% | 0% | 80% | 40.4% | 15.0% |
| it | 10 | 50% | 10% | 50% | 52.4% | 36.6% |
| LIBERO-Para test | 3762 | 56.7% | 1.3% | 43.3% | 69.6% | 49.1% |

(10 candidates: LIBERO-Para test 61.4% accepted, 1.0% wrong, success 73.7% -> 53.1%.)

Reading: the reject option does what it should, wrong actions drop from ~21% to ~1% on LIBERO-Para, but it asks
to rephrase in ~40% of cases, so success per first attempt falls. "Success with reject" counts a rejection as a
failure; in use the person rephrases, so this is a lower bound and the cost is an extra turn, not a failed task.
German is rejected most (80%): the multilingual similarities for German stay lower than for English. Thresholds
from 180 dev sentences are coarse; the cost ratio 5 is a choice, not a measurement.

Numbers above are after the author's review of the Italian dev sentences (before the review, 40 candidates:
best >= 0.67, LIBERO-Para test 60.8% accepted, 2.1% wrong, success 52.0%).
