# Step 2: SmolVLA under changed instructions (2026-12-11)

**Status: done.** All eight conditions run on 2026-12-11; results in `results/instructions.csv`.

## Question

The policy stays fixed (`lerobot/smolvla_libero`, the step-1 baseline at 88.4%); only the instruction text changes.
How much success is left when the task is said differently, and what does the policy do instead?

## Conditions

All 10 LIBERO-Goal tasks x 50 episodes, same seed (1000), batch size 25 and fixed initial states as the baseline,
so episode j of task i starts from the same scene in every condition (paired).

| condition | instruction given for task i | purpose |
|---|---|---|
| original | the training instruction | sanity check of the instruction swap: must reproduce the baseline |
| empty | `""` | does the policy act without language? (reproduction, see 2611.38676) |
| wrongtask | the training instruction of task (i+1) mod 10 | does it follow the words or the scene? |
| para1-3 | three English paraphrases per task | rewording, same meaning |
| de | one German instruction per task | other language |
| it | one Italian instruction per task | other language |

Instruction sets: `data/instructions/libero_goal_user.yaml` (all), `data/instructions/sets/*.json` (one file per
condition, task id -> text). Sources, to report in the paper: Italian written by the author (native speaker);
English paraphrases drafted by an LLM and reviewed by the author, who rewrote 7 of 30; German drafted by an LLM
and reviewed by the author.

## How

`scripts/eval/eval_instructions.py` wraps `lerobot-eval`: it patches `LiberoEnv.__init__` to overwrite
`task_description` (the string the policy reads every step). For wrongtask it also checks, after every step, the
BDDL goal predicates of the *named* task in the current scene (all ten goals use objects present in every
LIBERO-Goal episode) and logs the first step at which they hold (`results/runs/goal_wrongtask_n50.named.jsonl`).
The logged `episode` is the initial-state index actually used (read before LeRobot adds the reset stride);
checked: 0-49, each once per task.

Runs: `scripts/eval/run_instructions.sh`, on the remote machine (NVIDIA GPU with 48 GB), ~19 min per condition, two
conditions in parallel on two GPUs. Analysis: `scripts/analysis/collect_instructions.py` -> `results/instructions.csv`.

Statistics: exact McNemar test per condition against the baseline (paired episodes), Holm correction over
empty, wrongtask, para1-3, de, it (family fixed before those results). Wilson 95% intervals for single rates.

## Predictions (made before the results)

- empty: 0%. Correct.
- wrongtask: first "50%"; made precise before the results: the robot fails its own task and tries the named
  one. Correct (90%).
- paraphrases: a drop if nothing maps them to the training sentence. Correct (−48 to −67 points).
- de, it: both work, German a bit better ("the embedding should end up in the same representation"). Wrong: both
  at the level of the empty instruction.

## Results

| condition | success | 95% CI | vs baseline | McNemar p (Holm) | same outcome as baseline |
|---|---|---|---|---|---|
| original | 88.4% | [85.3, 90.9] | +0.0 | (sanity check) | 500/500 |
| empty | 0.0% | [0.0, 0.8] | −88.4 | 1.2e-132 | 58/500 |
| wrongtask | 0.0% | [0.0, 0.8] | −88.4 | 1.2e-132 | 58/500 |
| para1 | 40.2% | [36.0, 44.6] | −48.2 | 4.1e-57 | 227/500 |
| para2 | 25.0% | [21.4, 29.0] | −63.4 | 2.7e-89 | 175/500 |
| para3 | 21.0% | [17.7, 24.8] | −67.4 | 7.8e-98 | 159/500 |
| de | 0.4% | [0.1, 1.4] | −88.0 | 2.8e-132 | 60/500 |
| it | 0.2% | [0.0, 1.1] | −88.2 | 1.8e-132 | 59/500 |

Per task (% success):

| condition | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline / original | 100 | 100 | 88 | 74 | 98 | 94 | 58 | 100 | 96 | 76 |
| para1 | 88 | 94 | 32 | 0 | 0 | 0 | 46 | 6 | 74 | 62 |
| para2 | 12 | 62 | 42 | 0 | 22 | 0 | 0 | 4 | 92 | 16 |
| para3 | 96 | 0 | 0 | 0 | 26 | 0 | 0 | 2 | 36 | 50 |
| de | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 2 | 0 |
| it | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |

Wrong task, named goal reached: **451/500 (90.2%)**, per task 29-50/50; the rate follows the baseline success of
the *named* task (named task 6, cream cheese, 58% in the baseline: 29/50; named task 7, stove, 100%: 49/50).
First hit at step 67 or later (median 75-182), so no named goal held at the start.

## Observations

- The original-instruction run is identical to the baseline episode for episode: the swap changes only the text.
- Wrong task: the policy executes the task the sentence names, about as well as when it is its own task. Scene
  and initial state do not select the task. Matches 2611.38676 (82.8% named-task completion for SmolVLA).
- Paraphrases: one word can decide. "please put the bowl on top of the cabinet" (training sentence + "please")
  98% -> 22%; "turn the stove on, please" 4% and "switch the stove on" 6% vs 100%; "upper drawer" / "highest
  drawer" 0% vs 74%; "cooktop" for "stove" (task 1, para3) 0%. Robust: "open the second drawer of the cabinet" 96%,
  "bowl on the plate please" 92%. Changes to object or fixture nouns look most harmful (as in LIBERO-Para), but
  word order and politeness words also break tasks.
- German and Italian behave like the empty instruction. Hypotheses, not yet tested: SmolVLA keeps only the first
  16 layers of SmolVLM2 (where representations are still language-specific), and the action expert was fine-tuned
  on 40 English sentences, so it reacts to those strings rather than to their meaning. Cheap test on the laptop:
  compare SmolVLA's text features of the English, German, Italian and paraphrased versions of each task.

## Open

- When a paraphrase fails, does the robot do another task or nothing? Extend the goal logger to all ten goals in
  every condition (also gives the missing control for the named-goal rate).

## Caveats

- One fine-tuned checkpoint (the official one, one training seed); training seeds come with step 4.
- The named-goal check has no control: how often does the named goal of task (i+1) happen by accident under the
  original instruction? Probably rare (hits come late, after a full reach-and-place), but to be measured with the
  all-goals logger before claiming the exact rate.
- Only one German and one Italian sentence per task; three English paraphrase sets. Per-task numbers rest on one
  sentence each.
