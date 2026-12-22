# Step 9: three more checks without training (planned 2026-12-22)

Queued on the remote machine after the step-8 trainings (`scripts/eval/start_step9.sh`, 80 evaluations, 25
episodes per task, about 8 h on two GPUs).

1. **Other suites (LIBERO-Spatial, LIBERO-Object).** The step-4/6 checkpoints were trained on all 40 LIBERO tasks
   with English sentences only (paraphrases only for Goal). German, French and Chinese translations of the 20
   sentences (`data/instructions/sets/{spatial,object}_{de,fr,zh}.json`), checked by the author by DeepL
   back-translation (files `check_suites_*.txt`) before the runs: the queue waits for `SUITES_REVIEWED`.
   Control first: official checkpoint with an empty instruction on both suites. Decided before the results: if the
   empty instruction keeps most of the success, the suite cannot test language and the result counts only as a
   no-harm check. Chinese: ketchup = 番茄酱, tomato sauce = 番茄酱汁 (the usual words are close; noted as a risk).
2. **What does the robot do instead?** `VLA_TRACK_ALL=1` logs the first time each other task's goal is reached.
   codeaug_s1000 on the eight foreign Goal sets. Hypothesis from the error analysis: task 5 failures are task 1
   (bowl on the stove). Smoke test (German, task 5, 25 episodes): 0 successes, task 1's goal reached in 11.
3. **Noisy input** (`scripts/text_fixes/make_noise_sets.py`): typos, speech style (lower case, no articles,
   fillers), both; official, aug x3, codeaug x3.

Predictions by the author: (to be filled in before the results)
