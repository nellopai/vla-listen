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

Translation check (2026-12-23, before any Spatial/Object foreign-language run): French and Chinese back-translated
with DeepL, German back-translated by the author from a German-only list (the English had been shown earlier) (`data/instructions/checks/*_back.txt`).
All 60 sentences keep the location (Spatial) or the object (Object); only synonyms differ (biscuit tin = cookie
box, small baking dish / small mold = ramekin). Chinese task 9 comes back as "from the wooden cabinet"; the source
says 木柜上 ("on the cabinet"), distinct from task 4 (顶层抽屉里, "in the top drawer"). Ketchup and tomato sauce stay
distinct in Chinese. No changes; `SUITES_REVIEWED` set 2026-12-23.

Predictions by the author (2026-12-23 15:27, given as multiple-choice answers in the chat, before anyone looked at a
step-9 result; 17-25 of the 80 evaluations had finished on the remote at that time, unseen). Known reference points:
Goal official 88.4% (original), 0.0% empty, ~1% in foreign languages; codeaug ~55-68% in foreign languages on Goal;
Object English: official 92.0, aug 91.7, codeaug 88.8. (The question for Spatial wrongly quoted ~92% as its English
result; Spatial English was not yet measured.)

1. Other suites
   - Official, empty instruction: Spatial 0-20%, Object 0-20% (language needed in both suites).
   - Official on DE/FR/ZH, Spatial and Object: higher than on Goal (~1%).
   - codeaug on DE/FR/ZH, Spatial and Object: lower than on Goal (<50%; no paraphrase training for these suites).
2. What does the robot do instead? (codeaug_s1000, foreign Goal sets)
   - Of the failed episodes, <20% complete another task's goal (mostly fumbling, not a confident wrong task).
   - Substitutes: scattered, no dominant confusion (not mainly task 5 -> task 1).
3. Noisy input (Goal)
   - Official, noise3 (typos + speech style): small drop, <10 points.
   - Loses the least from clean to noise3: aug.
