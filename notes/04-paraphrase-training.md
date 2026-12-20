# Step 4: fine-tuning on paraphrased instructions (plan and runbook, 2026-12-15)

**Status: done** (results at the end). Check on paraphrases not written by us (LIBERO-Para) running, see step 3.

Prepared on the laptop on 2026-12-15. Run on the remote machine on 2026-12-16 19:00 to 2026-12-17 06:21 (the first
automatic start on 2026-12-15 aborted before training because another user's process held memory on one GPU; the
GPU check was relaxed to "30 GB free" and nothing else changed). Results at the end of this file.

## Question

Step 2: SmolVLA does what its 40 training strings say, but fails on other wordings (paraphrases 21-40%, German and
Italian ~0%). Does training on several phrasings per task fix that, and does it transfer to languages never seen in
training? This is the expensive comparison point for the cheap test-time fixes of step 3.

## Design

- **Start:** the official checkpoint `lerobot/smolvla_libero` (88.4%), continued on `lerobot/libero` (all 40 tasks,
  1693 episodes, 273k frames). Not from `smolvla_base`: the original recipe's length is unknown (no
  `train_config.json` in the checkpoint) and would cost many times more per seed.
- **Two arms, same everything else:**
  - `aug`: each LIBERO-Goal sample keeps its sentence with probability 0.5, otherwise gets one of 8 English
    paraphrases of its task (`data/instructions/train_paraphrases.json`); the 30 other tasks are unchanged.
  - `ctrl`: identical run with the training sentences only (`P_ORIG=1.0`). Needed because more training alone could
    change the results: the comparison is `aug` vs `ctrl`, not `aug` vs the official checkpoint.
- **Recipe:** everything trainable (as the checkpoint), lr 1e-4, 1000 warmup steps, cosine decay over 5000 steps,
  batch 32 (160k samples, ~0.6 epochs). `scripts/train/train.sh`, hook `scripts/train/train_paraphrase.py`.
- **Seeds:** 1000, 2000, 3000 per arm (6 runs).
- **Evaluation:** each run on original, para1-3, de, it; 10 tasks x 50 episodes, the same fixed initial states and
  seed as step 2 (`scripts/eval/run_instructions.sh` with `POLICY`/`PREFIX`).
- **Training paraphrases:** English only, so German and Italian test transfer to unseen languages. Drafted by an LLM
  (Claude) that had seen the test sets; `scripts/train/check_train_paraphrases.py` checks that no paraphrase is closer to a
  test sentence than the original training sentence already is (0 of 80 flagged). To be reviewed by the author.

## Analysis (fixed before the results)

- Primary: `aug` vs `ctrl` on the three English paraphrase sets pooled (1500 paired episodes per run), hierarchical
  paired bootstrap over seeds and episodes, as in pusht-vla.
- Secondary (Holm with the primary): `aug` vs `ctrl` on de, on it, and on the original instructions (does
  augmentation cost anything on the training sentence?).
- Descriptive: `ctrl` vs the official checkpoint on the original instructions (effect of 5000 more steps).

## Cost estimate (to check against the first log lines)

- Training: full fine-tuning in pusht-vla cost 0.51 s/step at batch 32 with one 96x96 camera; LIBERO has two
  256x256 cameras, so assume ~0.8 s/step -> ~1.1 h per run.
- Evaluation: ~19 min per condition (step 2) x 6 conditions -> ~1.9 h per run.
- Per GPU: 3 runs x ~3 h = **~9 h**; two GPUs in parallel -> start 19:00, done around 04:00.
- Disk: per run one checkpoint (~1.8 GB weights + ~3.6 GB optimizer state) -> ~33 GB for 6 runs.

## Automatic start

`scripts/train/start_step4.sh` does steps 1-6 below unattended, started at 19:00 by a timer on the remote machine (tmux
session `s4start`). It aborts before the queues if a check fails; log `outputs/logs/step4_start.log`. Step 4 (a
time decision) is not automated: the measured s/step is logged, and the queues start regardless. The go/no-go of
step 6 is automatic: below 80% for `ctrl_s1000` on the original instructions it writes `outputs/logs/step4_STOP`,
and the queues start no further seeds (the current runs finish).

## Manual runbook (what the script does)

On the remote machine (`~/vla-listen-run/repo`, a copy of the repo synced with rsync, not a git checkout; conda via
`CONDA_SH=~/pusht-vla-run/miniconda3/etc/profile.d/conda.sh`):

1. `df -h ~` (need ~40 GB); `nvidia-smi` (both GPUs free).
2. Dataset: `conda activate libero && python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('lerobot/libero')"` (1.9 GB).
3. Smoke test, ~5 min, GPU 0: `STEPS=20 P_ORIG=0.5 GPU=0 bash scripts/train/train.sh smoke --seed=1` -> check in the log:
   `[paraphrase-aug]` lines (replacements happen), loss decreasing, s/step, peak memory (`nvidia-smi`).
   Then a 1-task evaluation of the smoke checkpoint:
   `POLICY=outputs/train/smoke/checkpoints/000020/pretrained_model PREFIX=smoke bash scripts/eval/run_instructions.sh para1 25 0 '[0]' data/instructions/sets/para1.json`
   (25 episodes = one batch of the fixed batch size 25)
   (checks that a local checkpoint loads in the evaluation). Then `rm -rf outputs/train/smoke outputs/eval/smoke_*`.
4. If s/step is far from 0.8 (time per run > 4 h): decide on STEPS or fewer seeds before starting.
5. Start, one tmux session per GPU:
   - `tmux new -s s4g0 'CONDA_SH=... GPU=0 bash scripts/train/run_step4.sh aug_s1000 ctrl_s2000 aug_s3000'`
   - `tmux new -s s4g1 'CONDA_SH=... GPU=1 bash scripts/train/run_step4.sh ctrl_s1000 aug_s2000 ctrl_s3000'`
   Seed 1000 of both arms comes first, so the first comparison is ready after ~3 h.
6. Go/no-go around 22:00: `ctrl_s1000` on the original instructions should stay near 88%. A large drop means the
   continued training hurts (lr too high for an already trained model): stop the queues and rethink before seeds
   2000/3000.

Progress: `outputs/logs/step4_gpu{0,1}.txt`; training logs `outputs/logs/train_<run>.log`.

## Open decisions (defaults above)

- Steps (5000) and lr (1e-4 restart): defaults chosen for cost; the go/no-go check at 22:00 guards the lr.
- English-only training: keeps German and Italian as a transfer test. A third arm with translated training
  sentences would answer whether multilingual training is needed; not planned yet.
- Only LIBERO-Goal tasks get paraphrases: the test is on LIBERO-Goal, and the other suites barely need language.

## Results (2026-12-17)

Run facts: smoke test 0.84 s/step and 28.3 GB peak memory at batch 32 (estimate was 0.8 s/step); training ~1.2 h
and evaluation ~2.5 h per run; go/no-go passed at 20:43 (`ctrl_s1000` original 89.2% >= 80%). All 6 runs and 36
evaluations finished. Analysis: `python scripts/analysis/collect_step4.py` -> `results/step4.csv`, `results/step4_runs.csv`.

Success (%), 500 episodes per cell:

| run | original | para1 | para2 | para3 | para mean | de | it |
|---|---|---|---|---|---|---|---|
| official checkpoint | 88.4 | 40.2 | 25.0 | 21.0 | 28.7 | 0.4 | 0.2 |
| ctrl s1000 / s2000 / s3000 | 89.2 / 87.2 / 87.2 | 41.2 / 38.8 / 38.8 | 30.4 / 33.4 / 28.6 | 22.6 / 24.8 / 20.6 | 31.4 / 32.3 / 29.3 | 0.0 / 0.0 / 0.0 | 0.6 / 0.2 / 0.0 |
| aug s1000 / s2000 / s3000 | 83.4 / 86.4 / 84.6 | 67.0 / 71.6 / 72.4 | 52.2 / 52.0 / 51.2 | 46.8 / 44.4 / 42.6 | 55.3 / 56.0 / 55.4 | 0.8 / 0.2 / 0.2 | 2.0 / 2.2 / 2.0 |

Tests (hierarchical paired bootstrap, 10k replicates, p floor 1e-4; Holm over primary + secondary):

| | comparison | instructions | difference | 95% CI | p | Holm |
|---|---|---|---|---|---|---|
| primary | aug - ctrl | para1-3 pooled | **+24.6** | [+21.8, +27.4] | 1e-4 | 4e-4 |
| secondary | aug - ctrl | German | +0.4 | [+0.0, +1.0] | 0.23 | 0.23 |
| secondary | aug - ctrl | Italian | +1.8 | [+0.7, +2.9] | 0.0016 | 0.0048 |
| secondary | aug - ctrl | original | -3.1 | [-6.1, -0.1] | 0.044 | 0.087 |
| descriptive | ctrl - official | original | -0.5 | [-3.3, +2.3] | 0.71 | |
| descriptive | ctrl - official | para1-3 pooled | +2.3 | [+0.1, +4.4] | 0.041 | |
| descriptive | aug - official | para1-3 pooled | +26.8 | [+24.3, +29.4] | 1e-4 | |

What this says:

- Training on 8 English paraphrases per task nearly doubles success on unseen English paraphrases (31% -> 56%),
  consistent across seeds (spread under 1 point). It does not close the gap: 56% vs 85-88% on the training
  sentences.
- The control shows that 5000 more steps on the original sentences change almost nothing (-0.5 on original, +2.3
  on paraphrases), so the gain comes from the paraphrases, not from more training.
- Cost on the training sentences: about -3 points, not significant after Holm (raw p 0.044). Worth watching; a
  replication with more seeds would settle it.
- Other languages: no transfer. Italian rises from 0.3% to 2.1% (significant, but useless in practice), German
  stays at ~0%. English paraphrases do not teach the model German or Italian; this is the case for a multilingual
  lookup (step 3) or translated training sentences.

Exploratory, after the results (`collect_step4.py`, last table; 30 test sentences, one per task and set). The
author's hypothesis: the training paraphrases cover a limited part of the ways to say each task. Checked with word
overlap (Jaccard on word sets, filler words removed) between each test sentence and the training sentences of its
task:

- Word overlap does not predict success (Spearman -0.09 with aug success over 30 sentences), and neither does the
  number of words absent from training (11 sentences with no new word: aug 46%; 14 with one: 62%).
- The clearest failures use only training words, in another form: "turn the stove on, please" 25% although
  "please turn on the stove" was trained (same words, different order); "stove on please" 13%; "move the plate
  forward so it is in front of the stove" 3% next to the trained "could you push the plate so it is in front of
  the stove?"; "can you put the cream cheese inside the bowl?" 3%. "cooktop" (a word never trained) stays at 0%.
- Some sentences get worse with augmentation: "bowl on the plate please" 91% -> 61%, "open the second drawer of
  the cabinet" 93% -> 79%.
- Reading: the limitation is not vocabulary coverage. The model generalises to forms close to the trained
  strings, not to the same words rearranged, which fits the author's hypothesis in a sharper form: 8 phrasings per
  task cover a narrow region of sentence structure. Per sentence each value comes from 150 episodes (3 seeds x
  50), so single sentences carry ~8 points of noise; the pattern, not individual values, is the result.

Open after step 4: more and more varied paraphrases (word order, short commands, questions), translated training
sentences as a third arm, and the comparison with the test-time lookup of step 3 at equal cost.
