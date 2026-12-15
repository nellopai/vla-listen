# Step 4: fine-tuning on paraphrased instructions (plan and runbook, 2026-12-15)

Prepared on the laptop; nothing started on the remote machine yet. Planned start: 2026-12-15, 19:00.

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
  batch 32 (160k samples, ~0.6 epochs). `scripts/train.sh`, hook `scripts/train_paraphrase.py`.
- **Seeds:** 1000, 2000, 3000 per arm (6 runs).
- **Evaluation:** each run on original, para1-3, de, it; 10 tasks x 50 episodes, the same fixed initial states and
  seed as step 2 (`scripts/run_instructions.sh` with `POLICY`/`PREFIX`).
- **Training paraphrases:** English only, so German and Italian test transfer to unseen languages. Drafted by an LLM
  (Claude) that had seen the test sets; `scripts/check_train_paraphrases.py` checks that no paraphrase is closer to a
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

`scripts/start_step4.sh` does steps 1-6 below unattended, started at 19:00 by a timer on the remote machine (tmux
session `s4start`). It aborts before the queues if a check fails; log `outputs/logs/step4_start.log`. Step 4 (a
time decision) is not automated: the measured s/step is logged, and the queues start regardless. The go/no-go of
step 6 is automatic: below 80% for `ctrl_s1000` on the original instructions it writes `outputs/logs/step4_STOP`,
and the queues start no further seeds (the current runs finish).

## Manual runbook (what the script does)

On the remote machine (`~/vla-listen-run/repo`, a copy of the repo synced with rsync, not a git checkout; conda via
`CONDA_SH=~/pusht-vla-run/miniconda3/etc/profile.d/conda.sh`):

1. `df -h ~` (need ~40 GB); `nvidia-smi` (both GPUs free).
2. Dataset: `conda activate libero && python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('lerobot/libero')"` (1.9 GB).
3. Smoke test, ~5 min, GPU 0: `STEPS=20 P_ORIG=0.5 GPU=0 bash scripts/train.sh smoke --seed=1` -> check in the log:
   `[paraphrase-aug]` lines (replacements happen), loss decreasing, s/step, peak memory (`nvidia-smi`).
   Then a 1-task evaluation of the smoke checkpoint:
   `POLICY=outputs/train/smoke/checkpoints/000020/pretrained_model PREFIX=smoke bash scripts/run_instructions.sh para1 25 0 '[0]' data/instructions/sets/para1.json`
   (25 episodes = one batch of the fixed batch size 25)
   (checks that a local checkpoint loads in the evaluation). Then `rm -rf outputs/train/smoke outputs/eval/smoke_*`.
4. If s/step is far from 0.8 (time per run > 4 h): decide on STEPS or fewer seeds before starting.
5. Start, one tmux session per GPU:
   - `tmux new -s s4g0 'CONDA_SH=... GPU=0 bash scripts/run_step4.sh aug_s1000 ctrl_s2000 aug_s3000'`
   - `tmux new -s s4g1 'CONDA_SH=... GPU=1 bash scripts/run_step4.sh ctrl_s1000 aug_s2000 ctrl_s3000'`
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
