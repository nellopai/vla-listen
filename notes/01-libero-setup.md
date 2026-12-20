# Step 1: LIBERO-Goal setup on the laptop (2026-12-11)

**Status: done.** Baseline 88.4% (official `lerobot/smolvla_libero`, 10 tasks x 50 episodes).

## Environment

- Separate conda env `libero` (Python 3.12, ffmpeg 7.1.1), `pip install "lerobot[libero,smolvla]==0.7.0"`.
  The pusht-vla env `lerobot` is untouched. torch 2.15.0+cu132, mujoco 3.3.7, robosuite 1.4.0, hf-libero 0.1.6.
- First import of LIBERO writes `~/.libero/config.yaml` (paths into the env's site-packages).
- Headless rendering: `MUJOCO_GL=egl`.

## What LIBERO-Goal is

10 tasks in **one** kitchen scene with the same objects; only the instruction says which task to do:

| id | instruction |
|---|---|
| 0 | open the middle drawer of the cabinet |
| 1 | put the bowl on the stove |
| 2 | put the wine bottle on top of the cabinet |
| 3 | open the top drawer and put the bowl inside |
| 4 | put the bowl on top of the cabinet |
| 5 | push the plate to the front of the stove |
| 6 | put the cream cheese in the bowl |
| 7 | turn on the stove |
| 8 | put the bowl on the plate |
| 9 | put the wine bottle on the rack |

Episode limit 300 steps (LeRobot `TASK_SUITE_MAX_STEPS`; longest demo 270). Fixed initial states per task
(`init_states=True`), so evaluation episodes are reproducible and pairable across conditions, as in the first study.

The instruction reaches the policy from `task.language` via `LiberoEnv.task_description`: the one place to swap in
paraphrases or translations.

## Official checkpoint `lerobot/smolvla_libero`

- Trained on `lerobot/libero`: **all four suites in one model** (40 tasks, 1693 episodes, 10 fps).
- 25k steps, batch 32, seed 1000, **full fine-tune** (`train_expert_only=False`, vision encoder not frozen),
  image augmentation off, two cameras renamed to `camera1`/`camera2`, state 8-dim, chunk 50.
- One training seed only: fine as a baseline and for the test-time fixes; the seeded comparison (step 4) needs our
  own training runs.
- Eval needs `--rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'`.

## Smoke test

`lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_goal --env.task_ids='[0]'
--eval.n_episodes=2 --eval.batch_size=1`: 2/2 success, peak GPU ~1.1 GB, **86 s per episode**.

## Why it is slow: rendering on the CPU

| measurement | time |
|---|---|
| physics substep | 0.08 ms |
| one 360x360 camera render, EGL (Mesa llvmpipe = CPU software renderer) | 81 ms |
| one camera render, Mesa D3D12 -> RTX 4060 (`GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`) | 41 ms |
| full env step (2 cameras), D3D12 | 138 ms |

Under WSL, EGL has no NVIDIA driver; Mesa falls back to llvmpipe. The D3D12 path uses the GPU but the copy back is
slow. Two cameras per step, up to 300 steps per episode. Parallel environments are the main lever (8 envs reached ~4
steps/s in total); results of the 8-env comparison below.

## Parallel envs (8 episodes, task 0, batch 8, async)

CPU rendering (llvmpipe), 8 async envs: all 8 rollouts finished in **~102 s, i.e. ~13 s per episode** (vs 86 s with
one env: ~7x), 8/8 success (running rate). The process was killed by a session restart before writing its final
json, so the exact numbers need a rerun. The D3D12 variant with 8 envs has not run yet.

Estimate: the full baseline (10 tasks x 50 episodes = 500) takes ~1.8 h on the laptop per condition. Long runs must go
in `tmux`, because background jobs die when the Claude session restarts.

## Remote machine (NVIDIA GPU with 48 GB)

Same env (`libero`, conda-forge only, same package versions) under `~/vla-listen-run`. Native Linux EGL renders on
the GPU: **21 ms per env step** (laptop: 138-190 ms). With 25 async envs ~7.5 steps/s for the whole batch, so the
full baseline (10 tasks x 50 episodes) takes ~15 min instead of ~2 h. Long runs use `tmux` there.
Script: `scripts/eval/run_baseline.sh [N_EPISODES] [GPU]` (set `CONDA_SH` to the remote conda).

Plan: the laptop for smoke tests and latency of the text-side fixes; the remote machine for all rollouts.

## Baseline result (2026-12-11)

`lerobot/smolvla_libero`, LIBERO-Goal, own instructions, 10 tasks x 50 episodes (fixed initial states), seed 1000,
remote machine, 18.6 min. **88.4% (442/500), 95% CI [85.3, 90.9]**. Per-episode successes in
`results/runs/baseline_goal_n50.json`.

| id | instruction | success |
|---|---|---|
| 0 | open the middle drawer of the cabinet | 100% |
| 1 | put the bowl on the stove | 100% |
| 2 | put the wine bottle on top of the cabinet | 88% |
| 3 | open the top drawer and put the bowl inside | 74% |
| 4 | put the bowl on top of the cabinet | 98% |
| 5 | push the plate to the front of the stove | 94% |
| 6 | put the cream cheese in the bowl | 58% |
| 7 | turn on the stove | 100% |
| 8 | put the bowl on the plate | 96% |
| 9 | put the wine bottle on the rack | 76% |

Reported elsewhere for SmolVLA on LIBERO-Goal: 92% (SmolVLA paper, their own training), 77.6% (2611.38676),
72.0% (GSR, 2608.02497). Ours is close to the paper and well above the other two, with this checkpoint and LeRobot
0.7.0. Go: the baseline is high enough that instruction changes have room to hurt and fixes room to recover.

## Laptop limit (2026-12-11)

A laptop rerun of tasks 3 and 6 (100 episodes, 8 parallel envs with CPU rendering) made WSL crash twice. The laptop
check is therefore the short runs above (2 episodes with 1 env: 2/2, peak GPU ~1.1 GB; 8 episodes with 8 envs: all rollouts finished, 8/8 by the progress bar, but the process was killed before writing its json). No more parallel rollouts on the laptop: rollouts run on the remote machine, the laptop only measures the
latency of the text-side fixes.
