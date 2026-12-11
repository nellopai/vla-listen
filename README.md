# vla-listen

**Making a small VLA robust to how you phrase the task.** Small vision-language-action (VLA) policies such as
SmolVLA fail when the instruction is reworded (recent work: 72% to 4.5% success under paraphrases on LIBERO). We
keep the policy fixed and work on the text side: we compare cheap fixes (nearest-training-instruction lookup with a
sentence-embedding model, a small local LLM that rewrites the instruction, and fine-tuning on paraphrased
instructions) on paraphrased and multilingual instructions, with several training seeds, paired tests and the
latency each fix adds on a laptop GPU.

Follow-up to [pusht-vla](https://github.com/nellopai/pusht-vla)
([arXiv:2612.05650](https://arxiv.org/abs/2612.05650)), which found that SmolVLA fine-tuned on PushT collapses
without its training instruction (0% success with an empty instruction) even though the task has a single, fixed
instruction.

## Results so far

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

## Setup

**Model:** SmolVLA (`lerobot/smolvla_base`, 450M parameters), fine-tuned with [LeRobot](https://huggingface.co/docs/lerobot); step 2 uses the official LIBERO checkpoint `lerobot/smolvla_libero`.
**Benchmark:** LIBERO-Goal (one scene, several tasks: only the instruction says which); PushT results from the first study as a single-task reference.
**Hardware:** everything fits on an NVIDIA RTX 4060 Laptop GPU (8 GB; the policy needs ~1 GB), checked with short
runs on the laptop. On the laptop under WSL the simulator renders on the CPU, which makes rollouts slow (~13 s per
episode with 8 parallel environments), so the full rollouts run on an NVIDIA GPU with 48 GB (~2 s per episode).
Latency of the text-side fixes is measured on the laptop.

## Plan

| Step | What | Status |
|---|---|---|
| 0 | Literature: what is known about VLA robustness to instruction changes; find the open angle | done (`notes/00-literature.md`) |
| 1 | LIBERO-Goal: setup, reproduce the SmolVLA baseline, check it runs on the laptop GPU (8 GB) (go/no-go) | done: 88.4% (`notes/01-libero-setup.md`) |
| 2 | Instruction sets: paraphrases, German, Italian, plus empty and wrong-task instructions as a short reproduction | done: paraphrases 21-40%, German/Italian ~0%, wrong task: named task done in 90% (`notes/02-instructions.md`) |
| 3 | Test-time fixes: nearest-instruction lookup and a small local LLM rewriter; success and added latency | in progress: lookup retrieval accuracy |
| 4 | Training fix: fine-tune on paraphrased (and translated) instructions, several seeds | |
| 5 | Write-up | |

Evaluation follows the first study: fixed start positions, three training seeds for headline configurations,
paired significance tests with Holm correction.

## License

To be added.
