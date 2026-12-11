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

**Model:** SmolVLA (`lerobot/smolvla_base`, 450M parameters), fine-tuned with [LeRobot](https://huggingface.co/docs/lerobot).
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
| 2 | Instruction sets: paraphrases, other languages (German, Italian, ...), plus empty, wrong-task and filler words as a short reproduction | done: paraphrases 21-40%, German/Italian ~0%, wrong task 90% named task () |
| 3 | Test-time fixes: nearest-instruction lookup and a small local LLM rewriter; success and added latency | |
| 4 | Training fix: fine-tune on paraphrased (and translated) instructions, several seeds | |
| 5 | Write-up | |

Evaluation follows the first study: fixed start positions, three training seeds for headline configurations,
paired significance tests with Holm correction.

## License

To be added.
