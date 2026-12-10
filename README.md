# vla-listen

**Does a small VLA actually listen?** How much does a small vision-language-action (VLA) policy use its language
instruction, how robust is it to rephrased, wrong or missing instructions, and can a small local language model that
rewrites free-form instructions restore its success, at what latency cost?

Follow-up to [pusht-vla](https://github.com/nellopai/pusht-vla)
([arXiv:2612.05650](https://arxiv.org/abs/2612.05650)), which found that SmolVLA fine-tuned on PushT collapses
without its training instruction (0% success with an empty instruction) even though the task has a single, fixed
instruction.

**Model:** SmolVLA (`lerobot/smolvla_base`, 450M parameters), fine-tuned with [LeRobot](https://huggingface.co/docs/lerobot).
**Benchmarks:** PushT (single task) and LIBERO-Goal (one scene, several tasks: only the instruction says which).
**Hardware:** NVIDIA RTX 4060 Laptop GPU (8 GB); larger runs on an NVIDIA GPU with 48 GB.

## Plan

| Step | What | Status |
|---|---|---|
| 0 | Literature: what is known about VLA robustness to instruction changes; find the open angle | running |
| 1 | PushT: wrong-but-plausible instructions, added to the existing paraphrase and empty-instruction results | |
| 2 | LIBERO-Goal: setup, one evaluation, memory and time on the laptop GPU | |
| 3 | LIBERO-Goal: robustness of SmolVLA to paraphrased, wrong and empty instructions | |
| 4 | A small local LLM rewrites free-form instructions into the training phrasing: success recovery and latency | |
| 5 | Write-up | |

Evaluation follows the first study: fixed start positions, three training seeds for headline configurations,
paired significance tests with Holm correction.

## License

To be added.
