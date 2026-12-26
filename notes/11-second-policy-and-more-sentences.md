# Step 11: a second policy and more German/Italian sentences (2026-12-25)

Two weaknesses a reviewer would raise first: (1) every result comes from one policy (SmolVLA fine-tuned on LIBERO);
(2) German and Italian have one test sentence per task (10 each), French and Chinese three (30 each).

## 1. Second policy

The front-ends need no training, so they apply to any policy. Candidates on the Hub with LeRobot LIBERO checkpoints:
`lerobot/smolvla_libero_plus` (SmolVLA trained on LIBERO-Plus, a LIBERO variant with perturbed instructions among
other things: does training on varied instructions already fix the problem?) and `lerobot/pi05-libero` (pi0.5,
~3B). Smoke tests (task 0, original sentence, 25 episodes): LIBERO-Plus model 88%; pi0.5 96% (needs the gated
`google/paligemma-3b-pt-224` tokenizer: the author accepted the license and logged in on the remote with a read-only
token, to be revoked after the runs; the checkpoint's `compile_model: true` with max-autotune took >10 min and
~26 GB before the first step, so it runs with `--policy.compile_model=false`, ~18 GB). `lerobot/xvla-libero` ran
but scored 0% (probably other simulator settings, not investigated).
Part C (`PART=C bash scripts/eval/start_step11.sh`): pi0.5 on everything part A runs plus the new German/Italian
sets and their LLM front-end sentences (50 evaluations), after parts A/B on each GPU.

Runs (`scripts/eval/start_step11.sh`, part A): LIBERO-Plus model on original, empty, para1-3, de, it, fr1-3,
zh1-3, noise1-3 x 3 draws, and on the sentences the LLM front-end selected in steps 5B/10 (policy-independent).
`run_instructions.sh` got a RENAME variable for policies with other camera keys.

## 2. More German and Italian sentences

Sets de2, de3, it2, it3 (`data/instructions/sets/`), styles as fr2/fr3: set 2 polite forms and questions, set 3
other words and structures; the existing de/it stay set 1. Drafted by an LLM (Claude) on 2026-12-25. Leak check
(exact match after lower-casing and removing punctuation) against every training and dev pool: 8 of the 40 drafts
were in the translation-training pool (e.g. "den Herd einschalten", "accendi i fornelli") and were replaced; no
leak after that. Approved by the author on 2026-12-25 after reading them (native Italian, fluent German; no
back-translation this time). Check files: `data/instructions/checks/check_goal_*.txt`.

Runs (part B): original, paraphrase-trained x3, encoder x3, translation-trained x3 and LIBERO-Plus models on the
four sets; the LLM and lookup front-ends (selection on the remote GPU, then rollouts with the original and the
LIBERO-Plus model).

## Results (2026-12-26, `scripts/analysis/collect_step11.py`; tables in RESULTS.md)

- LIBERO-Plus model: training sentence 87.2, empty 0.4, paraphrases 21.5, DE/IT/FR/ZH 0-0.5, typos 12.9, speech
  11.2, both 1.1. Training on perturbed LIBERO-Plus data does not give instruction robustness.
- pi0.5: 95.2 / 9.2 / 40.3, DE/IT/FR/ZH 5-10, typos 64.0, speech 79.6, both 45.9: the larger model (PaliGemma
  tokenizer and LM) absorbs much of the noise, not the languages.
- LLM front-end (same selections as for the original model): LIBERO-Plus model 82-87, pi0.5 91-95 on every set.
  Pooled post hoc tests: +79.4 and +60.6 points, p < 0.001.
- German/Italian, 3 sets: code input 61.4 / 57.9 (set 1 alone was 63.2 / 57.3); translation-trained 38.5 / 27.4;
  LLM front-end 86.4 / 85.3; lookup 41.2 / 70.1 (it varies most between sets: 23.6-59.6 German).
- Token for the gated PaliGemma tokenizer on the remote: to be revoked by the author now that the runs are done.

**Token (2026-12-26):** the Hugging Face read token used for the gated PaliGemma tokenizer was revoked by the author
after the π0.5 runs, and the login was removed from the remote (`hf auth logout`).
