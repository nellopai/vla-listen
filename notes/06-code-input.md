# Step 6: multilingual code input and language gate

Status: code written and smoke-tested on the laptop (2026-12-20); 3 training runs (codeaug) queued on the remote machine after the C runs. Gate evaluation on the nonsense set: not run yet.

## Goal

Give SmolVLA a language input that works in any language, and a gate that stops the robot before inference when an instruction makes no sense.

```
instruction (any language)
      │
      ▼
 language gate ── no sense / unsure ──► robot does not move, asks to rephrase
      │ accepted
      ▼
 frozen multilingual encoder → adapter → 4 code tokens → SmolVLA → actions
```

## Where the text enters SmolVLA (LeRobot 0.7.0, checked in the source)

- `VLAFlowMatching.embed_prefix` (`policies/smolvla/modeling_smolvla.py`): the tokenized instruction (padded to 48 tokens, `pad_language_to='max_length'`) becomes word embeddings `embed_language_tokens(tokens) * sqrt(960)`, placed after the image tokens and before the single state token.
- The checkpoint `lerobot/smolvla_libero` uses `prefix_length=0` and no image special tokens, so the language block has a fixed position.
- `from_pretrained` loads with `strict=False`, so extra adapter weights in a checkpoint are restored and the official checkpoint still loads.

## Design (`scripts/code_input/`)

- **Encoder:** frozen, chosen by screening (below). The sentence is recovered by decoding the language tokens, so no change to LeRobot's data pipeline is needed.
- **Adapter:** `Linear(enc_dim, 960) → GELU → Linear(960, K·960)`, then LayerNorm and a learned scale initialised to the norm of SmolVLA's own word embeddings. K = 4.
- **Prefix:** the 4 code tokens take the first 4 language positions; the other 44 are masked out. Images, state and the action expert are unchanged.
- **Training:** same recipe as step 4 aug (5000 steps, batch 32, frozen VLM, P_ORIG 0.5, the same English paraphrase pool). The only difference to aug is the input. Trained on English only; German and Italian are zero-shot.
- Installed by monkey-patching from outside the library (`CODE_INPUT=1`), like the paraphrase hook. `eval_instructions.py` refuses to evaluate a code checkpoint without the code input, and the other way round.

## Encoder screening (dev data only, decision rule fixed before the last result)

Rule: highest mean retrieval accuracy over EN/DE/IT dev sentences (10 Goal candidates); within 2 points, the larger mean margin; then the smaller model.

| encoder | EN | DE | IT | mean |
|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | 87 | 63 | 63 | 71.0 |
| paraphrase-multilingual-mpnet-base-v2 | 87 | 80 | 90 | 85.7 |
| multilingual-e5-small | 88 | 67 | 50 | 68.3 |
| multilingual-e5-base | 92 | 80 | 73 | 81.7 |
| bge-m3 | 92 | 77 | 87 | 85.3 |
| **LaBSE** | 93 | 100 | 97 | **96.7** |

LaBSE chosen (margins about +0.10 in all three languages). Note: step 3's lookup used MiniLM; the gate and lookup are re-evaluated with LaBSE for a fair comparison.

## Smoke test (laptop, 3 steps, batch 2)

Adapter attached (labse → 4 × 960, scale 3.67); language block at positions 128..175; decoded sentences correct; peak memory 3.5 GB; the checkpoint contains `model.lang_code.*` and loading restores it.

## Nonsense set (`data/instructions/nonsense.json`)

30 items (10 dev, 20 test) in EN/DE/IT, three groups reported separately:

- **not_in_scene** (sensible, but objects not in this kitchen, e.g. "metti il ketchup in frigo"): the gate needs the scene's task list.
- **nonsense** (not a task, includes the empty instruction that gave 0% in step 2).
- **ambiguous** ("put it over there"): should ask back.

Written by Claude; Italian reviewed by the author (1 changed), German not reviewed.

## Analyses fixed before results

- **Primary:** codeaug vs aug on German + Italian pooled (zero-shot for codeaug), hierarchical paired bootstrap over seeds/tasks/episodes.
- **Secondary (Holm):** codeaug vs aug on English paraphrases, original instructions, LIBERO-Para (without lp_act task 6, see notes/05); codeaug vs multi (C) on German + Italian.
- **Gate (laptop, no rollouts):** on the nonsense test set and on all valid test sets: correct refusals per group, wrong refusals, wrong tasks; thresholds tuned on dev only.

## Predictions (fill in before results)

| question | author's prediction |
|---|---|
| codeaug on DE/IT zero-shot: close to its English paraphrase level? | |
| codeaug vs aug on English paraphrases | |
| codeaug vs multi (trained on translations) on DE/IT | |
| gate: share of nonsense refused / valid wrongly refused | |
