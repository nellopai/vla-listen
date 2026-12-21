# Step 6: multilingual code input and language gate

Status: 3 codeaug runs trained and (nearly all) evaluated on the remote machine (2026-12-21 morning), not collected yet; gate evaluated (below).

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
| codeaug on DE/IT zero-shot: close to its English paraphrase level? | clearly less: the adapter only learned from English embeddings |
| codeaug vs aug on English paraphrases | better: an encoder should generalise more than the word embeddings |
| codeaug vs multi (trained on translations) on DE/IT | multi reaches about 35% on DE/IT |
| A: lookup-mapped LIBERO-Para episodes | "I do not know" |
| gate: share of nonsense refused / valid wrongly refused | 50% of the nonsense set refused (all groups together); 25% of valid instructions wrongly refused |

Predictions given by the author on 2026-12-21 at ~09:00, before any C, A or code-input result was shown; the gate prediction on 2026-12-21 at ~09:15, before the gate was written.

## Gate results (2026-12-21, `scripts/text_fixes/gate.py`, laptop)

No training: frozen encoder, the scene's 10 LIBERO-Goal sentences as candidates, the step-3 rules (refuse if best
similarity < T_ABS or gap to the second < T_GAP), thresholds by grid search on dev (180 valid + 30 invalid
sentences), maximising correct accepted - 5 x (wrong task accepted + invalid accepted). Test: 20 invalid items x 3
languages, and the valid test sets.

| | LaBSE (T_ABS 0.63, T_GAP 0.035) | MiniLM (T_ABS 0.71, T_GAP 0.055) |
|---|---|---|
| refused: not_in_scene (15) | 7% | 100% |
| refused: nonsense (33) | 82% | 94% |
| refused: ambiguous (12) | 100% | 92% |
| refused: all invalid (60) | 67% | 95% |
| valid refused: para1-3 / de / it | 7% / 10% / 10% | 3% / 80% / 40% |
| valid refused: LIBERO-Para test (3762) | 50% | 43% |
| valid accepted as wrong task: LIBERO-Para test | 1.2% | 0.7% |
| expected success: de / it / LIBERO-Para test | 80 / 81 / 43% | 13 / 42 / 50% |

Reading:
- LaBSE gives high similarities across languages, so it accepts German and Italian (MiniLM refuses 80% of German),
  but for the same reason it also passes sensible commands about objects that are not in the scene: "put the
  ketchup in the fridge" -> "put the cream cheese in the bowl" (0.76), "put the apple on the plate" -> "put the bowl
  on the plate" (0.86). Impossible actions on scene objects pass too ("fold the stove" -> "turn on the stove").
  A similarity threshold sees sentence form, not whether the objects exist.
- MiniLM refuses almost all invalid items, but mostly because it refuses a lot in general (all non-English
  sentences sit low); its separation of invalid from valid is not better, its threshold is just stricter.
- With 30 invalid dev sentences the thresholds are coarse; the per-group numbers rest on 12-33 test sentences.
- Against the prediction (50% refused, 25% valid refused): LaBSE refuses more invalid items (67%) and fewer valid
  ones on our sets (7-10%), but 50% on LIBERO-Para. Refusing not_in_scene commands needs knowledge of the objects,
  the LLM selection (step 5B) can test that.

## Results (2026-12-21, `scripts/analysis/collect_step5.py`, 3 seeds per arm)

| arm | original | para1-3 | de | it | LIBERO-Para (4 sets) |
|---|---|---|---|---|---|
| official | 88.4 | 28.7 | 0.4 | 0.2 | 14.8 |
| ctrl | 87.9 | 31.0 | 0.0 | 0.3 | 16.7 |
| aug (EN paraphrases) | 84.8 | 55.6 | 0.4 | 2.1 | 38.1 |
| multi (DE/IT translations, step 5C) | 78.9 | 32.6 | 43.0 | 19.0 | 22.6 |
| **codeaug** (LaBSE code input, EN only) | 80.3 | **72.9** | **63.2** | **57.3** | **51.5** |

Tests (hierarchical paired bootstrap, Holm within the family; results/step5.csv):

| comparison | set | diff | 95% CI | Holm p |
|---|---|---|---|---|
| **primary** codeaug - aug | de+it | +59.0 | [+55.8, +62.1] | 5e-4 |
| codeaug - aug | para1-3 | +17.3 | [+14.6, +20.2] | 5e-4 |
| codeaug - aug | original | -4.5 | [-8.0, -1.2] | 0.010 |
| codeaug - aug | LIBERO-Para (without lp_act task 6) | +13.9 | [+9.4, +18.5] | 5e-4 |
| codeaug - multi | de+it | +29.2 | [+25.9, +32.5] | 5e-4 |

Against the predictions: codeaug on DE/IT is below its English paraphrase level (60 vs 73), as predicted, but far
from "clearly less" in absolute terms: zero-shot German/Italian goes from ~1% to 60%. Better than aug on English
paraphrases: confirmed (+17). Cost: -4.5 points on the training sentence.
