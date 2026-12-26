# Step 13: test sentences that neither we nor the front-end's LLM wrote (planned 2026-12-26, post hoc)

**Read first:** nothing new; LIBERO-Para (notes/03) and the multilingual sets (notes/07).

## Why
Weakness: most test sentences (paraphrases, French, Chinese, German/Italian sets 2-3) were drafted by an LLM (Claude),
and the best front-end is an LLM (Qwen). A reviewer can argue the LLM front-end only understands "LLM-style" text.
Recruiting people to write instructions was not possible.

What existing data already says: the LLM front-end is *worse* on the human-anchored sets than on ours
(LIBERO-Para 69.0 vs our paraphrases 85.4; Italian set 1, written by the author, 75.0 vs Claude's it2/it3 90.4).
So the bias is real in size, and the paper must report the independent sets as the headline numbers.

## What
LIBERO-Para (other authors; Gemini-written, 5% checked by humans) machine-translated with **OPUS-MT**
(Helsinki-NLP Marian models, not an LLM; greedy) into German, Italian, French, Chinese
(`scripts/text_fixes/make_mt_sets.py`). Machine-translation errors are part of the test, as with a real
translation app in front of a robot.
- Text level: LLM front-end on all 3762 test paraphrases x 4 languages (`llm_select.py --split mt`), lookup the same.
- Rollouts (25 episodes/task) on the 16 translated rollout sets `mt_lp_{act,comp1,comp2,obj}_{de,it,fr,zh}`:
  original model, encoder model (3 seeds), original model + LLM front-end. 80 evaluations.
- Queue: `scripts/eval/start_step13.sh`, on the remote, waiting until the other project's runs are idle.

## Predictions (before results)
- Original model: near 0 in all four languages (as with our sets).
- Encoder model: lower than on our sets (LIBERO-Para English is already 51.5 vs 72.9 on ours), maybe 30-45%.
- LLM front-end: below its LIBERO-Para English level (69%), since translation adds errors; 55-65%.

## Results
(pending)
