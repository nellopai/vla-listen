# Step 12: front-ends with more candidate sentences (2026-12-26)

Reviewer objection: the front-ends turn the VLA into a task classifier over a closed list of 40 sentences; does
that still work when the list is longer and contains near-duplicates? LIBERO-90 adds 74 distinct sentences (2 of
its 90 tasks share a sentence with the 40, e.g. "turn on the stove"; others are close to Goal tasks: other bowls,
plates, drawers), 112 candidates in total (`data/instructions/libero90.json`, exported from the LIBERO package).
Nothing tuned: same lookup model and LLM prompt (v3) as before; `scripts/text_fixes/scale_candidates.py`.

Lookup (multilingual MiniLM, no reject), correct % (wrong %):

| | 40 candidates | 112 candidates |
|---|---|---|
| English paraphrases | 100 (0) | 96.7 (3.3) |
| LIBERO-Para test | 79.3 (20.7) | 69.3 (30.7) |
| German / Italian | 55 (45) | 40 (60) |
| French / Chinese | 90 (10) | 78.3 (21.7) |

The lookup loses 3-15 points: near-duplicate candidates take its matches. The LLM front-end with 112 candidates
(Qwen3.5-4B, test sets) is queued on the remote behind the pusht-vla runs of another session
(`llm_select.py --candidates libero`, tmux llm112).

Also on the scope question: CoBoVLA (notes/00, fourth check) cites a 0.5M-parameter policy with 40 task
identifiers at 95.8% on LIBERO: LIBERO's language is close to a task ID. The paper should say plainly that the
front-ends rely on a known task list (the setting of LIBERO and of many deployed robots) and that the code input
is the option without one.
