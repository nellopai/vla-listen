# Step 0: literature on VLA language robustness (searched 2026-12-10)

**Status: done.** Later additions (LIBERO-Para, multilingual LIBERO papers) are in step 3.

Titles, authors and arXiv IDs checked on the arXiv abstract pages; details beyond the abstract from the HTML full
text. "No venue" = none listed on arXiv. Items marked *unchecked* still need verification before citing.

## Closest prior work

| Paper | What it shows | Gap for us |
|---|---|---|
| **Rephrase Before You Act** (Watts, Cui et al., arXiv 2610.10526, Oct 2026, no venue) | One word swings pi0.5 from 100% to 2%. LLM-distilled rewrite rules applied at deployment recover success (frozen pi0 on SIMPLER: +16-27% relative; pi0.5 on LIBERO 93.6 -> 97.8%). Appliers: Claude, Gemini, local Qwen 9B; latency ~1-17 s per episode, no hardware given. | Large VLAs only; rules come from cloud models; 9B rewriter; no laptop latency against the control loop; no empty/wrong/multilingual inputs. Rewriter model names *unchecked* (from a summary). |
| **LIBERO-Para** (Kim et al., arXiv 2603.28301, EMNLP 2026 Main, oral) | Paraphrase benchmark on LIBERO-Goal (4,092 paraphrases). Seven VLAs 0.6-7.5B drop 22-52 points; object-noun changes hurt most; 80-96% of failures pick the wrong task. | No SmolVLA; no training seeds or significance tests; explicitly no augmentation or LLM-rewriting fixes. |
| **GSR** (Yin, Zhang, arXiv 2608.02497, Aug 2026, no venue) | **SmolVLA on LIBERO-Para: 72.0% canonical -> 4.5% paraphrased.** Fix: frozen T5 semantics fused into a retrained action expert (49.1%). | One training seed; architectural fix, no rewriting, no latency. Its SmolVLA baseline (72%) is far below the SmolVLA paper's 92% on LIBERO-Goal. |

## Does the policy need language at all? (controls)

- **LangForce** (Lian et al., arXiv 2601.15197, ICML 2026), Table 6: a VLA trained *without* language reaches
  9.8% on LIBERO-Goal (97.4% with language) but 90.2 / 99.6 / 86.0% on Spatial / Object / Long. **Only
  LIBERO-Goal needs the instruction.**
- **LIBERO-PRO** (Zhou et al., arXiv 2510.03827, no venue): >90% models drop to 0% under generalised
  perturbations; actions barely change when the instruction is replaced by "xxxx" (memorised trajectories).
- **LIBERO-Plus** (Fei et al., arXiv 2510.13626; CVPR 2026 *unchecked*): language perturbations, blank
  instruction, goal replacement on OpenVLA(-OFT), pi0, pi0-FAST and others. Blank instruction barely changes
  OpenVLA-OFT on LIBERO-Object; swapping the target object -> robot does the original task.
- **When Vision Overrides Language / LIBERO-CF** (Fang et al., arXiv 2602.17659, CoRL 2026): VLAs fall back on
  scene habits; counterfactual action guidance as a fix.

## More on instruction sensitivity

- **LangGap** (Hou, Zhao, arXiv 2603.00592): pi0.5 ignores meaning changes; augmentation helps (0 -> 90% single
  task, 0 -> 28% multi-task).
- **Do VLA Models Understand Instructions?** (Wulff, Cangelosi, arXiv 2610.10178): pi0.5 and GR00T barely react to
  rephrasing or nonexistent objects, strongly to empty instructions and direction words (mechanistic study).
- **Paraphrase Consensus Is Not Self-Consistency** (Li et al., arXiv 2610.19438): rewording costs OpenVLA 38 points;
  prompt ensembling does not help; LoRA on paraphrases helps. Two seeds, no tests.
- **When Does Language Matter?** (Dong et al., arXiv 2606.11906, ACL 2026): LIBERO in 10 languages, -30 to -50%;
  failures concentrate at a few language-critical steps. Models *unchecked*.
- *Unchecked model lists:* LIBERO-MOR (arXiv 2611.28867), LADEV (arXiv 2410.05191), VLA Grounder (arXiv
  2607.04517, RL-trained rewriter for black-box VLAs).
- Other fixes: LLM edits of token embeddings (arXiv 2611.09376); frozen cached text encoder, 6.1 ms (DEM, arXiv
  2609.18374).

## LIBERO and SmolVLA facts

- **LIBERO** (Liu et al., arXiv 2306.03310, NeurIPS 2023 Datasets and Benchmarks). LIBERO-Goal: 10 tasks, same
  scene and initial state, only the instruction says which task. Demonstrations per task (50?) *unchecked*.
- **LeRobot:** `pip install -e ".[libero]"`, Linux, `MUJOCO_GL=egl`. Dataset `lerobot/libero` (1,693 episodes,
  40 tasks, two 256x256 cameras `observation.images.image` / `image2`, state 8, action 7, 1.9 GB).
  `lerobot-eval --env.type=libero --env.task=libero_goal ...`; 10 episodes per task; docs recommend 3 evaluation
  seeds and same `--seed` + `--env.init_states=true` for paired comparisons. No compute estimate for SmolVLA.
- **SmolVLA paper (arXiv 2506.01844), LIBERO, 0.45B:** Spatial 90, Object 96, **Goal 92**, Long 71 (100k steps,
  batch 64, 10 trials per task); pi0 Goal 95, OpenVLA 79.2, Diffusion Policy 68.3. No language-robustness test.

## Where our angle is

1. **Small VLA, studied systematically.** The only SmolVLA language numbers are one GSR baseline row (one seed).
   Nobody has run empty, wrong-task, paraphrase and multilingual instructions on SmolVLA, with PushT and
   LIBERO-Spatial/Object (language not needed) as controls against LIBERO-Goal (language needed).
2. **Cheap fixes, compared on consumer hardware.** Rewriting works for large VLAs (Rephrase Before You Act), but
   open are: a fully local small rewriter (1-4B) on an 8 GB GPU or CPU; a non-generative baseline, mapping the
   instruction to the nearest training instruction with a sentence-embedding model (not tested anywhere, as far
   as we found); training-time paraphrase augmentation (our PushT result: empty 0% -> 35%); all with latency
   against the control loop.
3. **Rigour.** Several training seeds and paired tests on matched initial states are missing in all of these
   papers; this is our PushT methodology.

Risks: the field is moving fast (many papers Oct-Nov 2026); the SmolVLA LIBERO-Goal baseline must be reproduced
(72% in GSR vs. 92% in the SmolVLA paper) before anything else.

## Update after the second check (2026-12-10)

None of LIBERO-MOR (2611.28867; 7 large VLAs, 4 language perturbations, no fix, no training seeds), the
multilingual ACL paper (2606.11906; OpenVLA-OFT and pi0.5 only; fix = nearest-neighbour alignment of hidden
states) or LADEV (2410.05191; SimplerEnv, RT-1/Octo/OpenVLA) tests SmolVLA. But three other papers do:

- **Success Rates Are Not Model Properties** (Ide et al., arXiv 2611.38676, Dec 2026): SmolVLA on LIBERO-Goal,
  500 episodes per condition: own instruction 77.6%, +2 neutral words 16.0%, +8 words 2.4%, **empty 0.0%**,
  **another task's instruction: 0% on the evaluated task but 82.8% completion of the named task** (it does what
  it is told). LIBERO-Object: 69.0% -> 37.2% with 2 extra words. Bootstrap CIs, 3 evaluation seeds, no training
  seeds, no fix.
- **Harness Compilation** (Fan et al., arXiv 2610.11231, Oct 2026), appendix G.2: SmolVLA-0.45B on LIBERO-plus
  with **nearest-training-instruction canonicalization (MiniLM)**: 3.8 -> 33.2 (mixed score); gain mostly from
  stripping LIBERO-plus perturbation tags. Exploratory, no training seeds.
- **GSR** (2608.02497): SmolVLA on LIBERO-Para 72.0% -> 4.5% (see above).
- **Paraphrase Consensus** (2610.19438), appendix M: nearest-instruction canonicalizer, retrieval accuracy only
  (93-100% on Object/Goal/Long, 63-76% on Spatial structural rewrites), no rollouts, no SmolVLA.

**Still open for SmolVLA:** multilingual instructions; paraphrase robustness with several training seeds and
paired tests; a rollout comparison of fixes (paraphrase training vs. nearest-instruction lookup vs. a small local
LLM rewriter) on paraphrased and multilingual instructions, with latency on consumer hardware. Already done:
empty and wrong-task diagnosis (2611.38676), canonicalization on LIBERO-plus tags (2610.11231).

## Third check (2026-12-21): frozen text encoders and multilingual fixes (for the code-input result)

Read on the arXiv HTML pages (parts from a model summary of the truncated text are marked *unverified*).

- **GSR** (Yin, Zhang et al., arXiv 2608.02497, Aug 2026, no venue) is the closest method: **frozen T5-large**
  token states injected into SmolVLM's language positions (projection 1024 -> 960 + gated grounding attention;
  native text replaced by a fixed sentence). SmolVLA on LIBERO-Para: native 72.0 / 4.5% (canonical / paraphrased),
  native + T5 76.0 / 13.5%, GSR 78.0 / 49.1%. English only, no other languages; one training seed per
  configuration; McNemar tests and bootstrap CIs *unverified*.
- **Beyond English** (Chen, Li, Cao et al., arXiv 2606.15714, Jun 2026, no venue): LIBERO and SimplerEnv in zh, fr,
  ru, ar and code-switched; OpenVLA-OFT, pi0.5, GR00T-style heads and others, no SmolVLA. OpenVLA-OFT drops ~29
  points per language on average, **-89 on LIBERO-Goal**. Fix (MPCA): co-training with **translated** data plus a
  loss aligning multilingual hidden states in a PCA subspace (*unverified* details: 50k translated COCO-VQA, LIBERO
  averages en/zh/fr ~95/91/90). Needs target-language training data; no seeds or tests.
- **When Does Language Matter?** (Dong et al., arXiv 2606.11906, ACL 2026): 10 languages, -30 to -50%; fix aligns
  hidden states at language-sensitive steps (already listed above).
- **DEM** (Sun, Liang, Zeng et al., arXiv 2609.18374, Sep 2026): frozen NeoBERT token states as the policy's
  language input (RoboCasa, real xArm); encoder ablation: none 11.3%, one-hot 37.4%, T5-base 44.5%, multilingual
  mmBERT 50.6%, NeoBERT frozen 55.6% (one training run each). English paraphrases in training, no other languages.
- Older: RT-1 (frozen Universal Sentence Encoder), Octo (frozen T5), BC-Z (multilingual sentence encoder,
  *unchecked*): pooled or token sentence embeddings were the standard language input before VLAs.

**Where step 6 stands after this check:** a frozen text encoder in place of the VLM's own text input is not new
(GSR for SmolVLA on paraphrases; DEM; pre-VLA policies). New, as far as we found: (1) **zero-shot cross-lingual
transfer** with a frozen multilingual sentence encoder and English-only training (Beyond English and the ACL
paper train on or align with translated data); (2) the direct comparison with training on translations
(codeaug 60% vs multi 31% on de/it); (3) a pooled sentence vector as 4 code tokens (GSR and DEM use token
sequences); (4) several training seeds and paired tests on SmolVLA. Must cite GSR prominently and compare with its
SmolVLA LIBERO-Para numbers (different protocol: their native SmolVLA reaches only 72% canonical).

## Fourth check (2026-12-26): before the write-up

Searches: VLA paraphrase robustness with LLM rewriting; multilingual instructions for VLAs; VLA robustness to typos
and speech noise, frozen sentence encoders. Already covered: Rephrase Before You Act (2610.10526), Paraphrase
Consensus (2610.19438; typos and casing cost ~29 points), GSR/ParaVLA (2608.02497), the multilingual ACL paper
(2606.11906), LIBERO-MOR (2611.28867). New:

| paper | what | relation to this work |
|---|---|---|
| **CoBoVLA** (Arora, Agarwal, Agrawal, arXiv 2611.22395, 17 Nov 2026, no venue) | 250M VLA in three stages: a sentence encoder (bge, top layers fine-tuned) maps the instruction to discrete "step codes" (32-entry codebook); a planner and an actor that never see language. 27k Claude-written training paraphrases. LIBERO-Goal 91.4% (SmolVLA 82.8%), LIBERO-Para 81.1% (SmolVLA 8%, SmolVLA + paraphrase LoRA 36.5%). | **Closest to the code input**: language reaches the policy only through codes from a sentence encoder. Differences: a new architecture trained from scratch with 27k paraphrases vs our minimal change to SmolVLA (frozen LaBSE, small adapter, English-only data); no multilingual, no typo/noise tests, one policy, no front-ends. Its LIBERO-Para result is far above our code input (51.5%): must be stated. It cites a "lookup-table" argument: a 0.5M-parameter policy with 40 task identifiers reaches 95.8% on LIBERO (source not yet checked), i.e. LIBERO language is close to a task ID. |
| What Can One Sentence Fix? (Kwon et al., arXiv 2608.29967) | Human correction sentence -> GPT-5 mini -> additive action bias on a frozen OpenVLA-OFT / pi0.5; LIBERO and a real xArm7. | Not instruction robustness (execution corrections); cite at most in passing. |
| Audio-language-action, direct speech conditioning (arXiv 2610.33866, late-breaking) | Frozen Whisper encoder as the policy input; held-out accents. | Related to the speech/noise angle; no ASR-noise test. |

Consequences for the write-up: (1) position the code input against CoBoVLA (minimal change, multilingual zero-shot,
noise; theirs is better on English paraphrases); (2) the "LIBERO language is almost a task ID" point supports the
scope statement for the front-ends (closed task list) and has to be addressed, not hidden; (3) still no paper found
with multilingual zero-shot transfer through a frozen encoder, the typo collapse across policies, or a cascade.
