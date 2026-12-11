# Reading list

In reading order; the step that needs each item in brackets.

1. **LIBERO** (Liu et al., "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning", NeurIPS 2023
   Datasets and Benchmarks, [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)). Read the introduction and the
   description of the four task suites (Spatial, Object, Goal, 100/Long), above all LIBERO-Goal: same scene and
   objects, different goals, so only the instruction defines the task. Skip the lifelong-learning algorithms and
   forgetting experiments. [step 0, 2]
2. **SmolVLA** (Shukor et al., 2025; already read for pusht-vla): only a refresher of the LIBERO results table
   (success per suite). [step 0, 2]
3. **LIBERO-Para** (Kim et al., EMNLP 2026, [arXiv:2603.28301](https://arxiv.org/abs/2603.28301)). The paraphrase
   benchmark on LIBERO-Goal that we will most likely use: how paraphrases are built (action wording vs. object
   references) and the main results table. [step 0, 3]
4. **Rephrase Before You Act** (Watts, Cui et al., [arXiv:2610.10526](https://arxiv.org/abs/2610.10526)). The closest
   prior work: LLM rewriting in front of a frozen VLA. Read the method and the latency results; our paper must say
   clearly what we add. [step 0, 4]
5. **GSR** (Yin, Zhang, [arXiv:2608.02497](https://arxiv.org/abs/2608.02497)). Only the SmolVLA rows (72% -> 4.5%
   under paraphrases) and how they trained SmolVLA. [step 0, 2]
6. Optional: **LangForce** ([arXiv:2601.15197](https://arxiv.org/abs/2601.15197)), Table 6 only: without language
   a VLA still solves LIBERO-Spatial/Object/Long but not Goal (9.8%). [step 0]
7. **Sentence-BERT** (Reimers, Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP
   2019, [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)). Sections 3 (model, pooling) and 4 (STS results):
   why the cosine similarity of mean-pooled embeddings measures meaning. [step 3]
8. **Multilingual sentence embeddings** (Reimers, Gurevych, "Making Monolingual Sentence Embeddings Multilingual
   using Knowledge Distillation", EMNLP 2020, [arXiv:2004.09813](https://arxiv.org/abs/2004.09813)). Section 2
   only: the distillation idea (a translation is trained to land on the English sentence's vector). [step 3]
9. **Paraphrase Consensus Is Not Self-Consistency** (Li et al., [arXiv:2610.19438](https://arxiv.org/abs/2610.19438)).
   Appendix M only: the same nearest-instruction lookup, measured as retrieval accuracy without rollouts. [step 3]

Summary of the search, with what is still unchecked: [notes/00-literature.md](notes/00-literature.md).
