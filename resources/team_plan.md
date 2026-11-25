# Four-person project plan

This is a proposed work allocation, not an additional course requirement. It is based on the [guidelines](project_guidelines-1.pdf) and the selected [paper](2211.17192v2.pdf). Replace A–D with the team members' names.

## 1. Shared objective and scope

Explain speculative decoding clearly, implement Algorithm 1, and investigate how proposal length affects actual latency and tokens produced per target verification. Deliver a ten-minute presentation and a report of at most six pages, including the mandatory AI-assistant disclosure.

The core study uses one hardware-feasible target/draft pair with a shared tokenizer, one task or fixed prompt set, and gamma in {1, 2, 4, 8}. Implement stochastic speculative sampling, including the residual correction. Also support a greedy configuration for validation. Training large models, reproducing the TPU experiments, and implementing speculative beam search are outside the core scope.

Start by checking available hardware and model compatibility. Choose a small pretrained pair if feasible; agree on exact checkpoint and tokenizer identifiers before integration. If downloading or running such a pair is infeasible, use small local causal Transformers and a cheaper compatible draft, documenting training/setup costs and limited model quality. Toy distributions are correctness fixtures; they do not replace the Transformer experiment.

## 2. Balanced ownership

Plan for approximately **16–20 hours per person**, including reading, implementation or analysis, writing, review, and rehearsal. These are planning estimates. Each person owns a technical artifact and a report/presentation contribution.

| Member | Main technical responsibility | Concrete handoff | Report and presentation contribution | Estimated effort |
| --- | --- | --- | --- | --- |
| A — Sampling and correctness | Derive the acceptance/correction rules; implement the probability-level sampling primitive; build meaningful correctness checks | Sampling functions, finite-distribution fixtures, proof notes, review of rejection handling | Motivation, exactness, assumptions, critique of the guarantee | 16–20 h |
| B — Model execution and baseline | Select and load compatible models; implement ordinary target autoregressive generation; expose target block verification and manage target caches | Model adapter, baseline, aligned block probabilities, hardware/memory feasibility note | Model setup, baseline, execution and cache details | 16–20 h |
| C — Speculative decoder | Implement the draft loop and Algorithm 1 using A's primitive and B's interface; handle draft state, EOS, output limits, and rejected suffixes | End-to-end speculative decoder, generation statistics, integration checks | Algorithm walkthrough, implementation decisions, failure cases | 16–20 h |
| D — Experimental study | Define prompts, benchmark protocol, and result schema; build runner and plotting; execute agreed comparisons and analyze uncertainty | Fixed prompt set, saved configurations and measurements, one or two figures, analysis | Experimental design, results, limitations, report assembly | 16–20 h |

All four read the paper's Sections 1–4 and Algorithm 1. A reads Appendix A.1 in depth; B focuses on Sections 3.3–3.4 and Appendix A.3; C focuses on Section 2 and Section 3.6; D focuses on Sections 3 and 4 and Table 4. Each person writes their own section. D assembles the report after contributors supply finished text; D is not responsible for writing everyone else's sections.

To balance unexpected implementation work, D helps B run baseline measurements while C integrates; A helps C investigate sampling or state errors once the probability primitive passes its checks. If cache work dominates, B and C pair on it and A takes their algorithm documentation. Rebalance at each milestone based on remaining work, not just initial ownership.

## 3. Agree on interfaces before coding

Use a short shared design session to choose Python/PyTorch conventions, token IDs, device, dtype, random-number generators, and output fields. The following are proposed contracts, not files already implemented in this repository:

| Component | Contract to agree | Producer → consumer |
| --- | --- | --- |
| Probability primitive | Normalized p and q with shape `[vocab_size]`, candidate token, RNG → acceptance; residual distribution on rejection | A → C |
| Draft step | Committed prefix / draft state → q with shape `[vocab_size]`; sample one draft token and advance state | B/C → C |
| Target verification | Committed prefix and gamma draft tokens → p with shape `[gamma + 1, vocab_size]`, with explicitly documented logit alignment | B → C |
| Generation | Prompt, output budget, EOS rule, gamma, sampling settings, seed → token IDs and statistics | B/C → D |
| Measurement record | Model IDs, hardware, dtype, prompt ID, seed, gamma, settings, output count, timing scope, duration, verification count, proposed and accepted counts | B/C → D |

Suggested future code ownership: A owns `src/sampling.py` and sampling checks; B owns `src/models.py` and `src/baseline.py`; C owns `src/speculative.py`; D owns `experiments/` and plotting. Agree before creating shared modules to avoid overlapping edits.

Cache ownership must be explicit: B provides target-cache operations; C coordinates commit/rollback and keeps draft state consistent with corrections and extra tokens. A reviews the rejection branch. A simple full-prefix reference path can establish correctness first, but benchmark results must state whether caching is enabled and compare against a competent cached baseline where feasible.

## 4. Work that can run in parallel

Immediately after interface agreement:

- A can implement and validate speculative sampling using synthetic distributions without any model downloads.
- B can establish model feasibility, cache behavior, and the ordinary decoding baseline.
- C can implement the algorithm against deterministic mock adapters and prepare block-commit logic.
- D can freeze prompts, build the measurement runner against a mock generator, and prepare theoretical curves and empty result schemas.

After B exposes a working model adapter, C connects real model execution. D can already measure the baseline while A reviews the integrated decoder. Final speculative timing runs depend on correctness checks passing. Written explanations and slide drafts can progress throughout; figures and conclusions depend on measured results.

Dependency flow: **shared contracts → A/B/C/D in parallel → A+B+C integration → validated decoder → D's final experiments → shared report and rehearsal**. There is no need for everyone to wait for the complete decoder before starting their own work.

## 5. Minimal experiment protocol

**Question:** How does the number of proposed tokens gamma change measured latency and the number of committed tokens per target verification?

**Hypothesis:** Larger gamma can reduce sequential target stages, but speedup may peak or disappear because drafting and verification cost increase. The optimum need not match the idealized formula.

1. Freeze a small prompt set, for example 20 prompts spanning several lengths, and a common maximum output budget, for example 64 new tokens. Choose these limits after the feasibility run and keep them fixed across configurations.
2. Use one model pair and a fixed stochastic setting, initially temperature 1 with no top-k/top-p truncation. Run the ordinary target sampler and speculative decoding with gamma in {1, 2, 4, 8}. Greedy decoding is an additional correctness configuration, not a required second experiment axis.
3. Use evaluation mode, inference without gradients, consistent precision, hardware, and caching policy. Warm up both paths. Synchronize accelerator work at timing boundaries. Exclude downloads, model loading, and warm-up from generation latency.
4. State the timing scope: preferably measure prompt processing plus generation for both paths, including both models' prompt processing for the speculative path. If decode-only timing is also used for comparison with theory, label it separately and apply the same boundary consistently.
5. Use identical prompts and output limits and at least three seed/repetition runs per prompt and configuration if the budget allows. Same seed does not imply identical stochastic sequences. Log actual output lengths because EOS can make lengths differ. Keep stopping rules identical.
6. Save raw per-run durations and token counts. Report throughput as total generated tokens divided by total measured time for each configuration; define speedup as speculative throughput divided by baseline throughput. For stochastic outputs of different lengths this is a length-normalized performance comparison, not strictly equal-output latency. Also record per-run latency to show the effect of output length.
7. Log proposed and consecutively accepted draft counts, actual committed tokens, and target verification stages. Report the accepted/proposed ratio with its definition: proposals after a rejection are discarded, not independent failed acceptance trials. Distinguish this operational statistic from the theoretical alpha.
8. To estimate the paper's alpha for the theoretical overlay, evaluate mean distribution overlap `sum(min(p, q))` on a fixed set of target-generated prefixes, following Section 4.2. Measure c as single draft-step time divided by single target-step time under comparable context conditions. Explain that these averages and the idealized verification-time assumption may not predict actual runtimes exactly.
9. Produce the final figures and discuss both improvements and slowdowns. Use variation across prompts/repetitions, for example bootstrap intervals over prompt-level measurements, to avoid interpreting tiny timing differences as reliable gains.

Keep the final output to **one or two figures**:

| Figure | Contents | Insight |
| --- | --- | --- |
| 1 | Measured speedup versus gamma, baseline line at 1, uncertainty, optional theoretical speedup overlay | Whether extra proposals improve real performance and where gains saturate |
| 2 | Mean committed tokens per target verification versus gamma, optional theoretical E[N] overlay | Whether fewer sequential target stages explain the timing behavior |

EOS and truncation can shorten final blocks, so record them and explain their effect on Figure 2. Store supporting acceptance, c, and timing details in a compact table or raw results rather than expanding the study into many plots. If time is limited, prioritize Figure 1 and explain verification statistics in text. A second temperature setting is optional only after the core sweep is complete.

## 6. Completion criteria and peer review

| Check | Owner | Reviewer | Evidence |
| --- | --- | --- | --- |
| Sampling preserves finite target distributions | A | D | Exact probability accounting on tiny vocabularies and a repeated-sampling sanity check; cover p = q, disjoint support, partial overlap, and q with zero-probability entries |
| Target block logits align with sequential evaluation | B | C | Compare next-token distributions for the same prefixes within a documented numerical tolerance |
| Decoder handles first rejection and all-accepted blocks | C | A | Controlled adapter cases; no committed rejected suffix; correct correction and extra-token paths |
| Greedy decoding matches the target baseline | C | B | Token equality on the fixed prompt set, including EOS and output-length boundaries |
| Stochastic sequence logic is sound | A/C | B | Exact enumeration on a tiny conditional model plus empirical short-sequence frequencies; do not use same-seed string equality as the criterion |
| Timing comparison is reproducible | D | B | Saved configurations, repetitions, timing boundaries, hardware metadata, and raw measurements |
| Report and presentation satisfy the brief | All | A/D coordinate | At most six report pages, ten-minute rehearsal, mandatory AI disclosure, figures traceable to saved results |

Finite empirical checks support implementation validation; the theoretical proof establishes the exact distribution claim in exact arithmetic. Passing greedy checks alone does not validate stochastic correction.

## 7. Suggested calendar

The guidelines specify submission **before December 14 at 23:59**, but do not state a year or timezone. The calendar below assumes the current course deadline is **14 December 2026**; confirm the year, submission timezone, and submission channel with the course information.

| Dates (2026) | Milestone | Work in parallel |
| --- | --- | --- |
| 19–22 November | Scope, model feasibility, shared interfaces | Everyone reads; A drafts proof/fixtures; B checks hardware; C writes algorithm skeleton; D drafts protocol |
| 23–29 November | Independently usable components | A completes sampling; B completes baseline/verification; C completes mock-backed decoder; D completes runner and baseline pilot |
| 30 November–4 December | Integration and correctness | A/C validate stochastic paths; B/C resolve caches; D pilots timings and freezes final configurations |
| 5–8 December | Main experiment complete | D runs the sweep; B reviews timings; A/C review results and draft technical sections |
| 9–11 December | Report and slides ready | Each member finalizes their section; D assembles report; A checks claims; B/C assemble slides from shared material |
| 12–13 December | Final review and rehearsal | All review the report, verify AI disclosure, rehearse with a timer, and prepare submission |
| 14 December | Submission buffer | Submit ahead of 23:59 in the confirmed course timezone |

Before or alongside technical work, register the group by emailing Alexandre Allauzen and Paul Caillon with the paper title and its **number in the instructors' article list**. The number is not provided in the local guidelines and must be checked; it is not necessarily the arXiv identifier. At most two teams may select the same paper. One member can coordinate registration while the others start reading; all four should know the registration status.

## 8. Report and presentation allocation

Suggested six-page budget, to adjust after drafting: motivation and contributions (0.5 page, A); method and correctness (1.5 pages, A/C); implementation and setup (1 page, B/C); experiments and one or two figures (1.5 pages, D); critique, limitations, conclusion, AI disclosure, and references (1.5 pages, all). Until the instructors clarify any exclusions, keep the complete report within six pages including references and disclosure.

Suggested ten-minute presentation, with equal speaking time:

| Speaker | Time | Content |
| --- | --- | --- |
| A | 2 min 30 s | Problem, contribution, acceptance/correction intuition |
| B | 2 min 30 s | Parallel verification, model setup, baseline, timing assumptions |
| C | 2 min 30 s | Algorithm walkthrough, implementation, correctness evidence |
| D | 2 min 30 s | Experimental choices, figures, interpretation, limitations |

Keep transitions inside those slots and use rehearsal to trim detail. Everyone should be able to explain the correction distribution and the difference between theoretical and measured speedup.

## 9. AI-use disclosure

The report must contain a dedicated section briefly describing any use of AI assistants. These preparation documents were drafted with Codex assistance.

The [paper summary](paper_summary.md) and [root README](../README.md) provide the shared starting material. Neither these planning documents nor theoretical example calculations constitute completed experimental results.
