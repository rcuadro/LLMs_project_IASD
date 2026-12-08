# Experimental proposal: proposal quality and training-data affinity

Updated: 2026-12-08. This document is the scientific specification for two
complementary studies of Algorithm 1 in Leviathan et al. It supersedes the older
experimental advice in the resource notes and archived `EXPERIMENT.md`.

| Study | Question | Status |
| --- | --- | --- |
| Experiment 1: draft temperature | Can changing the draft distribution improve overlap and latency while preserving the target distribution? | Implemented and completed in `runs/gpt2/`; original protocol retained below |
| Experiment 2: Dolma/C4, domains and gamma | Does greater proposal/target affinity support longer useful speculative blocks across varied text? | Expanded protocol targeting roughly 8–12 hours (estimate, not a cutoff) specified below; existing single-domain gamma = 2 implementation/executions preserved; expanded implementation available; smoke-gated launch |

Only this document is changed by the present update. Experiment 1 is not rerun or
retuned, and the original measurements and code remain unchanged. Future changes
to the implementation must use new run directories and preserve old provenance.
The two experiments share a mechanism—proposal/target distribution overlap—but
manipulate different things: inference-time temperature versus training corpus,
with the expanded second study also sweeping gamma across stratified domains.
Their measurements must not be pooled into one effect estimate.

## Experiment 1 — Temperature-adjusted speculative decoding

The following describes the protocol used for the completed experiment. Planned
checks and measurement rules are requirements for a reproducible rerun, not a
claim that every optional diagnostic was collected in the original run.

### Research question and motivation

**With the target distribution fixed, can changing only the draft temperature
increase acceptance and reduce latency? How does this interact with proposal
length?**

Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*
([local paper](resources/2211.17192v2.pdf)), apply the same probability
standardization to both models in their experiments. Section 3.6 explicitly
describes this restriction, and Section 6 suggests different transformations as
future work. We investigate that untested choice rather than simply reproducing
the published proposal-length sweep. This is an extension of the original
paper's experiments, not a claim of novelty relative to all subsequent work.

A useful draft should propose tokens that the target can accept. Adjusting its
temperature changes distribution overlap without training new weights. Cooling
is not necessarily better: concentrating probability on the wrong tokens can
reduce overlap. We will test both colder and hotter drafts.

The [course guidelines](resources/project_guidelines-1.pdf) require an algorithm
implementation, a small study of one or two dimensions, and one or two meaningful
plots. The deliverables are a ten-minute presentation and a report of at most six
pages, including mandatory disclosure of AI assistance. Experiment 1 uses two
dimensions; Experiment 2 crosses the four model pairs with proposal length,
evaluated on a balanced multidomain collection. Neither requires training. The combined report will select at most two
main figures, as described at the end of this document.

### Mathematical basis and hypotheses

For a committed prefix h, let

    p(x | h) = softmax(target_logits(h) / T_p)
    q_tau(x | h) = softmax(draft_logits(h) / tau).

Fix T_p = 1 and vary only tau. At each proposal position:

    acceptance(x) = min(1, p(x | h) / q_tau(x | h))
    correction(x) proportional to max(0, p(x | h) - q_tau(x | h)).

The actual transformed q_tau must be used in BOTH acceptance and correction.
Using the untransformed draft probabilities would invalidate the algorithm.
With the correct rule, the final distribution remains p for every tau, in exact
arithmetic (Algorithm 1 and Appendix A.1).

The conditional probability of accepting a proposal is

    beta_tau(h) = sum_x min(p(x | h), q_tau(x | h))
                = 1 - total_variation(p, q_tau).

Hypotheses:

1. The temperature maximizing average overlap can differ from T_p = 1.
2. Higher overlap can make longer proposal blocks useful, but its latency benefit
   depends on real drafting, verification, and cache-management costs.

These are hypotheses, not expected findings that must be obtained.

### Parallel verification does not require replicated models

Only ONE target model and ONE draft model are loaded. The draft generates gamma
tokens sequentially. The target then evaluates the proposed block with one causal
forward pass, returning the distributions for its positions and the bonus token.
Causal attention prevents each position from seeing later proposals.

For example, verification with gamma = 8 requires nine aligned next-token
distributions, not nine copies of the target's weights. With a cached prefix, the
implementation processes the required uncached suffix and proposed tokens;
precise indexing depends on whether the final committed token is already cached.
Both caches must retain only valid prefix state; any uncached committed suffix
(including a correction or bonus token) is consumed on the next model call.

Activations, logits, KV storage, and arithmetic work still grow with block length.
A single block forward is not guaranteed to cost the same time as a single-token
forward. This distinction matters on a consumer GPU and is part of the analysis.

### Hardware and model pair

Locally inspected hardware: NVIDIA RTX 2060, 6 GiB VRAM; Ryzen 7 5800X, 8 cores /
16 threads; approximately 46 GiB system RAM. The desktop also consumes some VRAM.

| Setting | Main experiment |
| --- | --- |
| Target | `openai-community/gpt2-large`, 774M parameters |
| Draft | `distilbert/distilgpt2`, 82M parameters |
| Precision / placement | FP16 weights, both models on one CUDA device |
| Probability arithmetic | FP32 softmax, acceptance, and residual |
| Batch size | 1 |
| Prompt length | 128 tokens |
| Output length | Exactly 128 tokens |
| Target temperature | 1 |
| Truncation | No top-k or top-p |
| Training | None |

Model sizes are documented in the [GPT-2 Large model card](https://huggingface.co/openai-community/gpt2-large)
and [DistilGPT2 model card](https://huggingface.co/distilbert/distilgpt2).
Combined FP16 weights occupy approximately 1.7 GB (1.6 GiB), excluding caches,
activations, framework overhead, and temporary tensors. This is a feasibility
estimate, not a measured peak. The completed run passed preflight; any new execution must still verify
simultaneous residency and worst-case memory at gamma = 8. Token IDs, tokenizer behavior, special tokens,
output vocabularies, and context limits must be checked before running.

DistilGPT2 is not distilled from GPT-2 Large specifically. The pair is a feasible
compatible proposal pair, not a perfectly matched teacher/student experiment.
Its size ratio is also less favorable than the paper's best T5 setup. No 2–3x
speedup is promised.

For teammates, model identifiers, revisions, device, precision, and all study
settings are configurable for the implemented first experiment. CPU/FP32 provides a correctness path. Another
hardware/model configuration is a separate experiment with separate calibration
and results; it must not silently replace settings halfway through this study.

### Experimental conditions and controls

| Experimental dimension | Values |
| --- | --- |
| Draft temperature tau | 0.5, 0.75, 1, 1.25, 1.5 |
| Proposal length gamma | 1, 2, 4, 8 |

There are 20 speculative configurations and one ordinary cached autoregressive
(AR) target baseline. AR does not depend on tau or gamma and is measured once per
document/seed block, rather than duplicated twenty times. The tau = 1 subset is
the equal-temperature speculative control.

The primary quantity is paired latency speedup, time_AR / time_SD. We distinguish:

- Absolute acceleration relative to AR.
- The incremental benefit of temperature adjustment relative to an independently
  calibrated equal-temperature speculative configuration.
- Matched-gamma comparisons that isolate temperature from proposal length.

### Data and stages

Use [Salesforce WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext),
configuration `wikitext-2-raw-v1`. Reconstruct full articles before taking prefixes;
rows are not independent documents. Use one 128-token prefix per eligible article,
sample without replacement with a fixed seed, and store IDs, titles, source
revision, token IDs, and tokenizer revision. Reject articles shorter than the
required prefix. Check distinct IDs and normalized text hashes across phases.

1. **Feasibility pilot:** four articles from train, one seed, all 21 methods.
   Validate memory, numerical behavior, timing boundaries, and runtime budget.
   Exclude these articles from subsequent phases.
2. **Calibration:** twelve articles from validation, three seeds, all 21 methods.
   Select the fastest temperature-free (tau, gamma) configuration and the fastest
   tau = 1 configuration using mean paired log-speedup, averaged first within
   article and then across articles. Break exact ties by smaller gamma, then tau
   closest to 1, then smaller tau. Freeze the choices before opening test timings.
3. **Evaluation:** twenty-four articles from test, three seeds, all 21 methods.
   This produces 1,440 speculative generations and 72 AR generations. The two
   preselected configurations provide the final selection-independent comparison;
   the full grid describes the response surface.

The pilot and calibration add 84 and 756 generations, respectively. For a new execution, if eligible distinct articles or runtime are insufficient,
revise counts using only pilot information and document the amendment before
calibration/test. The completed execution keeps its original counts. Do not silently
substitute windows from the same article or adapt sample size to significance.

Use independent seed namespaces for selection, execution order, generation,
overlap continuations, and bootstrap. Sharing a generation seed across methods
does not produce identical stochastic texts; it only creates reproducible runs.

### Mechanistic overlap analysis

Separately generate one target-only continuation of 128 tokens for each
calibration/test prompt, using dedicated seeds. Evaluate p and every q_tau on the
same resulting prefixes, including the initial prompt prefix. Align logits so
the distribution at each position predicts the next token.

Compute beta_tau at each prefix, average within article, then across articles.
Compute transformed distributions from reusable logits in memory-bounded chunks.
This is a diagnostic pass outside all latency measurements. It estimates overlap
along target-distributed histories; it need not predict exactly the acceptance
observed along surviving speculative proposals. Accepted/proposed and
accepted/checked counts are operational diagnostics, not substitutes for this
common-prefix overlap estimate.

### Measurement protocol

- Evaluation mode, no gradients, warm-up of AR and all speculative configurations.
- Fresh generation state for each run; no cross-method prefix-cache reuse.
- Same attention backend and precision for AR and speculative execution.
- Synchronized wall-clock timing on CUDA, with CPU timing supported separately.
- Primary latency includes prompt prefill for every participating model, drafting,
  verification, probability operations, sampling, and cache rollback. Exclude
  downloads, model loading, tokenization, text decoding, file writes, and overlap
  diagnostics. Record this scope in the output.
- Randomize method order within each article/seed block, and article order within
  repetitions. Record order and timestamps. Avoid concurrent GPU workloads.
- Generate exactly 128 tokens, ignoring EOS consistently during timing. Shorten
  the final block to respect the budget, reserving the correction/bonus slot.
  Normal EOS behavior remains a correctness-test requirement.
- Record allocated and reserved peak GPU memory, total time, token counts,
  target/draft calls, proposed/checked/accepted tokens, rejected blocks, and output
  token IDs. Profile component costs separately so instrumentation does not bias
  the primary timings.

### Analysis and final figures

For each condition, average log(time_AR / time_SD) over seeds within each article,
then average across articles and exponentiate. This is geometric paired speedup,
not an aggregate-throughput ratio. Resample articles, keeping all their methods
and seeds together, for uncertainty estimates. Tokens and seeds are not independent
experimental units.

The primary comparison is time_equal_temperature / time_temperature_adjusted for
the configurations selected on calibration. Report a 95% article-bootstrap CI.
If selection yields the same configuration, the ratio is identically one; report
that outcome without a spurious significance test. Grid-wide curves are descriptive
with pointwise CIs explicitly labeled; do not present the best test-grid cell as
a preselected winner or make twenty uncorrected confirmatory claims.

1. **Overlap versus draft temperature:** article-level mean beta_tau with 95% CIs
   and tau = 1 reference. This explains proposal quality.
2. **Speedup versus gamma:** one curve per draft temperature, 95% CIs, and AR line
   at one. This shows whether better proposals improve actual runtime.

A compact table reports the two calibrated choices, absolute speedups, their
direct latency ratio, uncertainty, and peak memory. Component profiles and
acceptance counters support interpretation without adding more report figures.

### Interpretation, correctness, and limits

Higher overlap plus lower latency supports temperature adjustment for this pair.
Higher overlap without lower latency shows a systems limitation. An optimum at
tau = 1, an inconclusive interval, or slower-than-AR decoding is also a valid
finding. Small improvements with broad intervals are not evidence of useful gains.

Before timing, validate finite-distribution mass accounting and conditional
sequence distributions with unequal temperatures, causal alignment, cache
rollback, EOS, and final blocks. Equal random seeds or similar-looking outputs
do not establish stochastic correctness. Floating-point execution only
approximates the exact-arithmetic guarantee.

Results concern this corpus, model pair, precision, device, and implementation.
The overlap-independence and constant verification-cost assumptions of the
paper's latency model are not universal. Do not extrapolate to TPU results,
large-batch serving, other models, energy savings, or all consumer GPUs.
Historical Pythia results are preserved separately and are not observations in
either experiment. See the [historical code review](runs/legacy_pythia/CODE_REVIEW.md). The completed
implementation plan is retained in
[runs/gpt2/design/IMPLEMENTATION_PLAN.md](runs/gpt2/design/IMPLEMENTATION_PLAN.md).
Historical Pythia artifacts live in `runs/legacy_pythia/`; current final results
and interpretations are summarized in [HANDOFF.md](HANDOFF.md).

### Completed execution and reporting boundaries

The run in `runs/gpt2/` completed validation, pilot, calibration, evaluation,
common-prefix diagnostics and final analysis. Its immutable configuration and
provenance are stored in `resolved_config.json` and `provenance.json`; raw
observations remain in the phase JSONL files. Evaluation contains 1,512 timed
runs over 24 articles and three sampling repetitions.

Both calibration selections chose tau = 1 and gamma = 2. That configuration's
test speedup over AR was 1.3486, with a 95% article-bootstrap CI of
[1.3306, 1.3670], approximately 25.8% less latency. The adjusted-versus-control
ratio is exactly one because both labels refer to the SAME configuration and
measurements. It is not a statistical equivalence result and does not establish
that every other temperature is worse in every setting. Do not select another
winner from the test grid and call it a calibration-selected result.

Preserve `summary.json`, `selection.json`, and the two figures as the evidence
for these statements. The current runner records total latency, counters and
memory. Its optional separate profiling trace was not part of the automatic
completed pipeline; component-specific causal explanations must therefore remain
hypotheses unless a separately labeled diagnostic run is performed. Three
sampling seeds per article are repeated measurements, not training replications.


## Experiment 2 — Training-corpus affinity, domain robustness and proposal length

### Status and relationship to the existing study

This is the definitive expanded protocol agreed on 2026-12-08. It replaces the
single-domain, fixed-gamma design as the specification for the next study, without
changing the interpretation or files of any previous execution. The existing
implementation supports a WikiText-2 cross at gamma = 2; its full-size GPU smoke
passed with all four real pairings. That implementation does NOT yet support the
multidomain/gamma sweep specified here. No code, configuration, running process
or existing measurement is changed by this documentation update.

The earlier restricted study uses four pilot articles, twelve calibration
articles and twenty-four evaluation articles, three repetitions in the latter
two phases, and six conditions per document/repetition: 24 + 216 + 432 timed
runs. Preserve it as a restricted preliminary study. It is not the pilot or test
sample for the expanded protocol, and its test results must not determine new
sample selection, gamma values or stopping decisions.

### Question, hypotheses and mechanism

**Across a small but varied collection of text, does a better approximation of
the target distribution allow longer speculative blocks to remain useful, and
does sharing the training-corpus recipe help produce that approximation?**

Use eight Dolma/C4 pairings (two targets, two draft corpora, two draft sizes)
at gamma in {1, 2, 4, 8}. Treat pairing and proposal
length as the main study dimensions. Three equally weighted evaluation domains
provide stratified coverage and a bounded robustness analysis, rather than a
large search over domain-by-parameter interactions. Both temperatures remain 1.
No models are trained or fine-tuned.

The proposed chain is:

    training-recipe affinity -> greater conditional output overlap
                            -> longer consecutive accepted proposal prefixes
                            -> potentially greater benefit from increasing gamma.

These links must be assessed separately. Shared recipes need not yield greater
overlap. Stochastic acceptance depends on full probability distributions, not
only argmax agreement. Higher mean overlap need not yield the same acceptance-run
pattern, because overlap varies with the prefix and successive acceptances are
not generally independent. Longer accepted prefixes need not lower latency when
drafting and verification become more expensive.

- **Affinity:** compare matched and crossed drafts within each target, on common
  target-generated histories; do not assume DD and CC are closest in advance.
- **Block tolerance:** test whether higher-overlap pairings exhibit stronger
  survival of consecutive proposals as block length grows.
- **Practical consequence:** measure whether this shifts the fastest gamma or
  improves relative speedup at larger gamma. A positive mechanism result without
  a latency gain is informative.

This extends the paper's experimental evidence; it does not claim novelty
relative to all subsequent literature or a universal law about shared data.

### Models, authoritative sources and checkpoint identity

Use the official Ai2 repositories below. Names such as `150M` and `1B` are the
published scale labels; they are not the complete parameter counts in the
uploaded untied-embedding checkpoints.

| Role | Training recipe | Official checkpoint repository | Stored parameters |
| --- | --- | --- | ---: |
| Target D | Dolma 1.7 | [allenai/DataDecide-dolma1_7-1B](https://huggingface.co/allenai/DataDecide-dolma1_7-1B) | 1,279,854,592 |
| Target C | C4 | [allenai/DataDecide-c4-1B](https://huggingface.co/allenai/DataDecide-c4-1B) | 1,279,854,592 |
| Draft D | Dolma 1.7 | [allenai/DataDecide-dolma1_7-150M](https://huggingface.co/allenai/DataDecide-dolma1_7-150M) | 190,532,352 |
| Draft C | C4 | [allenai/DataDecide-c4-150M](https://huggingface.co/allenai/DataDecide-c4-150M) | 190,532,352 |
| Draft D, smaller | Dolma 1.7 | [allenai/DataDecide-dolma1_7-16M](https://huggingface.co/allenai/DataDecide-dolma1_7-16M) | 26,467,792 |
| Draft C, smaller | C4 | [allenai/DataDecide-c4-16M](https://huggingface.co/allenai/DataDecide-c4-16M) | 26,467,792 |

Stored counts were checked against the official Hugging Face model API's
`safetensors.total` metadata on 2026-12-07. Verify the count again after loading
with `sum(p.numel() for p in model.parameters())`, and record both the scale label
and actual count. The model-card hyperparameter tables use a different counting
convention; do not use their smaller numbers to budget VRAM.

The [DataDecide repository](https://github.com/allenai/DataDecide) documents model
recipes, training corpora, hyperparameters and evaluations. Dolma 1.7 is a
heterogeneous mixture; C4 is filtered Common Crawl text. They are different but
not disjoint data distributions. The published training budgets are approximately
15B tokens at the small scale and 100B at the large scale, equal across the two
corpus variants at each scale. A target and its draft therefore share a recipe,
not an identical number or sequence of observed training examples.

At preparation, pin final default-training-seed checkpoints to immutable commits;
verify their final steps and token counts rather than assuming any `main` branch
is necessarily the desired training endpoint. Compare full configs between D/C
at each scale. Confirm matching layers, width, heads, activation, normalization,
embedding tying, context length, vocabulary, optimizer/schedule and training
budget to the extent documented. Log any deviations and amend the interpretation
before timing. Pin the Ai2 loading implementation and all dependencies as well.

All six participating checkpoints must use the same token IDs, tokenization rules and special-token
semantics. On 2026-12-07, all four official `tokenizer.json` files were retrieved
and found identical after canonical JSON serialization (SHA-256:
`8712594293af3aa717abbe91bc01b4ff8d4305f5339dd4196dddaf2575d9f322`).
They differ from Pythia, including EOS IDs. This is a metadata check, not an OLMo
execution test. Preflight must recheck the pinned tokenizers and output dimensions;
no Pythia remapping or cross-tokenizer speculative algorithm is part of this study.
Also record how model-vocabulary padding beyond valid tokenizer IDs is handled.
Any masking must define the same explicit target distribution in AR and SD.

### Conditions, controls and fixed settings

| Target / draft | Draft D: Dolma | Draft C: C4 |
| --- | --- | --- |
| Target D: Dolma | DD: matched | DC: crossed |
| Target C: C4 | CD: crossed | CC: matched |

| Setting | Expanded study |
| --- | --- |
| Proposal lengths | gamma = 1, 2, 4, 8, for EACH of the eight pairings |
| Temperatures | Target = 1, draft = 1; no temperature sweep |
| Precision | FP16 weights; FP32 probabilities, acceptance and residual correction |
| Attention backend | One validated backend supported by the local GPU, consistent across cells |
| Batch / prompt / output | 1 / 128 tokens / exactly 128 new tokens |
| EOS / top-k / top-p | Ignore EOS for fixed-length timing; no probability truncation |
| Training checkpoints | Same pinned four checkpoints across every domain and gamma |

Each document/repetition has 32 SD conditions plus two cached AR controls, one
per target: **34 timed generations**. Measure each AR control once and reuse it
for all sixteen conditions belonging to its target. Do not duplicate AR per gamma.
All methods receive the same prompt and output budget. Same-seed stochastic
outputs can differ; comparisons are paired by document and repetition, not by
identical generated strings.

### Bounded, diverse evaluation collection

| Stratum | Proposed authoritative source | Coverage |
| --- | --- | --- |
| Encyclopedic prose | [Salesforce WikiText-103 raw](https://huggingface.co/datasets/Salesforce/wikitext) | Formal prose across topics; continuity with the preliminary study |
| Web prose | [Ai2 C4 English validation](https://huggingface.co/datasets/allenai/c4) | Web styles and material close to the C4 training recipe |
| Python code | [CodeParrot clean-valid](https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid) | Code structure, repetition and a different vocabulary mix |

Freeze exact revisions, files/shards and bounded source pools before timing;
never download entire pretraining corpora for this small evaluation. Sample
reproducibly across the selected pools rather than taking their first records.
CodeParrot's repository calls its available split `train` despite the dataset
name ending in `valid`; record actual source split names, not inferred names.
Paloma remains a possible source for a future revision, but this protocol does
not depend on accepting its gated-access agreement.

Assign PROJECT pilot/calibration/test partitions with fixed, domain-stratified
sampling and group-disjoint identities. These are evaluation partitions, not
model training data. For Wikipedia, use a sufficiently large bounded article
pool (e.g. from WikiText-103 train) and create project partitions if the standard
validation/test article counts cannot support the chosen sample size. Do not
silently exceed source capacity or reuse previously inspected articles to fill
quotas. For web, use separate sites/registrable-domain groups across phases; for
code, split by repository. Use one selected document per group so that bootstrap
units remain plausibly independent. Preserve article, URL/site and repository/
file metadata. Check source identities and normalized content hashes against
all previously used pilot/smoke/main documents, and exclude known overlaps.

Sampling and filtering rules are fixed before any new acceptance/timing result:

- One window per selected article/page/repository; no many-window pseudoreplication.
- Require enough tokens for a 128-token prompt and a separate 128-token real-text
  continuation. Exclude empty, corrupt or duplicated documents.
- Choose an eligible window offset reproducibly from a document-specific seed;
  avoid systematically choosing the introduction. For code, prefer a line-aligned
  start and preserve whitespace/indentation. Record the exact offset and IDs.
- Exclude metadata-marked generated code and header-only/license-only windows
  using declared deterministic rules; do not filter according to model quality.
- Avoid concentration in one website or code repository. Keep source licensing
  metadata. Do not equate topic variety with diversity of writing styles.

Project partition separation is not evidence that examples were absent from
pretraining. Code and Wikipedia may overlap training sources, and the recipes
share substantial web content. Report that limitation. The domain label refers
to the prompt source; generated continuations need not remain on-domain.

### Sample sizes and stages

The nominal regime is:

| Phase | Documents per domain | Domains | Sampling repetitions | Conditions per document/repetition | Timed runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent pilot | 3 | 3 | 1 | 34 | 306 |
| Calibration | 12 | 3 | 2 | 34 | 2,448 |
| Test | 48 | 3 | 3 | 34 | 14,688 |
| Total | 63 | 3 | — | — | 17,442 |

Thus the nominal test has **144 independent document/group units**, not 14,688
independent observations. Repetitions reduce sampling/timing noise but do not
replace new documents. The number of training seeds remains one per model.

1. **Prepare:** cache weights and bounded dataset pools; freeze source and group
   identities, candidate documents, code/runtime and all four model revisions.
   Verify the common token space and padding policy. Use a new run namespace;
   previous preliminary results are not overwritten or pooled.
2. **Validate and pilot:** exercise all eight pairings, all gamma values and all
   three domains. Measure full campaign wall time, transfers/warmup, worst-case
   memory (including gamma = 8), numerical behavior and diagnostic cost. Pilot
   documents are excluded from calibration/test.
3. **Fixed schedule:** retain 48 test documents per domain, 12 calibration
   documents per domain and three pilot documents per domain. The extra draft
   size does NOT reduce document counts. Freeze identities, ordering and resume
   policy. Pilot timings update the ETA only, not the sample size.
4. **Calibration:** run its full 2,448-condition schedule, collect independent
   quality/overlap diagnostics, and select gamma for each pairing by the rule
   below. Keep all eight pairings regardless of their measured quality.
5. **Test:** run the complete eight-pair/four-gamma grid with three sampling seeds.
   Preserve all cells, including slowdowns. No test-set gamma selection or
   significance-based sample-size extension.
6. **Independent diagnostics/analysis:** evaluate both drafts on each target's
   common histories, calculate paired contrasts and clustered uncertainty, and
   regenerate the final figures/tables. Heavy diagnostic passes are never inside
   the primary latency timer.

### Eight-to-twelve-hour planning estimate (no automatic cutoff)

Target approximately **8–12 hours including validation, pilot, calibration, test
and diagnostics**, preferably around 9–10 hours. This range is solely a planning
reference for sample sizing, NOT an execution deadline or stopping rule. Once
the schedule is frozen, finish it even if actual execution exceeds 12 hours.
Forty-eight test units per domain is a starting point, not a duration guarantee.
Weights and corpus should be cached before launch; report preparation/download
time separately from model execution and include it in any whole-campaign ETA.
Do not assume unbounded network downloads fit the planning estimate.

The restricted gamma = 2 study measured roughly 2.45 seconds per timed condition
INCLUDING scheduling transfers/warmup in wall time. This is only an anchor:
gamma = 8 and other domains have not been measured. Predict from the new pilot
using complete 34-condition document/repetition blocks, with domains equally
weighted, rather than scaling GPU-generation time alone.

Let T_block be the pilot mean full-block wall time, and N be test documents per
domain. A planning calculation is:

    test blocks        = 3 domains * N documents * 3 repetitions = 9N
    calibration blocks = 3 domains * 12 documents * 2 repetitions = 72
    predicted time(N)  = elapsed validation/pilot time
                       + T_block * (72 + 9N)
                       + separately estimated diagnostic/analysis time.

Apply a 25% contingency when reporting an ETA. Do not reduce the fixed number
of documents, remove cells or stop because runtime is longer than originally
estimated. The user explicitly accepts the extra time for the second draft size.
The 8–12-hour range is no longer a sizing constraint; finish all 17,442 main
measurements and diagnostics. Downloads and the separate smoke are additional.

Arrange the test schedule in randomized balanced packs, each containing one
complete document from each domain with all methods/repetitions. Update the ETA
between packs, but do not stop, skip packs, reduce N or truncate diagnostics merely
because elapsed time reaches 8, 10 or 12 hours. No wall-clock watchdog should
terminate the study for exceeding this planning range. Keep durable progress and
checkpoint handling so an explicit user interruption, process failure or external
resource interruption can be resumed. Incomplete runs remain partial/provisional
until the frozen schedule is finished; final inference must not silently discard
incomplete units. Never stop or extend the sample according to significance.

### Hardware, randomization and timing boundaries

One FP16 target/draft pair has about 2.94 GB (2.74 GiB) of weights. The previous
full-size gamma = 2 smoke used about 2.82 GiB allocated / 2.90 GiB reserved GPU
memory, but that is not a measured peak for the new gamma = 8 regime. Keep inactive
models in CPU RAM and only the active pair on the 6 GiB RTX 2060. All six models'
FP16 weights together occupy about 5.58 GiB before caches/activations and must
not be loaded simultaneously onto this GPU. Do not silently use BF16, offload
part of an active model, or change precision after OOM.

Randomize the 18 conditions within document/repetition, with reproducible balanced
scheduling across domains. Do not measure all matched pairs or gamma = 8 in a
single late-night segment. Log switch order and warm up after placement. Model
loading, CPU/GPU transfers, warmup, tokenization, output text decoding, persistence
and diagnostics are excluded from synchronized generation latency but INCLUDED
in campaign-duration planning. Generation latency includes both participating
models' prefill, drafting, verification, sampling and rollback. Use identical
boundaries for AR and SD. One process owns the GPU lease; reject source/config/
runtime changes on resume. Preserve previous attempts with fresh output directories
for forced reruns. CPU tests are software checks, not observations in this study.

### Metrics and their definitions

| Metric | Definition / role |
| --- | --- |
| Generation latency L | Synchronized prefill plus generation; main operational observable |
| Absolute speedup S(g) | Same-target AR latency / SD latency at gamma g, paired within document/repetition |
| Relative gamma benefit R(g) | S(g) / S(1); separates block-length benefit from a generally faster pairing |
| Common-prefix overlap beta | sum_x min(p_t(x given h), q_d(x given h)); full-distribution affinity |
| Consecutive acceptance K | Accepted prefix length before the first rejection, capped by effective proposal length |
| Survival / full acceptance | P(K >= k) and P(K = effective block length), with denominators and censoring explicit |
| Tokens per verification | Emitted tokens / target forward calls; includes correction/bonus tokens |
| Checked acceptance / utilization | accepted / checked and accepted / proposed, kept distinct |
| Calls, rejected blocks, wasted proposals | Operational work diagnostics, not direct FLOP/energy measurements |
| Peak allocated/reserved memory | Feasibility and overhead for each pairing and gamma |
| Real-text draft NLL/perplexity | Independent predictive-quality diagnostic on calibration reference continuations |

Log a histogram of consecutive acceptance counts conditioned on the EFFECTIVE
proposal length, plus the number of blocks of each length. Final shortened blocks
must not masquerade as fully accepted gamma = 8 blocks. Use full-size blocks for
like-for-like survival curves, or present shortened blocks separately. A value
K = gamma is right-capped; it does not mean rejection would occur at gamma + 1.
Counts must be collected consistently with negligible overhead, with heavy
profiling on a separate workload outside the main benchmark.

For each calibration/test document, generate one dedicated 128-token AR history
with EACH target, with diagnostic seeds independent of benchmark seeds. On each
history, evaluate BOTH drafts at the exact same prefixes. These histories and
beta values do not depend on gamma and are computed once, not four times.
Chunk full-vocabulary diagnostics to bound memory. Histories from different
targets may differ; compare drafts within target before averaging targets.

Mean overlap alone is not a sufficient explanation of block survival: report
measured K distributions rather than assuming independent acceptance trials with
constant beta. The paper's geometric-token formula is an explanatory approximation,
not an identity to impose on these data. Optional top-1 agreement is descriptive
and cannot replace overlap in stochastic decoding.

Teacher-force each draft on the separate REAL reference continuations from
calibration documents. Average token NLL within document, then equally across
documents/domains; report exp(mean NLL) as perplexity. Generated target histories
are not a general language-quality benchmark. A draft quality gap is reported,
not used to replace a checkpoint after viewing test behavior or adjusted away
as though it could not mediate the training-data effect.

Save per-run domain/group/document identity, window offset, exact prompt/output
IDs, models/revisions, gamma/effective-block counters, seed, order, timestamps,
latency, memory and timing scope. Keep sampling seeds distinct from model-training
seeds. Retain all raw measurements, validation, provenance, schedule, budget
freeze, calibration choices, completion/interruption state and actual duration.

### Calibration-selected gamma, without test selection

For each of the eight pairings choose one gamma maximizing mean paired log-speedup
on calibration, giving each document equal weight within domain and each domain
weight 1/3. Average its two repetitions within document first. Break exact ties
by smaller gamma. Save eight choices and the calibration input digest BEFORE new
test results are examined. Do not select a different gamma for each domain in
the primary comparison; that would multiply choices on small calibration samples.

Evaluate the eight preselected choices on test, alongside the full descriptive
gamma curves. Report calibrated choices as selections from a finite noisy grid,
not guaranteed population optima. The highest point on a test curve may be shown
as an observed maximum, but not described as an independently selected winner.

### Paired estimands and pre-specified comparisons

Let L[t,d,z,i,r,g] be SD latency for target t, draft d, domain z, document i,
repetition r and gamma g. Define per-document log-speedup and gamma benefit:

    s[t,d,z,i,g] = mean_r log(L_AR[t,z,i,r] / L[t,d,z,i,r,g])
    rho[t,d,z,i,g] = s[t,d,z,i,g] - s[t,d,z,i,1].

Exponentiate averages of s for S(g) and of rho for R(g). First average documents
within domain, then give the three domains equal weight. Do not divide arithmetic
means of heterogeneous runtimes or pool all tokens into independent observations.

The corpus-affinity contrast from the restricted study extends to each gamma:

    a_D[z,i,g] = mean_r log(L[D,C,z,i,r,g] / L[D,D,z,i,r,g])
    a_C[z,i,g] = mean_r log(L[C,D,z,i,r,g] / L[C,C,z,i,r,g])
    m[z,i,g]   = (a_D[z,i,g] + a_C[z,i,g]) / 2
    G(g)      = exp(mean_z mean_i m[z,i,g]).

G(g) > 1 indicates an average matched-corpus latency advantage at that gamma.
A pre-specified primary interaction contrast is:

    J = log G(8) - log G(1), reported also as exp(J) = G(8)/G(1).

A positive J supports a greater matching advantage at long versus short blocks;
it does not by itself establish the full mechanism. Matching must first be
checked against observed overlap and survival. Do not automatically equate
matched labels with greater distribution similarity. Other gamma contrasts,
per-domain effects, selection outcomes and quality diagnostics are secondary
and descriptive; do not turn every cell into an uncorrected confirmatory test.

For the mechanistic matched contrast use beta differences within target:

    b_D[z,i] = beta_bar[D,D,z,i] - beta_bar[D,C,z,i]
    b_C[z,i] = beta_bar[C,C,z,i] - beta_bar[C,D,z,i]
    B = mean_z mean_i (b_D[z,i] + b_C[z,i]) / 2.

Report B in percentage points and show the two row differences. If one draft wins
with both targets, that is not a preference reversal favoring matching. Positive
average contrasts can be dominated by one target/domain; retain row/domain
results. Higher matched affinity can coexist with SD slower than AR in all cells.

### Uncertainty, figures and interpretation

Use 20,000 fixed-seed STRATIFIED document-cluster bootstrap resamples: resample
units within each domain, preserving every target, draft, gamma, repetition,
AR control and diagnostic history belonging to each unit. Keep equal domain
weights in each resample. Compute the primary interaction's two-sided 95% CI
from paired per-document contrasts. Other effect/curve intervals are explicitly
pointwise descriptive 95% CIs; define and correct a family before adding any
additional confirmatory tests. Repetition and token counts are not sample sizes.

Intervals crossing the null are inconclusive, not proof of no effect. Report
magnitudes and practical relevance rather than seeking a significant result.
Do not claim statistical power from the time budget alone. One training seed
per checkpoint means bootstrap uncertainty covers evaluation documents, not
replication of model training. The four pairing averages, or twelve pairing/domain
averages, are not independent samples for a naive correlation test. Relations
between overlap, survival and gamma benefit are mechanism checks, not a causal
mediation analysis.

Retain detailed artifacts, but prioritize:

1. Speedup versus gamma for all four pairs, faceted by the three domains, with
   the AR reference at one and clear pointwise uncertainty. Show a domain-balanced
   summary in a table rather than hiding domain reversals in a pooled curve.
2. A compact mechanism display/table: common-prefix overlap and accepted-prefix
   survival, plus calibration-selected gamma, G(g), the primary interaction, and
   peak memory. Do not require a separate report figure for every diagnostic.

| Pattern | Interpretation |
| --- | --- |
| Greater overlap, stronger long-prefix survival and improved R(g) | Consistent with the proposed mechanism |
| Greater overlap/survival without latency benefit | Approximation improves, but drafting/verification costs absorb the gain |
| Corpus matching helps only in some domains | Evaluation-domain dependence, not a universal matching advantage |
| One draft wins across both targets | General draft quality/cost may dominate training-recipe affinity |
| Best gamma changes without supporting diagnostics | Inspect system costs and sampling variability before attributing a mechanism |

### Required implementation changes (not performed by this document update)

Reuse the validated OLMo adapter, cached AR/SD engine and protected common launcher.
The current fixed-gamma runner remains the executable preliminary protocol until
these extensions are implemented and tested:

1. Add three source adapters, group-disjoint partitioning, reproducible document
   windows, prior-document exclusion, reference text and equal-domain manifests.
   Unit-test reconstruction, offsets, deduplication and repository/site isolation.
2. Replace the six-condition fixed-gamma schedule with 34-condition blocks. Extend
   condition/row IDs with domain, window and gamma; AR uses null gamma and occurs
   once per target/document/repetition. Randomize all conditions and preserve
   balanced domain packs. Do not encode corpus or gamma as fake temperature values.
3. Add pilot-based one-time time-budget sizing, frozen candidate order, ETA
   updates and partial-result labels, WITHOUT a time-based termination policy.
   Time switches/warmup in campaign planning while excluding them from generation
   latency. Test user interruption, failure and resume at each phase, and refuse
   incompatible identities or missing/duplicate rows. Finish the frozen schedule
   even if it exceeds the preferred 8–12-hour planning range.
4. Extend generation counters with effective-length acceptance histograms. Test
   every rejection position, all-accepted blocks, EOS, final shortened blocks,
   output budgets and gamma = 8 memory, with probability alignment tolerances
   declared separately for FP16/FP32. Keep old study semantics unchanged.
5. Implement shared target histories and overlap reuse across gamma, independent
   calibration quality diagnostics and separately instrumented profiles. Save
   them apart from timing rows; do not add full-vocabulary logging to timed loops.
6. Implement calibration-only gamma selection, S/R/G/J/B estimators, stratified
   paired bootstrap and report figures. Test known synthetic interactions,
   draft-wins-for-both counterexamples, domain reversals, ties, equal latency,
   incomplete packs and missing cells. Preserve source/runtime/config hashes.
7. Use a fresh expanded-study namespace, with explicit regime/schema version,
   dataset/model commits, group/window manifests, source hashes, budget plan,
   calibration choices, raw runs, histories, diagnostics, interruption status and
   summaries. Completed preliminary runs remain protected. CPU tests must not
   download checkpoints incidentally; GPU acceptance requires all real pairings.

## Combined reporting and scope

Experiment 1 studies inference-time proposal transformation. The definitive
Experiment 2 studies corpus affinity and block length over a bounded diverse
collection. Preserve the existing gamma = 2 run as preliminary evidence, without
pooling its documents into the expanded test or using its outcomes to select
new favorable examples. A null result is not a reason to search for a favorable
dataset or omit a domain.

The course report is still at most six pages with a ten-minute presentation and
mandatory AI-assistance disclosure. Keep at most two main report figures: one
compact Experiment 1 result and one multidomain Experiment 2 gamma-curve figure.
Put overlap/survival and direct contrasts into small tables or supporting
artifacts. Pairing and gamma are the main experimental dimensions; domain effects
remain a limited stratified robustness analysis rather than another exhaustive
hypothesis sweep. Include hardware, precision, timing scope, exact N, uncertainty,
source/pretraining overlap and training-seed limitations. The initial revision
specified the study; the implementation and launch amendment below records the
subsequently authorized execution.

### Amendment: two draft sizes, frozen sample and launch gate (2026-12-08)

Both 150M and 16M are retained, each with Dolma and C4 variants. Matching and
size must not be confounded by introducing only the Dolma 16M. The original 2x2
corpus matrix and all corpus-affinity formulas apply SEPARATELY to each size s:
report S_s(g), R_s(g), G_s(g), J_s and B_s. Choose eight calibration-only gamma
settings (target x draft corpus x size), with smaller gamma breaking ties.
Use J_150M as the primary corpus-by-gamma contrast; the 16M replication and
between-size interactions are secondary descriptive comparisons with labeled
pointwise CIs, not an expanded family of uncorrected confirmatory tests.

Compare sizes within target, draft corpus and domain. Report predictive quality,
overlap, effective-length acceptance histograms, latency and memory. Do not choose
one winning size and discard the other after seeing test. The larger draft may
approximate better while the smaller one costs less; both successful and failed
latency tradeoffs are outcomes. The 16M scale was trained on approximately 1.6B
tokens rather than the 15B of the 150M scale, so size changes also change training
budget; do not claim a pure intervention on depth alone.

The expanded executable lives in `experiments/multidomain/` and is selected with
`run_experiments.py --experiment multidomain`. It keeps inactive models on CPU,
uses a fresh protected namespace and runs a separate smoke BEFORE the full study:
one pilot document per domain, every one of the 34 conditions, one repetition,
eight new tokens (102 smoke generations). The pilot smoke also validates actual
model cache alignment. A failed smoke prevents any full benchmark measurements.
Smoke documents belong to the software/pilot pool, never calibration/test.

The full study still uses 128-token inputs and 128-token outputs and retains
9 pilot, 36 calibration and 144 test units. Data/model revisions, bounded source
pools, grouping, hashes, offsets, seeds, schedules and calibration selection are
persisted; partial runs are resumable only under unchanged provenance. AR controls
are shared across BOTH sizes and all gamma values. No time-based termination is
introduced. Previous experiments and selection checks remain untouched.
