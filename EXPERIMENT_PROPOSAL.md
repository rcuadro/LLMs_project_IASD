# Experimental proposal: temperature-adjusted speculative decoding

Status: implementation available through `python -m specdecode`; main-model validation, pilot and scientific measurements are pending.
This document supersedes the experimental recommendations in the older resource
notes and the archived `EXPERIMENT.md`.

## Research question and motivation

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
pages, including mandatory disclosure of AI assistance. This proposal uses two
dimensions and two plots; it does not require training or large-scale evaluation.

## Mathematical basis and hypotheses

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

## Parallel verification does not require replicated models

Only ONE target model and ONE draft model are loaded. The draft generates gamma
tokens sequentially. The target then evaluates the proposed block with one causal
forward pass, returning the distributions for its positions and the bonus token.
Causal attention prevents each position from seeing later proposals.

For example, verification with gamma = 8 requires nine aligned next-token
distributions, not nine copies of the target's weights. With a cached prefix, the
implementation processes the required uncached suffix and proposed tokens;
precise indexing depends on whether the final committed token is already cached.
The implementation plan specifies this invariant explicitly.

Activations, logits, KV storage, and arithmetic work still grow with block length.
A single block forward is not guaranteed to cost the same time as a single-token
forward. This distinction matters on a consumer GPU and is part of the analysis.

## Hardware and model pair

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
estimate, not a measured peak. The pilot must verify simultaneous residency and
worst-case memory at gamma = 8. Token IDs, tokenizer behavior, special tokens,
output vocabularies, and context limits must be checked before running.

DistilGPT2 is not distilled from GPT-2 Large specifically. The pair is a feasible
compatible proposal pair, not a perfectly matched teacher/student experiment.
Its size ratio is also less favorable than the paper's best T5 setup. No 2–3x
speedup is promised.

For teammates, model identifiers, revisions, device, precision, and all study
settings will be configurable. CPU/FP32 provides a correctness path. Another
hardware/model configuration is a separate experiment with separate calibration
and results; it must not silently replace settings halfway through this study.

## Experimental conditions and controls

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

## Data and stages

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

The pilot and calibration add 84 and 756 generations, respectively. If eligible
distinct articles or runtime are insufficient, revise counts using only pilot
information and document the amendment before calibration/test. Do not silently
substitute windows from the same article or adapt sample size to significance.

Use independent seed namespaces for selection, execution order, generation,
overlap continuations, and bootstrap. Sharing a generation seed across methods
does not produce identical stochastic texts; it only creates reproducible runs.

## Mechanistic overlap analysis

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

## Measurement protocol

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

## Analysis and final figures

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

## Interpretation, correctness, and limits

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
this experiment. See [CODE_REVIEW.md](CODE_REVIEW.md) and
[archived implementation plan](DISCARDED/IMPLEMENTATION_PLAN.md).
