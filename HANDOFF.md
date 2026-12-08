# Experimental work handoff

Updated: 2026-12-08, after completion of both final experiments.

This document brings teammates and their coding agents up to date. It summarizes
what actually ran, where the evidence lives, what we can conclude, and how to
present the results. It is not a request to rerun or modify the experiments.

**For concrete questions about experimental design or behavior, inspect the
implementation and saved configurations.** Do not infer implemented behavior
solely from this handoff or the proposal. In particular, check scheduling,
seed construction, cache management, timing boundaries, data grouping and
statistical aggregation in the files listed below. If a planned diagnostic is
absent from the completed pipeline, do not claim it was performed.

## 1. Current state and authoritative evidence

Both final studies completed successfully. The multidomain study finished at
2026-12-08 16:44:55 UTC (17:44:55 Europe/Madrid); its supervisor recorded exit
code 0. No rerun is needed to obtain the final results.

| Study | Authoritative result directory | Role |
| --- | --- | --- |
| Draft-temperature study | `runs/gpt2/` | Final Experiment 1 |
| Multidomain corpus/size/gamma study | `runs/multidomain-20261208T012213224881Z-0d2152/` | Final Experiment 2 |
| Earlier DataDecide comparison | `runs/datadecide-20261207T232149556572Z-244239/` | Preliminary single-domain, gamma=2 evidence only |
| Draft-size screening | `runs/draft_selection-20261208T003526716196Z/` | Calibration screening, not final test evidence |
| Software checks | `runs/software_checks/` | Implementation checks, not scientific test results |

For each final study, start with `summary.json`, then `resolved_config.json`,
`selection.json`, `provenance.json`, the phase JSONL files, and `corpus.json`.
The latter contains the frozen sample and token windows. Model/dataset commits
and source hashes are saved; use those rather than mutable online defaults.

The repository is ready for teammate review: both final runs, their configurations,
raw observations, summaries and report figures are available locally. There is
one main launcher (`run_experiments.py`); analyses and editable input configs
live with their runs. The historical Pythia archive is isolated under
`runs/legacy_pythia/`. `DISCARDED/` and the root `analysis/` and `configs/`
directories have been removed. See README for the cleaned layout.

The final-result artifacts and this cleanup are included together in the
teammate handoff. Both run statuses and summaries are final. Historical campaign
PIDs and machine paths remain execution records, not portable commands. No
benchmark rerun is needed to inspect the results.

`runs/multidomain-20261208T012213224881Z-0d2152/analysis/partial-20261208/` and
`runs/multidomain-20261208T012213224881Z-0d2152/analysis/partial-20261208-two-repetitions/` are obsolete intermediate analyses
using one and two complete test repetitions. Use the final run for reporting.
Do not pool preliminary, screening, calibration and final test measurements.

## 2. Shared question and measurement protocol

The common question is how proposal quality and proposal length interact with
actual speculative-decoding latency. We explored two ways of changing the
draft distribution: inference-time temperature, and training-corpus recipe.
The second study additionally compares two draft sizes.

Both final experiments use:

- Cached autoregressive target sampling as the AR baseline, and cached
  speculative decoding with rejection correction.
- Target temperature 1, stochastic sampling, batch size 1, 128 input tokens and
  exactly 128 output tokens; EOS does not stop generation early.
- An NVIDIA RTX 2060 with approximately 6 GB VRAM, FP16 model execution and
  FP32 probability calculations. Consult each run's provenance for its exact
  software environment; the two studies use different Transformers environments.
- Timing of prefill plus generation, including sampling and cache handling.
  Downloads, model loading/placement, tokenization, warmup, file I/O and separate
  diagnostics are excluded. Both draft and target prefill costs belong to SD.
- Randomized condition order within document/repetition blocks and warmup.
- Paired latency speedup `S = time_AR / time_SD`: values above 1 are faster
  than AR. A speedup of 1.35 means approximately 26% less latency, not 35% less.
- Three generation-seed repetitions per document and configuration in final
  evaluation. These are repeated measurements, not independently trained models.

Reported speedups are geometric means of paired ratios: average log ratios
within document over repetitions, then across documents. They are not pooled
throughput ratios. Confidence intervals resample documents/articles as clusters,
not individual tokens or all timed rows as independent observations.

## 3. Experiment 1: draft temperature

Target: `openai-community/gpt2-large`. Draft: `distilbert/distilgpt2`.
Only the draft temperature changes: tau in {0.5, 0.75, 1, 1.25, 1.5}, crossed
with gamma in {1, 2, 4, 8}, plus one shared AR condition: 21 conditions total.
The transformed proposal distribution is used in acceptance and correction.

Data: WikiText-2 raw, with 4 pilot articles from train, 12 calibration articles
from validation and 24 evaluation articles from test. Pilot/calibration/test
repetitions are 1/3/3, giving 84/756/1,512 timed generations.

Master seed: `20261120`. Generation seeds vary by phase, document and repetition,
and are shared across temperature/gamma/AR conditions. Final evaluation contains
72 distinct generation seeds (24 articles x 3 repetitions). Sharing a seed does
not imply identical generated strings across algorithms.

Calibration separately selected the best unrestricted (tau, gamma) and best
tau=1 configuration. **Both selected tau=1, gamma=2.** On final test:

- Speedup over AR: **1.3486x**, 95% article-bootstrap CI **[1.3306, 1.3670]**.
- Approximately **25.8% lower latency** than AR.
- The temperature-adjusted-versus-control ratio is exactly 1 because both
  selections refer to the same configuration and measurements. This is not a
  statistical equivalence test between different temperatures.

Independent common-target-history diagnostics on the 24 evaluation articles
give these mean distribution overlaps, `sum(min(p, q_tau))`:

| Draft tau | 0.5 | 0.75 | 1 | 1.25 | 1.5 |
| --- | --- | --- | --- | --- | --- |
| Overlap | 0.456 | 0.554 | **0.602** | 0.533 | 0.424 |

Interpretation: speculative decoding accelerates this pair, but the tested
temperature transformations provide no additional calibration-selected benefit.
Do not conclude that temperature adjustment can never help other model pairs.

## 4. Experiment 2: corpus affinity, gamma and draft size

All six models are official `allenai/DataDecide-*` checkpoints:

| Role | Dolma recipe | C4 recipe |
| --- | --- | --- |
| Target | `DataDecide-dolma1_7-1B` | `DataDecide-c4-1B` |
| Larger draft | `DataDecide-dolma1_7-150M` | `DataDecide-c4-150M` |
| Smaller draft | `DataDecide-dolma1_7-16M` | `DataDecide-c4-16M` |

D and C in the code mean Dolma and C4. The size names are checkpoint labels;
actual total parameter counts are approximately 1.280B, 190.5M and 26.5M,
respectively. Both draft sizes have BOTH corpus variants. Within each size,
compare all four target/draft corpus combinations at gamma in {1, 2, 4, 8}.
There are 32 SD conditions and two shared AR controls: **34 conditions**.
AR is reused across sizes and gamma; do not duplicate it as independent data.

Data comprises three equally weighted domains:

| Domain | Source | Grouping unit |
| --- | --- | --- |
| Wikipedia | WikiText-103 raw train | Reconstructed top-level article |
| Web prose | C4 English validation | Registrable domain |
| Python | CodeParrot clean validation | Repository |

Sampling uses bounded source pools, deterministic group-based assignment and
fixed token windows; pilot/calibration/evaluation groups are separated. Python
windows start at line boundaries. See `experiments/multidomain/data.py` and the
saved manifest for exact filtering, offsets, grouping and exclusion rules.
These are bounded source samples, not representative random samples of the web.

Per domain: 3 pilot, 12 calibration and 48 evaluation documents. Across domains:

| Phase | Documents | Repetitions | Timed generations |
| --- | ---: | ---: | ---: |
| Pilot | 9 | 1 | 306 |
| Calibration | 36 | 2 | 2,448 |
| Evaluation | 144 | 3 | 14,688 |

Total main measurements: 17,442. A separate 102-generation, eight-output-token
smoke passed before the main study; it used pilot documents and is not included
in test statistics. The sample was not reduced and there was no time cutoff.

Master seed: `20261209`. Generation seeds vary by phase, document, repetition
and target, and are shared across that target's drafts/sizes/gammas/AR control.
Final evaluation has 864 distinct generation seeds (144 x 3 x 2 targets).

Calibration selected gamma=1 for all eight target/draft/size pairings. Final
test still measures the entire frozen gamma grid to evaluate the hypothesis.

### Absolute speed versus relative corpus advantage

Final speedups over AR, with equal domain weights and geometric averaging over
the two matched or two crossed pairings:

| Gamma | 150M matched | 150M crossed | 16M matched | 16M crossed |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.925x | 0.877x | 0.955x | 0.915x |
| 2 | 0.839x | 0.767x | 0.847x | 0.796x |
| 4 | 0.663x | 0.582x | 0.645x | 0.596x |
| 8 | 0.444x | 0.374x | 0.416x | 0.378x |

No tested condition has an aggregate speedup above AR. The best observed
aggregate condition is target Dolma + draft Dolma 16M, gamma=1:
**0.9674x [0.9618, 0.9730]**. Its Python-only result is 1.0077x, but an additional
pointwise document-bootstrap CI is [0.9951, 1.0211], which includes 1. Do not
present this tiny subgroup estimate as clear acceleration.

For each draft size, define corpus advantage:

`G(g) = sqrt((S_DD(g) / S_DC(g)) * (S_CC(g) / S_CD(g)))`.

The first subscript is target corpus, the second draft corpus. This is the
balanced matched/crossed comparison, with document-level paired calculations.
The report should distinguish it explicitly from speedup over AR.

| Draft size | G(1) | G(8) | G(8)/G(1), with 95% CI |
| --- | ---: | ---: | --- |
| 150M | 1.0546 | 1.1867 | **1.1253 [1.1098, 1.1413]** |
| 16M | 1.0433 | 1.0997 | **1.0541 [1.0428, 1.0655]** |

The prespecified primary interaction is `log G(8) - log G(1)` for 150M; the
table gives its exponentiation. The 16M replication and other comparisons are
secondary. The increasing relative advantage supports the hypothesis that
affinity buffers the penalty of longer blocks. It does NOT show that increasing
gamma improves absolute latency: every aggregate pairing gets slower.

### Domain and target asymmetry are central findings

For 150M drafts, matched-corpus advantage by domain is:

| Domain | G(1) | G(8) |
| --- | ---: | ---: |
| Wikipedia | 1.019 | 1.059 |
| Web | 1.004 | 1.022 |
| Python | **1.146** | **1.545** |

For 16M on Python it grows from 1.112 to 1.301; in web it remains approximately
1. The aggregate interaction is mainly driven by Python. The target asymmetry
is also important: Dolma drafts strongly benefit the Dolma target on Python;
differences for the C4 target are much smaller. Matching is not uniformly best
in every individual target/domain/size cell.

Final independent overlap diagnostics use one common 128-token target-generated
history per document/target, then evaluate all four drafts on those same
prefixes. There are 288 histories, outside the timing measurements. For Python
with 150M drafts:

| Target | Dolma draft overlap | C4 draft overlap |
| --- | ---: | ---: |
| Dolma | **0.764** | 0.359 |
| C4 | 0.572 | **0.606** |

This supports the observed compatibility difference. It does not isolate a
universal causal effect of sharing a corpus. `quality.json` additionally records
draft NLL on real calibration continuations, not on final test references.
For Python, mean NLL is 1.857 versus 5.066 for Dolma/C4 150M drafts, indicating
a substantial domain-quality difference as well as a matching comparison.

### Acceptance, cost and draft size

At gamma=1, the pooled accepted/verified fraction is approximately 61.9% for
150M drafts and 45.2% for 16M drafts. Nevertheless, 16M is generally faster at
small gamma. Better proposal accuracy does not automatically outweigh draft cost.

With 150M drafts, increasing gamma from 1 to 8 increases emitted tokens per
target call from about 1.61 to 2.61, but draft proposals per emitted token rise
from 0.61 to 2.96. For 16M the corresponding changes are 1.45 to 1.86 and 0.68
to 4.16. These are pooled operational counters, not document-geometric estimates.
They demonstrate that fewer target calls can coexist with more total work and
worse latency. Accepted/verified is not the independent common-prefix overlap
estimate, and discarded suffix proposals are not independent rejection trials.

Detailed component-level attribution to GPU kernels, synchronization, cache
operations or layer depth remains a hypothesis: this final study did not record
a separate component timing profile. Do not use profiles from earlier software
checks as measurements of the final protocol.

## 5. Recommended report narrative and figures

The course asks for a report of at most six pages, a ten-minute presentation,
one or two informative plots and a mandatory AI-assistance disclosure. Keep
the experimental narrative focused despite the full grid of measurements.

Suggested order:

1. Explain speculative decoding and distribution-preserving correction, then
   motivate proposal quality versus computational cost.
2. Introduce draft-temperature adjustment as an inference-time intervention.
   Report the 1.35x acceleration and lack of additional adjustment benefit.
3. Introduce the crossed corpus design, gamma hypothesis, and two draft sizes.
   Separate absolute AR speedup from relative matched/crossed performance.
4. Explain the growing relative corpus advantage, then show that domain and
   target asymmetry are essential to interpreting it.
5. Connect overlap and counters to the accuracy/cost tradeoff, and state limits.

Two report-ready figures have been generated as PNG and PDF:

- `runs/gpt2/analysis/temperature.pdf`: common-history overlap versus tau,
  and speedup versus gamma for all draft temperatures. Overlap is a descriptive
  mean; latency error bars are pointwise 95% article-bootstrap intervals.
- `runs/multidomain-20261208T012213224881Z-0d2152/analysis/final-results/corpus-affinity.pdf`: absolute performance for each
  pairing and corpus advantage by domain, for both draft sizes. Shaded intervals
  are pointwise 95% bootstrap intervals on pairing speedups and aggregate G;
  the domain curves are descriptive means without interval bands. D=Dolma,
  C=C4. The right-hand panels use different vertical scales; compare labeled
  values rather than apparent slopes across sizes.

Supporting aggregate calculations are in
`runs/multidomain-20261208T012213224881Z-0d2152/analysis/final-results/diagnostics.json`. These figures and diagnostics were
produced in post-run analysis, not by an additional GPU experiment. The original
runner-generated summaries and figures remain in each run directory.

A possible English conclusion:

> Draft–target compatibility and computational cost must be considered jointly.
> Temperature adjustment provided no additional benefit for GPT-2 large and
> DistilGPT2, although speculative decoding achieved a 1.35x speedup. In
> DataDecide, corpus matching increasingly improved relative performance at
> larger proposal lengths, mainly for the Dolma target on Python. However,
> these gains did not translate into aggregate acceleration over autoregressive
> decoding on our hardware.

## 6. Interpretation limits to preserve

- Three inference seeds per document do not provide model-training replication:
  there is one chosen checkpoint per model. Confidence intervals describe
  document variability conditional on these models, not training-seed uncertainty.
- The temperature study uses 24 evaluation articles; the multidomain study uses
  144 evaluation documents. Do not call 14,688 runs independent samples.
- Corpus recipes can overlap and differ in composition. These are comparisons
  of trained checkpoints, not a fully isolated intervention on training data.
  Evaluation grouping does not establish absence of pretraining contamination.
- Comparing 150M and 16M also changes architecture and training budget
  (approximately 15B versus 1.6B training tokens), not only parameter count or
  depth. Target training is at a different scale again.
- Results depend on this hardware, batch size, implementation, attention backend,
  context length and output length. The OLMo slowdown does not invalidate the
  paper's results in other regimes. The GPT-2 and OLMo studies are not a controlled
  architecture comparison.
- The 150M interaction is primary; subgroup, size and grid intervals are secondary
  and pointwise, without family-wide multiplicity correction. Avoid selecting
  a test-grid winner and retrospectively calling it calibration-selected.
- More overlap, fewer target calls, matching corpus, and speedup over AR are
  distinct quantities. State which one each claim concerns.
- Explain CPU model placement separately from generation latency: only the
  active pair is on GPU, inactive models are on CPU, and placement is untimed.
  No gamma copies of the target weights are loaded. Causal verification evaluates
  multiple prefix positions in a single target forward pass.

## 7. Implementation map for teammates and agents

| Question | Inspect |
| --- | --- |
| Scientific specification and original hypotheses | `EXPERIMENT_PROPOSAL.md` |
| Course requirements and paper | `resources/project_guidelines-1.pdf`, `resources/2211.17192v2.pdf` |
| Common CLI, prior-run protection and force/resume | `run_experiments.py` |
| Detached supervisor, GPU lease, logs and exit status | `scripts/coordinate_experiments.py` |
| Temperature scheduling, seed derivation and selection | `specdecode/experiment.py`, `specdecode/config.py` |
| Original decoder and sampling correction | `specdecode/decoding.py`, `specdecode/sampling.py` |
| Cache alignment and rollback | `specdecode/cache.py`, both decoder files |
| Timing records | `specdecode/measurement.py`, decoder `generate()` methods |
| Temperature statistics and overlap | `specdecode/analysis.py`, `specdecode/overlap.py` |
| Multidomain sample selection and grouping | `experiments/multidomain/data.py` |
| Multidomain scheduling, smoke, seeds, quality and overlap | `experiments/multidomain/run.py` |
| Multidomain decoder and acceptance histograms | `experiments/multidomain/decoding.py` |
| Multidomain bootstrap, contrasts and final report | `experiments/multidomain/analysis.py` |
| OLMo adapter and vocabulary masking | `experiments/datadecide/adapter.py` |
| Active-pair model placement | `experiments/draft_selection/run.py`, function `place` |
| Saved actual configuration | Each final run's `resolved_config.json` |
| Tests | `tests/test_package.py`, `tests/test_multidomain.py`, `tests/test_olmo_adapter.py`, other files in `tests/` |

The multidomain decoder is a separate instrumented version of the original
decoder, sharing sampling/cache primitives. Inspect the appropriate version;
do not assume edits to one automatically propagate to the other.

After cleanup, the full CPU suite ran 16 tests, with one skipped and no failures.
A mock campaign also verified that the supervisor receives its own run/config.json.
SHA-256 checks confirmed all 38 original files in the two final run directories
were unchanged. Use:

```bash
.venv/bin/python -m unittest discover -s tests -q
```

GPU smoke and alignment checks also passed for the real model pairings before
the definitive benchmark. Finite tests support implementation validation; they
do not replace the theoretical distribution-preservation argument.

The common launcher supports `temperature`, `datadecide`, `multidomain`, and
`both`; `both` currently means temperature plus the definitive multidomain study.
`datadecide` selects the older preliminary protocol. Completed runs are protected;
`--force` allocates a new attempt rather than overwriting them. The OLMo study
uses `.venv-datadecide`; the temperature study uses `.venv`. Every new run gets `config.json` (launch input), separate from
`resolved_config.json` (pinned execution settings). Customize a COPY in a new
run folder rather than modifying final-run configurations. Reorganization does
not rewrite historical source hashes or absolute paths in provenance: those
records describe the original execution, not a portable launch recipe.
Environments and checkpoints are local and ignored by Git. Do not launch expensive repeats just
to answer a design question: inspect saved metadata and source first.

## 8. Remaining work

The experiments and repository cleanup are complete. The repository is ready
for teammate and agent review. Remaining work is report/presentation preparation,
review of claims and figures, and the mandatory AI-use disclosure. No benchmark rerun is
needed. The read-only figures can also be inspected with `visualize_results.ipynb`.
Preserve the frozen raw results and keep any later analyses or new experiments
clearly separate. Do not remove preliminary history or overwrite completed runs.
