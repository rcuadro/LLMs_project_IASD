# Implementation plan

Status: future work, not implemented by this change. The current root-level Python
files are the reviewed legacy Pythia implementation. Commands and paths below
describe the intended replacement; they are not available yet.

Scientific specification: [EXPERIMENT_PROPOSAL.md](EXPERIMENT_PROPOSAL.md).
Reuse decisions and historical evidence: [CODE_REVIEW.md](CODE_REVIEW.md).

## 1. Principles and scope

Build a small readable Python package implementing Algorithm 1, a cached AR
baseline, common-prefix overlap evaluation, and reproducible experiments.
Prefer explicit functions and dataclasses over a plugin framework. Keep scientific
choices in configuration, model-specific details in one adapter, and statistical
analysis independent of model loading. Document shapes, causal indexing, RNG
ownership, and cache state where they are used.

Support batch size one and compatible Hugging Face causal LMs. Initially validate
GPT-2/DistilGPT2 and the existing Pythia pair. Supporting arbitrary architectures,
different tokenizers, quantization, offloading, tensor parallelism, dynamic gamma,
beam search, or training is outside the first implementation. Unsupported cache
layouts and devices must fail clearly rather than silently produce measurements.

Do not alter or resume the archived runs. Port useful functions from the legacy
scripts with their tests, then remove the obsolete entry points only after their
replacements pass. Preserve the archived source snapshot and provenance.

## 2. Package layout and responsibilities

```text
pyproject.toml
README.md
configs/
  gpt2_temperature.json
  pythia_smoke.json
src/specdecode/
  __init__.py
  __main__.py             # Thin CLI dispatch; no models loaded on import
  config.py               # Typed configuration, validation, resolved run identity
  sampling.py             # Probability transforms, draws, acceptance/residual
  models.py               # Model/tokenizer loading and causal LM adapter
  cache.py                # Validated cache lengths and rollback operations
  decoding.py             # Shared result type, cached AR, speculative generation
  data.py                 # Pinned article reconstruction and phase manifests
  overlap.py              # Target histories and common-prefix distribution overlap
  measurement.py          # Timing, warm-up, memory, optional separate profiling
  storage.py              # JSON/JSONL, run locking, atomic saves, safe resume
  experiment.py           # Stage schedule, execution, calibration selection
  analysis.py             # Completeness, paired estimands, clustered bootstrap
  plotting.py             # Two publication/report figures, no model imports
tests/
  test_sampling.py
  test_decoding.py
  test_models.py
  test_data.py
  test_experiment.py
  test_analysis.py
```

Each module should have a short purpose statement and simple public contracts.
Use English identifiers, documentation, figure labels, and errors. A notebook may
later display saved results, but must not contain a second decoder or silently
install packages/download models when displaying figures.

## 3. Configuration and portability

Use JSON (standard-library parsing) and dataclasses with validation. Separate
model/runtime settings from the two scientific sweep axes. A representative
configuration is:

```json
{
  "schema_version": 1,
  "target": {"id": "openai-community/gpt2-large", "revision": "RESOLVE_AND_PIN"},
  "draft": {"id": "distilbert/distilgpt2", "revision": "RESOLVE_AND_PIN"},
  "runtime": {
    "device": "cuda:0", "dtype": "float16", "probability_dtype": "float32",
    "attention_backend": "eager", "batch_size": 1, "cpu_threads": 4
  },
  "decoding": {
    "target_temperature": 1.0, "draft_temperatures": [0.5, 0.75, 1.0, 1.25, 1.5],
    "gammas": [1, 2, 4, 8], "prompt_tokens": 128, "new_tokens": 128,
    "stop_on_eos": false
  },
  "data": {
    "id": "Salesforce/wikitext", "subset": "wikitext-2-raw-v1",
    "revision": "RESOLVE_AND_PIN", "pilot_split": "train",
    "calibration_split": "validation", "evaluation_split": "test",
    "pilot_articles": 4, "calibration_articles": 12, "evaluation_articles": 24
  },
  "experiment": {
    "pilot_repetitions": 1, "calibration_repetitions": 3,
    "evaluation_repetitions": 3, "master_seed": 20261120,
    "overlap_histories_per_article": 1, "bootstrap_resamples": 20000
  }
}
```

Preparation resolves mutable names to immutable commits and writes a resolved
configuration before execution. Never accept the placeholder in a measured run.
The CLI may override device, dtype, model pair, sample counts, and output root;
store the fully resolved result rather than just the original config file.

Validate finite positive experimental temperatures, distinct positive integer
gammas, batch size one, sample counts, split separation, token budgets, device
availability, and context limits. Temperature zero is supported explicitly for
correctness tests, not added as an experimental axis. CPU defaults to FP32;
unsupported dtype/device combinations raise an actionable error. Do not silently
fall back from CUDA to CPU or reduce model size/precision after an OOM.

Use a platform-appropriate PyTorch installation and a tested Transformers version;
do not impose the local machine's CUDA wheel on teammates. The existing
`requirements.txt` is a legacy environment reference, not proof of compatibility
with every device. Add package installation instructions and a recorded resolved
environment after integration tests. Analysis should run without loading Torch
models or requiring CUDA. Use standard logging and pathlib; avoid a Unix-only
top-level dependency such as unconditional `fcntl`.

## 4. Probability operations and RNG

Port `probabilities`, `residual`, and finite-distribution fixtures first. Expose
explicit target and draft temperatures; no shared-temperature shortcut in the
generation API. Normalize each transformed distribution in FP32. Keep the exact
proposal q used for sampling until verification/correction finishes.

Contract: distributions have vocabulary on the last axis, live on the same device,
and use matching token IDs. The sampling primitive accepts p, q, the proposed
token, and an explicit torch Generator. It returns acceptance or a corrected token.
Do not substitute an unconditional p draw after rejection. If a genuine rejection
has nonfinite or zero residual mass, fail with diagnostic context; do not hide the
problem behind a biased fallback.

Derive reproducible seeds from stable hashes of the master seed, stage, article,
repetition, and namespace. Keep generation, scheduling, corpus sampling, overlap,
and bootstrap RNG streams separate. Never use Python's process-randomized hash.
Record derivation version and per-row generation seed. Same-seed text equality
is not a stochastic correctness criterion.

## 5. Model adapter, block verification, and cache contract

Load one target and one draft in eval/inference mode; preserve configurable model
IDs and local cache locations. Disable remote custom code. Support standard
safetensors layouts, including sharded checkpoints if selected, rather than the
legacy downloader's single-file assumptions.

Check tokenizer ID mappings, normalization/pretokenization, special tokens,
added tokens, model output vocabulary compatibility, and maximum context lengths.
Length equality alone is insufficient. Store resolved revisions and tokenizer
fingerprints. Models with unsupported cache layouts must fail preflight.

For a known committed prefix h and proposals x_1...x_m, the verifier must return:

    p[0] = P(next token | h)
    p[i] = P(next token | h, x_1, ..., x_i), 1 <= i <= m.

Thus p[i] verifies proposal x_(i+1) for i < m, and p[m] samples the bonus token.
One causal target forward produces these m+1 rows. This is sequence-position
parallelism, not model replication or gamma separate CUDA processes.

Document cache state as: each cache represents a validated prefix of the current
token buffer; the next forward consumes the entire missing suffix, not an assumed
single token. During speculation that buffer also contains tentative proposals.
After committing accepted tokens and a correction/bonus, crop away rejected
suffixes. A newly sampled correction/bonus has not yet been processed by the
models. The draft can lag by more than one token after an all-accepted block, so
do not hard-code identical target/draft cache lengths.

Port the legacy cache logic behind an adapter that validates dimensions. Prefer
cache views where safe; avoid unnecessary `.contiguous()` copies after every
crop. Verify actual cache growth and rollback before optimizing. Any optimization
must apply consistently across temperatures and pass the same tests.

## 6. Decoders and output contracts

Keep separate readable AR and speculative functions sharing the model adapter and
probability helpers. AR must not execute the draft. Both start with fresh caches,
accept prompt token IDs, explicit generators and stopping rules, and return a
typed GenerationResult with token IDs and counters, not decoded text in the hot
path.

Speculative iterations:

1. Set m = min(gamma, remaining_tokens - 1), reserving one correction/bonus slot.
2. Generate m proposals autoregressively with q_tau and retain q rows.
3. Obtain m+1 aligned p rows with the target block forward.
4. Check proposals in order; stop at the first rejection and correct with p-q.
5. If all proposals pass, sample the bonus from the final p row.
6. Commit only valid tokens, enforce EOS/budget, and roll back caches.

When one token remains, m = 0 and the target emits the final token without drafting.
Test zero-length generation, EOS at each branch, and gamma greater than remaining
budget. Track proposed, checked, accepted, rejected blocks, target calls, draft
calls, and emitted tokens with precise definitions. Do not call every discarded
proposal a failed acceptance trial.

## 7. Corpus and overlap diagnostics

Port article reconstruction, but replace the hard-coded train shard, 512-token
filter, 256-token truncation, and title-only identity. Pin dataset revisions;
store article ID, title, normalized text hash, split, tokenizer fingerprint, and
exact prefix IDs. Choose one prefix per article and reject duplicate identities
or texts across phases. Confirm that eligible article counts support the planned
sample sizes before running. Cached manifests must be checked against their
requested settings; do not reuse a corpus merely because a file exists.

Implement overlap evaluation separately from the timed decoder. Generate target
histories with dedicated seeds, then teacher-force both models along those exact
histories. Compare common-prefix p and q_tau distributions in vocabulary/sequence
chunks sized for memory. Reuse draft logits across temperatures. Avoid retaining
all full-vocabulary logits for the whole corpus on the GPU. Save per-article means
and enough history/provenance to reproduce them; optionally retain per-position
beta values in a separate diagnostic file.

Unit-test next-token offsets and overlap against hand-computed distributions.
Verify that overlap evaluation cannot contaminate latency records or share caches
with benchmark runs.

## 8. Runner, timing, profiling, and storage

Use explicit stage subcommands; no automatic launch of evaluation after a pilot.
Warm up all methods before measured blocks. Schedule 21 methods per article/seed
block, measuring AR once and reusing that observation for paired ratios. Randomize
order reproducibly and log position. Run one benchmark process per device.

Primary measurements use synchronized wall time and include both models' prefill
when applicable. Exclude model loading, tokenization, text decoding, persistence,
and diagnostics. Store allocated/reserved GPU memory peaks with the models loaded;
CPU runs use null GPU fields. Keep all allocations consistent across methods.
Capture hardware, framework versions, dtype, attention backend, CPU threads,
determinism/TF32 settings, timing scope, source hashes, and configuration digest.

Profiling is a separate small workload on pilot/calibration articles. Use device
events or a profiler for GPU forwards and wall-clock measurements for host work.
Do not insert a CUDA synchronization at every substep in the primary benchmark.
Do not assume asynchronously measured component durations add exactly to wall time.
Use profiles to investigate bottlenecks, not to fabricate a measured speedup.

Each run directory contains:

```text
resolved_config.json       # Frozen scientific and execution settings
provenance.json            # Code, environment, model/data identities
corpus.json                # Phase membership and exact prompt IDs
validation.json            # Correctness/preflight results
schedule.json              # All expected row IDs and execution order
pilot.jsonl
calibration.jsonl
selection.json             # Frozen choices and calibration digest
evaluation.jsonl
overlap.jsonl
profiles/                  # Separate, explicitly instrumented diagnostics
status.json
summary.json / summary.csv
figures/overlap.png / figures/speedup.png
```

Row identity includes schema/config identity, phase, article, repetition, method,
tau, and gamma (AR has null draft parameters). Store duration, counters, output
IDs, peak memory, seed, and timestamps. Use append-only JSONL with flush/fsync,
atomic metadata writes, and an exclusive portable run lock. On recovery repair
only an unterminated final JSONL fragment; reject malformed complete lines,
duplicates, foreign configurations, and inconsistent counters.

Resume only missing scheduled rows under the same scientific/runtime identity
and code hashes. Ignore invocation-only differences such as the resume flag in
that identity. Store environment diagnostics separately from the immutable
identity so volatile values such as free VRAM do not prevent resumption. Refuse
resume on a different device/model/dtype; use a new run directory. Interruption
finishes the current generation, saves it, and leaves a resumable status. Analysis
must expose missing data and never silently present partial results as final.

## 9. Selection, uncertainty, and plots

Port the existing paired log-ratio and article-bootstrap ideas, not the old
context-specific 12-contrast family. Selection uses calibration only and the
deterministic tie rule in the proposal. Write `selection.json` with the chosen
configurations and calibration input digest before evaluating test latencies.
Refuse a confirmatory analysis if the selection artifact is missing or changed.

Primary effect: geometric mean of time_equal_temperature / time_adjusted, first
averaging logs within article, then across articles. Report its 95% clustered
bootstrap CI. If choices coincide, report an identical configuration and ratio
one without testing. Also report absolute AR speedups for both choices. The grid
is descriptive with clearly labeled pointwise CIs; if formal grid-wide tests are
later added, predefine and correct their comparison family first.

Bootstrap whole articles with all seeds and conditions together. Enforce exact
schedule completeness, unique rows, finite positive durations, correct output
lengths, and matching configuration identities before final analysis. Never
silently drop incomplete articles and label the result final. Use a separate
provisional mode for incomplete descriptive inspection. Report all scheduled
conditions, including slowdowns.

Produce the proposal's two figures and compact summary table in English. Include
metadata captions: pair, device, dtype, prompt/output lengths, article count,
timing scope, and CI definition. Save machine-readable summaries beside images.
Keep statistical and plotting functions usable without a GPU.

## 10. Implementation sequence and acceptance gates

| Step | Work | Evidence required before proceeding |
| --- | --- | --- |
| 1 | Configuration/package scaffolding and sampling port | Unequal-temperature finite-mass checks; CPU imports; config validation |
| 2 | Model adapter, cache helpers, cached AR | One model instance each; tokenizer checks; block/sequential logit alignment |
| 3 | Speculative decoder port | Toy conditional joint distributions and forced rejection/all-accept cases |
| 4 | Corpus, overlap, and metric schema | Split isolation, reproducible IDs, known overlap/offset fixtures |
| 5 | Runner and persistence | Exact schedules, unique rows, interrupted resume, config-mismatch rejection |
| 6 | Selection/analysis/plotting | Known synthetic paired ratios, clustered resampling, no test-set selection |
| 7 | Real-model integration and four-article pilot | FP16 numerical checks, gamma=8 memory, runtime estimate |
| 8 | Freeze settings; calibration then evaluation | Immutable selection and complete raw records; no significance-based stopping |
| 9 | Report artifacts and documentation | Two regenerated figures, table, limitations, AI disclosure guidance |

The current task stops before Step 1. For the later implementation, the CLI should
support commands resembling the following (names are proposed):

```bash
python -m specdecode prepare --config configs/gpt2_temperature.json --output runs/gpt2
python -m specdecode validate --run runs/gpt2
python -m specdecode pilot --run runs/gpt2
python -m specdecode calibrate --run runs/gpt2
python -m specdecode evaluate --run runs/gpt2
python -m specdecode overlap --run runs/gpt2
python -m specdecode analyze --run runs/gpt2
```

README instructions must cover setup, CPU smoke tests, changing a model pair,
running on another GPU, memory troubleshooting, resuming, and regenerating figures.
Do not promise cross-device bitwise equality. Smaller configurations can test the
software, but their timings must remain separate from the main study.

## 11. Meaningful validation

Extend the existing useful tests rather than replacing them with implementation
mirrors. Required cases include p=q, disjoint/partial supports, zero entries,
unequal temperatures, exact one-step probability mass, short conditional sequence
frequencies, every rejection position, all-accepted blocks, pending suffixes,
cache rollback, EOS and output limits. Use exact enumeration where small enough;
keep Monte Carlo checks fixed-seed with tolerances justified by sample size.

For real models, compare block and sequential next-token distributions within
declared numerical tolerances for each tested dtype. Greedy equality is a useful
diagnostic, but near-tie FP16 argmax differences require inspection rather than
a false claim of mathematical inequivalence. Never rely on same-seed stochastic
string equality. Reject nonfinite probabilities or excessive alignment errors.

Storage/statistical tests must cover missing, duplicate, mixed-config, and
interrupted records; deterministic selection; clustered repeats; and identity
comparisons when both selected methods coincide. CPU toy tests run without model
downloads; explicitly marked integration tests require local model assets. Do
not download checkpoints as an incidental side effect of unit tests.

For a four-person review, useful ownership boundaries are sampling/correctness,
model/cache execution, decoder integration, and experiment/analysis. Each boundary
has an explicit contract above; another teammate should review it before the
final pilot. This is a suggested human work split, not a dependency on concurrent
agent execution.
