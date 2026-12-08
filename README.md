# Speculative decoding experiments

For protected overnight execution of one or both studies, use
`run_experiments.py` as described in **Unified launcher** below.

Implement Algorithm 1 from Leviathan et al. with independent target/draft
 temperatures and measure overlap and latency. See
[EXPERIMENT_PROPOSAL.md](EXPERIMENT_PROPOSAL.md) for the scientific protocol.
The implementation plan is archived at
[DISCARDED/IMPLEMENTATION_PLAN.md](DISCARDED/IMPLEMENTATION_PLAN.md) locally;
that ignored archive is not distributed through Git.

## Setup

Python 3.10+; install a PyTorch build suitable for your CPU/GPU first. From the
repository root:

```bash
python -m venv .venv
# Activate the environment, then install your platform's PyTorch build.
python -m pip install -r requirements.txt
python -m specdecode --help
python -m unittest discover -s tests -v
```

The package runs directly from the repository; `pip install -e .` is optional.
CPU unit tests use tiny conditional models and never download checkpoints.
Models and dataset files are downloaded only when explicitly preparing/loading a
real run. Standard Hugging Face caching supports sharded safetensors checkpoints.
The supported model adapters are GPT-2/DistilGPT2 and Pythia (legacy tuple caches).
No remote model code, training, quantization or offloading is used.

## Launch the study

Use the same Python environment for all commands:

```bash
python -m specdecode prepare --config configs/gpt2_temperature.json --run runs/gpt2
python -m specdecode validate --run runs/gpt2
python -m specdecode pilot --run runs/gpt2
```

Preparation loads the two models, pins their revisions and the dataset revision,
checks tokenizers, reconstructs articles and freezes schedules/configuration.
Validation checks finite distributions and real-model block alignment. Read
`pilot_estimate.json` and inspect peak memory in `pilot.jsonl` before continuing.
The estimate excludes loading, diagnostics and thermal drift. If you need to
change sample counts or models, edit a copy of the configuration and prepare a
NEW run directory; do not edit resolved artifacts.

```bash
python -m specdecode calibrate --run runs/gpt2
python -m specdecode evaluate --run runs/gpt2
python -m specdecode overlap --run runs/gpt2
python -m specdecode analyze --run runs/gpt2
```

Calibration freezes the best adjusted and equal-temperature configurations before
any test timing. Evaluation runs the full descriptive grid. Overlap evaluates
shared target histories separately. Analysis requires complete evaluation and
overlap records, saves paired article-bootstrap estimates in `summary.json` and
`summary.csv`, and creates `figures/speedup.png` and `figures/overlap.png`.
The primary comparison is adjusted versus equal-temperature latency; the grid's
95% CIs are pointwise descriptive intervals. No significance-based stopping.

Optional separate diagnostic tracing:

```bash
python -m specdecode profile --run runs/gpt2
```

Open `profiles/trace.json` in a Chrome-compatible trace viewer to inspect operator
CPU/CUDA activity. Instrumented timings are not benchmark observations. Primary
latency includes both prefills, sampling and rollback, excludes loading,
tokenization, decoding to text, persistence, and diagnostic passes.

## Other hardware and models

Copy a configuration file. Change `runtime.device` to `cpu` with `dtype=float32`,
or choose your GPU index and supported dtype. Change target/draft IDs to another
supported pair with identical tokenization. Change token lengths, temperatures,
gammas and article counts before preparation. The target temperature remains fixed
throughout a study. `configs/pythia_smoke.json` provides a short software check,
not a replacement for the main experiment. Each hardware/model setup needs its own
run directory and calibration. Do not pool its timings with another device's.

Only one instance of each model is loaded. Gamma=8 verifies nine next-token
positions using one causal target forward; it does not load eight copies of the
target. Activation/logit/cache memory and verification compute still increase.
On OOM, stop and prepare a smaller configuration in a new directory. There is no
silent precision/model/device fallback. Close other GPU workloads before timing.
FP32 probability arithmetic does not eliminate FP16 model rounding differences;
the exact-distribution theorem assumes exact arithmetic.

## Resume and reproducibility

Repeat an interrupted stage command; completed row IDs are skipped. SIGINT/SIGTERM
finishes the current generation before saving. A hard crash can leave a stale
`run.lock`: check that the recorded PID is no longer running, then remove only
that lock before resuming. Never remove an active process's lock. Only a final
unterminated JSONL fragment is repaired automatically. Malformed complete rows,
duplicates, changed source/config/environment, or incomplete final analysis are
rejected. A partially failed preparation should be restarted in a fresh directory.

Source hashes, immutable model/data revisions, corpus IDs and token IDs,
configuration digests, seeds, timing scope, environment, counters, and peak GPU
memory are saved. Same-seed stochastic outputs need not match between methods.
Archived Pythia metrics are preserved under `DISCARDED/` and never mixed into
this study. Existing root scripts remain unchanged porting references; use the
`python -m specdecode` interface for the new experiment.

## Code guide

- `sampling.py`, `cache.py`, `decoding.py`: probability rules and cached generation.
- `models.py`, `config.py`, `data.py`: validated runtime, supported model pairs and corpus.
- `measurement.py`, `overlap.py`: latency versus independent diagnostic passes.
- `experiment.py`, `storage.py`: frozen schedules, stage execution and resume.
- `analysis.py`, `plotting.py`: calibration choices, paired inference and two figures.

Include the mandatory AI-assistance disclosure in the course report. Report null
results and slowdowns as well as gains; findings concern the tested implementation,
corpus and hardware, not all inference engines.

## Unified launcher: one or both experiments

The supported campaign entry point is now `run_experiments.py`. The old
`scripts/launch_experiment.py` forwards to the same protected interface.

```bash
# OLMo uses a separate environment because its dependencies require NumPy 1.x.
# Run this once from the existing PyTorch-enabled project environment:
.venv/bin/python scripts/setup_datadecide_env.py

# Launch the new corpus study independently of the terminal:
.venv/bin/python run_experiments.py --experiment datadecide --detach

# Select temperature, or both sequentially on the same GPU:
.venv/bin/python run_experiments.py --experiment temperature --force --detach
.venv/bin/python run_experiments.py --experiment both --force --detach
```

Existing attempts (including the completed `runs/gpt2` study) block ordinary
launches. `--force` always creates NEW timestamped/unique directories; it never
overwrites or deletes earlier results. `--resume` selects the latest incomplete
attempt and requires unchanged config, sources and runtime. It cannot be combined
with `--force`. Completed attempts cannot resume. A global GPU lease prevents
concurrent campaigns; each study also has its own exclusive lock. Hard-killed
processes can leave locks; verify the recorded PID is gone before removing one.
Never delete an active process's lock. SIGINT/failure leaves appended rows available
for resumption; do not use `--force` if you want to reuse partial measurements.

```bash
.venv/bin/python run_experiments.py --experiment datadecide --resume --detach
```

The launcher prints the campaign log path and each result directory. Per-study
`console.log` and `campaign.json` retain progress/failure status. Models download
on first use; no full experiment runs merely by importing a module. Use
`--datadecide-config path.json` or `--temperature-config path.json` for hardware
and corpus limits configured BEFORE preparation. The default corpus study fixes
gamma=2 and temperatures=1. It runs validation, pilot, calibration, evaluation,
independent diagnostics, quality evaluation and final analysis; failures stop the
campaign before starting another study. All four model weights can reside in CPU
RAM, but only the active pair is placed on GPU. Transfers/warmup are outside timing.

Structure:

```text
run_experiments.py                 # Selection, force/resume, detached launch
scripts/coordinate_experiments.py  # Sequential supervision and logs
experiments/temperature/run.py     # Existing temperature stage pipeline
experiments/datadecide/run.py      # Corpus cross pipeline and persistence
experiments/datadecide/adapter.py  # Official Ai2 OLMo adapter / padding semantics
experiments/datadecide/analysis.py # Crossed contrasts and two matrices
specdecode/                       # Shared generation, statistics, corpus, IO
configs/datadecide_cross.json      # Four model IDs and fixed study settings
```

DataDecide outputs include raw phase measurements, validation, model/data/source
identities, common-target histories and overlaps, independent held-out draft NLL,
perplexity summaries, a separate profiler trace, `summary.json`/CSV and
`corpus_cross.png`. Positive G means average matched-corpus latency advantage;
the D and C row effects must also be inspected. One draft winning for both targets
is not evidence that matching is beneficial. Prompt-bootstrap intervals do not
capture model-training-seed uncertainty. These new measurements stay separate
from the completed temperature experiment.

An earlier GPU preflight detected a host driver mismatch (kernel module
580.178.04 versus NVML 580.196). This was resolved before the current launch;
CUDA and `nvidia-smi` now work. If it recurs, resolve the host driver issue
(usually rebooting after the driver update) before the overnight command. The
launcher refuses a CUDA run before reserving an attempt; it never silently moves
the scientific experiment to CPU. `configs/datadecide_smoke.json` is an explicit
small CPU/software-check configuration and is NOT the scientific study.

## Definitive multidomain study (150M and 16M)

```bash
.venv/bin/python run_experiments.py --experiment multidomain --detach
```

This selects `configs/multidomain.json`: two targets, four drafts (Dolma/C4 at
150M/16M), gamma 1/2/4/8, Wikipedia/web/Python. The nominal sample is fixed at
3 pilot, 12 calibration and 48 evaluation documents per domain, with 1/2/3
repetitions respectively: 17,442 benchmark generations in total. AR is measured
once per target/document/repetition and reused across sizes and gamma.

A separate 102-generation, eight-output-token smoke on pilot documents runs
first. Failure prevents the full benchmark. Main output length is 128 tokens.
Inactive models remain on CPU; only the active pair is on GPU. No time-based
cutoff or automatic sample reduction applies. Calibration-only gamma choices,
effective-length acceptance histograms, independent overlap/quality diagnostics,
stratified bootstrap, summaries and speedup panels are saved in the new run.

`both` now selects temperature plus this definitive multidomain study. The old
`datadecide` option remains available for the preliminary single-domain gamma=2
protocol. Previous attempts remain protected by the same force/resume rules.
Install the updated `experiments/datadecide/requirements.txt` in the OLMo
environment to include offline public-suffix grouping with tldextract.

### Execution status: awaiting results (2026-12-08)

The detached definitive study is running in
`runs/multidomain-20261208T012213224881Z-0d2152/`. Its initial smoke passed
all 102 generations, the 306-generation pilot completed, and calibration has
started. Files committed from this directory are a partial snapshot, not final
results; `campaign.json` and status files describe the launch machine at that
snapshot and do not imply an active process on another checkout.

The pilot took approximately 937 seconds for 306 generations, including
placement overhead. Extrapolation gives approximately 14.6 hours for the full
calibration/evaluation timing workload, plus independent diagnostics and analysis.
Allow roughly 15–17 hours remaining as of 02:45 CET on December 8; this is an
estimate, not a deadline or automatic stop. All 48 test documents per domain
are retained. Final results and conclusions are pending.
