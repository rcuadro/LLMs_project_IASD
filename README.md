# Temperature-adjusted speculative decoding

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
