# Speculative decoding experiments

Both final experiments are complete. Start with [HANDOFF.md](HANDOFF.md) for the
results, interpretation and limitations, and [EXPERIMENT_PROPOSAL.md](EXPERIMENT_PROPOSAL.md)
for the scientific design. Open [visualize_results.ipynb](visualize_results.ipynb)
to inspect the final figures without loading models or launching benchmarks.

## Repository layout

```text
run_experiments.py           Main launcher: study selection, protection, detach
visualize_results.ipynb      Read-only visualization of completed results
EXPERIMENT_PROPOSAL.md       Experimental specification
HANDOFF.md                  Final results and guidance for teammates/agents
experiments/                One pipeline per study, plus the OLMo adapter
specdecode/                 Shared sampling, caches, data, timing and statistics
scripts/                    Environment setup and campaign supervisor
resources/                  Paper, course guidelines and background notes
tests/                      CPU tests and tiny model fixtures
runs/                       Configurations, raw measurements, analyses and figures
```

Only `run_experiments.py` is the main campaign launcher. The superseded singular
`run_experiment.py` and its dependencies are retained together as frozen legacy
sources under `runs/legacy_pythia/source_snapshot/`. They are not active APIs.
The redundant forwarding script `scripts/launch_experiment.py` has been removed.

## Results and configurations

| Study | Directory | State |
| --- | --- | --- |
| Temperature: GPT-2 large + DistilGPT2 | `runs/gpt2/` | Final |
| Multidomain: Dolma/C4, 150M and 16M drafts | `runs/multidomain-20261208T012213224881Z-0d2152/` | Final |
| Earlier single-domain gamma=2 comparison | `runs/datadecide-20261207T232149556572Z-244239/` | Preliminary |
| Draft-size screening | `runs/draft_selection-20261208T003526716196Z/` | Screening |
| Small software checks and configs | `runs/software_checks/` | Not scientific test results |
| Earlier Pythia implementation and measurements | `runs/legacy_pythia/` | Historical archive |

Each main study now keeps its editable launch input as `config.json` alongside
its results. New campaign launches also snapshot their input to that file.
`resolved_config.json` records pinned execution settings; do not modify it or
other final evidence. Existing source hashes and absolute paths in historical
provenance remain unchanged and describe the original execution layout.

Analysis files live with the run they concern:

- Temperature report figures: `runs/gpt2/analysis/temperature.pdf` and `.png`.
- Multidomain report figures and diagnostics:
  `runs/multidomain-20261208T012213224881Z-0d2152/analysis/final-results/`.
- One/two-repetition snapshots: the same multidomain run's `analysis/partial-*`
  directories. These are superseded by final results.

For exact estimates, read the final run's `summary.json`/CSV, `selection.json`,
raw phase JSONL files, independent overlap diagnostics and `corpus.json`.
The final temperature configuration achieved 1.3486x speedup over cached AR;
allowing draft-temperature adjustment selected the same tau=1, gamma=2 control.
The multidomain study found an increasing relative matched-corpus advantage at
larger gamma, mainly on Python, but no aggregate acceleration over AR. See the
handoff before interpreting either result.

## Setup and tests

Python 3.10+; first install a PyTorch build suitable for your CPU/GPU, then:

```bash
python -m venv .venv
# Activate .venv and install the appropriate PyTorch build.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py --help
```

The package works directly from the repository root; editable installation is
optional. CPU tests use tiny conditional models and do not download checkpoints.
Models, environments and Python caches are ignored by Git.

OLMo/DataDecide uses a separate environment because its dependencies differ
from the GPT-2 environment. From the existing PyTorch-enabled `.venv`:

```bash
.venv/bin/python scripts/setup_datadecide_env.py
```

This creates `.venv-datadecide`, installs
`experiments/datadecide/requirements.txt`, and reuses the parent environment's
PyTorch runtime. The official Ai2 OLMo adapter supports the DataDecide models.
Model loading/downloads occur only when an experiment explicitly requests them.
The temperature adapter supports GPT-2/DistilGPT2 and Pythia tuple caches.

For the visualization notebook, use an existing Jupyter environment with IPython
and a Python kernel, open the repository root, and run its cells. It reads saved
JSON and PNG files only; Jupyter is not needed to run experiments or tests.

## Launching a new attempt

Completed studies are protected. These are commands for intentionally creating
NEW runs, not commands required to inspect the existing results:

```bash
# Definitive corpus study, detached from the terminal:
.venv/bin/python run_experiments.py --experiment multidomain --force --detach

# Temperature study:
.venv/bin/python run_experiments.py --experiment temperature --force --detach

# Both final protocols sequentially on the same GPU:
.venv/bin/python run_experiments.py --experiment both --force --detach
```

`both` means temperature plus multidomain. The `datadecide` choice remains
available for the earlier single-domain gamma=2 protocol. Default input configs
are the `config.json` files in the corresponding completed run directories.
`--force` always creates a timestamped unique directory; it never overwrites
previous results. CUDA preflight fails explicitly if the driver/runtime is broken;
there is no silent device/precision fallback.

For another machine, model pair or sample, make a configuration copy in a new
study folder BEFORE execution; never edit a completed run's input or resolved
settings. For example:

```bash
mkdir -p runs/my_setup
cp runs/multidomain-20261208T012213224881Z-0d2152/config.json runs/my_setup/config.json
# Edit this copy for your hardware/models BEFORE launching.
.venv/bin/python run_experiments.py --experiment multidomain \
  --multidomain-config runs/my_setup/config.json --force --detach
```

Equivalent overrides exist as `--temperature-config` and `--datadecide-config`.
The supervisor reads each attempt's own input snapshot, so later edits to the
external source file do not change an allocated campaign. Do not mix timings
across hardware or model configurations. Shared tokenization and compatible
architectures are required; inspect the adapters before choosing other models.

The multidomain protocol runs an eight-output-token smoke first: all eight
pairings, four gamma values and three pilot-domain examples (102 generations).
Failure blocks the main study. The full fixed sample uses 3/12/48 documents per
domain and 1/2/3 repetitions for pilot/calibration/evaluation: 17,442 timed
main generations plus separate diagnostics. No time-based cutoff applies.

Only the active target/draft pair is on GPU; inactive DataDecide models stay on
CPU. Placement/loading and warmup are outside generation timing. Gamma=8 does
not require eight copies of the target: one causal forward verifies multiple
positions, though activation/logit/cache memory and compute still grow.

## Resume, metadata and historical records

For an incomplete attempt, use its original input configuration:

```bash
.venv/bin/python run_experiments.py --experiment multidomain \
  --multidomain-config runs/INCOMPLETE_ATTEMPT/config.json --resume --detach
```

`--resume` selects the latest attempt of that study under `--output-root`, so
verify the selected directory. It requires unchanged config, sources and runtime;
completed attempts cannot resume. `--resume` and `--force` are mutually exclusive.
After this cleanup, historical source hashes may differ from current source;
keep them as evidence rather than editing provenance to bypass checks.

The launcher prints campaign and result paths. `console.log`, `status.json` and
`campaign.json` report execution state. The supervisor uses a global lease and
per-run locks. A hard crash can leave a stale lock: verify its PID is no longer
running before removing it. Never remove an active lock. Incomplete final JSONL
fragments can be repaired on resume; malformed complete records, duplicates and
changed provenance are rejected. An interrupted attempt keeps appended results.
Historical PIDs and absolute machine paths in saved campaign files are not
portable launch instructions or evidence of active processes on another machine.

Advanced temperature-stage commands remain available via `python -m specdecode
--help`. They validate source fingerprints and operate directly on run evidence;
use a new run for new execution rather than modifying completed artifacts.
Independent profiling is optional and its instrumented timings are not benchmark
observations. The final multidomain study did not record a component timing trace.

## Code and reporting

- `specdecode/sampling.py`, `cache.py`, `decoding.py`: probability correction and
  cached generation; `measurement.py` defines recorded metrics.
- `specdecode/experiment.py`, `analysis.py`, `overlap.py`: temperature scheduling,
  selection, statistics and common-history diagnostics.
- `experiments/multidomain/`: data grouping, full schedule, instrumented decoder
  with acceptance histograms, bootstrap and report generation.
- `experiments/datadecide/adapter.py`: official OLMo model adapter and logit masking.
- `experiments/draft_selection/run.py`: screening pipeline and active-pair placement.
- `scripts/coordinate_experiments.py`: detached sequential supervisor.

Review source and saved configurations for specific design questions. Do not
assume every proposal item was implemented, or use preliminary profiling traces
as measurements from the definitive protocol. The mandatory course AI-assistance
disclosure belongs in the report. Report null results and slowdowns as well as
gains, and distinguish three inference seeds from model-training replication.
