> Historical review. Paths and decisions below describe the layout on
> 2026-11-20, not the current interface. The old root scripts now live in
> `source_snapshot/` in this archive; their duplicate root copies were removed.
> See [current handoff](../../HANDOFF.md) for completed experiments.

# Review of the existing implementation and results

Update: the new modular implementation is now in `specdecode/`. This review
describes the legacy root scripts. See README.md for the active interface; the
completed design plan is archived locally in DISCARDED/IMPLEMENTATION_PLAN.md.

Reviewed on 2026-11-20, after the independent experimental proposal was agreed.
No new experimental implementation or model benchmark was run in this review.
The five existing CPU correctness/analysis tests were run and all passed.

## Decisions

| Item | Decision | Reason |
| --- | --- | --- |
| `speculative_backend.py` | Keep as a porting reference | Contains real Algorithm 1, cached AR, residual correction, block verification, and rollback |
| `test_experiment.py` | Keep and extend during implementation | Meaningful finite/conditional distribution, cache, EOS, recovery, and clustered-analysis tests |
| `experiment_data.py` | Keep as a porting reference | Article reconstruction, pinned dataset retrieval and reproducible sampling are useful |
| `run_experiment.py` | Keep as a porting reference | Random scheduling, atomic saves, append-only records, locking, provenance, and resume are useful |
| `analyze_experiment.py` | Keep as a porting reference | Paired log-ratios, article clustering, duplicate detection, and bootstrap are useful |
| `requirements.txt` | Keep as the legacy environment reference | Useful tested starting point; portability/version choices need validation in the new package |
| `models/` and `.venv/` | Keep locally, ignored | Existing assets/environment can support integration checks; no need to redownload/delete |
| `EXPERIMENT.md` | Move to `DISCARDED/` | Superseded context-by-gamma protocol; its final text incorrectly says the main run has not started |
| `speculative_decoding.ipynb` | Move to `DISCARDED/` | Historical display/demo, duplicated orchestration, install/download side effects, old metrics |
| `results.json` | Move to `DISCARDED/` | Three-prompt, three-repeat pilot; not evidence for the new question |
| `runs/` | Move to `DISCARDED/runs/` | Preserve old complete results and smoke checks, but isolate them from future measurements |
| `resources/` | Preserve | Original paper/guidelines and background notes remain useful; new proposal supersedes old study advice |

Kept Python files remain unchanged and implement the OLD Pythia study. They do not
implement the new proposal. Their defaults must not be mistaken for the new
protocol. They remain together because tests and runner import the shared modules.
After successful modular ports, archive these entry points too. A frozen copy of
all five scripts and requirements is also saved in `DISCARDED/source_snapshot/`
so the historical run remains interpretable after future source changes.

`DISCARDED/` is Git-ignored. Here “discarded” means excluded from the active study,
not scientifically worthless or deleted. No checkpoints or environments were
removed. Cleanup is reversible. Teammates will receive the tracked review, not
the ignored archive, unless it is explicitly shared separately.

## What is already sound and reusable

The decoder stores complete q rows, verifies with one causal target forward,
uses min(1,p/q), samples the normalized positive residual after rejection, and
emits a bonus token after full acceptance. It reserves an output slot in the
last block. Both AR and speculative paths use KV caches. It does not replicate
the target model per proposal.

The test suite includes a tiny conditional three-token model exercising the actual
generation loop, empirical joint sequence frequencies, p=q/disjoint supports,
forced rejection, full acceptance, greedy equality, EOS, and budget boundaries.
It also checks crash-tail repair and article-level grouping. These are useful
tests rather than simply checking that functions return expected shapes.

Runner provenance pins model/data revisions and hashes sources. The complete
overnight run matches the four recorded source hashes exactly. Its paired
statistics average repeats within article, avoiding token/repetition
pseudoreplication. These practices should survive the rewrite.

## Limitations to fix, not reinterpret as new evidence

- Both temperatures are currently controlled by one argument. No unequal-
  temperature experiment or common-prefix overlap evaluator exists.
- Loading, local directory names, and download selection are hard-coded to
  Pythia-410M / Pythia-70M. Cache handling assumes legacy tuple layouts.
- Data uses the train shard, requires 512 tokens and stores 256, and IDs are
  title hashes. Cached corpus files are reused without validating tokenizer or
  sampling settings. New phases need split isolation and stronger provenance.
- Runner hard-codes FP32/CUDA-related settings, context lengths, and a Unix-only
  lock. Device, dtype, models and phase behavior need configuration.
- Analysis assumes the old two-context design and its 12-test family. Some
  labels even hard-code 256/64. It cannot be used unchanged for temperature.
- Per-token `.item()` operations and Python branching synchronize GPU work;
  cache cropping calls `.contiguous()` and may copy large cache tensors.
  These costs can matter for small models. This does not invalidate measured
  timings, but it limits comparisons to optimized serving engines.
- No component timing or fixed-prefix overlap is measured. Counters alone do
  not identify the reason for a slowdown or establish the paper's alpha.
- Existing tests use a common temperature; they must cover unequal temperatures,
  all rejection positions, model adapters, and new selection/resume identities.
- Passing CPU toy tests does not validate the proposed GPT-2 FP16 configuration.
  The new pair still needs model integration and memory preflight.

## Historical metrics audit

Parsed all JSONL measurement files in `overnight`, `smoke`, and `resume_check`.
Checked expected row keys, duplicate/missing/extra keys, fixed output lengths,
source fingerprints, and recomputed every stored speedup from raw durations.
No missing/extra/duplicate rows or wrong output lengths were found in these runs.
Recomputed geometric ratios agree to floating-point precision.

The overnight study is COMPLETE: 259 articles, 3 seeds, two initial contexts
(64/256), AR plus four gammas, 256 generated tokens, Pythia-410M/70M in FP32 on
RTX 2060; 7,770 measured generations. Allocated peak memory was about 2.21 GiB.
That memory figure is not a measurement of GPT-2 Large/DistilGPT2.

| Gamma | Speedup, context 64 | Speedup, context 256 |
| --- | --- | --- |
| 1 | 1.1483 | 1.1300 |
| 2 | 1.1347 | 1.0920 |
| 4 | 0.9569 | 0.9083 |
| 8 | 0.6674 | 0.6278 |

These historical results show that fewer target calls need not imply lower
latency. They do not estimate the effect of draft temperature, and the largest
observed speedup does not by itself prove gamma=1 is significantly better than
gamma=2. The historical source identity and internally consistent summaries
support retaining the data, not pooling them with a different experiment.

Smoke and resume-check runs contain 30 main rows each and are software checks,
not substantive experiments. The smoke runner fingerprint differs from the
current runner; its other source hashes match. Overnight and resume-check source
fingerprints all match. The 45-row root `results.json` is an earlier short pilot.

The review checked metric integrity and aggregation, not every historical
hardware state or an independent rerun of 7,770 generations. Original validation
artifacts report successful model-alignment/greedy checks, but those were not
rerun on the large models during this documentation task.

## Verification of this cleanup

- Existing `python -m unittest -v test_experiment`: five tests passed.
- Original sources retained unchanged; archived copies have matching SHA-256.
- Archived paths and file contents checked after moving; nothing deleted.
- New documents use relative links and clearly distinguish planned features
  from existing code. `DISCARDED/` is explicitly ignored by Git.

See [EXPERIMENT_PROPOSAL.md](../../EXPERIMENT_PROPOSAL.md) for the scientific protocol
and [archived implementation plan](../gpt2/design/IMPLEMENTATION_PLAN.md) for the replacement design.
