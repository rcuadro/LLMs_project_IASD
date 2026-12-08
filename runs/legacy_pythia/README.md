# Historical Pythia archive

This archive was moved from the ignored `DISCARDED/` folder during the final
repository cleanup on 2026-12-08. It is intentionally preserved: `runs/overnight/`
contains a complete earlier Pythia-410M/70M study (7,770 timed generations),
and `source_snapshot/` contains the exact legacy implementation and tests.
These are not results for either final experiment and must not be pooled with them.

- `CODE_REVIEW.md`: original audit and integrity checks, with historical layout notes.
- `runs/`: old overnight results plus smoke and resume checks.
- `source_snapshot/`: frozen legacy code and requirements; not the supported API.
- `EXPERIMENT.md`, `speculative_decoding.ipynb`, `results.json`: old protocol/demo/pilot.
- `archive_manifest.json`: original pre-relocation hashes and paths, kept unchanged.

The completed replacement implementation plan now lives at
`../gpt2/design/IMPLEMENTATION_PLAN.md`. Duplicate legacy source files have been
removed from the repository root. Historical commands/paths in the archive may
assume the old layout; do not execute them in final experiment directories.
Use `../../run_experiments.py` for active studies. Archived locks and PIDs are
historical artifacts, not evidence that these runs are active.
