"""Temperature study entry point; uses the existing immutable stage pipeline."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    a = p.parse_args()
    if (Path(a.run) / "summary.json").exists():
        raise ValueError(
            "Existing summary; use common launcher --force for a new attempt"
        )
    for stage in [
        "prepare",
        "validate",
        "pilot",
        "calibrate",
        "evaluate",
        "overlap",
        "analyze",
    ]:
        if stage == "prepare" and (Path(a.run) / "resolved_config.json").exists():
            continue
        cmd = [sys.executable, "-u", "-m", "specdecode", stage, "--run", a.run]
        if stage == "prepare":
            cmd += ["--config", a.config]
        print(stage, flush=True)
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
