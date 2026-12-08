"""Sequential supervisor; exclusive hardware lease and per-study logs."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from specdecode.storage import read, save, lock


def main():
    jobs = read(sys.argv[1])
    (ROOT / "runs").mkdir(exist_ok=True)
    with lock(ROOT / "runs"):
        for job in jobs:
            run = Path(job["run"])
            with lock(run):
                save(
                    run / "campaign.json",
                    dict(status="running", pid=os.getpid(), **job),
                )
                command = [
                    job["python"],
                    "-u",
                    str(ROOT / "experiments" / job["name"] / "run.py"),
                    "--run",
                    str(run),
                    "--config",
                    job["config"],
                ]
                env = os.environ.copy()
                env.setdefault("HF_HUB_DISABLE_XET", "1")
                env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
                with (run / "console.log").open("ab", buffering=0) as log:
                    result = subprocess.run(
                        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env
                    )
                save(
                    run / "campaign.json",
                    dict(
                        status="complete" if result.returncode == 0 else "failed",
                        returncode=result.returncode,
                        **job,
                    ),
                )
                if result.returncode:
                    return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
