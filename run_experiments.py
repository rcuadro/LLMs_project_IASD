"""Safe common entry point: select a study, preserve previous attempts."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import uuid
from specdecode.storage import lock, read, save

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIGS = {
    "temperature": ROOT / "runs/gpt2/config.json",
    "datadecide": ROOT / "runs/datadecide-20261207T232149556572Z-244239/config.json",
    "multidomain": ROOT / "runs/multidomain-20261208T012213224881Z-0d2152/config.json",
}


def snapshot_config(run, source):
    """Keep the launch input with its run, independently of the source file."""
    settings = read(source)
    destination = Path(run) / "config.json"
    if destination.exists():
        if read(destination) != settings:
            raise ValueError("Run input config changed; use --force for a new attempt")
    else:
        save(destination, settings)
    return destination.resolve()


def allocate(root, name, force=False, resume=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    previous = sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith(name + "-")
    )
    if name == "temperature" and (ROOT / "runs/gpt2/resolved_config.json").exists():
        previous.insert(0, ROOT / "runs/gpt2")
    if force and resume:
        raise ValueError("--force and --resume are mutually exclusive")
    if resume:
        if not previous:
            raise ValueError("No previous attempt to resume")
        p = previous[-1]
        if (p / "campaign.json").exists() and read(p / "campaign.json")[
            "status"
        ] == "complete":
            raise ValueError("Completed study requires --force for a NEW attempt")
        if (p / "supervisor.json").exists() and read(p / "supervisor.json")[
            "status"
        ] == "complete":
            raise ValueError("Completed study requires --force")
        return p
    if previous and not force:
        raise ValueError(
            f"{name} already has results at {previous[-1]}; use --resume or --force (new directory)"
        )
    p = root / (
        name
        + "-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "-"
        + uuid.uuid4().hex[:6]
    )
    p.mkdir()
    return p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--experiment",
        choices=["temperature", "datadecide", "multidomain", "both"],
        required=True,
    )
    p.add_argument("--output-root", default="runs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--detach", action="store_true")
    for name, config in DEFAULT_CONFIGS.items():
        p.add_argument("--" + name + "-config", default=str(config))
    a = p.parse_args()
    names = ["temperature", "multidomain"] if a.experiment == "both" else [a.experiment]
    try:
        with lock(ROOT):
            # Preflight all choices before reserving any new attempt.
            if not (a.force or a.resume):
                for name in names:
                    root = Path(a.output_root)
                    if (name == "temperature" and (ROOT / "runs/gpt2").exists()) or (
                        root.exists() and any(root.glob(name + "-*"))
                    ):
                        raise ValueError(
                            f"{name} already exists; choose --force or --resume"
                        )
            jobs = []
            plans = []
            for name in names:
                config = Path(getattr(a, name + "_config")).resolve()
                if not config.is_file():
                    raise ValueError(f"Missing config {config}")
                interpreter = (
                    ROOT / ".venv-datadecide/bin/python"
                    if name in ["datadecide", "multidomain"]
                    else Path(sys.executable)
                )
                if not interpreter.exists():
                    raise ValueError("Create .venv-datadecide first (see README)")
                settings = read(config)
                if settings["runtime"]["device"].startswith("cuda"):
                    check = subprocess.run(
                        [
                            str(interpreter),
                            "-c",
                            "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if check.returncode:
                        raise ValueError(
                            "CUDA unavailable in "
                            + str(interpreter)
                            + ". Check nvidia-smi / driver mismatch before starting. "
                            + check.stderr[-600:]
                        )
                plans.append((name, config, interpreter))
            for name, config, interpreter in plans:
                run = allocate(a.output_root, name, a.force, a.resume).resolve()
                config = snapshot_config(run, config)
                jobs.append(
                    dict(
                        name=name,
                        run=str(run),
                        config=str(config),
                        python=str(interpreter),
                    )
                )
            campaign = Path(a.output_root).resolve() / (
                "campaign-" + uuid.uuid4().hex[:10] + ".json"
            )
            save(campaign, jobs)
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/coordinate_experiments.py"),
            str(campaign),
        ]
        if a.detach:
            log = campaign.with_suffix(".log")
            with log.open("ab", buffering=0) as f:
                child = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"PID {child.pid}; log: {log}")
        else:
            return subprocess.call(cmd, cwd=ROOT)
        for job in jobs:
            print(job["name"], job["run"])
    except (ValueError, FileExistsError) as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
