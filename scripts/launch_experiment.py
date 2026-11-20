"""Run the frozen study sequentially; keep a durable supervisor status."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    status = run / 'supervisor.json'

    def save(stage, state, code=None):
        temp = status.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(pid=os.getpid(), stage=stage,
            status=state, returncode=code,
            timestamp=datetime.now(timezone.utc).isoformat()), indent=2)+'\n')
        temp.replace(status)

    stages = ['prepare', 'validate', 'pilot', 'calibrate', 'evaluate', 'overlap', 'analyze']
    for stage in stages:
        if stage == 'prepare' and (run / 'resolved_config.json').exists():
            continue
        command = [sys.executable, '-u', '-m', 'specdecode', stage, '--run', str(run)]
        if stage == 'prepare':
            command += ['--config', str(Path(args.config).resolve())]
        save(stage, 'running')
        print(f'=== {stage} ===', flush=True)
        try:
            result = subprocess.run(command, cwd=root)
        except BaseException:
            save(stage, 'failed')
            raise
        if result.returncode:
            save(stage, 'failed', result.returncode)
            return result.returncode
    save('analyze', 'complete', 0)
    return 0


if __name__ == '__main__':
    sys.exit(main())
