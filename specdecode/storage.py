"""Atomic metadata, strict JSONL recovery and portable exclusive run locks."""
from contextlib import contextmanager
import json
import os
from pathlib import Path


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path, repair=False):
    path = Path(path)
    if not path.exists(): return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        if not repair: raise ValueError(f'Unterminated record: {path}')
        raw = raw[:raw.rfind(b'\n')+1]
        path.write_bytes(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def append(path, value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value, allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())


@contextmanager
def lock(directory):
    path = Path(directory)/'run.lock'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode()); os.close(fd)
        yield
    finally:
        path.unlink()
