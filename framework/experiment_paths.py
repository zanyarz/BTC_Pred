"""Canonical experiment categories; never traverse nested artifacts."""
from pathlib import Path
from contextlib import contextmanager
import fcntl

CATEGORIES = ('offline', 'live', 'online', 'ensemble', 'trading/classical', 'trading/deep')

def folders(root):
    root = Path(root)
    for category in CATEGORIES:
        base = root / category
        if base.is_dir() and not base.is_symlink():
            yield from (p for p in base.iterdir() if p.is_dir() and not p.is_symlink() and not p.name.startswith(('.', '_')))
    # Read-only compatibility for existing flat runs.
    if root.is_dir():
        yield from (p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and p.name not in ('offline','live','online','ensemble','trading') and not p.name.startswith(('.', '_')))

@contextmanager
def allocation_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.allocation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
