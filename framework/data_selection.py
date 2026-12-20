"""Resolve immutable datasets without relying on file modification times."""
import json
import re
from pathlib import Path


def latest_dataset(original):
    original = Path(original)
    candidates = []
    for path in (original.parent / 'snapshots').rglob('*.csv'):
        match = re.fullmatch(r'btcusd_1-min_(\d+)_(.+)\.csv', path.name)
        if match and path.is_file():
            candidates.append((int(match[1]), match[2], str(path), path))
    return max(candidates)[-1] if candidates else original


def model_dataset(parent):
    source = json.loads((Path(parent) / 'data_source.json').read_text())
    path = Path(source['path'])
    if not path.is_file():
        raise FileNotFoundError(f'Original model dataset unavailable: {path}; supply --data with an identical copy')
    return path
