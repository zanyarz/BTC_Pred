"""Discover committed live sessions without loading neural models."""
import sys
from collections import Counter
from framework.experiment_paths import folders
from framework.registry import read


def generation(folder, prefix):
    name = read(folder / f'{prefix}_latest.json')['generation']
    if not isinstance(name, str) or not name or name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError('Invalid checkpoint generation')
    path = folder / f'{prefix}_snapshots' / name
    read(path / 'state.json')
    return path


def session_kind(folder):
    try:
        if (folder / 'trading_recovery.json').exists():
            cfg = read(folder / 'trading_recovery.json')
            kind = cfg['kind']
            if kind not in ('online_classical', 'online_deep'): return None
            path = generation(folder, 'trading')
            if kind == 'online_deep' and not all((path / n).is_file() for n in ('model.keras','target.keras','replay.npz')): return None
            return 'rl', kind
        if (folder / 'online_config.json').exists():
            cfg = read(folder / 'online_config.json')
            path = generation(folder, 'online')
            if not cfg['experts'] or not (path / 'dataset.csv').is_file(): return None
            if not all((path / f'expert_{i}.keras').is_file() for i in range(len(cfg['experts']))): return None
            if cfg['method'] == 'learned' and not (path / 'fusion.keras').is_file(): return None
            return ('rl' if cfg.get('rl_settings') else 'online'), 'online ' + cfg['method']
        if (folder / 'live_state.json').exists():
            state = read(folder / 'live_state.json')
            mode = state['live_mode']
            if mode not in ('rolling_partial_dollar_bias_v1','ensemble_rolling_v1') or not state['identity'] or not (folder / 'live_config.json').is_file(): return None
            read(folder / 'live_config.json')
            return ('rl' if state.get('rl_settings') else 'live'), 'live ensemble' if mode == 'ensemble_rolling_v1' else 'live individual'
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None


def select_recovery(root, kind, flag):
    if not sys.stdin.isatty():
        raise ValueError(f'{flag} requires an experiment ID in noninteractive execution')
    paths = list(folders(root))
    counts = Counter(p.name for p in paths)
    choices = []
    for path in sorted(paths, key=lambda p: p.name):
        result = session_kind(path)
        if result and result[0] == kind and counts[path.name] == 1:
            choices.append((path.name, result[1]))
    if not choices: raise ValueError(f'No recoverable sessions found for {flag}')
    print('Select a session to recover (stop the original process first):')
    for i, (name, label) in enumerate(choices, 1): print(f'{i}. {name} ({label})')
    while True:
        answer = input('Select session [1]: ').strip() or '1'
        if answer.isdecimal() and 1 <= int(answer) <= len(choices): return choices[int(answer)-1][0]
        print('Invalid selection; try again.')
