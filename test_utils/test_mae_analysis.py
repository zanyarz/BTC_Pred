"""Standalone offline experiment leaderboard and interactive pruning (stdlib only).
Run directly; importing this module never prompts or deletes anything.
"""
import json
import math
import shutil
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent / 'experiments'


def read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError('invalid MAE')
    return x


def scan(root):
    ranked, unranked, ignored = [], [], []
    candidates = list(root.iterdir())
    if (root / "offline").is_dir(): candidates += list((root / "offline").iterdir())
    for p in sorted(candidates):
        if not p.is_dir() or p.is_symlink() or p.name.startswith(('_', '.')):
            continue
        try:
            cfg = read(p / 'config.json')
        except (OSError, ValueError) as e:
            ignored.append((p, f'unknown directory: {e}'))
            continue
        if cfg.get('train') is not True and not (p / 'training_summary.json').is_file() and not (p / 'training_state.json').is_file():
            ignored.append((p, 'not identified as offline training'))
            continue
        try:
            status = read(p / 'status.json')['status']
            if status != 'completed':
                unranked.append((p, status))
                continue
            summary = read(p / 'training_summary.json')
            mae = number(summary['validation_price_mae'])
            baseline = number(summary['validation_persistence_mae'])
            source = 'training_summary'
            evaluations = []
            for ev in (p / 'evaluations' / 'validation').glob('*/evaluation.json'):
                try:
                    d = read(ev)
                    st = read(ev.parent / 'status.json')
                    if d.get('split') == 'validation' and st.get('status') == 'completed':
                        evaluations.append((st.get('finished_utc', ''), str(ev), d))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if evaluations:
                _, _, d = max(evaluations, key=lambda x: (x[0], x[1]))
                em, eb = number(d['mae']), number(d['persistence_mae'])
                if not (math.isclose(mae, em, rel_tol=1e-5, abs_tol=1e-4) and math.isclose(baseline, eb, rel_tol=1e-5, abs_tol=1e-4)):
                    raise ValueError('validation evaluation disagrees with training summary')
                mae, baseline, source = em, eb, 'evaluation'
            data = read(p / 'data_source.json')
            part = read(p / 'partitions.json')['validation']
            cohort = (data['sha256'], cfg['horizon'], part['first_issue'], part['last_target'], part['shape'][0])
            ranked.append(dict(path=p, mae=mae, baseline=baseline, profile=cfg.get('config_profile','?'), model=cfg.get('model','?'), blocks=cfg.get('blocks','?'), epochs=cfg.get('epochs','?'), best=summary.get('best_epoch','?'), source=source, cohort=cohort))
        except (OSError, ValueError, KeyError, TypeError) as e:
            unranked.append((p, f'invalid/missing artifacts: {e}'))
    ranked.sort(key=lambda r: (r['mae'], r['path'].name))
    return ranked, unranked, ignored


def suite_blockers(root):
    """Protect unfinished suites; completed reports remain historical records."""
    folder = root / '_suites'
    blockers = []
    for plan in sorted(folder.glob('*_suite_plan.json')):
        prefix = plan.name.removesuffix('_suite_plan.json')
        try:
            status = read(folder / (prefix + '_status.json'))['status']
            if status == 'running' or ((folder / (prefix + '_suite_state.json')).exists() and status != 'completed'):
                blockers.append(prefix)
        except (OSError, ValueError, KeyError, TypeError):
            blockers.append(prefix)
    return blockers


def main(root=ROOT):
    root = Path(root).resolve()
    if not root.is_dir():
        print(f'Experiments directory not found: {root}')
        return
    ranked, unranked, ignored = scan(root)
    total = len(ranked) + len(unranked)
    print(f'\nGLOBAL VALIDATION PRICE MAE LEADERBOARD — {root}')
    print(f'{"Rank":>4}  {"Experiment":<32} {"MAE":>10} {"Persist":>10} {"Gain %":>9} {"Epochs":>6} {"Best":>5} {"Blocks":>6}  Profile / Architecture / Source')
    for i,r in enumerate(ranked,1):
        b=r['baseline']; gain=f'{100*(b-r["mae"])/b:+.2f}' if b else 'N/A'
        print(f'{i:4}  {r["path"].name:<32} {r["mae"]:10.2f} {b:10.2f} {gain:>9} {str(r["epochs"]):>6} {str(r["best"]):>5} {str(r["blocks"]):>6}  {r["profile"]} / {r["model"]} / {r["source"]}')
    print(f'\nOffline runs: {total}; ranked: {len(ranked)}; unranked: {len(unranked)}; other directories: {len(ignored)}')
    print(f'Beating persistence: {sum(r["mae"] < r["baseline"] for r in ranked)}/{len(ranked)}')
    print('Top 10 epoch budgets:', dict(Counter(r['epochs'] for r in ranked[:10])))
    for p,reason in unranked: print(f'UNRANKED: {p.name}: {reason}')
    for p,reason in ignored: print(f'PROTECTED: {p.name}: {reason}')
    if not ranked: return
    if len({r['cohort'] for r in ranked}) != 1:
        print('Different validation datasets/windows/horizons: leaderboard is descriptive only. Pruning blocked.')
        return
    if any(reason == 'running' or reason.startswith('invalid/missing') for _,reason in unranked):
        print('Running or unverifiable experiments exist. Pruning blocked; inspect artifacts first.')
        return
    blockers = suite_blockers(root)
    if blockers:
        print('Unfinished or unverifiable suites: ' + ', '.join(blockers) + '. Pruning blocked.')
        return
    print('\nRetention options: 25%, 50%, 75% (anything else cancels).')
    choice = input('Keep percentage: ').strip().rstrip('%')
    if choice not in ('25','50','75'): return
    count = total * int(choice) // 100
    if count > len(ranked):
        print('Not enough ranked experiments to satisfy retention count. Nothing deleted.')
        return
    keep = [r['path'] for r in ranked[:count]]
    remove = [r['path'] for r in ranked[count:]] + [p for p,_ in unranked]
    print(f'\nKEEP ({len(keep)}):'); print('\n'.join(p.name for p in keep))
    print(f'\nDELETE ({len(remove)}):'); print('\n'.join(p.name for p in remove))
    if not remove: return
    if input('\nType DELETE to permanently remove these directories: ').strip() != 'DELETE':
        print('Cancelled.'); return
    # Recheck the plan after the interactive preview.
    if suite_blockers(root) or scan(root) != (ranked, unranked, ignored):
        print('Experiment metadata changed. Nothing deleted.'); return
    for p in remove:
        if p.is_symlink() or p.parent not in (root, root / "offline") or not p.is_dir():
            raise RuntimeError(f'Unsafe path: {p}')
    for p in remove:
        shutil.rmtree(p)
        print(f'Deleted {p.name}')
    print('Cleanup complete. Suite reports and other directories were preserved.')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nCancelled.')
