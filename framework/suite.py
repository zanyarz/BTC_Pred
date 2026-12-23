
"""Sequential validation-only experiments on one pinned dataset."""

import itertools
from dataclasses import replace
from uuid import uuid4
import re
import fcntl
from contextlib import contextmanager
import json
from framework.experiment import experiment_slug, utc, allocate_id
from framework.logger import create_logger, close_logger
import subprocess
import sys
import tempfile
from pathlib import Path
from framework.experiment_resolver import resolve

import pandas as pd

from framework.registry import read, digest, SUITE_REPORT_DIR


class SuiteReport:
    """Uniquely prefixed reports in one reserved directory."""
    def __init__(self, root, name=None, resume=False):
        self.path = Path(root) / SUITE_REPORT_DIR
        self.path.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        stem = 'suite_' + (experiment_slug(name) or 'run')
        if resume:
            exact = self.path / (str(name) + '_suite_plan.json')
            if name and re.fullmatch(r'suite_[A-Za-z0-9_-]+_\d+', name) and exact.is_file():
                matches = [exact]
            else:
                matches = [p for p in self.path.glob(stem + '_*_suite_plan.json')
                           if re.fullmatch(re.escape(stem) + r'_\d+_suite_plan.json', p.name)]
            if len(matches) != 1:
                raise ValueError('Suite resume requires exactly one matching suite name; found %d' % len(matches))
            self.id = matches[0].name.removesuffix('_suite_plan.json')
        else:
            self.id = allocate_id(self.path, stem, report=True)
        self.failures = 0
        self.logger = create_logger(self.file('experiment.log'), self.id)

    def file(self, name):
        return self.path / (self.id + '_' + name)

    def save(self, name, data):
        path = self.file(name)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + '\n', encoding='utf-8')
        tmp.replace(path)

    def refresh_dataset(self, source, buffer_minutes):
        from framework.data_updater import update_dataset
        source = Path(source).resolve()
        before = source.stat()
        sha = digest(source)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError('Dataset changed during hashing')
        self.save('data_source.json', {'path': str(source), 'bytes': after.st_size,
                  'mtime_ns': after.st_mtime_ns, 'sha256': sha})
        return update_dataset(source, self, buffer_minutes,
                              source_fingerprint=(after.st_size, after.st_mtime_ns),
                              source_sha256=sha).resolve()

    def __enter__(self):
        self.lock = self.file('lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            close_logger(self.logger)
            raise RuntimeError('Suite is already active')
        self.save('status.json', {'status': 'running', 'started_utc': utc()})
        self.logger.info('Suite report prefix: %s', self.path / self.id)
        return self

    def __exit__(self, typ, value, tb):
        try:
            self.save('status.json', {'status': ('completed_with_failures' if self.failures else 'completed') if typ is None else 'interrupted' if issubclass(typ, KeyboardInterrupt) else 'failed', 'finished_utc': utc(), 'error': str(value) if value else None})
        finally:
            close_logger(self.logger)
            self.lock.close()
        return False


def select_suite(root):
    folder = Path(root) / SUITE_REPORT_DIR
    ids = sorted(p.name.removesuffix('_suite_plan.json')
                 for p in folder.glob('suite_*_suite_plan.json')
                 if re.fullmatch(r'suite_[A-Za-z0-9_-]+_\d+_suite_plan.json', p.name))
    if not ids:
        raise ValueError('No saved suite plans found')
    if not sys.stdin.isatty():
        raise ValueError('Specify --exp-name with the exact suite ID')
    print('Available suites:')
    for i, identifier in enumerate(ids, 1):
        print(f'{i}. {identifier}')
    while True:
        choice = input('Please select a suite [1]: ').strip() or '1'
        if choice.isdecimal() and 1 <= int(choice) <= len(ids):
            return ids[int(choice)-1]
        print('Invalid selection; please try again.')


def restore_suite_profiles(args, plan):
    from copy import copy
    from config import Config, parser_defaults
    multi = plan['dimensions'][0] == 'config'
    profiles = []
    for name, values in plan['profiles'].items():
        cfg = Config(**dict(values, data_path=Path(plan['dataset'])))
        child = copy(args)
        for key, value in parser_defaults(cfg).items():
            setattr(child, key, value)
        child.config = name
        child.data = cfg.data_path
        cases = [row[1:] for row in plan['cases'] if row[0] == name] if multi else plan['cases']
        for i, key in enumerate(('suite_features', 'suite_normalizations', 'suite_seeds', 'suite_losses')):
            setattr(child, key, list(dict.fromkeys(row[i] for row in cases)))
        profiles.append((child, cfg))
    if not profiles or (not multi and len(profiles) != 1):
        raise ValueError('Invalid saved suite profiles')
    calibration_keys = ['calibrate']
    if plan['calibrate']:
        calibration_keys.extend(('calibration_window', 'calibration_minimum'))
    for key in calibration_keys:
        setattr(args, 'suite_calibrate' if key == 'calibrate' else key, plan[key])
        for child, _ in profiles:
            setattr(child, 'suite_calibrate' if key == 'calibrate' else key, plan[key])
    if not multi:
        child, cfg = profiles[0]
        for key, value in vars(child).items():
            setattr(args, key, value)
        return cfg, None
    return profiles[0][1], profiles


def grid(features, normalizations, seeds, losses=None):
    dimensions = [features, normalizations, seeds]

    if losses is not None:
        dimensions.append(losses)

    if any(not dimension for dimension in dimensions):
        raise ValueError('Empty suite grid')

    return list(itertools.product(
        *(dict.fromkeys(dimension) for dimension in dimensions)
    ))


def compare(rows):
    if not rows:
        return pd.DataFrame()

    frame = pd.DataFrame(rows)

    if frame[
        ['samples', 'first_issue', 'last_target', 'persistence_mae']
    ].nunique().max() != 1:
        raise ValueError(
            'Validation samples or baseline differ; comparison rejected'
        )

    return frame.sort_values('mae', kind='stable')


class ChildFailed(RuntimeError):
    def __init__(self, error, child=None):
        super().__init__(str(error))
        self.child = child


@contextmanager
def persistent_receipt(path):
    path.mkdir(parents=True, exist_ok=True)
    yield path


def invoke_child(script, flags, expected_root, sha, receipt_root):
    """Use a private receipt per subprocess; unrelated runs cannot be selected."""
    with (tempfile.TemporaryDirectory(prefix='child_') if receipt_root is None else persistent_receipt(receipt_root)) as tmp:
        receipt = Path(tmp) / 'result.txt'
        try:
            subprocess.run([sys.executable, str(script), *flags,
                            '--suite-child-receipt', str(receipt.resolve())], check=True)
        except subprocess.CalledProcessError as exc:
            child = Path(receipt.read_text(encoding='utf-8')).resolve() if receipt.exists() else None
            if child is not None and child.parent != expected_root.resolve():
                raise RuntimeError('Child experiment returned an unexpected location') from exc
            if exc.returncode < 0 or exc.returncode == 130:
                if child is not None and (child / 'status.json').exists():
                    status = read(child / 'status.json')
                    if status.get('status') == 'running':
                        status.update(status='interrupted', error=str(exc))
                        tmp_status = child / 'status.json.tmp'
                        tmp_status.write_text(json.dumps(status))
                        tmp_status.replace(child / 'status.json')
                raise
            error = str(exc)
            if child is not None and (child / 'status.json').exists():
                error = read(child / 'status.json').get('error') or error
            raise ChildFailed(error, child) from exc
        child = Path(receipt.read_text(encoding='utf-8')).resolve()
        if child.parent != expected_root.resolve():
            raise RuntimeError('Child experiment returned an unexpected location')
        if read(child / 'status.json')['status'] != 'completed':
            raise RuntimeError('Child experiment did not complete')
        if read(child / 'data_source.json')['sha256'] != sha:
            raise RuntimeError('Dataset changed')
        return child


def profile_cases(profiles):
    return [(args, cfg, f, n, seed, loss)
            for args, cfg in profiles
            for f, n, seed, loss in grid(
                args.suite_features or [cfg.feature_set],
                args.suite_normalizations or [cfg.normalization],
                args.suite_seeds or [cfg.seed],
                args.suite_losses or [cfg.loss])]


def run_suite(args, cfg, run, profiles=None, fine_tune=False, refresh=None, parents=None):
    multi = profiles is not None
    profiles = profiles if multi else [(args, cfg)]
    cases = profile_cases(profiles)
    source = profiles[0][1].data_path.resolve()
    if any(c.data_path.resolve() != source for _, c in profiles):
        raise ValueError('All suite profiles must use the same pinned dataset')
    if multi and len({(c.historical_days, c.horizon, c.train_fraction, c.validation_fraction) for _, c in profiles}) != 1:
        raise ValueError('Suite profiles must share history, horizon and split fractions for comparable validation')
    sha = digest(source)
    plan = {
        'dataset': str(source), 'sha256': sha,
        'cases': [[a.config, f, n, seed, loss] if multi else [f, n, seed, loss]
                  for a, c, f, n, seed, loss in cases],
        'dimensions': (['config'] if multi else []) + ['features', 'normalization', 'seed', 'loss'],
        'split': 'validation',
        **({} if multi else {'epochs': cfg.epochs,
            'checkpoint_monitor': cfg.checkpoint_monitor,
            'early_stopping_monitor': cfg.early_stopping_monitor,
            'lr_monitor': cfg.lr_monitor}),
        'profiles': {a.config: vars(c) for a, c in profiles},
        'calibrate': args.suite_calibrate,
        'calibration_window': args.calibration_window,
        'calibration_minimum': args.calibration_minimum,
        'resume_version': 1,
    }
    plan = json.loads(json.dumps(plan, default=str))
    if fine_tune:
        # Lock the original report without changing its status or results.
        try:
            with run.file('lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if read(run.file('suite_plan.json')) != plan:
                    raise ValueError('Suite plan differs from original')
                old_state = read(run.file('suite_state.json'))
                if len(old_state) != len(cases) or any(not e.get('row') for e in old_state):
                    raise ValueError('Fine-tuning requires a completed model for every suite case; resume normally first')
                root = Path(args.experiment_dir).resolve()
                parents = [e['row']['model_id'] for e in old_state]
                for parent in parents:
                    if Path(parent).name != parent or read(resolve(root,parent) / 'status.json')['status'] != 'completed' or read(resolve(root,parent) / 'data_source.json')['sha256'] != sha:
                        raise ValueError('Invalid original suite model')
                name = run.id.removeprefix('suite_')[:40] + '_ft_' + uuid4().hex[:12]
                print(f'Fine-tuning suite name: {name}; use this --exp-name for recovery (answer N).')
                with SuiteReport(root, name) as child_report:
                    child_report.save('fine_tune_info.json', {'parent_suite':run.id, 'parents':parents})
                    updated = refresh(child_report)
                    new_cfg = replace(cfg, data_path=updated)
                    new_profiles = [(a, replace(c, data_path=updated)) for a,c in profiles] if multi else None
                    return run_suite(args, new_cfg, child_report, profiles=new_profiles, parents=parents)
        finally:
            close_logger(run.logger)
    if run.resume:
        if read(run.file('suite_plan.json')) != plan:
            raise ValueError('Suite plan differs from original or legacy suite lacks recovery metadata')
    else:
        run.save('suite_plan.json', plan)

    rows = []
    failures = []
    progress = []
    state_path = run.file('suite_state.json')
    if run.resume:
        state = read(state_path)
        if len(state) != len(cases):
            raise ValueError('Suite state does not match plan')
    else:
        state = [{"fine_tune_parent": parents[i]} if parents else {} for i in range(len(cases))]
        run.save('suite_state.json', state)

    def persist():
        run.save('suite_state.json', state)
        all_rows = [dict(e['row'], status='completed') for e in state if e.get('row')]
        current_failures = [e['failure_history'][-1] for e in state if not e.get('row') and e.get('failure_history')]
        run.save('suite_progress.json', all_rows + current_failures)
        run.save('suite_failures.json', [f for e in state for f in e.get('failure_history', [])])
        csv_path = run.file('suite_results.csv')
        tmp = csv_path.with_suffix('.tmp')
        pd.DataFrame(all_rows + current_failures).to_csv(tmp, index=False)
        tmp.replace(csv_path)

    root = Path(args.experiment_dir).resolve()
    script = Path(__file__).resolve().parents[1] / 'main.py'

    root.mkdir(parents=True, exist_ok=True)

    def invoke(flags, expected_root, receipt_dir):
        if digest(source) != sha:
            raise RuntimeError('Dataset changed')
        return invoke_child(script, flags, expected_root, sha, receipt_dir)

    for index, (args, cfg, f, n, s, loss) in enumerate(cases):
        entry = state[index]
        if entry.get('row'):
            row = entry['row']
            model_path = resolve(root,row['model_id'])
            evaluation_path = Path(args.experiment_dir).resolve() / row['evaluation_path']
            if read(model_path / 'status.json')['status'] != 'completed' or read(evaluation_path / 'status.json')['status'] != 'completed':
                raise ValueError('Completed suite case artifacts are missing or incomplete')
            if read(model_path / 'data_source.json')['sha256'] != sha:
                raise ValueError('Completed suite case dataset differs')
            rows.append(row)
            progress.append(dict(row, status='completed'))
            continue
        def launch(flags, expected_root, stage):
            attempts = entry.setdefault(stage, [])
            receipt_dir = run.file(f'case_{index}_{stage}_{len(attempts)}')
            attempts.append(str(receipt_dir))
            persist()
            if stage == 'training' and entry.get('fine_tune_parent') and '--model-id' in flags and flags[flags.index('--model-id')+1] == entry['fine_tune_parent']:
                receipt_dir.mkdir(parents=True, exist_ok=True)
                (receipt_dir / 'fine_tune.json').write_text(json.dumps({'parent':entry['fine_tune_parent'], 'sha256':sha}))
            return invoke(flags, expected_root, receipt_dir)

        def previous(stage, expected_root):
            for directory in reversed(entry.get(stage, [])):
                receipt = Path(directory) / 'result.txt'
                if receipt.exists():
                    child = Path(receipt.read_text()).resolve()
                    if child.parent != expected_root.resolve():
                        raise ValueError('Unexpected suite child path')
                    return child
            return None

        common = [
            '--config', getattr(args, 'config', 'main'),
            '--heads', str(cfg.heads),
            '--key-dim', str(cfg.key_dim),
            '--blocks', str(cfg.blocks),
            '--ff-dim', str(cfg.ff_dim),
            '--train-fraction', str(cfg.train_fraction),
            '--validation-fraction', str(cfg.validation_fraction),
            '--model', cfg.model,
            '--activation', cfg.activation,
            '--activation-res', cfg.activation_res,
            '--data', str(source),
            '--experiment-dir', str(root),
            '--days', str(args.days),
            '--features', f,
            '--normalization', n,
            '--target', cfg.target,
            '--horizon', str(cfg.horizon),
            '--seed', str(s),
            '--loss', loss,
            '--epochs', str(cfg.epochs),
            '--batch-size', str(cfg.batch_size),
            '--patience', str(cfg.patience),
            '--learning-rate', str(cfg.learning_rate),
            '--shuffle' if cfg.shuffle else '--no-shuffle',
        ]

        for key in (
            'checkpoint_monitor',
            'early_stopping_monitor',
            'lr_monitor',
            'optimizer',
            'weight_decay',
            'clipnorm',
            'lr_scheduler',
            'lr_patience',
            'lr_factor',
            'min_lr',
            'warmup_epochs',
        ):
            common.extend([
                '--' + key.replace('_', '-'),
                str(getattr(cfg, key)),
            ])

        run.logger.info(
            'Suite case %s %s seed=%s loss=%s',
            f, n, s, loss,
        )

        label = args.config
        suffix = []
        if args.suite_features: suffix.append(f)
        if args.suite_normalizations: suffix.append(n)
        if args.suite_seeds: suffix.append(f's{s}')
        if args.suite_losses: suffix.append(loss)
        if suffix: label += '_' + '_'.join(suffix)

        stage = 'training'
        model = None
        try:
            model = previous('training', root / 'offline')
            if model is None:
                if entry.get('fine_tune_parent'):
                    model = launch(common + ['--exp-name', label, '--resume', '--model-id', entry['fine_tune_parent']], root / 'offline', 'training')
                else:
                    model = launch(common + ['--exp-name', label, '--from-scratch'], root / 'offline', 'training')
            elif read(model / 'status.json')['status'] != 'completed':
                if read(model / 'status.json')['status'] == 'running':
                    raise ValueError('Child still marked running; verify it has stopped before recovery')
                checkpoint = read(model / 'training_state.json')
                remaining = cfg.epochs - checkpoint['epoch']
                if remaining <= 0:
                    raise ValueError('Incomplete child has exhausted its epoch budget; manual recovery required')
                # The individual trainer verifies checkpoint hashes and optimizer state.
                model = launch(['--config', args.config, '--experiment-dir', str(root),
                                '--resume', '--model-id', model.name, '--epochs', str(remaining)],
                               root / 'offline', 'training')
            if read(model / 'data_source.json')['sha256'] != sha:
                raise ValueError('Suite child dataset differs')

            stage = "validation"
            ev = previous("validation", model / "evaluations" / "validation") if entry.get("validation") else None
            if ev is None or read(ev / "status.json")["status"] != "completed":
                ev = launch(common + [
                '--exp-name', label + '_validation',
                '--evaluate', 'validation',
                '--model-id', model.name,
            ] + (
                [
                    '--calibrate',
                    '--calibration-window',
                    str(args.calibration_window),
                    '--calibration-minimum',
                    str(args.calibration_minimum),
                ]
                if args.suite_calibrate else []
            ), model / "evaluations" / "validation", "validation")

        except (KeyboardInterrupt, subprocess.CalledProcessError) as exc:
            entry.setdefault('interruptions', []).append({'stage': stage, 'error': str(exc), 'utc': utc()})
            persist()
            raise
        except ChildFailed as exc:
            if digest(source) != sha:
                raise RuntimeError('Dataset changed') from exc
            failure = dict(exp_name=label, suite_id=run.id, config=args.config,
                           features=f, normalization=n, seed=s, loss=loss,
                           status='failed', stage=stage, error=str(exc),
                           model_id=model.name if model else (exc.child.name if exc.child else None),
                           failed_path=str(exc.child.relative_to(root)) if exc.child else None)
            entry.setdefault('failure_history', []).append(failure)
            failures.append(failure)
            progress.append(failure)
            run.failures = len(failures)
            run.logger.error('Suite case %s failed during %s: %s', label, stage, exc)
            run.save('suite_failures.json', failures)
            persist()
            continue

        m = read(ev / 'evaluation.json')
        p = read(model / 'partitions.json')['validation']

        row = {
            'exp_name': label, 'suite_id': run.id,
            'config': args.config,
            'features': f,
            'normalization': n,
            'seed': s,
            'loss': loss,
            'model_id': model.name,
            'evaluation_id': ev.name,
            'evaluation_path': str(ev.resolve().relative_to(root.resolve())),
            'first_issue': p['first_issue'],
            'last_target': p['last_target'],
            **{
                k: m[k] for k in (
                    'samples',
                    'mae',
                    'persistence_mae',
                    'mae_improvement_percent',
                    'direction_accuracy',
                    'return_pearson',
                    'return_amplitude_ratio',
                )
            },
        }

        if args.suite_calibrate:
            c = read(ev / 'calibration.json')['metrics']

            row.update(
                bias_mae=c['bias']['mae'],
                affine_mae=c['affine']['mae'],
            )

        entry['row'] = row
        rows.append(row)
        progress.append(dict(row, status='completed'))
        persist()

    frame = compare(rows)
    pd.DataFrame([dict(row, status='completed') for row in frame.to_dict('records')] + failures).to_csv(run.file('suite_results.csv'), index=False)
    run.save('suite_failures.json', [f for e in state for f in e.get('failure_history', [])])
    if frame.empty:
        run.logger.warning('No successful validation cases; comparison plot omitted')
        return

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    labels = [
        f'{r.config}/{r.features}/{r.normalization}/{r.seed}/{r.loss}'
        for r in frame.itertuples()
    ]

    fig, ax = plt.subplots(
        figsize=(11, max(4, len(rows) * .45))
    )

    ax.barh(labels, frame.mae)

    ax.axvline(
        frame.persistence_mae.iloc[0],
        label='Persistence',
        linestyle='--',
    )

    ax.set_xlabel('Validation MAE (USD)')
    ax.invert_yaxis()
    ax.legend()

    fig.tight_layout()
    fig.savefig(run.file('suite_comparison.png'), dpi=150)

    plt.close(fig)
