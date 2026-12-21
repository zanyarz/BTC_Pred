
"""Sequential validation-only experiments on one pinned dataset."""

import itertools
import json
from framework.experiment import experiment_slug, utc, allocate_id
from framework.logger import create_logger, close_logger
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from framework.registry import read, digest, SUITE_REPORT_DIR


class SuiteReport:
    """Uniquely prefixed reports in one reserved directory."""
    def __init__(self, root, name=None):
        self.path = Path(root) / SUITE_REPORT_DIR
        self.path.mkdir(parents=True, exist_ok=True)
        self.id = allocate_id(self.path, 'suite_' + (experiment_slug(name) or 'run'), report=True)
        self.failures = 0
        self.logger = create_logger(self.file('experiment.log'), self.id)

    def file(self, name):
        return self.path / (self.id + '_' + name)

    def save(self, name, data):
        path = self.file(name)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + '\n', encoding='utf-8')
        tmp.replace(path)

    def __enter__(self):
        self.save('status.json', {'status': 'running', 'started_utc': utc()})
        self.logger.info('Suite report prefix: %s', self.path / self.id)
        return self

    def __exit__(self, typ, value, tb):
        try:
            self.save('status.json', {'status': ('completed_with_failures' if self.failures else 'completed') if typ is None else 'interrupted' if issubclass(typ, KeyboardInterrupt) else 'failed', 'finished_utc': utc(), 'error': str(value) if value else None})
        finally:
            close_logger(self.logger)
        return False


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


def invoke_child(script, flags, expected_root, sha, receipt_root):
    """Use a private receipt per subprocess; unrelated runs cannot be selected."""
    with tempfile.TemporaryDirectory(prefix='child_', dir=receipt_root) as tmp:
        receipt = Path(tmp) / 'result.txt'
        try:
            subprocess.run([sys.executable, str(script), *flags,
                            '--suite-child-receipt', str(receipt.resolve())], check=True)
        except subprocess.CalledProcessError as exc:
            if exc.returncode < 0 or exc.returncode == 130:
                raise
            child = Path(receipt.read_text(encoding='utf-8')).resolve() if receipt.exists() else None
            if child is not None and child.parent != expected_root.resolve():
                raise RuntimeError('Child experiment returned an unexpected location') from exc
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


def run_suite(args, cfg, run, profiles=None):
    multi = profiles is not None
    profiles = profiles if multi else [(args, cfg)]
    cases = profile_cases(profiles)
    source = profiles[0][1].data_path.resolve()
    if any(c.data_path.resolve() != source for _, c in profiles):
        raise ValueError('All suite profiles must use the same pinned dataset')
    if multi and len({(c.historical_days, c.horizon, c.train_fraction, c.validation_fraction) for _, c in profiles}) != 1:
        raise ValueError('Suite profiles must share history, horizon and split fractions for comparable validation')
    sha = digest(source)
    run.save('suite_plan.json', {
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
    })

    rows = []
    failures = []
    progress = []
    root = Path(args.experiment_dir).resolve()
    script = Path(__file__).resolve().parents[1] / 'main.py'

    root.mkdir(parents=True, exist_ok=True)

    def invoke(flags, expected_root):
        if digest(source) != sha:
            raise RuntimeError('Dataset changed')
        return invoke_child(script, flags, expected_root, sha, None)

    for args, cfg, f, n, s, loss in cases:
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
            model = invoke(common + [
                '--exp-name', label,
                '--from-scratch',
            ], root)

            stage = "validation"
            ev = invoke(common + [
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
            ), model / "evaluations" / "validation")

        except ChildFailed as exc:
            if digest(source) != sha:
                raise RuntimeError('Dataset changed') from exc
            failure = dict(exp_name=label, suite_id=run.id, config=args.config,
                           features=f, normalization=n, seed=s, loss=loss,
                           status='failed', stage=stage, error=str(exc),
                           model_id=model.name if model else (exc.child.name if exc.child else None),
                           failed_path=str(exc.child.relative_to(root)) if exc.child else None)
            failures.append(failure)
            progress.append(failure)
            run.failures = len(failures)
            run.logger.error('Suite case %s failed during %s: %s', label, stage, exc)
            run.save('suite_failures.json', failures)
            run.save('suite_progress.json', progress)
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
            'evaluation_path': str(ev.relative_to(root)),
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

        rows.append(row)
        progress.append(dict(row, status='completed'))
        run.save('suite_progress.json', progress)

    frame = compare(rows)
    pd.DataFrame([dict(row, status='completed') for row in frame.to_dict('records')] + failures).to_csv(run.file('suite_results.csv'), index=False)
    run.save('suite_failures.json', failures)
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
