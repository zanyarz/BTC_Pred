
"""Sequential validation-only experiments on one pinned dataset."""

import itertools
import subprocess
import sys
from pathlib import Path

import pandas as pd

from framework.registry import read, digest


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


def run_suite(args, cfg, run):
    features = args.suite_features or [cfg.feature_set]
    normalizations = args.suite_normalizations or [cfg.normalization]
    seeds = args.suite_seeds or [cfg.seed]
    losses = args.suite_losses or [cfg.loss]

    cases = grid(features, normalizations, seeds, losses)

    source = cfg.data_path.resolve()
    sha = digest(source)

    run.save('suite_plan.json', {
        'dataset': str(source),
        'sha256': sha,
        'cases': cases,
        'dimensions': ['features', 'normalization', 'seed', 'loss'],
        'split': 'validation',
        'epochs': cfg.epochs,
        'checkpoint_monitor': cfg.checkpoint_monitor,
        'early_stopping_monitor': cfg.early_stopping_monitor,
        'lr_monitor': cfg.lr_monitor,
        'calibrate': args.suite_calibrate,
    })

    rows = []
    root = Path(args.experiment_dir).resolve()
    script = Path(__file__).resolve().parents[1] / 'main.py'

    def invoke(flags):
        if digest(source) != sha:
            raise RuntimeError('Dataset changed')

        before = set(root.iterdir())

        subprocess.run(
            [sys.executable, str(script), *flags],
            check=True,
        )

        new = [
            p for p in set(root.iterdir()) - before
            if (p / 'status.json').exists()
            and read(p / 'status.json')['status'] == 'completed'
        ]

        if len(new) != 1:
            raise RuntimeError(
                'Expected one completed child experiment; avoid concurrent runs'
            )

        if read(new[0] / 'data_source.json')['sha256'] != sha:
            raise RuntimeError('Dataset changed')

        return new[0]

    for f, n, s, loss in cases:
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

        label = (
            getattr(args, 'exp_name', None)
            or getattr(args, 'config', 'main')
        ).strip()

        suffix = []

        if args.suite_features:
            suffix.append(f'features_{f}')

        if args.suite_normalizations:
            suffix.append(f'norm_{n}')

        if args.suite_seeds:
            suffix.append(f'seed_{s}')

        if args.suite_losses:
            suffix.append(f'loss_{loss}')

        if suffix:
            label += '_' + '_'.join(suffix)

        model = invoke(common + [
            '--exp-name', label,
            '--from-scratch',
        ])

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
        ))

        m = read(ev / 'evaluation.json')
        p = read(model / 'partitions.json')['validation']

        row = {
            'exp_name': label,
            'features': f,
            'normalization': n,
            'seed': s,
            'loss': loss,
            'model_id': model.name,
            'evaluation_id': ev.name,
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
        run.save('suite_progress.json', rows)

    frame = compare(rows)
    frame.to_csv(run.path / 'suite_results.csv', index=False)

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    labels = [
        f'{r.features}/{r.normalization}/{r.seed}/{r.loss}'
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
    fig.savefig(run.path / 'suite_comparison.png', dpi=150)

    plt.close(fig)
