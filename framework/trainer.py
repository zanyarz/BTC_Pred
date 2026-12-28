from framework.device import device_call, device_scope, on_device
import logging
import shutil
import numpy as np
import tensorflow as tf
from tensorflow import keras
from framework.model import create_model, get_builder
from framework.dataset import reconstruct, price_output, scale_targets
from framework.optimization import training_callbacks, callback_state, restore_callback
from framework.registry import read, digest


def assert_finite_checkpoint(model):
    for variable in [*model.weights, *model.optimizer.variables]:
        if not np.isfinite(variable.numpy()).all():
            raise FloatingPointError(f'Nonfinite checkpoint variable: {variable.name}')


@on_device('offline training')
def train_model(parts, cfg, run, parent=None, fine_tune=False):
    if fine_tune and parent is None:
        raise ValueError("Fine-tuning requires a parent")
    if parent is None or fine_tune:
        cfg.validate_fresh_training()
    keras.utils.set_random_seed(cfg.seed)
    tr, va = parts['train'], parts['validation']
    for part in (tr, va):
        if not np.isfinite(part.X).all() or not np.isfinite(part.y).all():
            raise ValueError('Nonfinite training or validation data')
    # Fit target scaling on training data only; preserve parent scaling on resume.
    train_y = tr.y.astype('float64')
    price_y = price_output(train_y)
    center = float(price_y.mean()) if cfg.target == 'absolute' else 0.0
    scale = float(price_y.std())
    scale = (scale if scale > 1e-12 else 1.0) if cfg.target == 'absolute' else max(scale, 1e-12)
    scaling = {'scale':scale, 'center':center, 'target':cfg.target}
    if cfg.loss == 'cvpsl':
        volume = train_y[:, 1]
        scaling.update(volume_center=float(volume.mean()), volume_scale=float(volume.std()) if volume.std()>1e-12 else 1.0)
    if parent is not None:
        scaling = read(parent/'target_scaling.json')
        center, scale = scaling['center'], scaling['scale']
    run.save('target_scaling.json', scaling)
    train_target = scale_targets(tr.y, scaling)
    val_target = scale_targets(va.y, scaling)
    if parent is not None:
        get_builder(cfg.model)  # Register architecture custom layers before loading.
    state = None
    legacy = False
    if parent is not None:
        state_path = parent/'training_state.json'
        if state_path.exists():
            state = read(state_path)
            if set(state['sha256']) != {'latest.keras', 'best.keras', 'training_history.csv'}:
                raise ValueError('Incomplete checkpoint integrity metadata')
            for name, expected in state['sha256'].items():
                if digest(parent/name) != expected:
                    raise ValueError(f'Resume checkpoint integrity mismatch: {name}')
        else:
            if (parent/'latest.keras').exists():
                raise ValueError('Latest checkpoint has no matching training state')
            legacy = True
            run.logger.warning('LEGACY RESUME: latest checkpoint unavailable; using best epoch and saved LR; callback state unavailable')
    model = create_model(tr.X.shape[-1], cfg) if parent is None else keras.models.load_model(parent/('model.keras' if legacy else 'latest.keras'))
    if parent is not None:
        old = read(parent/'config.json')
        for key, default in [('loss','mse'),('optimizer','adam'),('weight_decay',0.0),('clipnorm',0.0), *[(k,getattr(cfg,k)) for k in ('learning_rate','min_lr','warmup_epochs','lr_scheduler','rl_lr_factors','rl_lr_max_ratio','rl_lr_alpha','rl_lr_epsilon','lr_patience','lr_factor','lr_monitor','checkpoint_monitor','early_stopping_monitor','patience','batch_size','shuffle','seed')]]:
            if old.get(key,default) != getattr(cfg,key):
                raise ValueError(f'Resume requires matching {key}; use from-scratch to change training objective or optimizer settings')
        if state is not None:
            assert_finite_checkpoint(model)
            if int(model.optimizer.iterations.numpy()) != state['optimizer_iterations'] or not np.isclose(float(model.optimizer.learning_rate.numpy()),state['learning_rate'],rtol=1e-6,atol=0):
                raise ValueError('Restored optimizer state does not match checkpoint metadata')
    if fine_tune:
        from framework.model import make_optimizer
        from framework.losses import get_loss
        assert_finite_checkpoint(model)
        model.compile(optimizer=make_optimizer(cfg), loss=get_loss(cfg.loss), metrics=['mae'])
        # New validation cohort: do not inherit historical metrics or callbacks.
        state, legacy = None, False
    model.summary(print_fn=run.logger.info)
    run.save('training_environment.json', {'tensorflow':tf.__version__, 'keras':getattr(keras,'__version__','unknown'), 'devices':[str(d) for d in tf.config.list_physical_devices()]})
    class EpochLog(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            record=run.logger.makeRecord(run.logger.name, logging.INFO, __file__, 0, 'Epoch %d | %s', (offset+epoch+1, ' | '.join(f'{k}={v:.8g}' for k,v in logs.items())), None)
            for handler in run.logger.handlers:
                if isinstance(handler, logging.FileHandler): handler.handle(record)
            if not all(np.isfinite(v) for v in logs.values()):
                raise FloatingPointError('Nonfinite epoch metrics')
    # Evaluate the inherited checkpoint on the exact current validation split.
    def price_mae(m):
        pred = price_output(device_call('forecast inference', m.predict, va.X, batch_size=cfg.batch_size, verbose=0)).astype('float64')*scale + center
        price = reconstruct(va.current, pred, cfg.target)
        if not np.isfinite(price).all():
            raise FloatingPointError('Nonfinite reconstructed prices')
        return float(np.mean(np.abs(price-va.future)))

    class PriceMetric(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            assert_finite_checkpoint(self.model)
            logs['val_price_mae'] = price_mae(self.model)

    offset = 0
    best_epoch = 0
    inherited = None
    schedule_epochs = cfg.epochs
    if parent is not None and not fine_tune:
        if legacy:
            summary = read(parent/'training_summary.json')
            offset = best_epoch = int(summary['best_epoch'])
            schedule_epochs = int(read(parent/'config.json')['epochs'])
        else:
            offset = int(state['epoch'])
            best_epoch = int(state['best_epoch'])
            schedule_epochs = int(state['schedule_epochs'])
        source = parent/('model.keras' if legacy else 'best.keras')
        best_model = keras.models.load_model(source)
        assert_finite_checkpoint(best_model)
        price_mae(model)
        values = device_call('offline evaluation', best_model.evaluate, va.X, val_target, batch_size=cfg.batch_size, verbose=0, return_dict=True)
        inherited = {'val_'+k: float(v) for k,v in values.items()}
        inherited['val_price_mae'] = price_mae(best_model)
        if state is not None:
            inherited[cfg.checkpoint_monitor] = state['best_monitor_value']
        shutil.copy2(source, run.path/'best.keras')
        del best_model
        import pandas as pd
        history = pd.read_csv(parent/'training_history.csv')
        history = history[history['global_epoch'] <= offset].copy()
        history['epoch'] = history['global_epoch'] - 1
        history.to_csv(run.path/'training_history.csv',index=False)
        run.save('resume_info.json', {'legacy':legacy,'checkpoint_epoch':offset,'parent':parent.name,'schedule_epochs':schedule_epochs})

    class Best(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best = inherited[cfg.checkpoint_monitor] if inherited is not None else float('inf')
            self.best_epoch = best_epoch
        def on_epoch_end(self, epoch, logs=None):
            value = float(logs[cfg.checkpoint_monitor])
            if value < self.best:
                self.model.save(run.path/'best.keras')
                self.best, self.best_epoch = value, offset + epoch + 1

    best = Best()
    class Stop(keras.callbacks.EarlyStopping):
        def on_train_begin(self, logs=None):
            super().on_train_begin(logs)
            if state is not None:
                restore_callback(self,state['early_stopping'])
            elif inherited is not None:
                self.best = inherited[cfg.early_stopping_monitor]
                self.best_epoch = best_epoch - 1
        def on_epoch_end(self, epoch, logs=None):
            super().on_epoch_end(offset+epoch,logs)
    stopping = Stop(monitor=cfg.early_stopping_monitor, mode='min', patience=cfg.patience, restore_best_weights=False)
    lr_callbacks = training_callbacks(cfg,offset,schedule_epochs,None if state is None else state['plateau'],legacy or bool(state and state.get('legacy_schedule')))
    plateau = next((c for c in lr_callbacks if isinstance(c,keras.callbacks.ReduceLROnPlateau)),None)
    class GlobalEpoch(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs['global_epoch'] = offset + epoch + 1
    class GlobalCSV(keras.callbacks.CSVLogger):
        def on_epoch_end(self, epoch, logs=None):
            super().on_epoch_end(offset+epoch,logs)
    class Latest(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            tmp = run.path/'latest.tmp.keras'
            self.model.save(tmp)
            tmp.replace(run.path/'latest.keras')
            run.save('training_state.json', {'epoch':offset+epoch+1,'best_epoch':best.best_epoch,
                'best_monitor_value':best.best,'schedule_epochs':schedule_epochs,
                'legacy_schedule':legacy or bool(state and state.get('legacy_schedule')),
                'learning_rate':float(self.model.optimizer.learning_rate.numpy()),
                'optimizer_iterations':int(self.model.optimizer.iterations.numpy()),
                'early_stopping':callback_state(stopping),'plateau':callback_state(plateau) if plateau else ({'reinforcement':next(c.controller.dump() for c in lr_callbacks if hasattr(c,'controller'))} if cfg.lr_scheduler=='reinforcement' else {}),
                'sha256':{n:digest(run.path/n) for n in ('latest.keras','best.keras','training_history.csv')}})
    callbacks = [PriceMetric(), GlobalEpoch(), EpochLog()] + lr_callbacks + [GlobalCSV(str(run.path/'training_history.csv'),append=parent is not None and not fine_tune), best, stopping, Latest(), keras.callbacks.TerminateOnNaN()]
    history = model.fit(tr.X, train_target, validation_data=(va.X, val_target), epochs=cfg.epochs,
        batch_size=cfg.batch_size, shuffle=cfg.shuffle, callbacks=callbacks, verbose=1)
    import pandas as pd
    cumulative = pd.read_csv(run.path/'training_history.csv')
    model = keras.models.load_model(run.path/'best.keras')
    model.save(run.path/'model.keras')
    pred = price_output(device_call('forecast inference', model.predict, va.X, batch_size=cfg.batch_size, verbose=0)).astype('float64')*scale + center
    price = reconstruct(va.current, pred, cfg.target)
    if not np.isfinite(price).all(): raise FloatingPointError('Nonfinite reconstructed prices')
    mae = float(np.mean(np.abs(price-va.future)))
    baseline = float(np.mean(np.abs(va.current-va.future)))
    run.save('training_summary.json', {'epochs_completed':len(history.history['loss']), 'global_epochs_completed':offset+len(history.history['loss']), 'best_epoch':best.best_epoch, 'checkpoint_monitor':cfg.checkpoint_monitor, 'early_stopping_monitor':cfg.early_stopping_monitor, 'lr_monitor':cfg.lr_monitor, 'best_monitor_value':best.best, 'early_stopping_best_epoch':int(stopping.best_epoch)+1, 'parameters':model.count_params(), 'validation_price_mae':mae, 'validation_persistence_mae':baseline, 'test_evaluated':False})
    run.logger.info('Validation price MAE %.6f | persistence %.6f', mae, baseline)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for ax, metric in zip(axes, ('loss','mae')):
        ax.plot(cumulative['global_epoch'],cumulative[metric],label='train'); ax.plot(cumulative['global_epoch'],cumulative['val_'+metric],label='validation'); ax.set_title(metric+' (scaled target)'); ax.set_xlabel('Global epoch'); ax.legend()
    fig.tight_layout(); fig.savefig(run.path/'learning_curves.png',dpi=150); plt.close(fig)
