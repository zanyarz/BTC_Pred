import logging
import numpy as np
import tensorflow as tf
from tensorflow import keras
from framework.model import create_model, get_builder
from framework.dataset import reconstruct
from framework.optimization import training_callbacks


def train_model(parts, cfg, run, parent=None):
    keras.utils.set_random_seed(cfg.seed)
    tr, va = parts['train'], parts['validation']
    for part in (tr, va):
        if not np.isfinite(part.X).all() or not np.isfinite(part.y).all():
            raise ValueError('Nonfinite training or validation data')
    # Fit target scaling on training data only; preserve parent scaling on resume.
    train_y = tr.y.astype('float64')
    center = float(train_y.mean()) if cfg.target == 'absolute' else 0.0
    scale = float(train_y.std())
    scale = (scale if scale > 1e-12 else 1.0) if cfg.target == 'absolute' else max(scale, 1e-12)
    if parent is not None:
        from framework.registry import read
        saved = read(parent/'target_scaling.json')
        center, scale = saved['center'], saved['scale']
    run.save('target_scaling.json', {'scale':scale, 'center':center, 'target':cfg.target})
    train_target = ((tr.y.astype('float64') - center) / scale).astype('float32')
    val_target = ((va.y.astype('float64') - center) / scale).astype('float32')
    if parent is not None:
        get_builder(cfg.model)  # Register architecture custom layers before loading.
    model = create_model(tr.X.shape[1], cfg) if parent is None else keras.models.load_model(parent/'model.keras')
    if parent is not None:
        old = read(parent/'config.json')
        for key, default in [('loss','mse'),('optimizer','adam'),('weight_decay',0.0),('clipnorm',0.0)]:
            if old.get(key,default) != getattr(cfg,key):
                raise ValueError(f'Resume requires matching {key}; use from-scratch to change training objective or optimizer settings')
        model.optimizer.learning_rate.assign(cfg.learning_rate)
    model.summary(print_fn=run.logger.info)
    run.save('training_environment.json', {'tensorflow':tf.__version__, 'keras':getattr(keras,'__version__','unknown'), 'devices':[str(d) for d in tf.config.list_physical_devices()]})
    class EpochLog(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            record=run.logger.makeRecord(run.logger.name, logging.INFO, __file__, 0, 'Epoch %d | %s', (epoch+1, ' | '.join(f'{k}={v:.8g}' for k,v in logs.items())), None)
            for handler in run.logger.handlers:
                if isinstance(handler, logging.FileHandler): handler.handle(record)
            if not all(np.isfinite(v) for v in logs.values()):
                raise FloatingPointError('Nonfinite epoch metrics')
    callbacks = training_callbacks(cfg) + [EpochLog(), keras.callbacks.CSVLogger(str(run.path/'training_history.csv')),
        keras.callbacks.ModelCheckpoint(str(run.path/'best.keras'), monitor='val_loss', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=cfg.patience, restore_best_weights=True),
        keras.callbacks.TerminateOnNaN()]
    history = model.fit(tr.X, train_target, validation_data=(va.X, val_target), epochs=cfg.epochs,
        batch_size=cfg.batch_size, shuffle=cfg.shuffle, callbacks=callbacks, verbose=1)
    model = keras.models.load_model(run.path/'best.keras')
    model.save(run.path/'model.keras')
    pred = model.predict(va.X, batch_size=cfg.batch_size, verbose=0).reshape(-1).astype('float64')*scale + center
    price = reconstruct(va.current, pred, cfg.target)
    if not np.isfinite(price).all(): raise FloatingPointError('Nonfinite reconstructed prices')
    mae = float(np.mean(np.abs(price-va.future)))
    baseline = float(np.mean(np.abs(va.current-va.future)))
    run.save('training_summary.json', {'epochs_completed':len(history.history['loss']), 'best_epoch':int(np.argmin(history.history['val_loss']))+1, 'parameters':model.count_params(), 'validation_price_mae':mae, 'validation_persistence_mae':baseline, 'test_evaluated':False})
    run.logger.info('Validation price MAE %.6f | persistence %.6f', mae, baseline)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for ax, metric in zip(axes, ('loss','mae')):
        ax.plot(history.history[metric],label='train'); ax.plot(history.history['val_'+metric],label='validation'); ax.set_title(metric+' (scaled target)'); ax.set_xlabel('Epoch (zero-based)'); ax.legend()
    fig.tight_layout(); fig.savefig(run.path/'learning_curves.png',dpi=150); plt.close(fig)
