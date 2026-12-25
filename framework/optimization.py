"""Offline learning-rate schedules and serializable callback state."""
import math
from tensorflow import keras


def epoch_lr(cfg, epoch, current, schedule_epochs=None):
    w = cfg.warmup_epochs
    if epoch < w:
        return cfg.learning_rate * (epoch + 1) / w
    if cfg.lr_scheduler == 'cosine':
        progress = min(1., max(0., (epoch-w)/max(1,(schedule_epochs or cfg.epochs)-w-1)))
        return cfg.min_lr + (cfg.learning_rate-cfg.min_lr)*(1+math.cos(math.pi*progress))/2
    if epoch == w and (w or cfg.lr_scheduler != 'reinforcement'):
        return cfg.learning_rate
    return current


def callback_state(callback):
    return {k: (None if getattr(callback,k,None) is None or not math.isfinite(float(getattr(callback,k))) else float(getattr(callback,k))) for k in ('best','wait','cooldown_counter','best_epoch') if hasattr(callback,k)}


def restore_callback(callback, state):
    for k,v in state.items():
        if v is not None:
            setattr(callback,k,int(v) if k != 'best' else float(v))


def training_callbacks(cfg, offset=0, schedule_epochs=None, state=None, legacy=False):
    class LRLog(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.used = float(self.model.optimizer.learning_rate.numpy())
        def on_epoch_end(self, epoch, logs=None):
            if logs is not None:
                logs['learning_rate'] = self.used
    class Plateau(keras.callbacks.ReduceLROnPlateau):
        def on_train_begin(self, logs=None):
            super().on_train_begin(logs)
            restore_callback(self, state or {})
        def on_epoch_end(self, epoch, logs=None):
            if offset + epoch >= cfg.warmup_epochs:
                super().on_epoch_end(epoch, logs)
    class Reinforcement(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            from framework.rl_lr_scheduler import ReinforcementLR
            self.controller=ReinforcementLR(cfg.learning_rate,cfg.min_lr,cfg.learning_rate*cfg.rl_lr_max_ratio,cfg.rl_lr_factors,cfg.seed,cfg.rl_lr_alpha,cfg.rl_lr_epsilon,(state or {}).get('reinforcement'))
        def on_epoch_end(self, epoch, logs=None):
            if offset+epoch < cfg.warmup_epochs or cfg.lr_monitor not in (logs or {}): return
            lr=float(self.model.optimizer.learning_rate.numpy())
            self.model.optimizer.learning_rate.assign(self.controller.step(float(logs[cfg.lr_monitor]),lr))
    callbacks = []
    if cfg.warmup_epochs or cfg.lr_scheduler == 'cosine':
        def schedule(e, lr):
            # Legacy checkpoint has no reliable scheduler state: hold saved LR.
            return lr if legacy else epoch_lr(cfg,offset+e,lr,schedule_epochs)
        callbacks.append(keras.callbacks.LearningRateScheduler(schedule))
    if cfg.lr_scheduler == 'plateau':
        callbacks.append(Plateau(monitor=cfg.lr_monitor,mode='min',factor=cfg.lr_factor,patience=cfg.lr_patience,min_lr=cfg.min_lr,verbose=1))
    callbacks.append(LRLog())
    if cfg.lr_scheduler == "reinforcement":
        callbacks.append(Reinforcement())
    return callbacks
