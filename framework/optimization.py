"""Session-local epoch schedules; no architecture changes."""
import math
from tensorflow import keras


def epoch_lr(cfg, epoch, current):
    w = cfg.warmup_epochs
    if epoch < w:
        return cfg.learning_rate * (epoch + 1) / w
    if cfg.lr_scheduler == 'cosine':
        progress = (epoch-w)/max(1,cfg.epochs-w-1)
        return cfg.min_lr + (cfg.learning_rate-cfg.min_lr)*(1+math.cos(math.pi*progress))/2
    if epoch == w:
        return cfg.learning_rate
    return current


def training_callbacks(cfg):
    class LRLog(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.used = float(self.model.optimizer.learning_rate.numpy())
        def on_epoch_end(self, epoch, logs=None):
            if logs is not None:
                logs['learning_rate'] = self.used
    class Plateau(keras.callbacks.ReduceLROnPlateau):
        def on_epoch_end(self, epoch, logs=None):
            if epoch >= cfg.warmup_epochs:
                super().on_epoch_end(epoch, logs)
    callbacks = []
    if cfg.warmup_epochs or cfg.lr_scheduler == 'cosine':
        callbacks.append(keras.callbacks.LearningRateScheduler(lambda e,lr: epoch_lr(cfg,e,lr)))
    if cfg.lr_scheduler == 'plateau':
        callbacks.append(Plateau(monitor=cfg.lr_monitor,mode='min',factor=cfg.lr_factor,patience=cfg.lr_patience,min_lr=cfg.min_lr,verbose=1))
    callbacks.append(LRLog())
    return callbacks
