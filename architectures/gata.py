"""Generalized SATA adaptation with attention/structure mixing."""
import tensorflow as tf
from tensorflow import keras
from architectures.sata import SATA


@keras.utils.register_keras_serializable(package="BTC")
class GATA(SATA):
    def __init__(self, alpha=1.0, mixing=0.5, tau=2.0, temporal=False, **kwargs):
        super().__init__(alpha=alpha, **kwargs)
        self.mixing = float(mixing)
        self.tau = float(tau)
        self.temporal = bool(temporal)

    def relationship(self, tokens, attention):
        a = super().relationship(tokens, attention)
        if self.temporal:
            i = tf.cast(tf.range(tf.shape(tokens)[1]), tf.float32)
            s = tf.exp(-tf.abs(i[:, None] - i[None, :]) / self.tau)
            s = s / tf.reduce_sum(s, axis=-1, keepdims=True)
        else:
            unit = tf.math.l2_normalize(tokens, axis=-1, epsilon=1e-6)
            s = tf.nn.softmax(tf.matmul(unit, unit, transpose_b=True), axis=-1)
        return self.mixing * a + (1.0 - self.mixing) * s

    def get_config(self):
        return {**super().get_config(), "mixing": self.mixing,
                "tau": self.tau, "temporal": self.temporal}
