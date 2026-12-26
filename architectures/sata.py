"""Shape-preserving SATA adaptation for Unified Attention forecasting.
Reference: Nikzad et al., CVPR 2025, sections 3–4.
Unlike the ViT algorithm, retain source tokens at their original indices
and replace destination tokens with group means before cross-attention.
No FFN token-count reduction is claimed.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="BTC")
class SATA(layers.Layer):
    def __init__(self, alpha=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = float(alpha)

    @staticmethod
    def standardize(x):
        centered = x - tf.reduce_mean(
            x, axis=-1, keepdims=True
        )
        n = tf.cast(tf.shape(x)[-1], x.dtype)
        variance = tf.reduce_sum(
            tf.square(centered), axis=-1, keepdims=True
        ) / tf.maximum(n - 1.0, 1.0)

        return centered / (tf.sqrt(variance) + 1e-6)

    @staticmethod
    def absolute_median(x):
        # Match PyTorch's lower median for even token counts.
        ordered = tf.sort(x, axis=-1)
        index = (tf.shape(x)[-1] - 1) // 2
        median = tf.gather(ordered, index, axis=-1)
        return tf.abs(median[..., None])

    def relationship(self, tokens, attention):
        return tf.reduce_mean(tf.cast(attention, tf.float32), axis=1)

    def call(self, inputs):
        tokens, attention = inputs
        x = tf.cast(tokens, tf.float32)
        w = self.relationship(x, attention)
        z = self.standardize(tf.reduce_mean(x, axis=-1))
        # Paper Eq. 3: diag(z z^T W), without constructing z z^T.
        scores = self.standardize(z * tf.linalg.matvec(w, z, transpose_a=True))
        mean = tf.reduce_mean(scores, axis=-1, keepdims=True)
        spread = self.absolute_median(scores)
        extreme = tf.logical_or(scores < self.alpha * (mean - spread),
                                scores > self.alpha * (mean + spread))
        # Alternate selected tokens into bipartite sets in original order.
        rank = tf.cumsum(tf.cast(extreme, tf.int32), axis=1)
        source = extreme & (rank % 2 == 1)
        destination = extreme & (rank % 2 == 0)
        unit = tf.math.l2_normalize(x, axis=-1, epsilon=1e-6)
        similarity = tf.matmul(unit, unit, transpose_b=True)
        similarity = tf.where(destination[:, None, :], similarity, -2.0)
        best = tf.argmax(similarity, axis=-1, output_type=tf.int32)
        active = source & tf.reduce_any(destination, axis=1, keepdims=True)
        assignment = tf.one_hot(best, tf.shape(x)[1], dtype=x.dtype)
        assignment *= tf.cast(active[:, :, None], x.dtype)
        sums = tf.matmul(assignment, x, transpose_a=True)
        counts = tf.reduce_sum(assignment, axis=1)[:, :, None]
        merged = (x + sums) / (1.0 + counts)
        return tf.cast(merged, tokens.dtype)

    def get_config(self):
        return {**super().get_config(), "alpha": self.alpha}
