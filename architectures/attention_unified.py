import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="BTC_UA_Paper")
class UnifiedSelfAttention(layers.Layer):

    def __init__(
        self,
        num_heads=12,
        key_dim=64,
        return_attention_scores=False,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.return_attention_scores = return_attention_scores
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.projection_dim = num_heads * key_dim

        # Single shared input/output projection
        self.shared_projection = layers.Dense(
            self.projection_dim
        )

    def build(self, input_shape):

        if int(input_shape[-1]) != self.projection_dim:
            raise ValueError(
                "Fully Unified Attention requires "
                "input_dim == num_heads * key_dim."
            )

        self.shared_projection.build(input_shape)

        super().build(input_shape)

    def call(self, inputs):

        batch_size = tf.shape(inputs)[0]
        seq_len = tf.shape(inputs)[1]

        # First application of shared projection
        q = self.shared_projection(inputs)

        # Separate attention heads
        q = tf.reshape(
            q,
            [batch_size, seq_len,
             self.num_heads, self.key_dim]
        )

        q = tf.transpose(q, [0, 2, 1, 3])

        # Q = K = V
        k = q
        v = q

        # Scaled dot-product attention
        scores = tf.matmul(q, k, transpose_b=True)

        scores = scores * tf.math.rsqrt(
            tf.cast(self.key_dim, scores.dtype)
        )

        weights = tf.nn.softmax(scores, axis=-1)

        attention = tf.matmul(weights, v)

        # Concatenate attention heads
        attention = tf.transpose(
            attention, [0, 2, 1, 3]
        )

        attention = tf.reshape(
            attention,
            [batch_size, seq_len, self.projection_dim]
        )

        # Second application of EXACT SAME projection
        output = self.shared_projection(attention)

        if self.return_attention_scores:
            return output, weights

        return output

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "return_attention_scores":
                self.return_attention_scores
        })

        return config


@keras.utils.register_keras_serializable(package="BTC_UA_Paper")
class UnifiedCrossAttention(layers.Layer):

    def __init__(self, num_heads=12, key_dim=64, **kwargs):
        super().__init__(**kwargs)

        self.num_heads = num_heads
        self.key_dim = key_dim
        self.projection_dim = num_heads * key_dim

        # Single shared Q/K/V/output projection
        self.shared_projection = layers.Dense(
            self.projection_dim
        )

    def build(self, input_shape):

        x1_shape, x2_shape = input_shape

        if x1_shape[-1] != x2_shape[-1]:
            raise ValueError(
                "X1 and X2 must have identical feature dimensions."
            )

        if int(x1_shape[-1]) != self.projection_dim:
            raise ValueError(
                "Fully Unified Attention requires "
                "input_dim == num_heads * key_dim."
            )

        self.shared_projection.build(x1_shape)

        super().build(input_shape)

    def call(self, inputs):

        x1, x2 = inputs

        batch_size = tf.shape(x1)[0]
        seq_len1 = tf.shape(x1)[1]
        seq_len2 = tf.shape(x2)[1]

        # Shared projection for both inputs
        u1 = self.shared_projection(x1)
        u2 = self.shared_projection(x2)

        # Separate attention heads
        u1 = tf.reshape(
            u1,
            [batch_size, seq_len1,
             self.num_heads, self.key_dim]
        )

        u2 = tf.reshape(
            u2,
            [batch_size, seq_len2,
             self.num_heads, self.key_dim]
        )

        u1 = tf.transpose(u1, [0, 2, 1, 3])
        u2 = tf.transpose(u2, [0, 2, 1, 3])

        # Q = U1, K = V = U2
        q = u1
        k = u2
        v = u2

        # Scaled dot-product cross-attention
        scores = tf.matmul(q, k, transpose_b=True)

        scores = scores * tf.math.rsqrt(
            tf.cast(self.key_dim, scores.dtype)
        )

        weights = tf.nn.softmax(scores, axis=-1)

        attention = tf.matmul(weights, v)

        # Concatenate attention heads
        attention = tf.transpose(
            attention, [0, 2, 1, 3]
        )

        attention = tf.reshape(
            attention,
            [batch_size, seq_len1, self.projection_dim]
        )

        # Reuse EXACT SAME projection for output
        return self.shared_projection(attention)

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim
        })

        return config
    

def build_model(n_features, cfg):
    n = getattr(cfg, 'lookback', 1)
    if n == 1:
        inputs = keras.Input(shape=(n_features,))
        x = layers.Reshape((n_features, 1))(inputs)
    else:
        inputs = keras.Input(shape=(n, n_features))
        x = inputs

    for _ in range(cfg.blocks):
        x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
        x = UnifiedSelfAttention(
            num_heads=cfg.heads, key_dim=cfg.key_dim
        )(x)

    x = layers.Flatten()(x)
    x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
    outputs = layers.Dense(1)(x)
    return keras.Model(inputs=inputs, outputs=outputs)
