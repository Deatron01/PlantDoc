"""Hand-written loss and activation (course requirement: custom loss / custom activation).

* ``FocalLoss``  - multi-class focal loss with optional label smoothing and class weights.
                   gamma = 0 reduces it exactly to (label-smoothed) cross-entropy.
* ``Mish``       - x * tanh(softplus(x)), a smooth non-monotonic activation.

Both are verified against reference implementations in tests/test_losses.py.
"""
from __future__ import annotations

import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="plantdoc")
class FocalLoss(keras.losses.Loss):
    r"""FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t), averaged over the batch.

    With label smoothing the target becomes q = (1 - eps) * onehot + eps / K and the loss is
    sum_k q_k * (1 - p_k)^gamma * (-log p_k), i.e. every class term gets its own modulating factor.

    Args:
        gamma: focusing parameter; 0 -> plain cross-entropy, larger -> easy examples down-weighted.
        label_smoothing: eps in [0, 1).
        class_weights: optional per-class alpha (list of length K).
        from_logits: whether y_pred are logits (otherwise probabilities).
    y_true is a vector of integer class ids (sparse labels).
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0, class_weights=None,
                 from_logits: bool = False, name: str = "focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.class_weights = None if class_weights is None else [float(w) for w in class_weights]
        self.from_logits = bool(from_logits)

    def call(self, y_true, y_pred):
        y_pred = tf.convert_to_tensor(y_pred, tf.float32)
        num_classes = tf.shape(y_pred)[-1]
        y_true = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        if self.from_logits:
            log_p = tf.nn.log_softmax(y_pred, axis=-1)
            p = tf.exp(log_p)
        else:
            p = tf.clip_by_value(y_pred, 1e-7, 1.0)
            log_p = tf.math.log(p)
        q = tf.one_hot(y_true, num_classes, dtype=tf.float32)
        if self.label_smoothing > 0:
            q = q * (1.0 - self.label_smoothing) + self.label_smoothing / tf.cast(num_classes, tf.float32)
        per_class = -q * tf.pow(1.0 - p, self.gamma) * log_p
        if self.class_weights is not None:
            per_class = per_class * tf.constant(self.class_weights, tf.float32)[tf.newaxis, :]
        return tf.reduce_sum(per_class, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(gamma=self.gamma, label_smoothing=self.label_smoothing,
                   class_weights=self.class_weights, from_logits=self.from_logits)
        return cfg


@keras.saving.register_keras_serializable(package="plantdoc")
class Mish(keras.layers.Layer):
    """Mish activation written by hand: f(x) = x * tanh(ln(1 + e^x))."""

    def call(self, inputs):
        return inputs * tf.math.tanh(tf.math.softplus(inputs))

    def compute_output_shape(self, input_shape):
        return input_shape


CUSTOM_OBJECTS = {"FocalLoss": FocalLoss, "Mish": Mish}
