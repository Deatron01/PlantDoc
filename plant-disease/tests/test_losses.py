"""The hand-written loss/activation must match reference implementations."""
import numpy as np
import tensorflow as tf
import keras

from src.losses import FocalLoss, Mish


def _data(n=64, k=38, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, k)).astype("float32") * 3
    return rng.integers(0, k, size=n), logits, tf.nn.softmax(logits).numpy()


def test_gamma_zero_equals_cross_entropy():
    y, logits, probs = _data()
    ref = keras.losses.SparseCategoricalCrossentropy()(y, probs).numpy()
    assert np.isclose(FocalLoss(gamma=0.0)(y, probs).numpy(), ref, atol=1e-5)
    assert np.isclose(FocalLoss(gamma=0.0, from_logits=True)(y, logits).numpy(), ref, atol=1e-5)


def test_label_smoothing_matches_keras():
    y, _, probs = _data()
    onehot = tf.one_hot(y, probs.shape[1])
    ref = keras.losses.CategoricalCrossentropy(label_smoothing=0.1)(onehot, probs).numpy()
    assert np.isclose(FocalLoss(gamma=0.0, label_smoothing=0.1)(y, probs).numpy(), ref, atol=1e-5)


def test_focal_matches_numpy_formula_and_downweights_easy_examples():
    y, _, probs = _data()
    pt = probs[np.arange(len(y)), y]
    ref = np.mean(-((1 - pt) ** 2.0) * np.log(pt))
    assert np.isclose(FocalLoss(gamma=2.0)(y, probs).numpy(), ref, atol=1e-5)
    easy, hard = np.array([[0.95, 0.05]], "float32"), np.array([[0.3, 0.7]], "float32")
    ratio_ce = FocalLoss(gamma=0.0)([0], easy).numpy() / FocalLoss(gamma=0.0)([0], hard).numpy()
    ratio_fl = FocalLoss(gamma=2.0)([0], easy).numpy() / FocalLoss(gamma=2.0)([0], hard).numpy()
    assert ratio_fl < ratio_ce / 50  # easy example contributes far less under focal loss


def test_class_weights_and_serialisation():
    y, _, probs = _data(k=4)
    w = [1.0, 2.0, 0.5, 3.0]
    pt = probs[np.arange(len(y)), y]
    ref = np.mean(-np.array(w)[y] * np.log(pt))
    loss = FocalLoss(gamma=0.0, class_weights=w)
    assert np.isclose(loss(y, probs).numpy(), ref, atol=1e-5)
    clone = FocalLoss.from_config(loss.get_config())
    assert np.isclose(clone(y, probs).numpy(), ref, atol=1e-5)


def test_mish_matches_formula_and_has_gradient():
    x = tf.constant(np.linspace(-6, 6, 101), tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        out = Mish()(x)
    ref = x.numpy() * np.tanh(np.log1p(np.exp(x.numpy())))
    assert np.allclose(out.numpy(), ref, atol=1e-5)
    assert np.isclose(Mish()(tf.constant([0.0])).numpy()[0], 0.0)
    assert np.all(np.isfinite(tape.gradient(out, x).numpy()))
