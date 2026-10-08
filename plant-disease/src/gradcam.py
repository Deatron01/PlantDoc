"""Grad-CAM (Selvaraju et al., 2017): which image regions drive the prediction?

Works for both model layouts used here:
* transfer models  - nested ``backbone`` -> gap -> dropout -> probs
* custom CNN       - flat graph, last feature map = the layer feeding ``gap``
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def _split_model(model):
    """Return (feature_fn, head_fn): image batch -> last conv map, conv map -> class probabilities."""
    import keras

    from .models import get_backbone

    base = get_backbone(model)
    if base is not None:
        pre = [l for l in model.layers[: model.layers.index(base)] if not isinstance(l, keras.layers.InputLayer)]
        post = model.layers[model.layers.index(base) + 1:]

        def features(x):
            for layer in pre:
                x = layer(x)
            return base(x, training=False)
    else:
        names = [l.name for l in model.layers]
        cut = names.index("gap")  # everything before global pooling is the feature extractor
        feat_model = keras.Model(model.inputs, model.layers[cut - 1].output)
        post = model.layers[cut:]

        def features(x):
            return feat_model(x, training=False)

    def head(fmap):
        x = fmap
        for layer in post:
            x = layer(x, training=False) if isinstance(layer, keras.layers.Dropout) else layer(x)
        return x

    return features, head


def grad_cam(model, images: np.ndarray, class_idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Heat maps in [0, 1] at input resolution for a float32 batch (N, H, W, 3) in [0, 255].

    class_idx: class to explain per image (default: the predicted class). Returns (heatmaps, probs).
    """
    features, head = _split_model(model)
    x = tf.convert_to_tensor(images, tf.float32)
    with tf.GradientTape() as tape:
        fmap = features(x)
        tape.watch(fmap)
        probs = head(fmap)
        idx = tf.argmax(probs, axis=1) if class_idx is None else tf.convert_to_tensor(class_idx, tf.int64)
        score = tf.gather(probs, idx, axis=1, batch_dims=1)
    grads = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)           # channel importance
    cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))               # (N, h, w)
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    cam = tf.image.resize(cam[..., None], images.shape[1:3], method="bicubic")[..., 0]
    return np.clip(cam.numpy(), 0, 1), probs.numpy()


def overlay(image: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heat map (jet) over an RGB uint8 image."""
    import matplotlib

    colour = matplotlib.colormaps["jet"](heat)[..., :3] * 255.0
    return np.clip((1 - alpha) * image.astype(np.float32) + alpha * colour, 0, 255).astype(np.uint8)


def leaf_focus_score(heat: np.ndarray, mask: np.ndarray) -> float:
    """Share of Grad-CAM mass that falls on the (heuristically segmented) leaf: 1.0 = all on the leaf."""
    return float((heat * mask).sum() / (heat.sum() + 1e-8))
