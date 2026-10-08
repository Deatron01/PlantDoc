"""Model zoo: classical baseline (sklearn Pipeline), custom CNN, transfer learning, autoencoder.

All neural models take float32 RGB images in [0, 255]; the normalisation layer is part of the
model, so the Keras, TFLite and ONNX versions share exactly the same input contract.
"""
from __future__ import annotations

import keras
from keras import layers

from .losses import Mish


# --------------------------------------------------------------------------------------------
# a) Classical baseline
# --------------------------------------------------------------------------------------------
def build_baseline(pca_components: int = 200, C: float = 10.0, seed: int = 42, features: str = "both",
                   probability: bool = True, hog_block_weight: float | None = 0.5):
    """Classical pipeline as one sklearn object:

        FeatureUnion( HOG -> StandardScaler -> PCA -> BlockScaler ,
                      HSV colour histogram -> StandardScaler -> BlockScaler ) -> RBF-SVM

    Each feature block is rescaled to a fixed total variance (colour = 1, HOG = `hog_block_weight`,
    a hyper-parameter chosen on the validation set). Without this balancing (hog_block_weight=None)
    the HOG block dominates the RBF distance and the combination is WORSE than colour alone - see
    the feature ablation written by `src.train` (feature_ablation.csv).
    """
    from sklearn.decomposition import PCA
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from .preprocessing import BlockScaler, ColorHistogram, HOGFeatures

    balance = hog_block_weight is not None
    parts = []
    if features in ("both", "hog"):
        steps = [("extract", HOGFeatures()), ("scale", StandardScaler()), ("pca", PCA(n_components=pca_components, random_state=seed))]
        parts.append(("hog", Pipeline(steps + ([("block", BlockScaler(hog_block_weight))] if balance else []))))
    if features in ("both", "color"):
        steps = [("extract", ColorHistogram()), ("scale", StandardScaler())]
        parts.append(("color", Pipeline(steps + ([("block", BlockScaler(1.0))] if balance else []))))
    svm = SVC(C=C, kernel="rbf", gamma="scale", random_state=seed)
    if probability:  # Platt scaling on 3 internal folds -> calibrated probabilities for top-k metrics
        from sklearn.calibration import CalibratedClassifierCV

        svm = CalibratedClassifierCV(svm, method="sigmoid", cv=3, ensemble=False)
    return Pipeline([("features", FeatureUnion(parts)), ("svm", svm)])


def baseline_support_vectors(pipe):
    """The fitted SVC inside the (optionally calibrated) baseline pipeline."""
    clf = pipe.named_steps["svm"]
    return clf.calibrated_classifiers_[0].estimator if hasattr(clf, "calibrated_classifiers_") else clf


# --------------------------------------------------------------------------------------------
# b) Custom CNN trained from scratch (hand-written Mish activation)
# --------------------------------------------------------------------------------------------
def _conv_block(x, filters: int, name: str, separable: bool = True):
    conv = layers.SeparableConv2D if separable else layers.Conv2D
    for i in (1, 2):
        x = conv(filters, 3, padding="same", use_bias=False, name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = Mish(name=f"{name}_mish{i}")(x)
    return x


def build_custom_cnn(img_size: int, num_classes: int, width: int = 32, dropout: float = 0.3) -> keras.Model:
    """Small CNN designed for CPU training: learned 4x down-sampling stem, then three double-conv
    stages of depthwise-separable convolutions (2w, 4w, 8w) with BatchNorm and hand-written Mish.

    128x128 input -> stem 32x32 -> stage1 32x32 -> stage2 16x16 -> stage3 8x8 -> GAP -> softmax.
    """
    inp = keras.Input((img_size, img_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(inp)
    for i in (1, 2):  # two stride-2 convolutions instead of pooling: cheap and learned
        x = layers.Conv2D(width, 3, strides=2, padding="same", use_bias=False, name=f"stem_conv{i}")(x)
        x = layers.BatchNormalization(name=f"stem_bn{i}")(x)
        x = Mish(name=f"stem_mish{i}")(x)
    x = _conv_block(x, width * 2, "stage1")
    x = layers.MaxPooling2D(name="pool1")(x)
    x = _conv_block(x, width * 4, "stage2")
    x = layers.MaxPooling2D(name="pool2")(x)
    x = _conv_block(x, width * 8, "stage3")          # last feature map: "stage3_mish2" (Grad-CAM target)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="custom_cnn")


# --------------------------------------------------------------------------------------------
# c) Transfer learning
# --------------------------------------------------------------------------------------------
def build_transfer(arch: str, img_size: int, num_classes: int, dropout: float = 0.2,
                   weights: str | None = "imagenet") -> keras.Model:
    """ImageNet backbone (frozen at first) + GAP + Dropout + softmax head."""
    inp = keras.Input((img_size, img_size, 3), name="image")
    if arch == "mobilenetv2":
        base = keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False,
                                              weights=weights, alpha=1.0)
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_m1_1")(inp)
    elif arch == "mobilenetv3s":
        base = keras.applications.MobileNetV3Small(input_shape=(img_size, img_size, 3), include_top=False,
                                                   weights=weights, include_preprocessing=True)
        x = inp  # the V3 backbone rescales [0,255] itself
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    base._name = "backbone"  # noqa: SLF001 - stable name for Grad-CAM / fine-tuning lookups
    base.trainable = False
    x = base(x, training=False)  # BatchNorm stays in inference mode, also while fine-tuning
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name=f"{arch}_transfer")


def get_backbone(model: keras.Model):
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    return None


def unfreeze_top(model: keras.Model, from_frac: float) -> int:
    """Unfreeze backbone layers above `from_frac` of its depth; BatchNorm layers stay frozen."""
    base = get_backbone(model)
    base.trainable = True
    cut = int(len(base.layers) * from_frac)
    n_trainable = 0
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cut and not isinstance(layer, layers.BatchNormalization)
        n_trainable += int(layer.trainable and bool(layer.weights))
    return n_trainable


# --------------------------------------------------------------------------------------------
# d) Optional: convolutional autoencoder (unsupervised embedding / anomaly score)
# --------------------------------------------------------------------------------------------
def build_autoencoder(img_size: int = 64, latent_dim: int = 64) -> tuple[keras.Model, keras.Model]:
    inp = keras.Input((img_size, img_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(inp)
    for f in (32, 64, 128):
        x = layers.Conv2D(f, 3, strides=2, padding="same", activation="relu")(x)
    shape = x.shape[1:]
    x = layers.Flatten()(x)
    z = layers.Dense(latent_dim, name="latent")(x)
    x = layers.Dense(int(shape[0] * shape[1] * shape[2]), activation="relu")(z)
    x = layers.Reshape(shape)(x)
    for f in (128, 64, 32):
        x = layers.Conv2DTranspose(f, 3, strides=2, padding="same", activation="relu")(x)
    out = layers.Conv2D(3, 3, padding="same", activation="sigmoid", name="reconstruction")(x)  # in [0, 1]
    return keras.Model(inp, out, name="conv_autoencoder"), keras.Model(inp, z, name="encoder")
