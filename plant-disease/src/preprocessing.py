"""Data processing: image quality scan, perceptual hashing, augmentation and hand-crafted features."""
from __future__ import annotations

import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HASH_COLS = [f"h{i}" for i in range(8)]  # pHash of the 8 dihedral variants (rot90 x flip)


# --------------------------------------------------------------------------------------------
# Quality scan (runs in worker processes; no TensorFlow here)
# --------------------------------------------------------------------------------------------
def _phash_bits(gray32: np.ndarray) -> np.uint64:
    """Classic 64-bit pHash: 32x32 grey -> DCT -> top-left 8x8 -> threshold at the median."""
    from scipy.fft import dctn

    low = dctn(gray32, norm="ortho")[:8, :8]
    bits = (low > np.median(low)).flatten()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def dihedral_variants(arr: np.ndarray) -> list[np.ndarray]:
    """The 8 rotations/flips of a square array - the offline augmentations are mostly these."""
    out = []
    for k in range(4):
        r = np.rot90(arr, k)
        out.extend([r, np.fliplr(r)])
    return out


def scan_one(path: str) -> dict:
    """Decode fully (catches truncated files) and compute per-image statistics + hashes."""
    from PIL import Image

    rec = {"ok": False, "error": "", "width": 0, "height": 0, "mode": "", "md5": "", "bytes": 0}
    try:
        raw = Path(path).read_bytes()
        rec["bytes"] = len(raw)
        rec["md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            rec["mode"], (rec["width"], rec["height"]) = im.mode, im.size
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            gray = np.asarray(rgb.convert("L"), dtype=np.float32)
            g32 = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        rec["mean_r"], rec["mean_g"], rec["mean_b"] = (float(v) for v in arr.mean(axis=(0, 1)))
        rec["std_r"], rec["std_g"], rec["std_b"] = (float(v) for v in arr.std(axis=(0, 1)))
        rec["brightness"] = float(gray.mean())
        rec["contrast"] = float(gray.std())
        # Variance of a 4-neighbour Laplacian: a standard blur score (low = blurry).
        lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
        rec["sharpness"] = float(lap.var())
        for col, variant in zip(HASH_COLS, dihedral_variants(g32)):
            rec[col] = int(_phash_bits(np.ascontiguousarray(variant)))
        rec["ok"] = True
    except Exception as exc:  # noqa: BLE001 - any decode problem marks the file as corrupted
        rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return rec


def scan_images(paths: list[str], workers: int = 8, chunksize: int = 256) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(scan_one, paths, chunksize=chunksize))
    df = pd.DataFrame(recs)
    for col in HASH_COLS:
        if col in df:
            df[col] = df[col].fillna(0).astype("uint64")
    return df


def flag_bad_images(stats: pd.DataFrame) -> pd.DataFrame:
    """Rule-based 'bad image' flags; thresholds are deliberately conservative and reported in EDA."""
    out = pd.DataFrame(index=stats.index)
    out["corrupted"] = ~stats["ok"]
    out["too_dark"] = stats["brightness"] < 30
    out["too_bright"] = stats["brightness"] > 225
    out["low_contrast"] = stats["contrast"] < 10
    out["blurry"] = stats["sharpness"] < 15
    out["odd_size"] = (stats["width"] != stats["width"].mode().iloc[0]) | (stats["height"] != stats["height"].mode().iloc[0])
    out["non_rgb"] = stats["mode"] != "RGB"
    return out


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two uint64 hash vectors via a +-1 matrix product."""
    def bits(h):
        u8 = h.astype(">u8").view(np.uint8).reshape(-1, 8)
        return np.unpackbits(u8, axis=1).astype(np.float32) * 2 - 1

    return ((64 - bits(a) @ bits(b).T) / 2).astype(np.int16)


def near_duplicate_pairs(stats: pd.DataFrame, labels: np.ndarray, threshold: int) -> pd.DataFrame:
    """All within-class image pairs whose dihedral-invariant pHash distance <= threshold.

    Returns positions (i < j) into ``stats`` plus the distance. Rotations by arbitrary angles
    (the ``new30deg...`` augmentations) are NOT dihedral and are therefore missed by design;
    the file-name grouping covers those.
    """
    rows = []
    hashes = stats[HASH_COLS].to_numpy(dtype=np.uint64)
    for y in np.unique(labels):
        pos = np.flatnonzero((labels == y) & stats["ok"].to_numpy())
        if len(pos) < 2:
            continue
        base = hashes[pos, 0]
        best = np.full((len(pos), len(pos)), 64, dtype=np.int16)
        for k in range(8):
            best = np.minimum(best, hamming_matrix(hashes[pos, k], base))
        ii, jj = np.nonzero(np.triu(best <= threshold, k=1))
        rows.append(pd.DataFrame({"i": pos[ii], "j": pos[jj], "dist": best[ii, jj]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["i", "j", "dist"])


# --------------------------------------------------------------------------------------------
# Augmentation (TensorFlow, per image, float32 RGB in [0, 255])
# --------------------------------------------------------------------------------------------
def leaf_mask(img):
    """Heuristic leaf segmentation for PlantVillage-style photos (uniform grey/blue backdrop).

    Leaf pixels are 'plant coloured' (hue from red-brown through yellow to green) and reasonably
    saturated; a morphological closing fills dark lesions. Returns a soft mask (H, W, 1) in [0, 1].
    """
    import tensorflow as tf

    hsv = tf.image.rgb_to_hsv(img / 255.0)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green_yellow = (h >= 0.10) & (h < 0.47) & (s > 0.18)
    red_brown = ((h < 0.10) | (h > 0.95)) & (s > 0.32)   # stricter: many backdrops are pinkish-grey
    m = tf.cast((green_yellow | red_brown) & (v > 0.12), tf.float32)[tf.newaxis, ..., tf.newaxis]
    k = max(3, int(img.shape[0]) // 12) | 1
    m = tf.nn.max_pool2d(m, k, 1, "SAME")            # dilate
    m = -tf.nn.max_pool2d(-m, k, 1, "SAME")          # erode  (closing: fill lesions/holes)
    m = -tf.nn.max_pool2d(-m, 3, 1, "SAME")          # small opening against speckle
    m = tf.nn.max_pool2d(m, 3, 1, "SAME")
    m = tf.nn.avg_pool2d(m, 5, 1, "SAME")            # feather the edge
    return m[0]


def procedural_background(size: int, seed=None):
    """Random smooth 'natural-ish' backdrop: blurred colour blobs + fine noise (soil/grass/sky tones)."""
    import tensorflow as tf

    palette = tf.constant([[92, 64, 40], [60, 100, 45], [140, 150, 150], [150, 180, 215], [200, 190, 170],
                           [40, 60, 30], [120, 95, 70], [225, 225, 220], [25, 25, 25]], tf.float32)
    base = tf.gather(palette, tf.random.uniform([], 0, tf.shape(palette)[0], tf.int32, seed=seed))
    grid = tf.random.uniform([], 3, 9, tf.int32, seed=seed)
    # mostly luminance variation (light/shadow patches) with only a little chroma
    blobs = tf.random.normal([grid, grid, 1], 0.0, 30.0, seed=seed) + tf.random.normal([grid, grid, 3], 0.0, 9.0, seed=seed)
    blobs = tf.image.resize(blobs, (size, size), method="bicubic")
    noise = tf.random.normal([size, size, 1], 0.0, 9.0, seed=seed)
    return tf.clip_by_value(base + blobs + noise, 0.0, 255.0)


def gaussian_blur(img, sigma):
    import tensorflow as tf

    radius = 3
    x = tf.range(-radius, radius + 1, dtype=tf.float32)
    kern = tf.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kern = kern / tf.reduce_sum(kern)
    k2d = (kern[:, None] * kern[None, :])[:, :, None, None]
    k2d = tf.tile(k2d, [1, 1, 3, 1])
    return tf.nn.depthwise_conv2d(img[tf.newaxis], k2d, [1, 1, 1, 1], "SAME")[0]


def _random_resized_crop(img, min_scale: float, size: int):
    import tensorflow as tf

    scale = tf.random.uniform([], min_scale, 1.0)
    crop = tf.cast(tf.round(scale * size), tf.int32)
    img = tf.image.random_crop(img, tf.stack([crop, crop, 3]))
    return tf.image.resize(img, (size, size), method="bilinear")


def augment_standard(img, label):
    """Geometry + mild photometric jitter. Label-preserving for leaf diseases."""
    import tensorflow as tf

    size = img.shape[0]
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, tf.random.uniform([], 0, 4, tf.int32))
    img = _random_resized_crop(img, 0.8, size)
    img = tf.image.random_brightness(img, 0.10 * 255)
    img = tf.image.random_contrast(img, 0.9, 1.1)
    return tf.clip_by_value(img, 0.0, 255.0), label


def augment_robust(img, label):
    """'Field-style' augmentation aimed at the lab->real domain gap:
    background replacement, off-centre crops, strong colour jitter and random blur."""
    import tensorflow as tf

    size = img.shape[0]
    # 1) replace the uniform lab background in half of the images
    def _swap():
        m = leaf_mask(img)
        area = tf.reduce_mean(m)
        # The colour heuristic fails on some photos (e.g. reddish leaves); skip implausible masks.
        m = tf.cond((area > 0.15) & (area < 0.90), lambda: m, lambda: tf.ones_like(m))
        return m * img + (1.0 - m) * procedural_background(size)

    img = tf.cond(tf.random.uniform([]) < 0.5, _swap, lambda: img)
    # 2) geometry: flips, rot90, aggressive scale/translation
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, tf.random.uniform([], 0, 4, tf.int32))
    img = _random_resized_crop(img, 0.55, size)
    # 3) photometric: illumination and white-balance changes of phone cameras
    img = tf.image.random_brightness(img, 0.25 * 255)
    img = tf.image.random_contrast(img, 0.7, 1.3)
    img = tf.clip_by_value(img, 0.0, 255.0)
    img = tf.image.random_saturation(img, 0.7, 1.3)
    img = tf.image.random_hue(img, 0.03)
    # 4) defocus / motion blur stand-in
    img = tf.cond(tf.random.uniform([]) < 0.3,
                  lambda: gaussian_blur(img, tf.random.uniform([], 0.6, 1.6)), lambda: img)
    img.set_shape((size, size, 3))
    return tf.clip_by_value(img, 0.0, 255.0), label


AUGMENTERS = {"none": None, "standard": augment_standard, "robust": augment_robust}


# --------------------------------------------------------------------------------------------
# Hand-crafted features for the classical baseline (sklearn transformers)
# --------------------------------------------------------------------------------------------
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class HOGFeatures(BaseEstimator, TransformerMixin):
    """Histogram of oriented gradients on the grey image: captures lesion/vein texture and shape."""

    def __init__(self, orientations: int = 9, pixels_per_cell: int = 8, cells_per_block: int = 2):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        from skimage.feature import hog

        gray = (np.asarray(X, dtype=np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)) / 255.0
        return np.stack([
            hog(g, orientations=self.orientations, pixels_per_cell=(self.pixels_per_cell,) * 2,
                cells_per_block=(self.cells_per_block,) * 2, block_norm="L2-Hys", feature_vector=True)
            for g in gray
        ]).astype(np.float32)


class ColorHistogram(BaseEstimator, TransformerMixin):
    """Per-channel HSV histograms + channel means/stds: captures chlorosis, browning, mildew."""

    def __init__(self, bins: int = 16):
        self.bins = bins

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        from skimage.color import rgb2hsv

        feats = []
        for img in np.asarray(X):
            hsv = rgb2hsv(img)
            hist = [np.histogram(hsv[..., c], bins=self.bins, range=(0, 1))[0] / hsv[..., c].size for c in range(3)]
            rgb = img.reshape(-1, 3).astype(np.float32) / 255.0
            feats.append(np.concatenate(hist + [rgb.mean(0), rgb.std(0)]))
        return np.asarray(feats, dtype=np.float32)


class BlockScaler(BaseEstimator, TransformerMixin):
    """Rescale a whole feature block to a fixed TOTAL variance (learned on the training data).

    An RBF kernel works on Euclidean distances, so a block with a larger summed variance dominates
    it. After StandardScaler -> PCA the 200 HOG components carry ~25x the variance of the 54 colour
    features and swamp them; giving every block a set share restores the balance.
    """

    def __init__(self, total_variance: float = 1.0):
        self.total_variance = total_variance

    def fit(self, X, y=None):  # noqa: N803
        self.scale_ = float(np.sqrt(self.total_variance / max(np.asarray(X).var(axis=0).sum(), 1e-12)))
        return self

    def transform(self, X):  # noqa: N803
        return np.asarray(X) * self.scale_
