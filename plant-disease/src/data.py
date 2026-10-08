"""Data collection layer: file index, source-image grouping, splits and tf.data input pipelines.

Two evaluation protocols are produced from the same Kaggle files:

* ``original`` - Kaggle ``train`` for training, Kaggle ``valid`` for testing (how the dataset is
  normally used). Offline-augmented copies of one photo sit on both sides -> leakage.
* ``safe``     - train/val/test split by *source image group*, so every augmented copy (and every
  exact / perceptual duplicate) of a photo stays on one side.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ROOT, load_json, save_json

# Offline augmentation suffixes found in the Kaggle file names (verified in notebook 01).
AUG_SUFFIX_RE = re.compile(r"_(new\d+degFlip(?:LR|TB)|\d+deg|flip(?:LR|TB))$")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# The 33-image Kaggle "test" folder has no class folders; labels are encoded in the file name.
KAGGLE_TEST_PREFIX = {
    "AppleCedarRust": "Apple___Cedar_apple_rust",
    "AppleScab": "Apple___Apple_scab",
    "CornCommonRust": "Corn_(maize)___Common_rust_",
    "PotatoEarlyBlight": "Potato___Early_blight",
    "PotatoHealthy": "Potato___healthy",
    "TomatoEarlyBlight": "Tomato___Early_blight",
    "TomatoHealthy": "Tomato___healthy",
    "TomatoYellowCurlVirus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}


def parse_filename(fname: str) -> tuple[str, str]:
    """Return (source_stem, augmentation) e.g. ('0114...___RS_Erly.B 7437', '180deg')."""
    stem = Path(fname).stem
    m = AUG_SUFFIX_RE.search(stem)
    if m:
        return stem[: m.start()], m.group(1)
    return stem, "original"


def split_label(label: str) -> tuple[str, str, bool]:
    plant, _, cond = label.partition("___")
    plant = plant.replace("_", " ").replace(",", "").strip()
    cond = cond.replace("_", " ").strip()
    return plant, cond, cond.lower() == "healthy"


def build_index(raw_root: str | Path) -> pd.DataFrame:
    """Walk train/ and valid/ (and test_flat/) and build one row per image file."""
    raw_root = Path(raw_root)
    rows = []
    classes = sorted(d.name for d in (raw_root / "train").iterdir() if d.is_dir())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    for split in ("train", "valid"):
        for c in classes:
            for f in sorted((raw_root / split / c).iterdir()):
                if f.suffix.lower() not in IMG_EXTS:
                    continue
                stem, aug = parse_filename(f.name)
                plant, cond, healthy = split_label(c)
                rows.append({
                    "path": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),
                    "kaggle_split": split, "label": c, "y": cls_to_idx[c], "plant": plant,
                    "condition": cond, "is_healthy": healthy, "aug": aug, "source_id": f"{c}/{stem}",
                })
    test_dir = raw_root / "test_flat"
    if test_dir.exists():
        for f in sorted(test_dir.iterdir()):
            if f.suffix.lower() not in IMG_EXTS:
                continue
            prefix = re.sub(r"\d+$", "", f.stem)
            c = KAGGLE_TEST_PREFIX.get(prefix)
            if c is None:
                continue
            plant, cond, healthy = split_label(c)
            rows.append({
                "path": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),
                "kaggle_split": "test", "label": c, "y": cls_to_idx[c], "plant": plant, "condition": cond,
                "is_healthy": healthy, "aug": "original", "source_id": f"kaggle_test/{f.stem}",
            })
    return pd.DataFrame(rows)


def class_names(cfg: dict) -> list[str]:
    """Single source of truth for class order: models/labels.json (created from the train folder)."""
    path = Path(cfg["paths"]["models"]) / "labels.json"
    if path.exists():
        return load_json(path)["class_names"]
    classes = sorted(d.name for d in (Path(cfg["paths"]["raw_root"]) / "train").iterdir() if d.is_dir())
    save_json({"class_names": classes, "num_classes": len(classes)}, path)
    return classes


def abs_paths(df: pd.DataFrame) -> list[str]:
    return [p if Path(p).is_absolute() else str(ROOT / p) for p in df["path"]]


# --------------------------------------------------------------------------------------------
# Grouping: filename-derived source id, merged with exact (md5) and perceptual duplicates
# --------------------------------------------------------------------------------------------
class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def assign_groups(index: pd.DataFrame, extra_pairs: np.ndarray | None = None) -> pd.DataFrame:
    """Add ``group_id``: connected components of (same source_id) U (same md5) U (extra index pairs).

    ``extra_pairs`` is an (n, 2) array of row positions, e.g. perceptual near-duplicate pairs.
    """
    index = index.reset_index(drop=True).copy()
    uf = _UnionFind(len(index))
    for col in ("source_id", "md5"):
        if col not in index.columns:
            continue
        for _, pos in index.groupby(col, sort=False).indices.items():
            for other in pos[1:]:
                uf.union(int(pos[0]), int(other))
    if extra_pairs is not None:
        for a, b in extra_pairs:
            uf.union(int(a), int(b))
    index["group_id"] = [uf.find(i) for i in range(len(index))]
    return index


def group_split(index: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> pd.Series:
    """Leakage-safe split: whole groups go to train/val/test, stratified per class.

    A group whose images carry more than one label (possible only via duplicate merging) is
    assigned through its majority class, so it still lands on exactly one side.
    """
    rng = np.random.default_rng(seed)
    grp = index.groupby("group_id").agg(n=("y", "size"), y=("y", lambda s: s.mode().iloc[0]))
    part = pd.Series("train", index=grp.index)
    for _, g in grp.groupby("y"):
        order = g.index.to_numpy().copy()
        rng.shuffle(order)
        sizes = g.loc[order, "n"].to_numpy()
        cum = np.cumsum(sizes) / sizes.sum()
        part.loc[order[cum <= test_frac]] = "test"
        part.loc[order[(cum > test_frac) & (cum <= test_frac + val_frac)]] = "val"
    return index["group_id"].map(part)


def _subsample(df: pd.DataFrame, per_class: int | None, seed: int) -> pd.DataFrame:
    if per_class is None:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    parts = [g.sample(n=min(per_class, len(g)), random_state=seed) for _, g in df.groupby("y")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_splits(cfg: dict, index: pd.DataFrame, protocol: str) -> dict[str, pd.DataFrame]:
    """Materialise (and save) train/val/test tables for a protocol under the active profile."""
    p, seed = cfg["p"], cfg["seed"]
    df = index[index["kaggle_split"].isin(["train", "valid"]) & index.get("ok", True)].copy()
    if protocol == "safe":
        df["part"] = group_split(df, cfg["data"]["group_val_frac"], cfg["data"]["group_test_frac"], seed)
        train = _subsample(df[df.part == "train"], p["train_per_class"], seed)
        val = _subsample(df[df.part == "val"], p["val_per_class"], seed)
        test = _subsample(df[df.part == "test"], p["test_per_class"], seed)
    elif protocol == "original":
        ktrain = df[df.kaggle_split == "train"]
        # Naive random hold-out from Kaggle train for early stopping (what most notebooks do).
        val_all = ktrain.sample(frac=cfg["data"]["naive_val_frac"], random_state=seed)
        train = _subsample(ktrain.drop(val_all.index), p["train_per_class"], seed)
        val = _subsample(val_all, p["val_per_class"], seed)
        test = _subsample(df[df.kaggle_split == "valid"], p["test_per_class"], seed)
    else:
        raise ValueError(protocol)
    # Leakage bookkeeping: does a test image share a source group with the training images used?
    train_groups = set(train["group_id"])
    full_train_groups = set(df.loc[df.kaggle_split == "train", "group_id"]) if protocol == "original" else train_groups
    test = test.copy()
    test["leak_in_train_subset"] = test["group_id"].isin(train_groups)
    test["leak_in_full_train"] = test["group_id"].isin(full_train_groups)
    out = {"train": train, "val": val, "test": test}
    split_dir = Path(cfg["paths"]["interim"]) / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, part in out.items():
        part.to_csv(split_dir / f"{protocol}_{name}.csv", index=False)
    return out


def load_splits(cfg: dict, protocol: str) -> dict[str, pd.DataFrame]:
    split_dir = Path(cfg["paths"]["interim"]) / "splits"
    files = {n: split_dir / f"{protocol}_{n}.csv" for n in ("train", "val", "test")}
    if not all(f.exists() for f in files.values()):
        raise FileNotFoundError(f"Splits for '{protocol}' not found - run `make data` (python -m src.prepare_data).")
    return {n: pd.read_csv(f) for n, f in files.items()}


def load_index(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["paths"]["interim"]) / "index.csv"
    if not path.exists():
        raise FileNotFoundError("data/interim/index.csv not found - run `make data` first.")
    return pd.read_csv(path)


# --------------------------------------------------------------------------------------------
# Own (real-world) photos
# --------------------------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def load_own_photos(cfg: dict) -> pd.DataFrame:
    """Index ./data/own_photos/<class_name>/*. Folder names are matched leniently
    (case/punctuation-insensitive) against the 38 class names. Returns an empty frame if none."""
    root = Path(cfg["paths"]["own_photos"])
    classes = class_names(cfg)
    lookup = {_norm(c): c for c in classes}
    rows, unknown = [], []
    if root.exists():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            label = lookup.get(_norm(d.name))
            if label is None:
                unknown.append(d.name)
                continue
            for f in sorted(d.rglob("*")):
                if f.suffix.lower() in IMG_EXTS | {".heic"}:
                    rows.append({"path": str(f), "label": label, "y": classes.index(label)})
    if unknown:
        print(f"[own_photos] WARNING: folders not matching any class were skipped: {unknown}")
    return pd.DataFrame(rows, columns=["path", "label", "y"])


# --------------------------------------------------------------------------------------------
# tf.data pipelines (models take float32 RGB in [0, 255]; normalisation lives inside the model)
# --------------------------------------------------------------------------------------------
def make_dataset(df: pd.DataFrame, img_size: int, batch_size: int, training: bool = False,
                 augment=None, cache: bool = True, seed: int = 42, with_labels: bool = True):
    """Decode -> resize -> (cache) -> (shuffle) -> (augment) -> batch -> prefetch."""
    import tensorflow as tf

    paths = abs_paths(df)
    labels = df["y"].to_numpy().astype("int32") if with_labels else np.zeros(len(df), "int32")

    def _load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size), method="bilinear", antialias=True)
        img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
        img.set_shape((img_size, img_size, 3))
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training and not cache:
        # Large runs (full data, 224 px) do not fit in RAM: shuffle the cheap file names and decode on the fly.
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    if cache:
        ds = ds.cache()
        if training:
            ds = ds.shuffle(min(len(df), 20000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if augment is not None:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_images_numpy(df: pd.DataFrame, img_size: int, batch_size: int = 256) -> np.ndarray:
    """All images of a table as one uint8 array (N, H, W, 3) - used by the sklearn baseline and EDA."""
    ds = make_dataset(df, img_size, batch_size, training=False, cache=False, with_labels=False)
    return np.concatenate([x.numpy() for x, _ in ds]).astype("uint8")
