"""Unit tests on a tiny synthetic stand-in dataset (no Kaggle download needed)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import data as D
from src import preprocessing as P


def test_parse_filename_strips_offline_augmentation_suffixes():
    cases = {
        "0114___RS_Erly.B 7437.JPG": ("0114___RS_Erly.B 7437", "original"),
        "0114___RS_Erly.B 7437_180deg.JPG": ("0114___RS_Erly.B 7437", "180deg"),
        "0114___RS_Erly.B 7437_flipTB.JPG": ("0114___RS_Erly.B 7437", "flipTB"),
        "ade2___FREC_Scab 3464_new30degFlipLR.JPG": ("ade2___FREC_Scab 3464", "new30degFlipLR"),
        "RS_Rust 2390_flipLR.JPG": ("RS_Rust 2390", "flipLR"),
    }
    for name, expected in cases.items():
        assert D.parse_filename(name) == expected


@pytest.fixture()
def tiny_dataset(tmp_path):
    """3 classes x 6 source photos; each photo also stored as 3 augmented copies spread over train/valid."""
    rng = np.random.default_rng(0)
    for c_i, c in enumerate(["Apple___healthy", "Apple___scab", "Tomato___healthy"]):
        for s in range(6):
            base = np.kron(rng.integers(0, 255, (8, 8, 3)), np.ones((8, 8, 1))).astype("uint8")
            base[..., 1] = np.clip(base[..., 1] // 2 + 60 * c_i, 0, 255)
            variants = {"": base, "_90deg": np.rot90(base), "_flipLR": np.fliplr(base), "_180deg": np.rot90(base, 2)}
            for j, (suffix, arr) in enumerate(variants.items()):
                split = "valid" if j == (s % 4) else "train"
                d = tmp_path / split / c
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.ascontiguousarray(arr)).save(d / f"img{s:02d}{suffix}.png")
    return tmp_path


def test_index_groups_and_leakage_safe_split(tiny_dataset):
    index = D.build_index(tiny_dataset)
    assert len(index) == 3 * 6 * 4 and index["y"].nunique() == 3
    assert index.groupby("source_id").size().eq(4).all()
    stats = P.scan_images(index["path"].tolist(), workers=2)
    assert stats["ok"].all()
    index = pd.concat([index, stats], axis=1)
    # Dihedral-invariant pHash recovers the augmented siblings without looking at file names.
    pairs = P.near_duplicate_pairs(index, index["y"].to_numpy(), threshold=2)
    same = index["source_id"].to_numpy()[pairs.i] == index["source_id"].to_numpy()[pairs.j]
    assert same.sum() == 18 * 6  # every within-photo pair (4 choose 2) is found
    index = D.assign_groups(index)
    part = D.group_split(index, val_frac=0.2, test_frac=0.2, seed=1)
    groups = {p: set(index.loc[part == p, "group_id"]) for p in ("train", "val", "test")}
    assert groups["train"] and groups["test"]
    assert not groups["train"] & groups["test"] and not groups["train"] & groups["val"] and not groups["val"] & groups["test"]
    # ...whereas the 'Kaggle-style' split leaks every validation image.
    train_src = set(index.loc[index.kaggle_split == "train", "source_id"])
    assert index.loc[index.kaggle_split == "valid", "source_id"].isin(train_src).all()


def test_corrupted_file_is_flagged(tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"\xff\xd8\xff not a real jpeg")
    rec = P.scan_one(str(bad))
    assert rec["ok"] is False and rec["error"]


def test_tf_dataset_shapes_and_augmenters(tiny_dataset):
    import tensorflow as tf

    index = D.build_index(tiny_dataset)
    for aug in ("standard", "robust"):
        ds = D.make_dataset(index, 32, 8, training=True, augment=P.AUGMENTERS[aug])
        x, y = next(iter(ds))
        assert x.shape == (8, 32, 32, 3) and x.dtype == tf.float32 and y.dtype == tf.int32
        assert 0.0 <= float(tf.reduce_min(x)) and float(tf.reduce_max(x)) <= 255.0


def test_baseline_pipeline_learns_colour_classes(tiny_dataset):
    from src.models import build_baseline

    index = D.build_index(tiny_dataset)
    x = D.load_images_numpy(index, 32)
    pipe = build_baseline(pca_components=8, features="both", probability=True).fit(x, index["y"])
    probs = pipe.predict_proba(x)
    assert probs.shape == (len(index), 3) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert pipe.score(x, index["y"]) > 0.9
