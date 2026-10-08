"""`make eda`: exploratory analysis + data-quality figures (report figures 2-7) and tables.

Reads data/interim/index.csv produced by `make data`; every function saves one figure and
returns its path so the notebooks can display it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from . import data as D  # noqa: E402
from .utils import PALETTE, ROOT, load_config, load_json, pretty_class, save_json, savefig, set_plot_style, set_seed  # noqa: E402


def _img(path: str, size: int | None = None) -> np.ndarray:
    im = Image.open(path if Path(path).is_absolute() else ROOT / path).convert("RGB")
    if size:
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im)


def _tv(index: pd.DataFrame) -> pd.DataFrame:
    return index[index.kaggle_split.isin(["train", "valid"])]


# ------------------------------------------------------------------ fig 02: class distribution
def fig_class_distribution(cfg: dict, index: pd.DataFrame) -> str:
    tv = _tv(index)
    counts = tv.groupby(["label", "kaggle_split"]).size().unstack(fill_value=0)
    counts["original_photos"] = tv[tv.aug == "original"].groupby("label").size()
    counts["augmented_copies"] = tv[tv.aug != "original"].groupby("label").size().reindex(counts.index).fillna(0).astype(int)
    counts["source_images"] = tv.groupby("label")["source_id"].nunique()
    counts["total"] = counts["train"] + counts["valid"]
    counts = counts.sort_values("total")
    counts.to_csv(Path(cfg["paths"]["tables"]) / "class_distribution.csv")

    fig, axes = plt.subplots(1, 2, figsize=(17, 12), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(counts))
    labels = [pretty_class(c) for c in counts.index]
    ax = axes[0]
    ax.barh(y, counts["train"], color=PALETTE["primary"], label="train")
    ax.barh(y, counts["valid"], left=counts["train"], color=PALETTE["secondary"], label="valid")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Number of images")
    ax.set_title("Images per class: Kaggle train vs valid")
    ax.legend(loc="lower right")
    ax = axes[1]
    ax.barh(y, counts["original_photos"], color=PALETTE["accent"], label="un-augmented files")
    ax.barh(y, counts["augmented_copies"], left=counts["original_photos"], color=PALETTE["light"],
            label="offline-augmented copies (flip / rotate)")
    ax.set_xlabel("Number of images")
    ax.set_title("How the balance was achieved")
    ax.legend(loc="lower right")
    ratio = counts["total"].max() / counts["total"].min()
    fig.suptitle(f"Class distribution: {len(counts)} classes, {int(counts['total'].sum()):,} images "
                 f"(largest/smallest class = {ratio:.2f}x)", fontsize=18, fontweight="bold", y=0.995)
    fig.tight_layout()
    return savefig(fig, cfg, "02_class_distribution.png")


# ------------------------------------------------------------------ fig 03: samples
def fig_sample_grid(cfg: dict, index: pd.DataFrame) -> str:
    tv = _tv(index)
    tv = tv[(tv.kaggle_split == "train") & (tv.aug == "original")]
    classes = D.class_names(cfg)
    cols = 8
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.95))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, c in zip(axes.ravel(), classes):
        row = tv[tv.label == c].sample(1, random_state=cfg["seed"]).iloc[0]
        ax.imshow(_img(row.path))
        plant, cond = pretty_class(c).split(": ", 1)
        ax.set_title(f"{plant}\n{cond[:27]}", fontsize=10, fontweight="normal",
                     color=PALETTE["dark"] if row.is_healthy else PALETTE["danger"])
    fig.suptitle("One sample per class (green title = healthy, red = diseased)", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "03a_sample_grid.png")


def fig_healthy_vs_diseased(cfg: dict, index: pd.DataFrame) -> str:
    tv = _tv(index)
    tv = tv[(tv.kaggle_split == "train") & (tv.aug == "original")]
    pairs = [("Apple", "Apple scab"), ("Corn (maize)", "Common rust"), ("Grape", "Black rot"),
             ("Pepper bell", "Bacterial spot"), ("Potato", "Late blight"), ("Tomato", "Early blight")]
    fig, axes = plt.subplots(2, len(pairs), figsize=(len(pairs) * 3, 6.8))
    for j, (plant, disease) in enumerate(pairs):
        for i, cond in enumerate(("healthy", disease)):
            sub = tv[(tv.plant == plant) & (tv.condition == cond)]
            ax = axes[i, j]
            ax.imshow(_img(sub.sample(1, random_state=cfg["seed"] + 1).iloc[0].path))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set(visible=True, linewidth=4, color=PALETTE["primary"] if i == 0 else PALETTE["danger"])
            ax.set_title(f"{plant}\n{cond}", fontsize=13, fontweight="normal")
    fig.suptitle("Healthy (top) vs diseased (bottom) leaves of the same species", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "03b_healthy_vs_diseased.png")


# ------------------------------------------------------------------ fig 04: image properties
def fig_image_properties(cfg: dict, index: pd.DataFrame) -> str:
    tv = _tv(index)
    per_class = tv.groupby("label")[["mean_r", "mean_g", "mean_b", "brightness", "contrast", "sharpness"]].mean()
    per_class.round(2).to_csv(Path(cfg["paths"]["tables"]) / "channel_stats_per_class.csv")
    order = per_class.sort_values("mean_g").index

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(per_class.loc[order, ["mean_r", "mean_g", "mean_b"]], aspect="auto", cmap="YlGn", vmin=60, vmax=190)
    ax.set_xticks(range(3), ["R", "G", "B"])
    ax.set_yticks(range(len(order)), [pretty_class(c) for c in order], fontsize=10)
    ax.grid(False)
    for i, c in enumerate(order):
        for j, col in enumerate(("mean_r", "mean_g", "mean_b")):
            ax.text(j, i, f"{per_class.loc[c, col]:.0f}", ha="center", va="center", fontsize=9)
    ax.set_title("Mean RGB per class (0-255)")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)

    ax = fig.add_subplot(gs[0, 1])
    sizes = tv.groupby(["width", "height"]).size()
    ax.bar([f"{w}x{h}" for w, h in sizes.index], sizes.values, color=PALETTE["primary"], width=0.4)
    for i, v in enumerate(sizes.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=12)
    ax.set_ylabel("Images"), ax.set_title("Image size (pixels)")
    ax.set_xlim(-1, max(1, len(sizes)))

    ax = fig.add_subplot(gs[0, 2])
    ax.hist(tv["bytes"] / 1024, bins=60, color=PALETTE["neutral"])
    ax.set_xlabel("JPEG file size (kB)"), ax.set_ylabel("Images"), ax.set_title("File size distribution")

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 255, 64)
    for split, color in (("train", PALETTE["primary"]), ("valid", PALETTE["secondary"])):
        ax.hist(tv.loc[tv.kaggle_split == split, "brightness"], bins=bins, density=True, histtype="step", linewidth=2.5,
                color=color, label=split)
    ax.set_xlabel("Mean brightness (0-255)"), ax.set_ylabel("Density"), ax.set_title("Brightness: train vs valid")
    ax.legend()

    ax = fig.add_subplot(gs[1, 2])
    ax.hist(tv.loc[tv.is_healthy, "mean_g"] - tv.loc[tv.is_healthy, "mean_r"], bins=60, density=True, alpha=0.7,
            color=PALETTE["primary"], label="healthy")
    ax.hist(tv.loc[~tv.is_healthy, "mean_g"] - tv.loc[~tv.is_healthy, "mean_r"], bins=60, density=True, alpha=0.6,
            color=PALETTE["danger"], label="diseased")
    ax.set_xlabel("Greenness (mean G - mean R)"), ax.set_ylabel("Density"), ax.set_title("Greenness: healthy vs diseased")
    ax.legend()
    fig.suptitle("Image properties", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "04_image_properties.png")


def fig_feature_correlation(cfg: dict, index: pd.DataFrame) -> str:
    """Pearson correlation between simple per-image statistics and the healthy/diseased flag."""
    tv = _tv(index).copy()
    tv["greenness"] = tv["mean_g"] - tv["mean_r"]
    tv["diseased"] = (~tv["is_healthy"]).astype(float)
    cols = ["mean_r", "mean_g", "mean_b", "greenness", "brightness", "contrast", "sharpness", "bytes", "diseased"]
    corr = tv[cols].corr()
    corr.round(3).to_csv(Path(cfg["paths"]["tables"]) / "feature_correlation.csv")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    names = ["mean R", "mean G", "mean B", "greenness", "brightness", "contrast", "sharpness", "file size", "diseased"]
    ax.set_xticks(range(len(cols)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), names)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation of per-image statistics")
    return savefig(fig, cfg, "04b_feature_correlation.png")


# ------------------------------------------------------------------ fig 05: data quality / leakage
def data_quality_table(cfg: dict, index: pd.DataFrame) -> pd.DataFrame:
    s = load_json(Path(cfg["paths"]["tables"]) / "data_quality_summary.json")
    rows = [
        ("Images in Kaggle train", s["n_train"]), ("Images in Kaggle valid", s["n_valid"]),
        ("Images in Kaggle test folder", s["n_kaggle_test"]), ("Classes", s["n_classes"]), ("Plant species", s["n_plants"]),
        ("Corrupted / undecodable files", s["n_corrupted"]),
        ("Files with a byte-identical twin (md5)", s["exact_duplicate_files"]),
        ("Distinct source photos (file-name stem)", s["n_source_images"]),
        ("Source groups after merging near-duplicates", s["n_groups_strict"]),
        ("Source photos present in BOTH train and valid", s["source_ids_in_both_splits"]),
        ("Valid images with an augmented sibling in train", s["valid_images_with_source_in_train"]),
        ("... as % of valid", round(s["valid_images_with_source_in_train_pct"], 1)),
        ("Valid images sharing a strict group with train (%)", round(s["valid_images_with_group_in_train_pct"], 1)),
        (f"pHash near-duplicate pairs across train/valid (dist <= {s['phash_threshold']})", s["near_dup_pairs_cross_split"]),
        ("... of these NOT explained by the file name", s["near_dup_pairs_cross_split_other_source"]),
        ("Kaggle test images that are near-duplicates of train/valid", s.get("kaggle_test_near_dups_of_trainvalid", 0)),
    ] + [(f"Flag: {k.replace('_', ' ')}", v) for k, v in s["flag_counts"].items()]
    df = pd.DataFrame(rows, columns=["check", "value"])
    df.to_csv(Path(cfg["paths"]["tables"]) / "data_quality.csv", index=False)
    return df


def fig_leakage(cfg: dict, index: pd.DataFrame) -> str:
    """Per-class share of valid images whose source photo also sits in train + pHash distance evidence."""
    tv = _tv(index)
    train_src = set(tv.loc[tv.kaggle_split == "train", "source_id"])
    valid = tv[tv.kaggle_split == "valid"].assign(leak=lambda d: d.source_id.isin(train_src))
    per_class = (100 * valid.groupby("label")["leak"].mean()).sort_values()
    per_class.rename("pct_valid_with_sibling_in_train").round(1).to_csv(Path(cfg["paths"]["tables"]) / "leakage_per_class.csv")
    s = load_json(Path(cfg["paths"]["tables"]) / "data_quality_summary.json")
    dist = pd.DataFrame(s["near_dup_pairs_by_distance"]).set_index("dist")

    fig, axes = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    colors = [PALETTE["danger"] if v > 50 else PALETTE["secondary"] for v in per_class.values]
    ax.barh([pretty_class(c) for c in per_class.index], per_class.values, color=colors)
    ax.axvline(100 * valid["leak"].mean(), color="black", linestyle="--", linewidth=2)
    ax.text(100 * valid["leak"].mean() + 1, 0.3, f"overall {100 * valid['leak'].mean():.1f}%", fontsize=13)
    ax.set_xlabel("% of Kaggle valid images with an augmented sibling in train")
    ax.set_xlim(0, 100)
    ax.set_title("Train/valid leakage per class")
    ax = axes[1]
    x = np.arange(len(dist))
    ax.bar(x - 0.2, dist.get("same_source", 0), 0.4, color=PALETTE["danger"], label="same source photo (file name)")
    ax.bar(x + 0.2, dist.get("other_source", 0), 0.4, color=PALETTE["neutral"], label="different file-name stem")
    ax.set_xticks(x, dist.index)
    ax.set_xlabel("pHash Hamming distance (best of 8 flips/rotations)")
    ax.set_ylabel("Within-class image pairs")
    ax.set_title("Perceptual-hash near-duplicates")
    ax.legend(loc="upper center")
    fig.suptitle("Data leakage check: offline augmentation puts copies of one photo on both sides",
                 fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "05a_leakage_per_class.png")


def analyse_cross_id_duplicates(cfg: dict, index: pd.DataFrame, n: int = 400) -> pd.DataFrame:
    """What are the near-duplicates that the file name does NOT explain?

    For a random sample of such pairs (pHash distance <= merge threshold, different file-name stem,
    not byte-identical) the two images are aligned over the 8 flips/rotations and compared in RGB,
    with and without permuting the colour channels of one of them.
    """
    import itertools

    out = Path(cfg["paths"]["tables"]) / "cross_id_duplicates_sample.csv"
    if out.exists():
        return pd.read_csv(out)
    from .preprocessing import dihedral_variants

    pairs = pd.read_csv(Path(cfg["paths"]["interim"]) / "near_dup_pairs.csv")
    sub = pairs[(~pairs.same_source_id) & (pairs.dist <= cfg["data"]["phash_merge_threshold"]) & (~pairs.exact)]
    sub = sub.sample(min(n, len(sub)), random_state=cfg["seed"])
    perms = list(itertools.permutations(range(3)))
    rows = []
    for r in sub.itertuples():
        a = _img(index.path.iloc[r.i], 64).astype(np.float32)
        b = _img(index.path.iloc[r.j], 64).astype(np.float32)
        best = min(dihedral_variants(b), key=lambda v: np.abs(v.mean(-1) - a.mean(-1)).mean())
        mad = {p: float(np.abs(best[..., list(p)] - a).mean()) for p in perms}
        pbest = min(mad, key=mad.get)
        kind = ("same colours" if mad[(0, 1, 2)] < 8 else "colour channels permuted" if mad[pbest] < 8 else "similar, not identical")
        rows.append({"i": r.i, "j": r.j, "dist": r.dist, "cross_split": r.cross_split, "label": index.label.iloc[r.i],
                     "mad_rgb": mad[(0, 1, 2)], "best_channel_order": "".join("RGB"[k] for k in pbest),
                     "mad_best": mad[pbest], "kind": kind})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    save_json({"n_sampled": len(df), "kind_counts": df["kind"].value_counts().to_dict(),
               "channel_permuted_by_class": df[df.kind == "colour channels permuted"]["label"].value_counts().to_dict()},
              Path(cfg["paths"]["tables"]) / "cross_id_duplicates_summary.json")
    return df


def fig_near_duplicate_pairs(cfg: dict, index: pd.DataFrame) -> str:
    """Example train/valid pairs: augmented siblings, colour-altered duplicates, and a pHash false positive."""
    pairs = pd.read_csv(Path(cfg["paths"]["interim"]) / "near_dup_pairs.csv")
    cross = pairs[pairs.cross_split]
    cross_id = analyse_cross_id_duplicates(cfg, index)
    cross_id = cross_id[cross_id.cross_split]
    rng = np.random.default_rng(cfg["seed"])
    picks = []

    def take(df, n, caption):
        if len(df):
            for k in rng.choice(len(df), size=min(n, len(df)), replace=False):
                picks.append((df.iloc[k], caption))

    take(cross[cross.same_source_id & (cross.dist == 0)], 3, "same photo,\naugmented copy")
    take(cross_id[cross_id.kind == "colour channels permuted"], 2, "other file id: same picture,\ncolour channels swapped")
    take(cross[~cross.same_source_id & (cross.dist == 6)], 1, "pHash false positive\n(different leaves)")
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(n * 3.1, 8.0))
    for j, (row, caption) in enumerate(picks):
        a, b = index.iloc[int(row.i)], index.iloc[int(row.j)]
        if a.kaggle_split != "train":
            a, b = b, a
        for i, (rec, split) in enumerate(((a, "TRAIN"), (b, "VALID"))):
            ax = axes[i, j]
            ax.imshow(_img(rec.path))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(f"{split}: {rec.aug}", fontsize=11.5)
            for s in ax.spines.values():
                s.set(visible=True, linewidth=3, color=PALETTE["primary"] if i == 0 else PALETTE["secondary"])
        axes[0, j].set_title(f"{caption}\npHash distance {int(row.dist)}", fontsize=11, fontweight="normal",
                             color=PALETTE["neutral"] if "false" in caption else PALETTE["danger"])
    fig.suptitle("Near-duplicate pairs across Kaggle train (top) and valid (bottom)", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "05b_near_duplicate_pairs.png")


def fig_flagged_images(cfg: dict, index: pd.DataFrame) -> str:
    tv = _tv(index)
    flags = [("flag_too_dark", "too dark", "brightness", True), ("flag_too_bright", "too bright", "brightness", False),
             ("flag_blurry", "blurry", "sharpness", True), ("flag_low_contrast", "low contrast", "contrast", True)]
    fig, axes = plt.subplots(len(flags), 6, figsize=(15, 2.75 * len(flags)))
    for i, (col, name, sort_by, asc) in enumerate(flags):
        sub = tv[tv[col]].sort_values(sort_by, ascending=asc).head(6)
        for j in range(6):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if j < len(sub):
                r = sub.iloc[j]
                ax.imshow(_img(r.path))
                ax.set_xlabel(f"{pretty_class(r.label)[:34]}\n{sort_by}={r[sort_by]:.0f}", fontsize=9)
        axes[i, 0].set_ylabel(f"{name}\n(n={int(tv[col].sum())})", fontsize=13)
    fig.suptitle("Rule-based 'bad image' flags: most extreme examples per rule", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "05c_flagged_images.png")


# ------------------------------------------------------------------ fig 06: preprocessing / augmentation
def fig_preprocessing(cfg: dict, index: pd.DataFrame) -> str:
    import tensorflow as tf

    from .preprocessing import augment_robust, augment_standard, leaf_mask

    tf.random.set_seed(cfg["seed"])
    size = cfg["p"]["img_size"]
    tv = _tv(index)
    tv = tv[(tv.kaggle_split == "train") & (tv.aug == "original")]
    wanted = ["Tomato___Early_blight", "Apple___Cedar_apple_rust", "Grape___Black_rot", "Potato___Late_blight"]
    rows = [tv[tv.label == c].sample(1, random_state=cfg["seed"] + 3).iloc[0] for c in wanted if (tv.label == c).any()]
    titles = ["original\n256x256", f"resized\n{size}x{size}", "normalised [-1, 1]\n(shown as grey ramp of G)",
              "leaf mask\n(heuristic)", "standard aug.", "standard aug.", "robust aug.", "robust aug.", "robust aug."]
    fig, axes = plt.subplots(len(rows), len(titles), figsize=(len(titles) * 2.25, len(rows) * 2.5 + 0.9))
    for i, r in enumerate(rows):
        orig = _img(r.path)
        x = tf.image.resize(tf.constant(orig, tf.float32), (size, size), antialias=True)
        x.set_shape((size, size, 3))
        cells = [orig, x.numpy().astype("uint8"), None, leaf_mask(x).numpy()[..., 0]]
        cells += [augment_standard(x, 0)[0].numpy().astype("uint8") for _ in range(2)]
        cells += [augment_robust(x, 0)[0].numpy().astype("uint8") for _ in range(3)]
        for j, cell in enumerate(cells):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if j == 2:
                norm = x.numpy() / 127.5 - 1.0
                ax.imshow(norm[..., 1], cmap="gray", vmin=-1, vmax=1)
                ax.set_xlabel(f"min {norm.min():.2f} / max {norm.max():.2f}", fontsize=10)
            elif j == 3:
                ax.imshow(cell, cmap="Greens", vmin=0, vmax=1)
            else:
                ax.imshow(cell)
            if i == 0:
                ax.set_title(titles[j], fontsize=12, fontweight="normal")
        axes[i, 0].set_ylabel(pretty_class(r.label).replace(": ", "\n"), fontsize=11)
    fig.suptitle("Preprocessing and augmentation: original -> resized -> normalised -> augmented",
                 fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "06_preprocessing_augmentation.png")


# ------------------------------------------------------------------ fig 07: embeddings
def compute_embeddings(cfg: dict, index: pd.DataFrame) -> dict:
    """ImageNet MobileNetV2 features (no fine-tuning) for a balanced sample -> t-SNE + class similarity."""
    import keras
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    out = Path(cfg["paths"]["interim"]) / "embeddings_imagenet.npz"
    if out.exists():
        return dict(np.load(out, allow_pickle=True))
    size = cfg["p"]["img_size"]
    tv = _tv(index)
    sample = D._subsample(tv[tv.aug == "original"], cfg["p"]["embed_per_class"], cfg["seed"])  # noqa: SLF001
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights="imagenet", pooling="avg")
    ds = D.make_dataset(sample, size, 64, cache=False).map(lambda x, y: (x / 127.5 - 1.0, y))
    feats = base.predict(ds, verbose=0)
    z = PCA(n_components=min(50, len(sample) - 1), random_state=cfg["seed"]).fit_transform(feats)
    xy = TSNE(n_components=2, perplexity=min(35, max(5, len(sample) // 20)), init="pca", random_state=cfg["seed"]).fit_transform(z)
    res = {"feats": feats.astype("float32"), "xy": xy.astype("float32"), "y": sample["y"].to_numpy(),
           "plant": sample["plant"].to_numpy().astype(str), "healthy": sample["is_healthy"].to_numpy()}
    np.savez_compressed(out, **res)
    return res


def fig_embeddings(cfg: dict, index: pd.DataFrame) -> str:
    emb = compute_embeddings(cfg, index)
    plants = sorted(set(emb["plant"]))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(13, 10))
    for k, plant in enumerate(plants):
        m = emb["plant"] == plant
        for healthy, marker in ((True, "o"), (False, "^")):
            mm = m & (emb["healthy"] == healthy)
            ax.scatter(emb["xy"][mm, 0], emb["xy"][mm, 1], s=26, marker=marker, color=cmap(k % 20), alpha=0.75,
                       edgecolors="none", label=plant if healthy else None)
        cx, cy = np.median(emb["xy"][m], axis=0)
        ax.text(cx, cy, plant, fontsize=11, fontweight="bold", ha="center",
                bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.5})
    ax.scatter([], [], marker="o", color="grey", label="healthy (circle)")
    ax.scatter([], [], marker="^", color="grey", label="diseased (triangle)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.8, title="Plant species")
    ax.set_xlabel("t-SNE 1"), ax.set_ylabel("t-SNE 2")
    ax.set_title(f"t-SNE of ImageNet MobileNetV2 features ({len(emb['y'])} images, coloured by species)")
    return savefig(fig, cfg, "07a_embedding_tsne.png")


def fig_class_similarity(cfg: dict, index: pd.DataFrame) -> str:
    """Cosine similarity between class centroids in embedding space: which classes will be confused?"""
    emb = compute_embeddings(cfg, index)
    classes = D.class_names(cfg)
    feats = emb["feats"] - emb["feats"].mean(axis=0, keepdims=True)
    cents = np.stack([feats[emb["y"] == i].mean(axis=0) for i in range(len(classes))])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    sim = cents @ cents.T
    iu = np.triu_indices(len(classes), 1)
    top = np.argsort(-sim[iu])[:15]
    pd.DataFrame({"class_a": [classes[iu[0][t]] for t in top], "class_b": [classes[iu[1][t]] for t in top],
                  "cosine_similarity": sim[iu][top].round(3)}).to_csv(
        Path(cfg["paths"]["tables"]) / "class_similarity_top_pairs.csv", index=False)
    fig, ax = plt.subplots(figsize=(14, 12.5))
    im = ax.imshow(sim, cmap="RdYlGn", vmin=-1, vmax=1)
    short = [pretty_class(c)[:38] for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=9)
    ax.set_yticks(range(len(classes)), short, fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="cosine similarity of class centroids")
    ax.set_title("Embedding similarity between classes (same-species blocks along the diagonal)")
    return savefig(fig, cfg, "07b_class_similarity.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--skip-embeddings", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    set_seed(cfg["seed"])
    set_plot_style()
    try:
        index = D.load_index(cfg)
    except FileNotFoundError as exc:
        print(f"[eda] {exc}")
        return 2
    print(data_quality_table(cfg, index).to_string(index=False))
    steps = [fig_class_distribution, fig_sample_grid, fig_healthy_vs_diseased, fig_image_properties,
             fig_feature_correlation, fig_leakage, fig_near_duplicate_pairs, fig_flagged_images, fig_preprocessing]
    if not args.skip_embeddings:
        steps += [fig_embeddings, fig_class_similarity]
    for step in steps:
        step(cfg, index)
    save_json({"eda_figures": [s.__name__ for s in steps]}, Path(cfg["paths"]["interim"]) / "eda_done.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
