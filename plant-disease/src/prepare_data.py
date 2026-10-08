"""`make data`: index the raw files, scan every image, group duplicates, and write both splits.

Outputs (data/interim/):
    index.csv            one row per image incl. quality statistics, hashes and group_id
    near_dup_pairs.csv   within-class perceptual near-duplicate pairs (dihedral-invariant pHash)
    splits/*.csv         original_{train,val,test}.csv and safe_{train,val,test}.csv
and reports/tables/data_quality_summary.json with the numbers quoted in the report.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import preprocessing as P
from .utils import load_config, save_json, set_seed, timer


def missing_data_message(cfg: dict) -> str:
    return f"""
[data] Dataset not found at {cfg['paths']['raw_root']}/train.

  Option A (no account needed, public dataset):
    curl -L -o data/raw/kaggle_zip/new-plant-diseases-dataset.zip \\
      https://www.kaggle.com/api/v1/datasets/download/vipoooool/new-plant-diseases-dataset
  Option B (Kaggle CLI): put kaggle.json into ~/.kaggle/ (chmod 600), then
    kaggle datasets download -d vipoooool/new-plant-diseases-dataset -p data/raw/kaggle_zip
  Then run:  make data   (the Makefile unzips one copy into data/raw/extracted/{{train,valid,test_flat}})
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    set_seed(cfg["seed"])
    raw_root, interim = Path(cfg["paths"]["raw_root"]), Path(cfg["paths"]["interim"])
    if not (raw_root / "train").exists():
        print(missing_data_message(cfg))
        return 2

    with timer("index"):
        index = D.build_index(raw_root)
    limit = cfg["p"].get("eda_scan_limit")
    if limit:  # smoke profile: keep a small, class-balanced, group-complete slice
        keep_groups = (index[index.kaggle_split != "test"].drop_duplicates("source_id")
                       .groupby("label").head(max(4, limit // index["label"].nunique()))["source_id"])
        index = index[index.source_id.isin(keep_groups) | (index.kaggle_split == "test")].reset_index(drop=True)
    classes = D.class_names(cfg)
    assert classes == sorted(index.loc[index.kaggle_split == "train", "label"].unique()), "class order mismatch"

    cache = interim / "scan_cache.csv"
    if cache.exists() and pd.read_csv(cache, usecols=["path"])["path"].tolist() == index["path"].tolist():
        print(f"[scan] reusing {cache.name} (delete it to force a rescan)")
        stats = pd.read_csv(cache, low_memory=False).drop(columns=["path"])
        stats["error"] = stats["error"].fillna("")
        for col in P.HASH_COLS:
            stats[col] = stats[col].astype("uint64")
    else:
        with timer(f"scan {len(index)} images"):
            stats = P.scan_images(D.abs_paths(index), workers=args.workers)
        pd.concat([index[["path"]], stats], axis=1).to_csv(cache, index=False)
    index = pd.concat([index, stats], axis=1)
    flags = P.flag_bad_images(index.fillna({"brightness": 0, "contrast": 0, "sharpness": 0}))
    index = pd.concat([index, flags.add_prefix("flag_")], axis=1)

    with timer("near-duplicate search"):
        thr = cfg["data"]["phash_near_dup_threshold"]
        pairs = P.near_duplicate_pairs(index, index["y"].to_numpy(), thr)
    same_src = index["source_id"].to_numpy()[pairs.i] == index["source_id"].to_numpy()[pairs.j]
    si, sj = index["kaggle_split"].to_numpy()[pairs.i], index["kaggle_split"].to_numpy()[pairs.j]
    pairs["same_source_id"] = same_src
    pairs["cross_split"] = (si != sj) & (si != "test") & (sj != "test")
    pairs["exact"] = index["md5"].to_numpy()[pairs.i] == index["md5"].to_numpy()[pairs.j]
    pairs.to_csv(interim / "near_dup_pairs.csv", index=False)

    # Groups = filename source id  U  identical bytes  U  perceptual near-duplicates (strict hold-out).
    # Only very close pairs are merged: at larger distances 64-bit pHash chains unrelated photos of
    # visually uniform classes (e.g. healthy soybean) into one giant group.
    merge_thr = cfg["data"]["phash_merge_threshold"]
    index = D.assign_groups(index, pairs.loc[pairs.dist <= merge_thr, ["i", "j"]].to_numpy())
    index.to_csv(interim / "index.csv", index=False)

    tv = index[index.kaggle_split.isin(["train", "valid"])]
    by_src = tv.groupby("source_id")["kaggle_split"].nunique()
    by_grp = tv.groupby("group_id")["kaggle_split"].nunique()
    valid = tv[tv.kaggle_split == "valid"]
    train_src, train_grp = set(tv.loc[tv.kaggle_split == "train", "source_id"]), set(tv.loc[tv.kaggle_split == "train", "group_id"])
    md5_counts = tv.groupby("md5")["path"].transform("size")
    summary = {
        "n_train": int((index.kaggle_split == "train").sum()),
        "n_valid": int((index.kaggle_split == "valid").sum()),
        "n_kaggle_test": int((index.kaggle_split == "test").sum()),
        "n_classes": len(classes),
        "n_plants": int(tv["plant"].nunique()),
        "n_corrupted": int((~index["ok"]).sum()),
        "n_source_images": int(tv["source_id"].nunique()),
        "n_groups_strict": int(tv["group_id"].nunique()),
        "aug_counts": tv["aug"].value_counts().to_dict(),
        "source_ids_in_both_splits": int((by_src > 1).sum()),
        "valid_images_with_source_in_train": int(valid["source_id"].isin(train_src).sum()),
        "valid_images_with_source_in_train_pct": float(100 * valid["source_id"].isin(train_src).mean()),
        "valid_images_with_group_in_train": int(valid["group_id"].isin(train_grp).sum()),
        "valid_images_with_group_in_train_pct": float(100 * valid["group_id"].isin(train_grp).mean()),
        "groups_in_both_splits": int((by_grp > 1).sum()),
        "exact_duplicate_files": int((md5_counts > 1).sum()),
        "exact_duplicate_sets": int(tv.loc[md5_counts > 1, "md5"].nunique()),
        "phash_threshold": thr,
        "phash_merge_threshold": merge_thr,
        "near_dup_pairs_by_distance": pd.crosstab(pairs["dist"], pairs["same_source_id"]).rename(
            columns={True: "same_source", False: "other_source"}).reset_index().to_dict("records"),
        "group_size_distribution": {str(k): int(v) for k, v in
                                    tv.groupby("group_id").size().value_counts().sort_index().items()},
        "source_group_size_distribution": {str(k): int(v) for k, v in
                                           tv.groupby("source_id").size().value_counts().sort_index().items()},
        "near_dup_pairs_total": int(len(pairs)),
        "near_dup_pairs_cross_split": int(pairs["cross_split"].sum()),
        "near_dup_pairs_cross_split_same_source": int((pairs["cross_split"] & pairs["same_source_id"]).sum()),
        "near_dup_pairs_cross_split_other_source": int((pairs["cross_split"] & ~pairs["same_source_id"]).sum()),
        "largest_group": int(tv.groupby("group_id").size().max()),
        "flag_counts": {c.replace("flag_", ""): int(index[c].sum()) for c in index.columns if c.startswith("flag_")},
        "image_sizes": tv.groupby(["width", "height"]).size().reset_index(name="n").to_dict("records"),
    }
    # Is the tiny Kaggle "test" folder independent of train/valid?
    kt = index[index.kaggle_split == "test"]
    if len(kt):
        tv_ok = tv[tv.ok]
        best = np.full(len(kt), 64)
        for k in range(8):
            d = P.hamming_matrix(kt[P.HASH_COLS[k]].to_numpy(np.uint64), tv_ok["h0"].to_numpy(np.uint64))
            best = np.minimum(best, d.min(axis=1))
        summary["kaggle_test_min_phash_dist_to_trainvalid"] = best.tolist()
        summary["kaggle_test_near_dups_of_trainvalid"] = int((best <= thr).sum())
    save_json(summary, Path(cfg["paths"]["tables"]) / "data_quality_summary.json")

    for protocol in ("original", "safe"):
        parts = D.make_splits(cfg, index, protocol)
        sizes = {k: len(v) for k, v in parts.items()}
        if protocol == "safe":  # hard guarantee: no group on two sides
            g = {k: set(v["group_id"]) for k, v in parts.items()}
            assert not (g["train"] & g["test"]) and not (g["train"] & g["val"]) and not (g["val"] & g["test"])
        print(f"[split] {protocol}: {sizes}  test leak (train subset): "
              f"{100 * parts['test']['leak_in_train_subset'].mean():.1f}%")
    print({k: v for k, v in summary.items() if not isinstance(v, (list, dict))})
    return 0


if __name__ == "__main__":
    sys.exit(main())
