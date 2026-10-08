"""`make train`: train one model on one split protocol and evaluate it on that protocol's test set.

    python -m src.train --model baseline|cnn|mobilenetv2|mobilenetv3s|autoencoder \
                        --split safe|original [--aug standard|robust] [--profile cpu_small]

Every run directory (models/runs/<model>_<split>[_<aug>]) contains the checkpoint, history.csv,
run_info.json, predictions and metrics, so all figures can be regenerated without retraining.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import evaluate as E
from .utils import load_config, run_dir, save_json, set_seed, versions


def _epoch_timer():
    import keras

    class EpochTimer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self._t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}
            logs["epoch_time_s"] = time.time() - self._t0
            print(f"  epoch {epoch + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in logs.items()), flush=True)

    return EpochTimer()


def train_baseline(cfg: dict, splits: dict, run: Path, classes: list[str]) -> dict:
    """Classical pipeline. Also runs a small feature ablation (HOG only / colour only / both)."""
    import joblib

    from .models import build_baseline

    p, size = cfg["p"], cfg["p"]["baseline_img_size"]
    if p.get("baseline_train_per_class"):  # kernel-SVM training time grows quadratically with the sample count
        splits = {**splits, "train": D._subsample(splits["train"], p["baseline_train_per_class"], cfg["seed"])}  # noqa: SLF001
    x_train = D.load_images_numpy(splits["train"], size)
    x_val = D.load_images_numpy(splits["val"], size)
    y_train, y_val = splits["train"]["y"].to_numpy(), splits["val"]["y"].to_numpy()
    b = p["baseline"]
    ablation = []
    # Feature ablation on the validation set; "both_unbalanced" shows why the blocks are re-weighted.
    for name, feats, weight in (("hog", "hog", b["hog_block_weight"]), ("color", "color", b["hog_block_weight"]),
                                ("both_unbalanced", "both", None), ("both", "both", b["hog_block_weight"])):
        pipe = build_baseline(b["pca_components"], b["C"], cfg["seed"], feats, probability=False, hog_block_weight=weight)
        t0 = time.time()
        pipe.fit(x_train, y_train)
        ablation.append({"features": name, "val_accuracy": float(pipe.score(x_val, y_val)),
                         "n_features": int(pipe.named_steps["features"].transform(x_train[:1]).shape[1]),
                         "fit_time_s": time.time() - t0})
        print(f"  [baseline ablation] {ablation[-1]}", flush=True)
    pd.DataFrame(ablation).to_csv(run / "feature_ablation.csv", index=False)

    t0 = time.time()
    pipe = build_baseline(b["pca_components"], b["C"], cfg["seed"], "both", probability=True, hog_block_weight=b["hog_block_weight"])
    pipe.fit(x_train, y_train)
    train_time = time.time() - t0
    joblib.dump(pipe, run / "model.joblib", compress=3)
    x_test = D.load_images_numpy(splits["test"], size)
    probs = pipe.predict_proba(x_test)
    assert list(pipe.classes_) == list(range(len(classes))), "baseline class order differs from labels.json"
    E.save_run_outputs(run, "val", splits["val"], pipe.predict_proba(x_val), classes)
    m = E.save_run_outputs(run, "test", splits["test"], probs, classes)
    pca = dict(pipe.named_steps["features"].transformer_list)["hog"].named_steps["pca"]
    return {"train_time_s": train_time, "epochs_run": None, "test_accuracy": m["accuracy"],
            "explained_variance_hog_pca": float(pca.explained_variance_ratio_.sum())}


def train_neural(cfg: dict, model_name: str, aug: str, splits: dict, run: Path, classes: list[str]) -> dict:
    import keras

    from .losses import FocalLoss
    from .models import build_custom_cnn, build_transfer, unfreeze_top
    from .preprocessing import AUGMENTERS

    p, seed = cfg["p"], cfg["seed"]
    size, bs = p["img_size"], p["batch_size"]
    train_ds = D.make_dataset(splits["train"], size, bs, training=True, augment=AUGMENTERS[aug], seed=seed,
                              cache=p.get("cache_images", True))
    val_ds = D.make_dataset(splits["val"], size, bs)
    steps = len(train_ds)
    ckpt = str(run / "model.keras")
    histories = []

    def fit(model, epochs, lr, loss, stage):
        sched = keras.optimizers.schedules.CosineDecay(lr, decay_steps=max(1, epochs * steps), alpha=0.05)
        model.compile(optimizer=keras.optimizers.Adam(sched), loss=loss,
                      metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
        cbs = [keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", mode="max", save_best_only=True,
                                               initial_value_threshold=fit.best),
               keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=6),
               _epoch_timer()]
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=0, callbacks=cbs)
        df = pd.DataFrame(h.history)
        df["stage"] = stage
        histories.append(df)
        fit.best = max(fit.best or 0.0, float(df["val_accuracy"].max()))

    fit.best = None
    t0 = time.time()
    if model_name == "cnn":
        model = build_custom_cnn(size, len(classes), width=p["cnn"]["width"])
        # Hand-written focal loss with light label smoothing (see src/losses.py).
        loss_cfg = {"name": "FocalLoss", "gamma": 2.0, "label_smoothing": 0.05}
        fit(model, p["cnn"]["epochs"], p["cnn"]["lr"], FocalLoss(gamma=2.0, label_smoothing=0.05), "scratch")
    else:
        t = p["transfer"]
        model = build_transfer(model_name, size, len(classes))
        # gamma = 0 turns the same hand-written loss into label-smoothed cross-entropy.
        loss_cfg = {"name": "FocalLoss", "gamma": 0.0, "label_smoothing": 0.1}
        loss = FocalLoss(gamma=0.0, label_smoothing=0.1)
        fit(model, t["head_epochs"], t["head_lr"], loss, "head")
        n_unfrozen = unfreeze_top(model, t["unfreeze_from_frac"])
        print(f"  fine-tuning: {n_unfrozen} backbone layers unfrozen", flush=True)
        fit(model, t["finetune_epochs"], t["finetune_lr"], loss, "finetune")
    train_time = time.time() - t0
    hist = pd.concat(histories, ignore_index=True)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist.to_csv(run / "history.csv", index=False)

    best = E.load_keras_model(run)  # best-validation checkpoint, also proves the saved file loads
    E.save_run_outputs(run, "val", splits["val"], E.predict_df(best, splits["val"], size), classes)
    m = E.save_run_outputs(run, "test", splits["test"], E.predict_df(best, splits["test"], size), classes)
    return {"train_time_s": train_time, "epochs_run": int(len(hist)), "loss": loss_cfg, "params": int(best.count_params()),
            "best_val_accuracy": float(hist["val_accuracy"].max()), "test_accuracy": m["accuracy"]}


def train_autoencoder(cfg: dict, splits: dict, run: Path) -> dict:
    """Optional unsupervised model: reconstruct 64x64 leaves; latent vectors are used as embeddings."""
    import keras
    import tensorflow as tf

    from .models import build_autoencoder

    p = cfg["p"]
    size = 64
    ae, enc = build_autoencoder(size, p["autoencoder"]["latent_dim"])
    to_pair = lambda x, y: (x, x / 255.0)  # noqa: E731
    train_ds = D.make_dataset(splits["train"], size, 64, training=True, seed=cfg["seed"], cache=p.get("cache_images", True)).map(to_pair)
    val_ds = D.make_dataset(splits["val"], size, 64).map(to_pair)
    ae.compile(optimizer=keras.optimizers.Adam(p["autoencoder"]["lr"]), loss="mse")
    t0 = time.time()
    h = ae.fit(train_ds, validation_data=val_ds, epochs=p["autoencoder"]["epochs"], verbose=0, callbacks=[_epoch_timer()])
    hist = pd.DataFrame(h.history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist.to_csv(run / "history.csv", index=False)
    ae.save(run / "model.keras")
    enc.save(run / "encoder.keras")
    # Embeddings + reconstruction error on the test set (anomaly view).
    test = D._subsample(splits["test"], 60, cfg["seed"])  # noqa: SLF001
    ds = D.make_dataset(test, size, 64)
    x = np.concatenate([b.numpy() for b, _ in ds])
    rec = ae.predict(x, verbose=0)
    err = ((rec - x / 255.0) ** 2).mean(axis=(1, 2, 3))
    np.savez_compressed(run / "embeddings_test.npz", z=enc.predict(x, verbose=0), y=test["y"].to_numpy(),
                        recon_error=err, paths=test["path"].to_numpy().astype(str))
    del tf
    return {"train_time_s": time.time() - t0, "epochs_run": int(len(hist)), "val_mse": float(hist["val_loss"].iloc[-1]),
            "test_recon_mse": float(err.mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["baseline", "cnn", "mobilenetv2", "mobilenetv3s", "autoencoder"])
    ap.add_argument("--split", default="safe", choices=["safe", "original"])
    ap.add_argument("--aug", default="standard", choices=["standard", "robust"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--force", action="store_true", help="retrain even if the run already finished")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    set_seed(cfg["seed"])
    classes = D.class_names(cfg)
    try:
        splits = D.load_splits(cfg, args.split)
    except FileNotFoundError as exc:
        print(f"[train] {exc}")
        return 2
    run = run_dir(cfg, args.model, args.split, args.aug)
    if (run / "run_info.json").exists() and not args.force:
        print(f"[train] {run.name} already finished - skipping (use --force to retrain)")
        return 0
    print(f"[train] {run.name}: profile={cfg['profile']} train={len(splits['train'])} val={len(splits['val'])} "
          f"test={len(splits['test'])}", flush=True)
    # Sanity: label ids in the split files must agree with labels.json.
    assert (splits["train"]["label"] == splits["train"]["y"].map(lambda i: classes[i])).all(), "label mapping broken"

    if args.model == "baseline":
        info = train_baseline(cfg, splits, run, classes)
    elif args.model == "autoencoder":
        info = train_autoencoder(cfg, splits, run)
    else:
        info = train_neural(cfg, args.model, args.aug, splits, run, classes)
    info.update(model=args.model, split=args.split, aug=args.aug, profile=cfg["profile"], seed=cfg["seed"],
                settings={k: v for k, v in cfg["p"].items()}, n_train=len(splits["train"]), n_val=len(splits["val"]),
                n_test=len(splits["test"]), versions=versions())
    save_json(info, run / "run_info.json")
    print(f"[train] done {run.name}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                   for k, v in info.items() if k in ("test_accuracy", "train_time_s", "epochs_run")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
