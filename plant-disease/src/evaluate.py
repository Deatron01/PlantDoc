"""Performance analysis: metrics, latency/size benchmarks, robustness stress test, own-photo evaluation.

`python -m src.evaluate` aggregates every finished run in models/runs into reports/tables/*.csv.
All figures are drawn later from these tables (src/figures.py), so nothing needs retraining.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .utils import load_config, load_json, save_json, set_seed

NEURAL = ("cnn", "mobilenetv2", "mobilenetv3s")


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def topk_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

    y_true = np.asarray(y_true).astype(int)
    y_pred = probs.argmax(axis=1)
    labels = np.arange(len(class_names))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = support > 0
    conf = probs.max(axis=1)
    # Expected calibration error (10 equal-width bins): is the confidence shown in the app honest?
    ece, bins = 0.0, np.linspace(0, 1, 11)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((y_pred[m] == y_true[m]).mean() - conf[m].mean())
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()),
        "top3_accuracy": topk_accuracy(y_true, probs, 3),
        "top5_accuracy": topk_accuracy(y_true, probs, 5),
        "macro_f1": float(f1[present].mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(prec[present].mean()),
        "macro_recall": float(rec[present].mean()),
        "ece": float(ece),
        "mean_confidence": float(conf.mean()),
        "per_class": [{"label": c, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(class_names, prec, rec, f1, support)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def leak_breakdown(test_df: pd.DataFrame, probs: np.ndarray) -> dict:
    """Accuracy on test images that do / do not share a source group with the training images."""
    correct = probs.argmax(1) == test_df["y"].to_numpy()
    out = {}
    for col in ("leak_in_train_subset", "leak_in_full_train"):
        if col not in test_df:
            continue
        leak = test_df[col].to_numpy().astype(bool)
        out[col] = {
            "n_leaked": int(leak.sum()), "n_clean": int((~leak).sum()),
            "acc_leaked": float(correct[leak].mean()) if leak.any() else None,
            "acc_clean": float(correct[~leak].mean()) if (~leak).any() else None,
        }
    return out


def save_run_outputs(run: Path, name: str, df: pd.DataFrame, probs: np.ndarray, class_names: list[str]) -> dict:
    """Persist predictions + metrics of one evaluation set inside the run directory."""
    m = compute_metrics(df["y"].to_numpy(), probs, class_names)
    m["leak"] = leak_breakdown(df, probs)
    np.savez_compressed(run / f"preds_{name}.npz", y_true=df["y"].to_numpy(), probs=probs.astype(np.float32),
                        paths=df["path"].to_numpy().astype(str))
    pd.DataFrame(m["per_class"]).to_csv(run / f"per_class_{name}.csv", index=False)
    save_json(m, run / f"metrics_{name}.json")
    return m


# --------------------------------------------------------------------------------------------
# Model loading / prediction
# --------------------------------------------------------------------------------------------
def load_keras_model(run: Path):
    import keras

    from .losses import CUSTOM_OBJECTS

    return keras.saving.load_model(run / "model.keras", custom_objects=CUSTOM_OBJECTS, compile=False)


def predict_df(model, df: pd.DataFrame, img_size: int, batch_size: int = 64, transform=None) -> np.ndarray:
    """Predict class probabilities for a table of image files (optionally through a stress transform)."""
    ds = D.make_dataset(df, img_size, batch_size, training=False, cache=False, augment=transform)
    return model.predict(ds, verbose=0)


# --------------------------------------------------------------------------------------------
# Latency / size
# --------------------------------------------------------------------------------------------
def _bench(fn, runs: int, warmup: int = 10) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    t = np.asarray(times)
    return {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "std_ms": float(t.std()), "runs": runs}


def tflite_interpreter(path: str | Path, threads: int = 1):
    """Use whichever TFLite runtime is installed (LiteRT / tflite-runtime / full TensorFlow)."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    return it


def tflite_predict(it, x: np.ndarray) -> np.ndarray:
    """Run a float32 batch (N, H, W, 3) in [0, 255] one image at a time; handles int8-I/O models."""
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    res = []
    for img in x:
        a = img[None].astype(np.float32)
        if inp["dtype"] != np.float32:
            scale, zero = inp["quantization"]
            a = np.clip(np.round(a / scale + zero), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
        it.set_tensor(inp["index"], a)
        it.invoke()
        o = it.get_tensor(out["index"])[0]
        if out["dtype"] != np.float32:
            scale, zero = out["quantization"]
            o = (o.astype(np.float32) - zero) * scale
        res.append(o)
    return np.asarray(res, dtype=np.float32)


def bench_tflite(path: str | Path, img_size: int, runs: int, threads: int = 1) -> dict:
    it = tflite_interpreter(path, threads)
    inp = it.get_input_details()[0]
    x = (np.random.default_rng(0).random((1, img_size, img_size, 3)) * 255).astype(np.float32)
    if inp["dtype"] != np.float32:
        scale, zero = inp["quantization"]
        x = np.clip(np.round(x / scale + zero), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max).astype(inp["dtype"])

    def fn():
        it.set_tensor(inp["index"], x)
        it.invoke()

    return _bench(fn, runs)


def keras_to_tflite_bytes(model, quantize: str | None = None, rep_data=None) -> bytes:
    """Keras 3 -> SavedModel -> TFLite. quantize: None | 'dynamic' | 'int8' (float I/O kept)."""
    import tempfile

    import tensorflow as tf

    with tempfile.TemporaryDirectory() as tmp:
        model.export(tmp, verbose=False)
        conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
        if quantize in ("dynamic", "int8"):
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if quantize == "int8":
            conv.representative_dataset = rep_data
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            conv.inference_input_type = tf.float32   # float in/out so every runtime shares one contract
            conv.inference_output_type = tf.float32
        return conv.convert()


def benchmark_run(cfg: dict, run: Path, model_name: str) -> dict:
    """Parameters, on-disk size and single-image CPU latency of one trained run."""
    runs = cfg["p"]["latency_runs"]
    out = {"model": model_name}
    if model_name == "baseline":
        import joblib

        pipe = joblib.load(run / "model.joblib")
        size = cfg["p"]["baseline_img_size"]
        x = (np.random.default_rng(0).random((1, size, size, 3)) * 255).astype(np.uint8)
        from .models import baseline_support_vectors

        # "Parameters" of a kernel SVM = stored support-vector coordinates (+ PCA/scaler are negligible).
        out.update(params=int(baseline_support_vectors(pipe).support_vectors_.size), deploy_format="joblib",
                   size_mb=(run / "model.joblib").stat().st_size / 1e6, img_size=size,
                   latency=_bench(lambda: pipe.predict_proba(x), max(20, runs // 4)))
        return out
    model = load_keras_model(run)
    img_size = int(model.input_shape[1])
    tfl = run / "model_float32.tflite"
    if not tfl.exists():
        tfl.write_bytes(keras_to_tflite_bytes(model))
    out.update(params=int(model.count_params()), deploy_format="tflite float32", img_size=img_size,
               size_mb=tfl.stat().st_size / 1e6, keras_size_mb=(run / "model.keras").stat().st_size / 1e6,
               latency=bench_tflite(tfl, img_size, runs, threads=1),
               latency_4threads=bench_tflite(tfl, img_size, runs, threads=4))
    return out


# --------------------------------------------------------------------------------------------
# Robustness stress test: a controlled *proxy* for the lab -> field domain gap
# --------------------------------------------------------------------------------------------
def make_stressors(img_size: int, seed: int = 123):
    """Deterministic image corruptions applied to test images (float32 [0,255]).

    The 'clutter' background is built from *other leaf photos* (blurred, zoomed), i.e. a different
    family than the procedural backgrounds used by the robust training augmentation.
    """
    import tensorflow as tf

    from .preprocessing import gaussian_blur, leaf_mask

    def dark(img, y):
        return tf.clip_by_value(img * 0.55, 0, 255), y

    def bright(img, y):
        return tf.clip_by_value(img * 1.35 + 20, 0, 255), y

    def warm(img, y):  # white-balance shift (indoor light)
        return tf.clip_by_value(img * tf.constant([1.18, 1.0, 0.78]), 0, 255), y

    def blur(img, y):
        return gaussian_blur(img, 1.6), y

    def offcentre(img, y):  # leaf smaller and off-centre on a mirrored canvas
        s = int(img_size * 0.65)
        small = tf.image.resize(img, (s, s))
        pad = img_size - s
        return tf.pad(small, [[pad // 4, pad - pad // 4], [pad - pad // 3, pad // 3], [0, 0]], mode="REFLECT"), y

    def stressors():
        return {"clean": None, "dark": dark, "bright": bright, "warm_light": warm, "blur": blur,
                "small_offcentre": offcentre}

    def clutter_batch(imgs, y):
        """Batch-level: paste each leaf on a blurred, zoomed copy of another image of the batch."""
        other = tf.roll(imgs, shift=1, axis=0)
        bg = tf.image.resize(tf.image.central_crop(other, 0.5), (img_size, img_size))
        bg = tf.map_fn(lambda im: gaussian_blur(im, 2.0), bg)
        bg = tf.clip_by_value(bg * tf.constant([0.75, 0.9, 0.7]), 0, 255)  # darker, greener: foliage-like
        m = tf.map_fn(leaf_mask, imgs)
        return m * imgs + (1 - m) * bg, y

    return stressors(), clutter_batch


def stress_test(cfg: dict, model, df: pd.DataFrame, img_size: int, n: int = 1900) -> dict:
    """Accuracy of `model` under each stressor on a class-balanced sample of the test set."""
    sample = D._subsample(df, max(1, n // df["y"].nunique()), cfg["seed"])  # noqa: SLF001
    y = sample["y"].to_numpy()
    stressors, clutter = make_stressors(img_size)
    out = {"n": int(len(sample))}
    for name, fn in stressors.items():
        probs = predict_df(model, sample, img_size, transform=fn)
        out[name] = float((probs.argmax(1) == y).mean())
    ds = D.make_dataset(sample, img_size, 64, cache=False).map(clutter)
    out["background_clutter"] = float((model.predict(ds, verbose=0).argmax(1) == y).mean())
    ds = D.make_dataset(sample, img_size, 64, cache=False, augment=stressors["warm_light"]).map(clutter)
    ds = ds.unbatch().map(stressors["blur"]).batch(64)
    out["combined"] = float((model.predict(ds, verbose=0).argmax(1) == y).mean())
    return out


# --------------------------------------------------------------------------------------------
# Real-world photos
# --------------------------------------------------------------------------------------------
def evaluate_own_photos(cfg: dict, predict_fn, class_names: list[str], tag: str, extra: dict | None = None) -> dict | None:
    """Evaluate `predict_fn(list_of_paths) -> probs` on data/own_photos. Skips cleanly if empty."""
    own = D.load_own_photos(cfg)
    if own.empty:
        print(f"[own_photos] No images found in {cfg['paths']['own_photos']}/<class_name>/ - "
              "skipping the real-world evaluation. See README section 'Real-world test set'.")
        return None
    probs = predict_fn(own["path"].tolist())
    m = compute_metrics(own["y"].to_numpy(), probs, class_names)
    present = sorted(own["y"].unique())
    m["classes_present"] = [class_names[i] for i in present]
    m.update(extra or {})
    top = np.argsort(-probs, axis=1)[:, :3]
    own = own.assign(pred=[class_names[i] for i in top[:, 0]], confidence=probs.max(1),
                     correct=top[:, 0] == own["y"].to_numpy(),
                     top3=[" | ".join(class_names[j] for j in row) for row in top])
    own.to_csv(Path(cfg["paths"]["tables"]) / f"own_photos_predictions_{tag}.csv", index=False)
    save_json(m, Path(cfg["paths"]["tables"]) / f"own_photos_metrics_{tag}.json")
    print(f"[own_photos] {tag}: n={m['n']} acc={m['accuracy']:.3f} top3={m['top3_accuracy']:.3f} "
          f"macroF1={m['macro_f1']:.3f} over {len(present)} classes")
    return m


# --------------------------------------------------------------------------------------------
# Aggregation over runs
# --------------------------------------------------------------------------------------------
def parse_run_name(name: str, suffix: str) -> dict | None:
    if suffix:
        if not name.endswith(suffix):
            return None
        name = name[: -len(suffix)]
    elif name.endswith(("_smoke", "_full")):
        return None
    parts = name.split("_")
    if len(parts) < 2 or parts[1] not in ("safe", "original"):
        return None
    return {"model": parts[0], "split": parts[1], "aug": parts[2] if len(parts) > 2 else "standard"}


def aggregate(cfg: dict, do_bench: bool = True, do_stress: bool = True) -> pd.DataFrame:
    tables = Path(cfg["paths"]["tables"])
    rows, stress_rows, leak_rows = [], [], []
    for run in sorted(Path(cfg["paths"]["runs"]).iterdir()):
        info = parse_run_name(run.name, cfg["p"]["suffix"])
        if info is None or not (run / "metrics_test.json").exists():
            continue
        m = load_json(run / "metrics_test.json")
        meta = load_json(run / "run_info.json") if (run / "run_info.json").exists() else {}
        row = {"run": run.name, **info, "n_test": m["n"],
               **{k: m[k] for k in ("accuracy", "top3_accuracy", "top5_accuracy", "macro_f1", "weighted_f1",
                                    "macro_precision", "macro_recall", "ece")},
               "train_time_min": meta.get("train_time_s", float("nan")) / 60, "epochs_run": meta.get("epochs_run")}
        if info["model"] not in NEURAL and info["model"] != "baseline":
            continue
        bench_path = run / "benchmark.json"
        if do_bench and not bench_path.exists():
            print(f"[bench] {run.name}", flush=True)
            save_json(benchmark_run(cfg, run, info["model"]), bench_path)
        if bench_path.exists():
            b = load_json(bench_path)
            row.update(params=b["params"], size_mb=b["size_mb"], img_size=b["img_size"],
                       latency_ms=b["latency"]["median_ms"], latency_p95_ms=b["latency"]["p95_ms"],
                       latency_4t_ms=b.get("latency_4threads", {}).get("median_ms"))
        rows.append(row)
        for key, lk in m.get("leak", {}).items():
            leak_rows.append({"run": run.name, **info, "definition": key, **lk})
        stress_path = run / "stress.json"
        if do_stress and info["model"] in NEURAL and info["split"] == "safe" and not stress_path.exists():
            print(f"[stress] {run.name}", flush=True)
            model = load_keras_model(run)
            test = D.load_splits(cfg, "safe")["test"]
            save_json(stress_test(cfg, model, test, int(model.input_shape[1])), stress_path)
        if stress_path.exists():
            s = load_json(stress_path)
            stress_rows += [{"run": run.name, **info, "condition": k, "accuracy": v} for k, v in s.items() if k != "n"]
    df = pd.DataFrame(rows)
    df.to_csv(tables / "model_comparison.csv", index=False)
    pd.DataFrame(leak_rows).to_csv(tables / "leakage_breakdown.csv", index=False)
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(tables / "stress_test.csv", index=False)
    if not df.empty:
        save_json(select_model(df, stress), tables / "model_selection.json")
    return df


F1_TOLERANCE = 0.01          # models within 1 pp macro-F1 of the best count as "equally accurate"
ROBUST_CLEAN_TOLERANCE = 0.02  # a robust-augmentation variant may cost at most 2 pp clean macro-F1


def select_model(df: pd.DataFrame, stress: pd.DataFrame) -> dict:
    """Deployment choice for a mobile/embedded target - explicit rule instead of 'highest accuracy':

    1. candidates: neural models trained on the leakage-safe split with standard augmentation;
    2. keep those within F1_TOLERANCE of the best macro-F1 (differences below that are noise here);
    3. among them take the lowest single-thread CPU latency (ties: smaller file);
    4. if the field-style ("robust") variant of that architecture loses at most
       ROBUST_CLEAN_TOLERANCE macro-F1 on the clean test set and has a higher mean accuracy under
       the stress conditions, deploy the robust variant instead.
    """
    cand = df[(df.split == "safe") & (df.aug == "standard") & df.model.isin(NEURAL) & df.latency_ms.notna()]
    if cand.empty:
        cand = df[(df.split == "safe") & df.model.isin(NEURAL)]
    best_f1 = cand.macro_f1.max()
    eligible = cand[cand.macro_f1 >= best_f1 - F1_TOLERANCE].sort_values(["latency_ms", "size_mb"])
    chosen = eligible.iloc[0]
    out = {"rule": select_model.__doc__, "f1_tolerance": F1_TOLERANCE, "best_macro_f1": float(best_f1),
           "eligible_runs": eligible.run.tolist(), "selected_run": chosen.run, "deployed_run": chosen.run,
           "robust_variant_considered": False}

    def mean_stress(run):
        s = stress[(stress.run == run) & (stress.condition != "clean")] if not stress.empty else stress
        return float(s.accuracy.mean()) if len(s) else None

    robust = df[(df.model == chosen.model) & (df.split == "safe") & (df.aug == "robust")]
    if len(robust):
        r = robust.iloc[0]
        ms_std, ms_rob = mean_stress(chosen.run), mean_stress(r.run)
        ok = (ms_std is not None and ms_rob is not None and ms_rob > ms_std
              and r.macro_f1 >= chosen.macro_f1 - ROBUST_CLEAN_TOLERANCE)
        out.update(robust_variant_considered=True, robust_run=r.run, robust_macro_f1=float(r.macro_f1),
                   standard_macro_f1=float(chosen.macro_f1), mean_stress_acc_standard=ms_std,
                   mean_stress_acc_robust=ms_rob, robust_deployed=bool(ok))
        if ok:
            out["deployed_run"] = r.run
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--no-stress", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    set_seed(cfg["seed"])
    df = aggregate(cfg, not args.no_bench, not args.no_stress)
    if df.empty:
        print("[evaluate] no finished runs found - run `make train` first.")
        return 1
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df.drop(columns=["run"]).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
