"""`make export`: package the selected model for deployment and verify the exported files.

Produces in models/:
    plant_disease.tflite            float32 TFLite (default for the app / Raspberry Pi / mobile)
    plant_disease_fp16.tflite       float16 weights (half the size)
    plant_disease_dynamic.tflite    dynamic-range quantisation (int8 weights)
    plant_disease_int8.tflite       full-integer internals, float32 input/output
    plant_disease.onnx              ONNX (opset 13) via tf2onnx
    model_card.json                 provenance + input contract
and reports/tables/export_verification.csv: size, CPU latency, accuracy and agreement with Keras.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import evaluate as E
from .infer import Classifier
from .utils import load_config, load_json, save_json, set_seed, versions


def selected_run(cfg: dict) -> str:
    sel = Path(cfg["paths"]["tables"]) / "model_selection.json"
    if not sel.exists():
        raise FileNotFoundError("reports/tables/model_selection.json missing - run `make eval` first.")
    return load_json(sel)["deployed_run"]


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scale probabilities: softmax(log p / T). T < 1 sharpens, T > 1 flattens."""
    z = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """One-parameter calibration (Guo et al., 2017): T that minimises the NLL on VALIDATION data."""
    from scipy.optimize import minimize_scalar

    def nll(log_t: float) -> float:
        p = apply_temperature(probs, float(np.exp(log_t)))
        return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(10.0)), method="bounded").x))


def with_temperature(model, temperature: float):
    """Same network with the softmax replaced by softmax(logits / T), so the calibration is baked
    into every exported file (and stays quantisation-friendly: it acts on logits, not on probabilities)."""
    import keras

    head = model.get_layer("probs")
    logits = keras.layers.Dense(head.units, name="logits")
    feats = model.get_layer("head_dropout").output
    z = logits(feats)
    logits.set_weights(head.get_weights())
    z = keras.layers.Rescaling(1.0 / temperature, name="temperature_scaling")(z)
    return keras.Model(model.inputs, keras.layers.Softmax(name="calibrated_probs")(z), name=model.name + "_calibrated")


def alternative_run(cfg: dict, run_name: str) -> str | None:
    """'<arch>_safe' <-> '<arch>_safe_robust' (same profile suffix), if that run has been trained."""
    suffix = cfg["p"]["suffix"]
    base = run_name[: -len(suffix)] if suffix else run_name
    alt = (base[: -len("_robust")] if base.endswith("_robust") else base + "_robust") + suffix
    return alt if (Path(cfg["paths"]["runs"]) / alt / "model.keras").exists() else None


def export_all(cfg: dict, run_name: str, n_verify: int = 1140) -> pd.DataFrame:
    import tensorflow as tf

    models_dir, run = Path(cfg["paths"]["models"]), Path(cfg["paths"]["runs"]) / run_name
    suffix = cfg["p"]["suffix"]
    model = E.load_keras_model(run)
    img_size = int(model.input_shape[1])
    classes = D.class_names(cfg)
    assert model.output_shape[-1] == len(classes), "model outputs != number of labels"
    splits = D.load_splits(cfg, "safe")
    tables = Path(cfg["paths"]["tables"])

    # ---- confidence calibration: fit T on validation predictions, report the effect on test ----
    val, test = np.load(run / "preds_val.npz"), np.load(run / "preds_test.npz")
    temperature = fit_temperature(val["probs"], val["y_true"])
    before = E.compute_metrics(test["y_true"], test["probs"], classes)
    after = E.compute_metrics(test["y_true"], apply_temperature(test["probs"], temperature), classes)
    assert after["accuracy"] == before["accuracy"], "temperature scaling must not change the predicted class"
    save_json({"run": run_name, "temperature": temperature, "fitted_on": f"validation ({len(val['y_true'])} images)",
               "test_ece_before": before["ece"], "test_ece_after": after["ece"],
               "test_mean_confidence_before": before["mean_confidence"], "test_mean_confidence_after": after["mean_confidence"],
               "test_accuracy": before["accuracy"]}, tables / "calibration.json")
    print(f"[export] temperature scaling: T={temperature:.3f}  test ECE {before['ece']:.4f} -> {after['ece']:.4f}", flush=True)
    raw_model, model = model, with_temperature(model, temperature)
    del raw_model

    # Calibration images for int8 quantisation come from TRAIN; verification images from TEST.
    rep = D._subsample(splits["train"], 8, cfg["seed"])  # noqa: SLF001
    rep_x = np.concatenate([x.numpy() for x, _ in D.make_dataset(rep, img_size, 64, cache=False)])

    def rep_data():
        for img in rep_x:
            yield [img[None].astype(np.float32)]

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        saved = Path(tmp) / "saved_model"
        model.export(str(saved), verbose=False)

        def convert(kind: str) -> bytes:
            conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
            if kind != "float32":
                conv.optimizations = [tf.lite.Optimize.DEFAULT]
            if kind == "fp16":
                conv.target_spec.supported_types = [tf.float16]
            if kind == "int8":
                conv.representative_dataset = rep_data
                conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                conv.inference_input_type = tf.float32
                conv.inference_output_type = tf.float32
            return conv.convert()

        for kind, fname in (("float32", f"plant_disease{suffix}.tflite"), ("fp16", f"plant_disease_fp16{suffix}.tflite"),
                            ("dynamic", f"plant_disease_dynamic{suffix}.tflite"), ("int8", f"plant_disease_int8{suffix}.tflite")):
            try:
                (models_dir / fname).write_bytes(convert(kind))
                out[f"TFLite {kind}"] = models_dir / fname
            except Exception as exc:  # noqa: BLE001 - report, do not hide, a failed variant
                print(f"[export] TFLite {kind} FAILED: {type(exc).__name__}: {str(exc)[:300]}")
        onnx_path = models_dir / f"plant_disease{suffix}.onnx"
        res = subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--saved-model", str(saved), "--output",
                              str(onnx_path), "--opset", "13"], capture_output=True, text=True)
        if res.returncode == 0 and onnx_path.exists():
            out["ONNX"] = onnx_path
        else:
            print(f"[export] ONNX FAILED:\n{res.stderr[-1500:]}")

    # ---- verification on a class-balanced test sample -------------------------------------
    sample = D._subsample(splits["test"], max(1, n_verify // len(classes)), cfg["seed"])  # noqa: SLF001
    x = np.concatenate([b.numpy() for b, _ in D.make_dataset(sample, img_size, 64, cache=False)])
    y = sample["y"].to_numpy()
    ref = model.predict(x, batch_size=64, verbose=0)
    runs = cfg["p"]["latency_runs"]
    one = tf.constant(x[:1])
    infer = tf.function(lambda t: model(t, training=False))
    infer(one)
    rows = [{"format": "Keras (reference)", "file": f"runs/{run_name}/model.keras",
             "size_mb": (run / "model.keras").stat().st_size / 1e6, "accuracy": float((ref.argmax(1) == y).mean()),
             "top1_agreement_pct": 100.0, "top3_agreement_pct": 100.0, "max_abs_diff": 0.0, "mean_abs_diff": 0.0,
             "latency_ms_1thread": E._bench(lambda: infer(one), runs)["median_ms"], "runtime": f"TensorFlow {tf.__version__}"}]  # noqa: SLF001
    # The reference is the calibrated Keras model (same weights as model.keras + temperature layer).
    for name, path in out.items():
        clf = Classifier(path, threads=1)
        probs = clf.predict_array(x)
        top3_ref, top3 = np.argsort(-ref, 1)[:, :3], np.argsort(-probs, 1)[:, :3]
        lat = E._bench(lambda: clf.predict_array(x[:1]), runs)  # noqa: SLF001
        rows.append({"format": name, "file": path.name, "size_mb": path.stat().st_size / 1e6,
                     "accuracy": float((probs.argmax(1) == y).mean()),
                     "top1_agreement_pct": float(100 * (probs.argmax(1) == ref.argmax(1)).mean()),
                     "top3_agreement_pct": float(100 * np.mean([set(a) == set(b) for a, b in zip(top3_ref, top3)])),
                     "max_abs_diff": float(np.abs(probs - ref).max()), "mean_abs_diff": float(np.abs(probs - ref).mean()),
                     "latency_ms_1thread": lat["median_ms"], "runtime": clf.backend})
        print(f"[export] {name:15s} {rows[-1]['size_mb']:.2f} MB  agree={rows[-1]['top1_agreement_pct']:.2f}%  "
              f"maxdiff={rows[-1]['max_abs_diff']:.2e}  {lat['median_ms']:.1f} ms", flush=True)
    df = pd.DataFrame(rows)
    df.insert(1, "n_verify", len(sample))
    df.to_csv(tables / "export_verification.csv", index=False)

    # ---- app preprocessing parity: Pillow (app/edge) vs tf.data (training) ------------------
    parity = {}
    if "TFLite float32" in out:
        clf = Classifier(out["TFLite float32"], threads=2)
        sub = sample.head(380)
        p_app = clf.predict_paths(D.abs_paths(sub))
        p_tf = clf.predict_array(x[: len(sub)])
        parity = {"n": int(len(sub)), "top1_agreement_pct": float(100 * (p_app.argmax(1) == p_tf.argmax(1)).mean()),
                  "accuracy_app_pipeline": float((p_app.argmax(1) == y[: len(sub)]).mean()),
                  "accuracy_tf_pipeline": float((p_tf.argmax(1) == y[: len(sub)]).mean()),
                  "mean_abs_prob_diff": float(np.abs(p_app - p_tf).mean())}
        print(f"[export] app-vs-training preprocessing parity: {parity}")

    info = load_json(run / "run_info.json")
    save_json({"source_run": run_name, "architecture": info["model"], "augmentation": info["aug"],
               "training_split": info["split"], "profile": info["profile"], "img_size": img_size,
               "temperature": temperature, "calibration": "softmax(logits / temperature), T fitted on validation data",
               "input": "float32 RGB, shape (1, H, W, 3), values 0..255 (normalisation is inside the model)",
               "output": f"softmax probabilities over {len(classes)} classes, order = models/labels.json",
               "preprocessing": "EXIF transpose -> centre crop to square -> bilinear resize",
               "test_accuracy_safe_split": info["test_accuracy"], "files": {k: v.name for k, v in out.items()},
               "preprocessing_parity": parity, "low_confidence_threshold": cfg["app"]["low_confidence_threshold"],
               "low_margin_threshold": cfg["app"]["low_margin_threshold"], "versions": versions()},
              models_dir / f"model_card{suffix}.json")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--run", default=None, help="run directory name (default: the model chosen by `make eval`)")
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    set_seed(cfg["seed"])
    try:
        run_name = args.run or selected_run(cfg)
    except FileNotFoundError as exc:
        print(f"[export] {exc}")
        return 2
    df = export_all(cfg, run_name)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(df.drop(columns=["file"]).round(4).to_string(index=False))
    # Own photos (if any) are evaluated with exactly the artefact the app uses.
    tfl = Path(cfg["paths"]["models"]) / f"plant_disease{cfg['p']['suffix']}.tflite"
    if tfl.exists():
        clf = Classifier(tfl)
        res = E.evaluate_own_photos(cfg, clf.predict_paths, clf.class_names, tag="tflite", extra={"run": run_name})
        # Does field-style augmentation narrow the REAL gap? Evaluate the other augmentation variant
        # of the same architecture on the same photos (Keras model, identical Pillow preprocessing).
        alt = alternative_run(cfg, run_name)
        if res is not None and alt is not None:
            from .infer import load_image

            alt_model = E.load_keras_model(Path(cfg["paths"]["runs"]) / alt)
            size = int(alt_model.input_shape[1])
            E.evaluate_own_photos(cfg, lambda paths: alt_model.predict(np.stack([load_image(p, size) for p in paths]), verbose=0),
                                  clf.class_names, tag="alt", extra={"run": alt})
    return 0


if __name__ == "__main__":
    sys.exit(main())
