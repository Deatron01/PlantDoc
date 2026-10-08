#!/usr/bin/env python3
"""Generate and execute the five course notebooks from the cell lists below.

The notebooks are thin, readable front-ends: heavy work lives in src/ (and its results in
models/runs + reports/), so each notebook executes in a few minutes and always shows the same
numbers as the report.     python notebooks/_build_notebooks.py [--profile cpu_small] [--only 03]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
SETUP = '''import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()))
import numpy as np, pandas as pd
from pathlib import Path
from IPython.display import display, Markdown
from src import nbutils, data as D
from src.utils import load_json, versions, pretty_class
cfg = nbutils.setup()
T, R = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["runs"])
pd.set_option("display.max_columns", 30, "display.width", 200, "display.precision", 4)
print("profile:", cfg["profile"], "| image size:", cfg["p"]["img_size"], "| seed:", cfg["seed"])'''

NB = {}

NB["01_data_collection_eda"] = [
    ("md", "# 01 · Data collection and exploratory analysis\n\n**Course chapter: Adatgyűjtés.** Public dataset: Kaggle "
           "*New Plant Diseases Dataset (Augmented)* (`vipoooool/new-plant-diseases-dataset`, PlantVillage based) plus a "
           "small set of own phone photos in `data/own_photos/` used only for real-world testing.\n\n"
           "Everything here is computed from the files on disk by `src/prepare_data.py` and `src/eda.py` (`make data eda`)."),
    ("code", SETUP),
    ("md", "## Environment (logged for reproducibility)"),
    ("code", "pd.Series(versions()).to_frame('version')"),
    ("md", "## What was actually downloaded?\nThe facts quoted on Kaggle are verified from the archive listing and the extracted files."),
    ("code", '''listing = Path("logs/zip_listing.txt")
if listing.exists():
    top = pd.Series([l.split("/")[0] + "/…/" + l.split("/")[2] if l.count("/") > 2 else l.split("/")[0] for l in listing.read_text().splitlines()])
    display(top.value_counts().rename("files in zip").to_frame())
    print("-> the archive stores train/ and valid/ TWICE (two identical folder trees); only one copy is extracted.")
index = D.load_index(cfg)
tv = index[index.kaggle_split != "test"]
print(f"{len(tv):,} train+valid images | {tv.label.nunique()} classes | {tv.plant.nunique()} plant species | "
      f"{(index.kaggle_split == 'test').sum()} images in the separate test folder")
index[["path", "kaggle_split", "label", "plant", "condition", "is_healthy", "aug", "source_id", "width", "height"]].sample(5, random_state=1)'''),
    ("md", "## Class distribution (figure 2)\nThe dataset was balanced *offline*: small classes were filled up with flipped/rotated copies."),
    ("code", '''dist = pd.read_csv(T / "class_distribution.csv", index_col=0)
display(dist.sort_values("total", ascending=False).head(8))
print("images per class: min", dist.total.min(), "max", dist.total.max(), "| share of augmented copies:",
      f"{100 * dist.augmented_copies.sum() / dist.total.sum():.1f}%")
nbutils.show(cfg, "02_class_distribution.png")'''),
    ("md", "## Sample images (figure 3)"),
    ("code", 'nbutils.show(cfg, "03a_sample_grid.png"); nbutils.show(cfg, "03b_healthy_vs_diseased.png")'),
    ("md", "## Image properties (figure 4)\nAll images are 256×256 RGB JPEGs. Mean colour differs clearly between classes - "
           "useful signal, but also a warning: part of it comes from the *background and lighting* of each photo session."),
    ("code", '''display(pd.read_csv(T / "channel_stats_per_class.csv", index_col=0).sort_values("mean_g").head(6))
nbutils.show(cfg, "04_image_properties.png")'''),
    ("md", "### Correlation between simple image statistics"),
    ("code", 'display(pd.read_csv(T / "feature_correlation.csv", index_col=0)); nbutils.show(cfg, "04b_feature_correlation.png", 900)'),
    ("md", "## Embedding view (figure 7)\nFeatures of an ImageNet-pretrained MobileNetV2 (no fine-tuning yet), projected with t-SNE, "
           "and the cosine similarity between class centroids: classes of the same species sit close together, which predicts "
           "where the classifiers will confuse classes."),
    ("code", '''nbutils.show(cfg, "07a_embedding_tsne.png", 1300)
display(pd.read_csv(T / "class_similarity_top_pairs.csv").head(8))
nbutils.show(cfg, "07b_class_similarity.png", 1300)'''),
    ("md", "## Own photos (real-world test set)\nThe folder is scanned on every run; an empty folder is reported, not an error."),
    ("code", '''own = D.load_own_photos(cfg)
if own.empty:
    print("No own photos found in data/own_photos/<class_name>/ yet - see README section 'Real-world test set'.")
else:
    display(own.groupby("label").size().rename("photos").to_frame())'''),
]

NB["02_preprocessing"] = [
    ("md", "# 02 · Data processing: quality checks, leakage, splits, normalisation, augmentation\n\n**Course chapter: Adatfeldolgozás.**"),
    ("code", SETUP),
    ("md", "## Data-quality scan\nEvery file is fully decoded (catches truncated JPEGs), hashed (md5 + perceptual hash) and "
           "measured (brightness, contrast, sharpness)."),
    ("code", '''index = D.load_index(cfg)
display(pd.read_csv(T / "data_quality.csv"))
nbutils.show(cfg, "05c_flagged_images.png", 1300)'''),
    ("md", "The rule-based flags are *not* used to delete images: the examples show legitimate photos (white backdrop, dark leaves). "
           "They are reported as an inspection aid."),
    ("md", "## Leakage check\nThe file names keep the id of the source photo and the offline augmentation that was applied:"),
    ("code", '''for name in ["0114f7b3-7f56-4bef-aa47-7a82da142d4b___RS_Erly.B 7437.JPG", "0114f7b3-7f56-4bef-aa47-7a82da142d4b___RS_Erly.B 7437_180deg.JPG",
             "ade2b601-d2ea-4f5b-afc2-2c88aefea6b6___FREC_Scab 3464_new30degFlipLR.JPG"]:
    print(f"{name:78s} -> {D.parse_filename(name)}")
tv = index[index.kaggle_split != "test"]
display(tv.aug.value_counts().rename("files").to_frame().T)
train_src = set(tv.loc[tv.kaggle_split == "train", "source_id"])
valid = tv[tv.kaggle_split == "valid"]
print(f"valid images whose source photo is also in train: {valid.source_id.isin(train_src).sum():,} of {len(valid):,} "
      f"= {100 * valid.source_id.isin(train_src).mean():.1f}%")'''),
    ("code", 'nbutils.show(cfg, "05a_leakage_per_class.png"); nbutils.show(cfg, "05b_near_duplicate_pairs.png")'),
    ("md", "### Independent confirmation with perceptual hashing\nA 64-bit pHash is computed for all 8 flips/rotations of every image, "
           "so augmented copies are found without looking at file names. It also reveals duplicates the file name hides: "
           "the same picture stored under another id with **permuted colour channels**."),
    ("code", '''s = load_json(T / "data_quality_summary.json")
display(pd.DataFrame(s["near_dup_pairs_by_distance"]))
print("near-duplicate pairs across train/valid:", s["near_dup_pairs_cross_split"], "| not explained by file name:", s["near_dup_pairs_cross_split_other_source"])
print("Kaggle 'test' images that are near-duplicates of train/valid:", s["kaggle_test_near_dups_of_trainvalid"], "of", s["n_kaggle_test"])
print(load_json(T / "cross_id_duplicates_summary.json"))'''),
    ("md", "## Leakage-safe split\nGroups = same source photo ∪ identical bytes ∪ pHash distance ≤ 2. Whole groups go to train / val / test "
           "(70 / 15 / 15 %, stratified by class). The *original* protocol (Kaggle train → Kaggle valid) is kept for comparison."),
    ("code", '''rows = []
for protocol in ("original", "safe"):
    sp = D.load_splits(cfg, protocol)
    g = {k: set(v.group_id) for k, v in sp.items()}
    rows.append({"protocol": protocol, **{k: len(v) for k, v in sp.items()}, "groups shared train∩test": len(g["train"] & g["test"]),
                 "test images with sibling in train (%)": round(100 * sp["test"].leak_in_train_subset.mean(), 1)})
display(pd.DataFrame(rows))
safe = D.load_splits(cfg, "safe")
assert not set(safe["train"].group_id) & set(safe["test"].group_id), "leak!"
display(safe["train"].groupby("label").size().describe().to_frame("train images per class").T)'''),
    ("md", "## Input pipeline, resizing and normalisation\n`tf.data`: decode → resize (bilinear, antialias) → cache → shuffle → augment → batch → prefetch. "
           "Models receive RGB in 0…255; the normalisation layer is **inside** each model, so Keras, TFLite and ONNX share one input contract."),
    ("code", '''import tensorflow as tf
from src.preprocessing import AUGMENTERS
ds = D.make_dataset(safe["train"].head(64), cfg["p"]["img_size"], 32, training=True, augment=AUGMENTERS["standard"], cache=False)
x, y = next(iter(ds))
print("batch:", x.shape, x.dtype, "| labels:", y.shape, y.dtype, "| value range:", float(tf.reduce_min(x)), "…", float(tf.reduce_max(x)))
print("after MobileNetV2 normalisation x/127.5-1:", round(float(tf.reduce_min(x / 127.5 - 1)), 3), "…", round(float(tf.reduce_max(x / 127.5 - 1)), 3))
print("label mapping check:", [D.class_names(cfg)[int(i)] for i in y[:3]])'''),
    ("md", "## Augmentation (figure 6)\n*Standard*: flips, 90° rotations, mild crop/brightness/contrast. *Robust* (field-style): background replacement "
           "through a heuristic leaf mask, strong scale/colour jitter and blur - aimed at the lab → field domain gap."),
    ("code", 'nbutils.show(cfg, "06_preprocessing_augmentation.png")'),
]

NB["03_models"] = [
    ("md", "# 03 · Model building\n\n**Course chapter: Modellek.** Three families (+ one optional):\n\n"
           "| | model | idea |\n|---|---|---|\n| a | HOG + colour histogram → SVM | classical baseline, sklearn `Pipeline` |\n"
           "| b | custom CNN from scratch | hand-written **Mish** activation and **focal loss** |\n"
           "| c | MobileNetV2 / MobileNetV3-Small | ImageNet transfer learning, two-stage fine-tuning |\n"
           "| d | convolutional autoencoder | optional unsupervised embedding |"),
    ("code", SETUP),
    ("md", "## a) Classical baseline"),
    ("code", '''from src.models import build_baseline
pipe = build_baseline(**{k: cfg["p"]["baseline"][k] for k in ("pca_components", "C", "hog_block_weight")})
display(pipe)
abl = R / f"baseline_safe{cfg['p']['suffix']}" / "feature_ablation.csv"
if abl.exists():
    display(pd.read_csv(abl).round(4))'''),
    ("md", "Colour alone is a surprisingly strong feature. That is good for the benchmark and a warning for deployment: "
           "colour depends on lighting and background, which change in the field."),
    ("md", "## b) Hand-written loss and activation"),
    ("code", '''import inspect, matplotlib.pyplot as plt, tensorflow as tf, keras
from src.losses import FocalLoss, Mish
print(inspect.getsource(FocalLoss.call))
p = np.linspace(0.01, 0.999, 200, dtype="float32")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for gamma in (0.0, 1.0, 2.0, 5.0):
    axes[0].plot(p, -((1 - p) ** gamma) * np.log(p), label=f"gamma = {gamma:g}" + (" (cross-entropy)" if gamma == 0 else ""), linewidth=2.2)
axes[0].set(xlabel="probability of the true class", ylabel="loss", title="Focal loss down-weights easy examples", ylim=(0, 5)); axes[0].legend()
x = np.linspace(-5, 5, 200, dtype="float32")
axes[1].plot(x, Mish()(tf.constant(x)).numpy(), label="Mish (hand-written)", linewidth=2.4); axes[1].plot(x, np.maximum(x, 0), "--", label="ReLU")
axes[1].set(xlabel="x", title="Mish activation: x · tanh(softplus(x))"); axes[1].legend(); plt.show()
y = np.array([3, 1]); probs = tf.nn.softmax(np.random.default_rng(0).normal(size=(2, 38)).astype("float32")).numpy()
print("gamma=0 equals Keras cross-entropy:", float(FocalLoss(gamma=0.0)(y, probs)), "vs", float(keras.losses.SparseCategoricalCrossentropy()(y, probs)))'''),
    ("md", "## b) Custom CNN"),
    ("code", '''from src.models import build_custom_cnn, build_transfer, unfreeze_top
cnn = build_custom_cnn(cfg["p"]["img_size"], 38, cfg["p"]["cnn"]["width"])
cnn.summary(line_length=100)'''),
    ("md", "## c) Transfer learning\nStage 1 trains only the new head on a frozen backbone; stage 2 unfreezes the top of the backbone "
           "(BatchNorm stays frozen) with a 10× smaller learning rate."),
    ("code", '''rows = []
for arch in ("mobilenetv2", "mobilenetv3s"):
    m = build_transfer(arch, cfg["p"]["img_size"], 38, weights=None)
    head = sum(int(np.prod(w.shape)) for w in m.trainable_weights)
    n_layers = unfreeze_top(m, cfg["p"]["transfer"]["unfreeze_from_frac"])
    rows.append({"architecture": arch, "total params": m.count_params(), "trainable in stage 1 (head)": head,
                 "trainable in stage 2": sum(int(np.prod(w.shape)) for w in m.trainable_weights), "backbone layers unfrozen": n_layers})
pd.DataFrame(rows)'''),
    ("md", "## Live mini-training (proof that the training code runs here)\nA 2-epoch run of the custom CNN on a tiny subset - "
           "*not* the reported result, just an executable demonstration of `tf.data` + focal loss + Mish."),
    ("code", '''from src.preprocessing import AUGMENTERS
sp = D.load_splits(cfg, "safe")
tiny_train, tiny_val = D._subsample(sp["train"], 6, 0), D._subsample(sp["val"], 3, 0)
demo = build_custom_cnn(64, 38, 16)
demo.compile(optimizer=keras.optimizers.Adam(2e-3), loss=FocalLoss(gamma=2.0, label_smoothing=0.05), metrics=["accuracy"])
hist = demo.fit(D.make_dataset(tiny_train, 64, 32, training=True, augment=AUGMENTERS["standard"]), validation_data=D.make_dataset(tiny_val, 64, 32), epochs=2, verbose=2)'''),
    ("md", "## The real runs (figure 8)\nSettings actually used (profile above), read from each run's `run_info.json` / `history.csv`."),
    ("code", '''from src import evaluate as E
rows = []
for run in sorted(R.iterdir()):
    if E.parse_run_name(run.name, cfg["p"]["suffix"]) and (run / "run_info.json").exists():
        i = load_json(run / "run_info.json")
        rows.append({"run": run.name, "train images": i["n_train"], "epochs": i.get("epochs_run"), "params": i.get("params"),
                     "train time (min)": round(i["train_time_s"] / 60, 1), "best val acc": i.get("best_val_accuracy"), "test acc": i.get("test_accuracy")})
display(pd.DataFrame(rows))
print("profile settings:", {k: v for k, v in cfg["p"].items() if k in ("img_size", "train_per_class", "batch_size", "cnn", "transfer")})
nbutils.show(cfg, "08_training_curves.png")'''),
    ("md", "## d) Optional: convolutional autoencoder"),
    ("code", 'nbutils.show(cfg, "17_autoencoder.png")'),
]

NB["04_evaluation"] = [
    ("md", "# 04 · Performance analysis\n\n**Course chapter: Teljesítményanalízis.** All numbers come from `reports/tables/*.csv` and "
           "`models/runs/*/metrics_test.json`, produced by `make eval`. Test set = leakage-safe hold-out unless stated otherwise."),
    ("code", SETUP),
    ("md", "## Model comparison (figure 9)"),
    ("code", '''comp = pd.read_csv(T / "model_comparison.csv")
cols = ["run", "n_test", "accuracy", "macro_f1", "top3_accuracy", "top5_accuracy", "ece", "params", "size_mb", "latency_ms", "latency_4t_ms", "train_time_min"]
display(comp[comp.split == "safe"][cols].round(4))
nbutils.show(cfg, "09_model_comparison.png")'''),
    ("md", "## Choosing the model - not by accuracy alone\nThe app targets phones / embedded boards, so the rule is explicit (`src/evaluate.py: select_model`)."),
    ("code", '''sel = load_json(T / "model_selection.json")
print(sel["rule"]); print({k: v for k, v in sel.items() if k != "rule"})
best = sel["deployed_run"]'''),
    ("md", "## Confusion matrix and the most confused pairs (figure 10)"),
    ("code", '''nbutils.show(cfg, "10a_confusion_matrix.png", 1300)
display(pd.read_csv(T / "top_confusions.csv")); nbutils.show(cfg, "10b_top_confusions.png")'''),
    ("md", "## Per-class precision / recall / F1 (figure 11)"),
    ("code", '''pc = pd.read_csv(T / "per_class_metrics_best_model.csv")
display(pc.head(8).round(4)); nbutils.show(cfg, "11_per_class_f1.png", 1100)'''),
    ("md", "## Is the confidence informative? (basis of the app's low-confidence warning)"),
    ("code", 'display(pd.read_csv(T / "confidence_threshold.csv").round(3)); nbutils.show(cfg, "11b_confidence_threshold.png")'),
    ("md", "## Grad-CAM: leaf or background? (figure 12)"),
    ("code", 'print(load_json(T / "gradcam_focus.json")); nbutils.show(cfg, "12_gradcam.png")'),
    ("md", "### Live Grad-CAM on two test images"),
    ("code", '''import matplotlib.pyplot as plt
from src import evaluate as E
from src.gradcam import grad_cam, overlay
from src.eda import _img
model = E.load_keras_model(R / best)
size = int(model.input_shape[1])
z = np.load(R / best / "preds_test.npz", allow_pickle=True)
idx = np.random.default_rng(3).choice(len(z["y_true"]), 2, replace=False)
x = np.stack([_img(z["paths"][i], size) for i in idx]).astype("float32")
heat, probs = grad_cam(model, x)
classes = D.class_names(cfg)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for k, i in enumerate(idx):
    axes[2 * k].imshow(x[k].astype("uint8")); axes[2 * k].set_title("true: " + pretty_class(classes[int(z["y_true"][i])])[:28], fontsize=10)
    axes[2 * k + 1].imshow(overlay(x[k].astype("uint8"), heat[k])); axes[2 * k + 1].set_title(f"pred: {pretty_class(classes[int(probs[k].argmax())])[:24]} ({probs[k].max():.2f})", fontsize=10)
for a in axes: a.axis("off")
plt.show()'''),
    ("md", "## Leakage-safe vs original split (figure 13)"),
    ("code", '''p = T / "leakage_comparison.csv"
if p.exists():
    display(pd.read_csv(p).round(4))
nbutils.show(cfg, "13_leakage_safe_vs_original.png")'''),
    ("md", "## Domain gap (figure 14)\nA controlled *proxy* (synthetic shifts applied to test images) plus the own-photo evaluation when photos are present."),
    ("code", '''st = pd.read_csv(T / "stress_test.csv")
display(st.pivot_table(index="condition", columns="run", values="accuracy").round(3))
nbutils.show(cfg, "14b_stress_examples.png"); nbutils.show(cfg, "14_domain_gap.png")
own = T / "own_photos_metrics_tflite.json"
print({k: v for k, v in load_json(own).items() if not isinstance(v, list)} if own.exists() else "Own photos: none yet (evaluation skipped, see README).")'''),
]

NB["05_export_and_device_test"] = [
    ("md", "# 05 · Packaging, device-style testing and the app\n\n**Course chapters: Becsomagolás, Valós eszközös teszt, Alkalmazás.**"),
    ("code", SETUP),
    ("md", "## Exported artefacts"),
    ("code", '''M, sfx = Path(cfg["paths"]["models"]), cfg["p"]["suffix"]   # sfx is "" for the real profile
card = load_json(M / f"model_card{sfx}.json")
display(pd.Series({k: v for k, v in card.items() if k not in ("versions", "files", "preprocessing_parity")}).to_frame("model card"))
display(pd.DataFrame([{"file": name, "MB": round((M / name).stat().st_size / 1e6, 2)} for name in card["files"].values()]))'''),
    ("md", "## Export verification (figure 15)\nSame test images through Keras and every exported file: prediction agreement, largest probability difference, size, CPU latency."),
    ("code", 'display(pd.read_csv(T / "export_verification.csv").round(5)); nbutils.show(cfg, "15_export_verification.png")'),
    ("md", "### Live check in this notebook\nTFLite and ONNX vs the Keras model on 100 fresh test images, and the app's Pillow preprocessing vs the training pipeline."),
    ("code", '''from src import evaluate as E
from src.infer import Classifier
sp = D.load_splits(cfg, "safe")
sample = D._subsample(sp["test"], 3, 7).head(100)
keras_model = E.load_keras_model(R / card["source_run"])
x = np.concatenate([b.numpy() for b, _ in D.make_dataset(sample, card["img_size"], 50, cache=False)])
ref = keras_model.predict(x, verbose=0)
rows = []
for f in card["files"].values():
    path = M / f
    if path.exists():
        clf = Classifier(path); pr = clf.predict_array(x)
        rows.append({"file": f, "runtime": clf.backend, "top-1 agreement %": 100 * (pr.argmax(1) == ref.argmax(1)).mean(), "max |Δp|": float(np.abs(pr - ref).max()),
                     "accuracy": (pr.argmax(1) == sample.y.to_numpy()).mean()})
display(pd.DataFrame(rows).round(5))
print("app-vs-training preprocessing parity:", card.get("preprocessing_parity"))'''),
    ("md", "## Device-style test: the Raspberry Pi script on this CPU\n`edge/raspberry_pi_infer.py` needs only numpy + Pillow + a TFLite runtime. "
           "It is executed here exactly as it would be on the Pi (no Pi hardware was available - see the report's limitations)."),
    ("code", '''import subprocess, sys
for threads in (1, 4):
    out = subprocess.run([sys.executable, "edge/raspberry_pi_infer.py", "--model", str(M / f"plant_disease{sfx}.tflite"), "--labels", str(M / "labels.json"),
                          "--benchmark", "100", "--threads", str(threads)], capture_output=True, text=True)
    print("\\n".join(l for l in (out.stdout + out.stderr).splitlines() if "latency" in l or "model=" in l))
ex = sorted(Path("app/examples").glob("*.jpg"))[:1]
if ex:
    print(subprocess.run([sys.executable, "edge/raspberry_pi_infer.py", "--model", str(M / f"plant_disease{sfx}.tflite"), "--labels", str(M / "labels.json"),
                          "--image", str(ex[0]), "--threads", "2"], capture_output=True, text=True).stdout)'''),
    ("md", "## Real-world photos\nEvaluated with the exported TFLite file through the same code path as the app."),
    ("code", '''clf = Classifier(M / f"plant_disease{sfx}.tflite")
res = E.evaluate_own_photos(cfg, clf.predict_paths, clf.class_names, tag="tflite")
if res is not None:
    display(pd.read_csv(T / "own_photos_predictions_tflite.csv")[["path", "label", "pred", "confidence", "correct"]])'''),
    ("md", "## The Streamlit app (figure 16)\nScreenshots taken from the running app with headless Chromium (`make screenshots`): "
           "a confident correct prediction and a low-confidence case that triggers the warning."),
    ("code", 'nbutils.show(cfg, "16a_app_high_confidence.png", 1300); nbutils.show(cfg, "16b_app_low_confidence.png", 1300)'),
    ("md", "## Docker\nResult of the container build / serve check (written by `scripts/docker_check.sh`)."),
    ("code", '''p = T / "docker_check.json"
print(load_json(p) if p.exists() else "docker_check.json not found - the Docker check has not been run on this machine.")'''),
]


def out_dir() -> Path:
    """notebooks/ for the real profile; reports/<profile>/notebooks for smoke runs (never overwrite the real ones)."""
    sys.path.insert(0, str(HERE.parent))
    from src.utils import load_config

    cfg = load_config(os.environ.get("PROFILE"))
    if not cfg["p"]["suffix"]:
        return HERE
    d = Path(cfg["paths"]["figures"]).parent / "notebooks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build(name: str, cells: list[tuple[str, str]]) -> Path:
    nb = new_notebook(cells=[new_markdown_cell(src) if kind == "md" else new_code_cell(src) for kind, src in cells])
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    path = out_dir() / f"{name}.ipynb"
    client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE.parent)}})
    client.execute()
    nbformat.write(nb, path)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--only", default=None, help="substring of the notebook name, e.g. 03")
    args = ap.parse_args()
    if args.profile:
        os.environ["PROFILE"] = args.profile
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    for name, cells in NB.items():
        if args.only and args.only not in name:
            continue
        path = build(name, cells)
        print(f"[notebook] executed {path.name} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
