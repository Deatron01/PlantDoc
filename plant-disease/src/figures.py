"""`make figures`: every results figure of the report, drawn from saved metrics (no retraining).

Figures 1 and 8-15 (+ optional extras). EDA figures 2-7 come from src/eda.py, app screenshots
(figure 16) from scripts/screenshots.py.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from . import data as D  # noqa: E402
from . import evaluate as E  # noqa: E402
from .eda import _img  # noqa: E402
from .utils import (MODEL_COLORS, MODEL_LABELS, PALETTE, load_config, load_json, pretty_class, save_json,  # noqa: E402
                    savefig, set_plot_style, set_seed)


def _runs(cfg):
    return Path(cfg["paths"]["runs"])


def _tables(cfg):
    return Path(cfg["paths"]["tables"])


def _label(row) -> str:
    return MODEL_LABELS.get(row["model"], row["model"]) + ("" if row["aug"] == "standard" else "\n+ robust aug.")


def _preds(cfg, run: str, name: str = "test", calibrated: bool = True):
    """Saved predictions of a run. For the deployed run the probabilities are temperature-scaled
    exactly as in the exported model (reports/tables/calibration.json), so figures match the app."""
    z = np.load(_runs(cfg) / run / f"preds_{name}.npz", allow_pickle=True)
    probs = z["probs"]
    cal = _tables(cfg) / "calibration.json"
    if calibrated and cal.exists():
        c = load_json(cal)
        if c["run"] == run:
            from .export import apply_temperature

            probs = apply_temperature(probs, c["temperature"])
    return z["y_true"], probs, z["paths"]


# ------------------------------------------------------------------ fig 01: pipeline diagram
def fig_pipeline(cfg: dict) -> str:
    fig, ax = plt.subplots(figsize=(18, 7.2))
    ax.set_xlim(0, 18), ax.set_ylim(0, 7.2)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18", linewidth=2,
                                    edgecolor=color, facecolor=color + "22"))
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=14.5, fontweight="bold", color=color)
        ax.text(x + w / 2, y + h - 0.95, "\n".join(lines), ha="center", va="top", fontsize=11.5, linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, linewidth=2.2,
                                     color=PALETTE["neutral"]))

    g, a, b, r, n = PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"], PALETTE["danger"], PALETTE["neutral"]
    box(0.2, 3.9, 2.9, 2.9, "1 Data", ["Kaggle PlantVillage", "(augmented), 38 classes", "+ own phone photos"], g)
    box(3.6, 3.9, 3.1, 2.9, "2 Quality & splits", ["corrupt / duplicate scan", "pHash + file-name groups", "leakage-safe split"], r)
    box(7.2, 3.9, 3.0, 2.9, "3 Preprocessing", ["resize, normalise", "tf.data pipeline", "standard / robust aug."], a)
    box(10.7, 3.9, 3.3, 2.9, "4 Models", ["HOG+colour SVM", "custom CNN (Mish, focal)", "MobileNetV2 / V3-Small"], b)
    box(14.5, 3.9, 3.3, 2.9, "5 Evaluation", ["accuracy, macro-F1, top-k", "confusions, Grad-CAM", "latency, size, stress test"], n)
    box(10.7, 0.4, 3.3, 2.7, "6 Packaging", ["TFLite (fp32/fp16/int8)", "ONNX", "prediction parity check"], g)
    box(5.6, 0.4, 4.4, 2.7, "7 Deployment", ["Streamlit app + Docker", "Raspberry Pi script", "mobile integration notes"], b)
    box(0.2, 0.4, 4.6, 2.7, "8 Real-world test", ["own photos -> same exported model", "domain gap: lab vs field", "low-confidence warning"], r)
    for x in (3.1, 6.7, 10.2, 14.0):
        arrow(x + 0.05, 5.35, x + 0.48, 5.35)
    arrow(16.15, 3.85, 14.05, 1.9)
    arrow(10.65, 1.75, 10.05, 1.75)
    arrow(5.55, 1.75, 4.85, 1.75)
    ax.set_title("Project pipeline: from leaf photos to an on-device disease classifier", fontsize=19, pad=8)
    return savefig(fig, cfg, "01_pipeline_diagram.png")


# ------------------------------------------------------------------ fig 08: training curves
def fig_training_curves(cfg: dict, comp: pd.DataFrame, standard_only: bool = False) -> str | None:
    """All neural runs on the safe split; standard_only=True gives the compact 3-panel version for slides."""
    runs = comp[comp.model.isin(E.NEURAL) & (comp.split == "safe")].sort_values(["aug", "model"], ascending=[False, True])
    if standard_only:
        runs = runs[runs.aug == "standard"]
    runs = [r for _, r in runs.iterrows() if (_runs(cfg) / r.run / "history.csv").exists()]
    if not runs:
        return None
    fig, axes = plt.subplots(2, len(runs), figsize=(4.6 * len(runs), 8.4), sharex=False, sharey="row", squeeze=False)
    for j, r in enumerate(runs):
        h = pd.read_csv(_runs(cfg) / r.run / "history.csv")
        for i, (tr, va, name) in enumerate((("loss", "val_loss", "Loss"), ("accuracy", "val_accuracy", "Accuracy"))):
            ax = axes[i, j]
            ax.plot(h.epoch, h[tr], marker="o", color=PALETTE["primary"], linewidth=2.4, label="train (augmented)")
            ax.plot(h.epoch, h[va], marker="s", color=PALETTE["secondary"], linewidth=2.4, label="validation")
            if "stage" in h and h.stage.nunique() > 1:
                cut = h.epoch[h.stage == h.stage.iloc[-1]].min() - 0.5
                ax.axvline(cut, color=PALETTE["neutral"], linestyle="--")
                ax.text(cut, ax.get_ylim()[1] if i == 0 else 0.02, " fine-tune", color=PALETTE["neutral"],
                        fontsize=11, va="top" if i == 0 else "bottom")
            ax.set_xlabel("Epoch")
            if j == 0:
                ax.set_ylabel(name)
            if i == 0:
                ax.set_title(_label(r).replace("\n", " "), fontsize=14)
            else:
                ax.set_ylim(0, 1.02)
                best = h[va].max()
                ax.annotate(f"best val {best:.3f}", (h.epoch[h[va].idxmax()], best), textcoords="offset points",
                            xytext=(0, -26), ha="center", fontsize=11, color=PALETTE["dark"])
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Training curves on the leakage-safe split (shared axes per row)", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "08b_training_curves_standard.png" if standard_only else "08_training_curves.png")


# ------------------------------------------------------------------ fig 09: model comparison
def fig_model_comparison(cfg: dict, comp: pd.DataFrame) -> str:
    df = comp[(comp.split == "safe")].copy()
    order = {"baseline": 0, "cnn": 1, "mobilenetv3s": 2, "mobilenetv2": 3}
    df = df.sort_values(by=["model", "aug"], key=lambda s: s.map(order) if s.name == "model" else s, ascending=[True, False])
    labels = [_label(r) for _, r in df.iterrows()]
    colors = [MODEL_COLORS.get(m, "grey") for m in df.model]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x, w = np.arange(len(df)), 0.27
    for k, (col, name, hatch) in enumerate((("accuracy", "accuracy", None), ("macro_f1", "macro-F1", "//"),
                                            ("top3_accuracy", "top-3 accuracy", ".."))):
        bars = ax.bar(x + (k - 1) * w, 100 * df[col], w, color=colors, edgecolor="white", hatch=hatch, alpha=1 - 0.18 * k)
        for b, v in zip(bars, df[col]):
            ax.text(b.get_x() + b.get_width() / 2, 100 * v + 0.6, f"{v * 100:.1f}", ha="center", fontsize=10, rotation=90)
        ax.bar(0, 0, color="grey", hatch=hatch, alpha=1 - 0.18 * k, label=name)
    ax.set_xticks(x, [l.replace("MobileNetV3-Small", "MobileNetV3-\nSmall").replace("HOG+colour SVM", "HOG+colour\nSVM") for l in labels], fontsize=11.5)
    ax.set_ylim(max(0, 100 * df["macro_f1"].min() - 25), 108)
    ax.set_ylabel("Score on the leakage-safe test set (%)")
    ax.set_title("Accuracy, macro-F1 and top-3 accuracy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)

    ax = axes[1]
    for (_, r), lab, c in zip(df.iterrows(), labels, colors):
        if pd.isna(r.get("latency_ms")):
            continue
        ax.scatter(r.latency_ms, 100 * r.macro_f1, s=max(120, r.size_mb * 110), color=c, alpha=0.8, edgecolor="black",
                   marker="o" if r.aug == "standard" else "D")
        ax.annotate(f"{lab.replace(chr(10), ' ')}\n{r.size_mb:.1f} MB", (r.latency_ms, 100 * r.macro_f1), textcoords="offset points",
                    xytext=(14, 6) if r.aug == "standard" else (14, -30), fontsize=11)
    ax.set_xscale("log")
    ax.set_xlabel("Single-image CPU latency, 1 thread (ms, log scale)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Accuracy vs latency (bubble area = file size)")
    ax.margins(x=0.35, y=0.15)
    fig.suptitle("Model comparison", fontsize=18, fontweight="bold")
    fig.tight_layout()

    table = df[["model", "aug", "accuracy", "macro_f1", "top3_accuracy", "top5_accuracy", "params", "size_mb",
                "latency_ms", "latency_4t_ms", "img_size", "train_time_min"]].copy()
    table.insert(0, "name", [l.replace("\n", " ") for l in labels])
    table.round(4).to_csv(_tables(cfg) / "model_comparison_safe_table.csv", index=False)
    return savefig(fig, cfg, "09_model_comparison.png")


# ------------------------------------------------------------------ fig 10: confusion matrix + top confusions
def fig_confusion(cfg: dict, run: str) -> tuple[str, str]:
    classes = D.class_names(cfg)
    m = load_json(_runs(cfg) / run / "metrics_test.json")
    cm = np.asarray(m["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    short = [pretty_class(c)[:38] for c in classes]
    fig, ax = plt.subplots(figsize=(15.5, 14))
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=9.5)
    ax.set_yticks(range(len(classes)), short, fontsize=9.5)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if norm[i, j] >= 0.02:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if norm[i, j] > 0.5 else PALETTE["danger"] if i != j else "black")
    ax.set_xlabel("Predicted class"), ax.set_ylabel("True class")
    ax.set_title(f"Normalised confusion matrix (% of true class), {run}: accuracy {m['accuracy'] * 100:.1f}%")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    p1 = savefig(fig, cfg, "10a_confusion_matrix.png")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(-off, axis=None)[:10]
    pairs = [(i, j, int(off[i, j]), norm[i, j]) for i, j in zip(*np.unravel_index(flat, off.shape)) if off[i, j] > 0]
    pd.DataFrame([{"true": classes[i], "predicted": classes[j], "count": c, "pct_of_true_class": round(100 * p, 2)}
                  for i, j, c, p in pairs]).to_csv(_tables(cfg) / "top_confusions.csv", index=False)
    y_true, probs, paths = _preds(cfg, run)
    y_pred = probs.argmax(1)
    n = len(pairs)
    fig = plt.figure(figsize=(17, max(4.0, 1.12 * n + 1.4)))
    gs = fig.add_gridspec(max(n, 1), 4, width_ratios=[6.5, 1, 1, 1], wspace=0.08, hspace=0.12)
    ax = fig.add_subplot(gs[:, 0])
    ypos = np.arange(n)[::-1]
    ax.barh(ypos, [100 * p for *_, p in pairs], color=PALETTE["danger"])
    ax.set_yticks(ypos, [f"{pretty_class(classes[i])[:44]}\n-> {pretty_class(classes[j])[:44]}" for i, j, *_ in pairs], fontsize=10.5)
    for yy, (_, _, c, p) in zip(ypos, pairs):
        ax.text(100 * p + 0.15, yy, f"{100 * p:.1f}%  (n={c})", va="center", fontsize=11)
    ax.set_xlabel("% of the true class predicted as the other class")
    ax.set_title("Top-10 confusions (true -> predicted)")
    ax.margins(x=0.22)
    ex_ds = D.load_splits(cfg, "safe")["train"]
    for row, (i, j, *_ ) in enumerate(pairs):
        wrong = np.flatnonzero((y_true == i) & (y_pred == j))
        cells = [(paths[wrong[0]], "misclassified") if len(wrong) else (None, ""),
                 (ex_ds[ex_ds.y == i].path.iloc[0], "true class"), (ex_ds[ex_ds.y == j].path.iloc[0], "predicted class")]
        for col, (path, title) in enumerate(cells):
            a = fig.add_subplot(gs[row, col + 1])
            a.set_xticks([]), a.set_yticks([]), a.grid(False)
            if path is not None:
                a.imshow(_img(path, 128))
            if row == 0:
                a.set_title(title, fontsize=11, fontweight="normal")
    p2 = savefig(fig, cfg, "10b_top_confusions.png")
    return p1, p2


# ------------------------------------------------------------------ fig 11: per-class F1 (+ confidence)
def fig_per_class_f1(cfg: dict, run: str) -> str:
    pc = pd.read_csv(_runs(cfg) / run / "per_class_test.csv").sort_values("f1")
    pc.round(4).to_csv(_tables(cfg) / "per_class_metrics_best_model.csv", index=False)
    worst = set(pc.head(5).label)
    fig, ax = plt.subplots(figsize=(12.5, 12))
    y = np.arange(len(pc))
    ax.barh(y, pc.f1, color=[PALETTE["danger"] if c in worst else PALETTE["primary"] for c in pc.label])
    ax.scatter(pc.precision, y, marker="|", s=170, color="black", label="precision", zorder=3)
    ax.scatter(pc.recall, y, marker="x", s=55, color=PALETTE["accent"], label="recall", zorder=3)
    ax.set_yticks(y, [pretty_class(c) for c in pc.label], fontsize=10.5)
    for yy, v in zip(y, pc.f1):
        ax.text(min(v, 1.0) + 0.004, yy, f"{v:.3f}", va="center", fontsize=9.5)
    lo = max(0.0, np.floor((min(pc.f1.min(), pc.precision.min(), pc.recall.min()) - 0.03) * 20) / 20)
    ax.set_xlim(lo, 1.03)
    ax.set_xlabel("F1 score (bars); precision and recall as markers")
    ax.set_title(f"Per-class F1 of the selected model (5 worst classes in red), macro-F1 {pc.f1.mean():.3f}")
    ax.legend(loc="lower right")
    return savefig(fig, cfg, "11_per_class_f1.png")


def fig_confidence(cfg: dict, run: str) -> str:
    """Does the low-confidence warning of the app carry information? Accuracy vs top-1 confidence."""
    y, probs, _ = _preds(cfg, run)
    conf, correct = probs.max(1), probs.argmax(1) == y
    thr = np.round(np.arange(0.30, 0.96, 0.05), 2)
    rows = [{"threshold": t, "share_flagged_pct": 100 * (conf < t).mean(),
             "accuracy_flagged": correct[conf < t].mean() if (conf < t).any() else np.nan,
             "accuracy_not_flagged": correct[conf >= t].mean() if (conf >= t).any() else np.nan,
             "errors_caught_pct": 100 * ((conf < t) & ~correct).sum() / max(1, (~correct).sum())} for t in thr]
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(_tables(cfg) / "confidence_threshold.csv", index=False)
    t0 = cfg["app"]["low_confidence_threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
    ax = axes[0]
    bins = np.linspace(0, 1, 26)
    ax.hist(conf[correct], bins=bins, color=PALETTE["primary"], alpha=0.85, label=f"correct (n={correct.sum()})")
    ax.hist(conf[~correct], bins=bins, color=PALETTE["danger"], alpha=0.85, label=f"wrong (n={(~correct).sum()})")
    ax.axvline(t0, color="black", linestyle="--", linewidth=2)
    ax.text(t0 - 0.01, ax.get_ylim()[1] * 0.6, f"app warning\nbelow {t0:.2f}", ha="right", fontsize=12)
    ax.set_yscale("log"), ax.set_xlabel("Top-1 confidence"), ax.set_ylabel("Test images (log scale)")
    ax.set_title("Confidence of correct vs wrong predictions")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.plot(tab.threshold, 100 * tab.accuracy_not_flagged, marker="o", color=PALETTE["primary"], linewidth=2.4,
            label="accuracy when NOT flagged")
    ax.plot(tab.threshold, 100 * tab.accuracy_flagged, marker="s", color=PALETTE["danger"], linewidth=2.4,
            label="accuracy when flagged")
    ax.plot(tab.threshold, tab.errors_caught_pct, marker="^", color=PALETTE["accent"], linewidth=2.4, label="% of all errors caught")
    ax.plot(tab.threshold, tab.share_flagged_pct, marker="d", color=PALETTE["neutral"], linewidth=2.4, label="% of images flagged")
    ax.axvline(t0, color="black", linestyle="--", linewidth=2)
    ax.set_xlabel("Confidence threshold"), ax.set_ylabel("%"), ax.set_ylim(0, 102)
    ax.set_title("Effect of the low-confidence threshold")
    ax.legend(loc="center left")
    fig.tight_layout()
    return savefig(fig, cfg, "11b_confidence_threshold.png")


# ------------------------------------------------------------------ fig 12: Grad-CAM
def fig_gradcam(cfg: dict, run: str, n: int = 6) -> str:
    import tensorflow as tf

    from .gradcam import grad_cam, leaf_focus_score, overlay
    from .preprocessing import leaf_mask

    classes = D.class_names(cfg)
    model = E.load_keras_model(_runs(cfg) / run)
    size = int(model.input_shape[1])
    y, probs, paths = _preds(cfg, run)
    pred, conf = probs.argmax(1), probs.max(1)
    rng = np.random.default_rng(cfg["seed"])
    ok = np.flatnonzero(pred == y)
    ok = np.array([rng.choice(ok[y[ok] == c]) for c in rng.choice(np.unique(y[ok]), size=min(n, len(np.unique(y[ok]))), replace=False)])
    bad_all = np.flatnonzero(pred != y)
    bad_all = bad_all[np.argsort(-conf[bad_all])]  # the most confident mistakes are the most instructive
    bad, seen = [], set()
    for i in bad_all:  # at most one failure per (true, predicted) pair so the grid shows different cases
        if (y[i], pred[i]) not in seen:
            seen.add((y[i], pred[i]))
            bad.append(i)
    bad = np.array(bad[:n], dtype=int)

    def render(idx):
        x = np.stack([_img(paths[i], size) for i in idx]).astype(np.float32)
        heat, _ = grad_cam(model, x, pred[idx])
        masks = np.stack([leaf_mask(tf.constant(im)).numpy()[..., 0] for im in x])
        return x.astype(np.uint8), heat, [leaf_focus_score(h, m) for h, m in zip(heat, masks)]

    # Dataset-level summary of where the model looks (class-balanced sample).
    sample = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(8, (y == c).sum()), replace=False) for c in np.unique(y)])
    _, _, focus_all = render(sample)
    mask_area = float(np.mean([leaf_mask(tf.constant(_img(paths[i], size).astype(np.float32))).numpy().mean() for i in sample]))
    save_json({"run": run, "n": int(len(sample)), "mean_leaf_focus": float(np.mean(focus_all)),
               "median_leaf_focus": float(np.median(focus_all)), "mean_leaf_mask_area": mask_area},
              _tables(cfg) / "gradcam_focus.json")

    fig, axes = plt.subplots(4, n, figsize=(n * 3.2, 15.2))
    for block, (idx, title_color) in enumerate(((ok, PALETTE["dark"]), (bad, PALETTE["danger"]))):
        if len(idx) == 0:
            continue
        imgs, heat, focus = render(idx)
        for j in range(n):
            a_img, a_cam = axes[2 * block, j], axes[2 * block + 1, j]
            for a in (a_img, a_cam):
                a.set_xticks([]), a.set_yticks([]), a.grid(False)
            if j >= len(idx):
                a_img.axis("off"), a_cam.axis("off")
                continue
            i = idx[j]
            a_img.imshow(imgs[j])
            a_cam.imshow(overlay(imgs[j], heat[j]))
            t = pretty_class(classes[y[i]])[:36]
            p = pretty_class(classes[pred[i]])[:36]
            a_img.set_title(f"true: {t}" if block == 0 else f"true: {t}\npred: {p}", fontsize=9, color=title_color,
                            fontweight="normal")
            a_cam.set_xlabel(f"conf {conf[i]:.2f} | on-leaf {focus[j] * 100:.0f}%", fontsize=10)
        axes[2 * block, 0].set_ylabel("correct" if block == 0 else "failure", fontsize=14, color=title_color)
        axes[2 * block + 1, 0].set_ylabel("Grad-CAM", fontsize=14)
    fig.suptitle(f"Grad-CAM of the selected model: correct predictions (top) and most confident failures (bottom)\n"
                 f"mean share of attention on the leaf: {np.mean(focus_all) * 100:.0f}% "
                 f"(leaf covers {mask_area * 100:.0f}% of the image)", fontsize=16, fontweight="bold")
    fig.tight_layout(h_pad=2.2)
    return savefig(fig, cfg, "12_gradcam.png")


# ------------------------------------------------------------------ fig 13: leakage
def _matched_leak(cfg: dict, run: str) -> dict:
    """Error on test images WITH vs WITHOUT an augmented sibling in the training set, with the 'without'
    group re-weighted to the class mix of the 'with' group (direct standardisation). Classes differ in
    how much they were augmented, so the raw comparison would mix the leakage effect with class difficulty."""
    test = D.load_splits(cfg, "original")["test"]
    y, probs, paths = _preds(cfg, run, calibrated=False)
    assert (paths == test["path"].to_numpy()).all(), "split file and saved predictions are out of sync"
    df = test.assign(correct=probs.argmax(1) == y)
    g = df.groupby(["y", "leak_in_train_subset"])["correct"].agg(["mean", "size"]).unstack().dropna()
    w = g[("size", True)]
    return {"err_leaked_pct": 100 * (1 - (g[("mean", True)] * w).sum() / w.sum()),
            "err_clean_matched_pct": 100 * (1 - (g[("mean", False)] * w).sum() / w.sum()),
            "err_clean_raw_pct": 100 * (1 - df.loc[~df.leak_in_train_subset, "correct"].mean()),
            "n_leaked": int(w.sum()), "n_clean": int(g[("size", False)].sum()), "n_classes_compared": int(len(g))}


def fig_leakage_comparison(cfg: dict, comp: pd.DataFrame) -> str | None:
    std = comp[comp.aug == "standard"]
    if not {"safe", "original"} <= set(std.split):
        return None
    wide = std.pivot_table(index="model", columns="split", values=["accuracy", "macro_f1"]).dropna()
    order = [m for m in ("baseline", "cnn", "mobilenetv3s", "mobilenetv2") if m in wide.index]
    rows = []
    for m in order:
        run = std[(std.model == m) & (std.split == "original")].run.iloc[0]
        rows.append({"model": m, "acc_original": wide.loc[m, ("accuracy", "original")], "acc_safe": wide.loc[m, ("accuracy", "safe")],
                     "f1_original": wide.loc[m, ("macro_f1", "original")], "f1_safe": wide.loc[m, ("macro_f1", "safe")],
                     "error_original_pct": 100 * (1 - wide.loc[m, ("accuracy", "original")]),
                     "error_safe_pct": 100 * (1 - wide.loc[m, ("accuracy", "safe")]), **_matched_leak(cfg, run)})
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(_tables(cfg) / "leakage_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7.4))
    x, w = np.arange(len(tab)), 0.38
    names = [MODEL_LABELS[m] for m in tab.model]

    def bars(ax, left, right, c_left, c_right, lab_left, lab_right):
        for vals, off, color, lab in ((left, -w / 2, c_left, lab_left), (right, w / 2, c_right, lab_right)):
            for b in ax.bar(x + off, vals, w, color=color, label=lab):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=12)
        ax.set_xticks(x, names)
        ax.set_ylim(0, max(max(left), max(right)) * 1.32)
        ax.legend(loc="upper right")

    bars(axes[0], tab.error_original_pct, tab.error_safe_pct, PALETTE["secondary"], PALETTE["primary"],
         "original Kaggle split (leaky)", "leakage-safe group split")
    axes[0].set_ylabel("Test error (%)  - lower is better")
    axes[0].set_title("Same models, same training size: error by split protocol")
    bars(axes[1], tab.err_leaked_pct, tab.err_clean_matched_pct, PALETTE["danger"], PALETTE["accent"],
         "test image HAS an augmented sibling in the training set", "NO sibling in training (same class mix)")
    axes[1].set_ylabel("Test error (%) on Kaggle valid")
    axes[1].set_title(f"Inside the original split: with vs without a sibling in training\n"
                      f"(n = {int(tab.n_leaked.iloc[0])} with sibling, {int(tab.n_classes_compared.iloc[0])} classes compared)", fontsize=14)
    fig.suptitle("Effect of train/valid leakage on the reported performance", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "13_leakage_safe_vs_original.png")


# ------------------------------------------------------------------ fig 14: domain gap
STRESS_ORDER = ["clean", "dark", "bright", "warm_light", "blur", "small_offcentre", "background_clutter", "combined"]
STRESS_LABELS = ["clean\ntest set", "darker", "brighter", "warm\nlight", "blur", "small,\noff-centre", "cluttered\nbackground", "combined"]


def fig_stress_examples(cfg: dict) -> str:
    """What the stress conditions look like (one test leaf under every condition)."""
    import tensorflow as tf

    size = cfg["p"]["img_size"]
    test = D._subsample(D.load_splits(cfg, "safe")["test"], 1, cfg["seed"] + 5).head(8)  # noqa: SLF001
    stressors, clutter = E.make_stressors(size)
    x = np.stack([_img(p, size) for p in test.path]).astype(np.float32)
    xt = tf.constant(x)
    fig, axes = plt.subplots(2, len(STRESS_ORDER), figsize=(len(STRESS_ORDER) * 2.3, 5.6))
    for j, (name, lab) in enumerate(zip(STRESS_ORDER, STRESS_LABELS)):
        if name == "background_clutter":
            out = clutter(xt, 0)[0]
        elif name == "combined":
            warm = tf.stack([stressors["warm_light"](im, 0)[0] for im in xt])
            out = tf.stack([stressors["blur"](im, 0)[0] for im in clutter(warm, 0)[0]])
        elif stressors[name] is None:
            out = xt
        else:
            out = tf.stack([stressors[name](im, 0)[0] for im in xt])
        for i in range(2):
            ax = axes[i, j]
            ax.imshow(np.clip(out[i + 1].numpy(), 0, 255).astype(np.uint8))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        axes[0, j].set_title(lab, fontsize=12, fontweight="normal")
    fig.suptitle("Stress conditions used as a controlled proxy for field photos", fontsize=16, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "14b_stress_examples.png")


def fig_domain_gap(cfg: dict, comp: pd.DataFrame, run: str) -> str:
    stress = pd.read_csv(_tables(cfg) / "stress_test.csv") if (_tables(cfg) / "stress_test.csv").exists() else pd.DataFrame()
    own_json = _tables(cfg) / "own_photos_metrics_tflite.json"
    own_csv = _tables(cfg) / "own_photos_predictions_tflite.csv"
    has_own = own_json.exists() and own_csv.exists()
    fig = plt.figure(figsize=(18, 11.5 if has_own else 7.6))
    gs = fig.add_gridspec(2 if has_own else 1, 6, height_ratios=[1, 0.72] if has_own else [1])
    ax = fig.add_subplot(gs[0, :4])
    if not stress.empty:
        runs = [r for r in comp[(comp.split == "safe") & comp.model.isin(E.NEURAL)].run if r in set(stress.run)]
        arch = load_json(_runs(cfg) / run / "run_info.json")["model"]
        runs = [r for r in runs if r.startswith(arch)] or runs
        x, w = np.arange(len(STRESS_ORDER)), 0.8 / max(1, len(runs))
        for k, r in enumerate(sorted(runs, key=lambda s: "robust" in s)):
            s = stress[stress.run == r].set_index("condition").reindex(STRESS_ORDER)
            color = PALETTE["primary"] if "robust" in r else PALETTE["secondary"]
            bars = ax.bar(x + (k - (len(runs) - 1) / 2) * w, 100 * s.accuracy, w, color=color,
                          label=("robust (field-style) augmentation" if "robust" in r else "standard augmentation"))
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}", ha="center", fontsize=11)
        ax.set_xticks(x, STRESS_LABELS)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.set_title("Synthetic domain shift on the test set (proxy, not real photos)")

    ax = fig.add_subplot(gs[0, 4:])
    val_acc = float(comp.loc[comp.run == run, "accuracy"].iloc[0])
    names, vals, cols = ["dataset\ntest set"], [100 * val_acc], [PALETTE["primary"]]
    if has_own:
        own = load_json(own_json)
        names += ["own photos\n(top-1)", "own photos\n(top-3)"]
        vals += [100 * own["accuracy"], 100 * own["top3_accuracy"]]
        cols += [PALETTE["danger"], PALETTE["secondary"]]
        alt_json = _tables(cfg) / "own_photos_metrics_alt.json"
        if alt_json.exists():  # the other augmentation variant of the same architecture
            alt = load_json(alt_json)
            names += ["own photos\n(top-1)\n" + ("robust aug." if "robust" in alt.get("run", "") else "standard aug.")]
            vals += [100 * alt["accuracy"]]
            cols += [PALETTE["accent"]]
    bars = ax.bar(names, vals, color=cols, width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", fontsize=13)
    ax.set_ylim(0, 110), ax.set_ylabel("Accuracy (%)")
    if has_own:
        ax.set_title(f"Lab vs real world (own photos: n={own['n']}, {len(own['classes_present'])} classes)", fontsize=14)
    else:
        ax.set_title("Lab vs real world", fontsize=14)
        ax.text(0.98, 0.5, "No own photos yet.\nAdd images to\ndata/own_photos/<class>/\nand run `make own`\nto fill this panel.",
                transform=ax.transAxes, ha="right", va="center", fontsize=13, color=PALETTE["danger"],
                bbox={"facecolor": "white", "edgecolor": PALETTE["danger"], "boxstyle": "round,pad=0.5"})
        ax.set_xlim(-0.6, 2.4)
    if has_own:
        preds = pd.read_csv(own_csv)
        show = pd.concat([preds[preds.correct].head(3), preds[~preds.correct].head(3)]).head(6)
        for j, (_, r) in enumerate(show.iterrows()):
            a = fig.add_subplot(gs[1, j])
            a.imshow(_img(r.path, 256))
            a.set_xticks([]), a.set_yticks([]), a.grid(False)
            a.set_title(f"true: {pretty_class(r.label)[:34]}\npred: {pretty_class(r.pred)[:34]} ({r.confidence:.2f})",
                        fontsize=10, fontweight="normal", color=PALETTE["dark"] if r.correct else PALETTE["danger"])
    fig.suptitle("Domain gap: PlantVillage lab photos vs field conditions", fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "14_domain_gap.png")


# ------------------------------------------------------------------ fig 15: export verification
def fig_export(cfg: dict) -> str | None:
    path = _tables(cfg) / "export_verification.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    colors = [PALETTE["neutral"]] + [PALETTE["primary"]] * (len(df) - 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.6))
    for ax, col, title, fmt in ((axes[0], "size_mb", "File size (MB)", "{:.2f}"),
                                (axes[1], "latency_ms_1thread", "CPU latency, 1 thread (ms / image)", "{:.1f}"),
                                (axes[2], "top1_agreement_pct", "Top-1 agreement with Keras (%)", "{:.2f}")):
        bars = ax.bar(df.format, df[col], color=colors)
        for b, v in zip(bars, df[col]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.set_xticks(range(len(df)), [f.replace(" (reference)", "\n(reference)").replace("TFLite ", "TFLite\n") for f in df.format], fontsize=11)
    axes[2].set_ylim(max(0, df.top1_agreement_pct.min() - 6), 101.5)
    lo = axes[2].get_ylim()[0]
    for i, r in df.iterrows():
        axes[2].text(i, lo + 0.02 * (101.5 - lo), f"max |Δp| {r.max_abs_diff:.1e}  ·  accuracy {100 * r.accuracy:.1f}%", ha="center",
                     va="bottom", rotation=90, fontsize=10.5, color="white")
    fig.suptitle(f"Export verification on {int(df.n_verify.iloc[0])} test images: exported models vs the Keras original",
                 fontsize=18, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "15_export_verification.png")


# ------------------------------------------------------------------ optional: autoencoder view
def fig_autoencoder(cfg: dict) -> str | None:
    run = _runs(cfg) / f"autoencoder_safe{cfg['p']['suffix']}"
    if not (run / "embeddings_test.npz").exists():
        return None
    import keras
    from sklearn.manifold import TSNE

    z = np.load(run / "embeddings_test.npz", allow_pickle=True)
    ae = keras.saving.load_model(run / "model.keras", compile=False)
    classes = D.class_names(cfg)
    err, paths, y = z["recon_error"], z["paths"], z["y"]
    worst, typical = np.argsort(-err)[:6], np.argsort(np.abs(err - np.median(err)))[:6]
    fig = plt.figure(figsize=(18, 9.5))
    gs = fig.add_gridspec(4, 10)
    for block, (idx, name) in enumerate(((typical, "typical"), (worst, "highest error"))):
        x = np.stack([_img(paths[i], 64) for i in idx]).astype(np.float32)
        rec = ae.predict(x, verbose=0)
        for j in range(6):
            for i, im in enumerate((x[j].astype(np.uint8), (rec[j] * 255).astype(np.uint8))):
                a = fig.add_subplot(gs[2 * block + i, j])
                a.imshow(im), a.set_xticks([]), a.set_yticks([]), a.grid(False)
                if j == 0:
                    a.set_ylabel(f"{name}\n{'input' if i == 0 else 'reconstruction'}", fontsize=11)
                if i == 0:
                    a.set_title(f"MSE {err[idx[j]]:.4f}", fontsize=10, fontweight="normal")
    ax = fig.add_subplot(gs[:, 6:])
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=cfg["seed"]).fit_transform(z["z"])
    plants = np.array([pretty_class(classes[i]).split(":")[0] for i in y])
    for k, pl in enumerate(sorted(set(plants))):
        m = plants == pl
        ax.scatter(xy[m, 0], xy[m, 1], s=16, color=plt.get_cmap("tab20")(k % 20), label=pl, alpha=0.8)
    ax.legend(fontsize=8.5, ncol=2, loc="best")
    ax.set_title("t-SNE of autoencoder latent vectors (by species)", fontsize=13)
    ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Optional: convolutional autoencoder, reconstructions and unsupervised embedding", fontsize=17, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, cfg, "17_autoencoder.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    set_seed(cfg["seed"])
    set_plot_style()
    fig_pipeline(cfg)
    comp_path = _tables(cfg) / "model_comparison.csv"
    if not comp_path.exists():
        print("[figures] model_comparison.csv missing - run `make eval` first (only the pipeline diagram was drawn).")
        return 1
    comp = pd.read_csv(comp_path)
    run = load_json(_tables(cfg) / "model_selection.json")["deployed_run"]
    fig_training_curves(cfg, comp)
    fig_training_curves(cfg, comp, standard_only=True)
    fig_model_comparison(cfg, comp)
    fig_confusion(cfg, run)
    fig_per_class_f1(cfg, run)
    fig_confidence(cfg, run)
    fig_gradcam(cfg, run)
    fig_leakage_comparison(cfg, comp)
    fig_stress_examples(cfg)
    fig_domain_gap(cfg, comp, run)
    fig_export(cfg)
    fig_autoencoder(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
