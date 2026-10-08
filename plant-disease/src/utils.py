"""Shared helpers: config loading, seeding, version logging, JSON I/O and the common plot style."""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # must be set before TensorFlow is imported

ROOT = Path(__file__).resolve().parents[1]

# One palette for every figure in the report and slides.
PALETTE = {
    "primary": "#2E7D32",    # leaf green
    "secondary": "#F9A825",  # amber
    "accent": "#1565C0",     # blue
    "danger": "#C62828",     # red
    "neutral": "#546E7A",    # blue-grey
    "light": "#A5D6A7",
    "dark": "#1B5E20",
}
MODEL_COLORS = {
    "baseline": "#546E7A",
    "cnn": "#F9A825",
    "mobilenetv2": "#2E7D32",
    "mobilenetv3s": "#1565C0",
    "autoencoder": "#6A1B9A",
}
MODEL_LABELS = {
    "baseline": "HOG+colour SVM",
    "cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "mobilenetv3s": "MobileNetV3-Small",
}


def load_config(profile: str | None = None, path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load configs/config.yaml and merge the selected profile into a flat `cfg["p"]` dict."""
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    profile = profile or os.environ.get("PROFILE") or cfg["profile"]
    if profile not in cfg["profiles"]:
        raise KeyError(f"Unknown profile '{profile}'. Available: {list(cfg['profiles'])}")
    cfg["profile"] = profile
    cfg["p"] = cfg["profiles"][profile]
    global FIG_LANG
    FIG_LANG = cfg.get("figure_language", "en")
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}
    if os.environ.get("PLANTDOC_OWN_PHOTOS"):  # tests point this at a stand-in folder
        cfg["paths"]["own_photos"] = os.environ["PLANTDOC_OWN_PHOTOS"]
    if cfg["p"]["suffix"]:
        # Every profile other than the default one (smoke, gpu, full) writes to its own folders, so
        # its splits, tables, figures and report never overwrite the cpu_small results.
        cfg["paths"]["figures"] = str(ROOT / "reports" / profile / "figures")
        cfg["paths"]["tables"] = str(ROOT / "reports" / profile / "tables")
        cfg["paths"]["interim"] = str(ROOT / "data" / f"interim_{profile}")
    for key in ("interim", "models", "runs", "figures", "tables"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and TensorFlow (if importable) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        for gpu in tf.config.list_physical_devices("GPU"):
            try:  # do not grab the whole GPU memory up front (shared desktops, 8 GB cards)
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass  # already initialised
    except ImportError:
        pass


def versions() -> dict[str, str]:
    """Versions of everything that can change results; stored next to each run."""
    out = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": str(os.cpu_count()),
    }
    for mod in ("numpy", "pandas", "sklearn", "skimage", "tensorflow", "keras", "onnx", "onnxruntime",
                "tf2onnx", "PIL", "streamlit", "matplotlib"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001 - optional dependency
            out[mod] = "not installed"
    try:
        import tensorflow as tf

        out["gpu"] = str([d.name for d in tf.config.list_physical_devices("GPU")] or "none")
    except Exception:  # noqa: BLE001
        out["gpu"] = "unknown"
    return out


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):  # noqa: D102
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, cls=_NumpyEncoder)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@contextmanager
def timer(name: str):
    t0 = time.time()
    yield
    print(f"[timer] {name}: {time.time() - t0:.1f}s", flush=True)


def run_dir(cfg: dict, model: str, split: str, aug: str = "standard") -> Path:
    """models/runs/<model>_<split>[_robust][_smoke]"""
    name = f"{model}_{split}" + ("" if aug == "standard" else f"_{aug}") + cfg["p"]["suffix"]
    d = Path(cfg["paths"]["runs"]) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


FIG_LANG = "en"  # set from the config (figure_language) by load_config()


def pretty_class(name: str, lang: str | None = None, full: bool = False) -> str:
    """'Tomato___Early_blight' -> 'Tomato: Early blight' (or the Hungarian name when lang == 'hu').
    full=True keeps long Hungarian names unabbreviated (used in running text, not in figures)."""
    if (lang or FIG_LANG) == "hu":
        from .i18n import class_name_hu

        hu = class_name_hu(name, full)
        if hu:
            return hu
    plant, _, cond = name.partition("___")
    plant = plant.replace("_", " ").replace(",", "").strip()
    cond = cond.replace("_", " ").strip()
    return f"{plant}: {cond}"


def set_plot_style() -> None:
    """Consistent, slide-readable matplotlib style. All figures are saved at 300 dpi."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 13,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.prop_cycle": matplotlib.cycler(color=[PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"],
                                                    PALETTE["danger"], PALETTE["neutral"], "#6A1B9A"]),
        "font.family": "DejaVu Sans",
    })


def savefig(fig, cfg: dict, name: str) -> str:
    import matplotlib.pyplot as plt

    from .i18n import localize_figure, write_misses

    localize_figure(fig, cfg.get("figure_language", "en"))
    write_misses(cfg["paths"]["tables"])
    path = Path(cfg["paths"]["figures"]) / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figure] {path.relative_to(ROOT)}", flush=True)
    return str(path)
