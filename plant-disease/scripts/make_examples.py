#!/usr/bin/env python3
"""Copy a few TEST-set images into app/examples/ for the demo's "Examples" tab.

Picks, per chosen class, the un-augmented test image the deployed model is most confident about
(so the examples illustrate the happy path; the low-confidence case comes from real uploads).
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D  # noqa: E402
from src.figures import _preds  # noqa: E402
from src.utils import load_config, load_json  # noqa: E402

WANTED = ["Tomato___Early_blight", "Tomato___healthy", "Apple___Apple_scab", "Apple___healthy", "Grape___Black_rot",
          "Potato___Late_blight", "Pepper,_bell___healthy", "Corn_(maize)___Common_rust_", "Strawberry___Leaf_scorch", "Peach___Bacterial_spot"]


def main() -> int:
    cfg = load_config()
    classes = D.class_names(cfg)
    run = load_json(Path(cfg["paths"]["tables"]) / "model_selection.json")["deployed_run"]
    y, probs, paths = _preds(cfg, run)
    conf, pred = probs.max(1), probs.argmax(1)
    out = ROOT / "app" / "examples"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for label in WANTED:
        c = classes.index(label)
        original = np.array([D.parse_filename(Path(p).name)[1] == "original" for p in paths])
        idx = np.flatnonzero((y == c) & (pred == c) & original)
        if not len(idx):
            continue
        best = idx[np.argmax(conf[idx])]
        name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") + ".jpg"
        shutil.copy(ROOT / paths[best], out / name)
        print(f"[examples] {name:40s} confidence {conf[best]:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
