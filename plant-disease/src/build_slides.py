"""`make slides`: build reports/slides.pptx (Hungarian, speaker notes) from the saved results.

Python prepares the inputs (report values as JSON, down-scaled copies of the figures), then the
pptxgenjs script scripts/slides/build_slides.js writes the deck. Needs Node.js; run
`npm install` once in scripts/slides/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

from .report_values import collect
from .utils import ROOT, load_config, save_json

SLIDE_FIGURES = ["01_pipeline_diagram.png", "03a_sample_grid.png", "03b_healthy_vs_diseased.png", "05b_near_duplicate_pairs.png",
                 "06_preprocessing_augmentation.png", "08b_training_curves_standard.png", "10a_confusion_matrix.png", "10b_top_confusions.png",
                 "12_gradcam.png", "13_leakage_safe_vs_original.png", "14_domain_gap.png", "15_export_verification.png",
                 "16a_app_high_confidence.png", "16b_app_low_confidence.png"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    figs, tables = Path(cfg["paths"]["figures"]), Path(cfg["paths"]["tables"])
    out = figs.parent / "slides.pptx"
    assets = figs.parent / ".slide_assets"
    if not shutil.which("node"):
        print("[slides] Node.js not found - install it, then run `npm install` in scripts/slides/ and `make slides`.")
        return 2
    if not (ROOT / "scripts" / "slides" / "node_modules" / "pptxgenjs").exists():
        subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=ROOT / "scripts" / "slides", check=True)
    values = collect(cfg)
    save_json(values, tables / "report_values.json")
    missing = [f for f in SLIDE_FIGURES if not (figs / f).exists()]
    if missing:
        print(f"[slides] figures missing, cannot build the deck: {missing}")
        return 1
    shutil.rmtree(assets, ignore_errors=True)
    assets.mkdir(parents=True)
    sizes = {}
    for name in SLIDE_FIGURES:  # 300-dpi report figures are far larger than a slide needs
        im = Image.open(figs / name).convert("RGB")
        if name.startswith("16"):  # app screenshots: drop the sidebar and the empty page bottom so the result is readable on a slide
            im = im.crop((int(im.width * 0.215), 0, im.width, min(im.height, int(im.width * 0.62))))
        if im.width > 2000:
            im = im.resize((2000, round(im.height * 2000 / im.width)), Image.Resampling.LANCZOS)
        im.save(assets / name, optimize=True)
        sizes[name] = im.size
    (assets / "sizes.json").write_text(json.dumps(sizes), encoding="utf-8")
    res = subprocess.run(["node", str(ROOT / "scripts" / "slides" / "build_slides.js"), str(tables / "report_values.json"),
                          str(assets), str(out)], cwd=ROOT / "scripts" / "slides")
    shutil.rmtree(assets, ignore_errors=True)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
