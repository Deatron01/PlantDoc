#!/usr/bin/env python3
"""Start the Streamlit app, drive it with headless Chromium (Playwright) and save real screenshots.

Produces reports/figures/16a_app_high_confidence.png, 16b_app_low_confidence.png, 16c_app_start.png
(+ 16d_app_english.png). The uploaded images are picked from the selected model's saved test
predictions: one confidently correct image and the least confident one.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.infer import Classifier  # noqa: E402
from src.utils import load_config, load_json, save_json  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pick_images(cfg: dict) -> dict:
    """Choose demo images using the exported model itself (same code path as the app)."""
    run = load_json(Path(cfg["paths"]["tables"]) / "model_selection.json")["deployed_run"]
    from src.figures import _preds

    y, probs, paths = _preds(cfg, run)  # calibrated, like the exported model
    conf, pred = probs.max(1), probs.argmax(1)
    clf = Classifier()
    thr = cfg["app"]["low_confidence_threshold"]

    def app_conf(p):
        pr = clf.predict_paths([ROOT / p])[0]
        return int(pr.argmax()), float(pr.max())

    wanted = clf.class_names.index("Tomato___Early_blight")
    ranked = paths[np.argsort(-conf * ((pred == y) & (y == wanted)))]
    high = next((p for p in ranked[:200] if app_conf(p)[1] > 0.9), paths[np.argmax(conf)])
    low = next((p for p in paths[np.argsort(conf)][:200] if app_conf(p)[1] < thr - 0.05), paths[np.argmin(conf)])
    return {"high": str(ROOT / high), "low": str(ROOT / low), "run": run,
            "low_true_label": clf.class_names[int(y[list(paths).index(low)])]}


def main() -> int:
    import argparse
    import os

    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    cfg = load_config(ap.parse_args().profile)
    if cfg["p"]["suffix"]:  # non-default profile: point the app at that profile's export
        os.environ["PLANTDOC_SUFFIX"] = cfg["p"]["suffix"]
    figs = Path(cfg["paths"]["figures"])
    picks = pick_images(cfg)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
                             "--server.port", str(port), "--server.address", "127.0.0.1", "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                if urllib.request.urlopen(f"{url}/_stcore/health", timeout=2).status == 200:
                    break
            except Exception:  # noqa: BLE001 - server still starting
                time.sleep(1)
        else:
            print("Streamlit did not start")
            return 1
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 980}, device_scale_factor=2)

            def shot(name: str, upload: str | None, english: bool = False) -> None:
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("h1", timeout=120000)
                if english:
                    page.get_by_text("English", exact=True).click()
                    page.wait_for_selector("text=Leaf disease classifier")
                if upload:
                    page.set_input_files("input[type=file]", upload)
                    page.wait_for_selector("text=Top-3", timeout=60000)
                    page.wait_for_timeout(1500)
                page.wait_for_timeout(800)
                page.screenshot(path=str(figs / name), full_page=True)
                print(f"[screenshot] {(figs / name).relative_to(ROOT)}")

            shot("16c_app_start.png", None)
            shot("16a_app_high_confidence.png", picks["high"])
            shot("16b_app_low_confidence.png", picks["low"])
            shot("16d_app_english.png", picks["high"], english=True)
            body = page.inner_text("body")
            browser.close()
        save_json({**picks, "url_used": url, "english_page_contains_result": "Top-3 predictions" in body},
                  Path(cfg["paths"]["tables"]) / "app_screenshots.json")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
