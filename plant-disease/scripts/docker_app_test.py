#!/usr/bin/env python3
"""Functional check of the RUNNING container: upload a test image through the web UI with headless
Chromium, read the prediction back, save a screenshot and append the outcome to docker_check.json.

    scripts/docker_check.sh && python scripts/docker_app_test.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.screenshots import pick_images  # noqa: E402
from src.infer import Classifier  # noqa: E402
from src.utils import load_config, load_json, save_json  # noqa: E402


def main(url: str = "http://localhost:8501") -> int:
    from playwright.sync_api import sync_playwright

    cfg = load_config()
    tables, figs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["figures"])
    image = pick_images(cfg)["high"]
    local = Classifier().top_k(image, 1)[0]  # what the same model file answers outside the container
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 980}, device_scale_factor=2)
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("h1", timeout=120000)
        page.get_by_text("English", exact=True).click()
        page.wait_for_selector("text=Leaf disease classifier")
        page.set_input_files("input[type=file]", image)
        page.wait_for_selector("text=Top-3", timeout=120000)
        page.wait_for_timeout(1500)
        body = page.inner_text("body")
        page.screenshot(path=str(figs / "16e_app_docker.png"), full_page=True)
        browser.close()
    runtime = re.search(r"runtime:\s*(\S+)", body)
    conf = re.search(r"·\s*([\d.]+)%", body)
    result = {"container_runtime": runtime.group(1) if runtime else None,
              "container_top1_confidence_pct": float(conf.group(1)) if conf else None,
              "local_top1": local[0], "local_top1_confidence_pct": round(100 * local[1], 1),
              "prediction_matches_local": bool(conf) and abs(float(conf.group(1)) - 100 * local[1]) < 0.2, "test_image": Path(image).name}
    path = tables / "docker_check.json"
    data = load_json(path) if path.exists() else {}
    data["ui_test"] = result
    save_json(data, path)
    print(result)
    return 0 if result["prediction_matches_local"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
