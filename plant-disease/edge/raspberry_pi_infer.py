#!/usr/bin/env python3
"""Stand-alone TFLite inference for Raspberry Pi (or any Linux/macOS CPU). No TensorFlow needed.

Setup on the Pi (Raspberry Pi OS 64-bit, Python 3.9-3.11):
    python3 -m venv ~/plantdoc && source ~/plantdoc/bin/activate
    pip install numpy pillow ai-edge-litert        # or: pip install tflite-runtime
    # copy edge/raspberry_pi_infer.py, models/plant_disease.tflite and models/labels.json to the Pi

Usage:
    python raspberry_pi_infer.py --image leaf.jpg                      # classify one photo
    python raspberry_pi_infer.py --image-dir photos/ --csv out.csv     # classify a folder
    python raspberry_pi_infer.py --benchmark 200 --threads 4           # latency benchmark
    python raspberry_pi_infer.py --camera                              # Pi camera (needs picamera2)

Input contract (same as the app): RGB float32 in 0..255, centre-cropped to a square and resized to
the model's input size; the normalisation layer is inside the model.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = next((p for p in (HERE / "plant_disease.tflite", HERE.parent / "models" / "plant_disease.tflite") if p.exists()),
                     HERE / "plant_disease.tflite")
LOW_CONFIDENCE = 0.60


def make_interpreter(model_path: Path, threads: int):
    try:
        from ai_edge_litert.interpreter import Interpreter
        backend = "LiteRT"
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
            backend = "tflite-runtime"
        except ImportError:
            from tensorflow.lite import Interpreter  # full TensorFlow as a last resort
            backend = "tensorflow.lite"
    it = Interpreter(model_path=str(model_path), num_threads=threads)
    it.allocate_tensors()
    return it, backend


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    im = ImageOps.exif_transpose(image).convert("RGB")
    side = min(im.size)
    left, top = (im.width - side) // 2, (im.height - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32)[None]


def classify(it, x: np.ndarray) -> tuple[np.ndarray, float]:
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    t0 = time.perf_counter()
    it.set_tensor(inp["index"], x)
    it.invoke()
    probs = it.get_tensor(out["index"])[0]
    return probs, (time.perf_counter() - t0) * 1000


def report(name: str, probs: np.ndarray, labels: list[str], ms: float) -> tuple[str, float]:
    order = np.argsort(-probs)[:3]
    print(f"\n{name}  ({ms:.1f} ms)")
    for rank, i in enumerate(order, 1):
        print(f"  {rank}. {labels[i]:55s} {probs[i] * 100:5.1f}%")
    if probs[order[0]] < LOW_CONFIDENCE:
        print(f"  ! low confidence (< {LOW_CONFIDENCE:.0%}): retake the photo - one leaf, close up, even light")
    return labels[order[0]], float(probs[order[0]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--labels", type=Path, default=None, help="labels.json (default: next to the model)")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--image-dir", type=Path)
    ap.add_argument("--csv", type=Path, help="write folder predictions to this CSV")
    ap.add_argument("--camera", action="store_true", help="capture one frame with picamera2")
    ap.add_argument("--benchmark", type=int, default=0, metavar="N", help="time N inferences on random input")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    if not args.model.exists():
        print(f"Model not found: {args.model}\nCopy models/plant_disease.tflite next to this script or pass --model.")
        return 2
    labels_path = args.labels or args.model.with_name("labels.json")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["class_names"]
    it, backend = make_interpreter(args.model, args.threads)
    size = int(it.get_input_details()[0]["shape"][1])
    assert int(it.get_output_details()[0]["shape"][-1]) == len(labels), "labels.json does not match the model"
    print(f"model={args.model.name} ({args.model.stat().st_size / 1e6:.2f} MB) backend={backend} input={size}x{size} "
          f"threads={args.threads} machine={platform.machine()} python={platform.python_version()}")

    if args.benchmark:
        x = (np.random.default_rng(0).random((1, size, size, 3)) * 255).astype(np.float32)
        for _ in range(10):
            classify(it, x)
        times = [classify(it, x)[1] for _ in range(args.benchmark)]
        q = statistics.quantiles(times, n=20)
        print(f"latency over {args.benchmark} runs: median {statistics.median(times):.1f} ms, mean {statistics.mean(times):.1f} ms, "
              f"p95 {q[18]:.1f} ms, min {min(times):.1f} ms  ->  {1000 / statistics.median(times):.1f} images/s")

    if args.image:
        probs, ms = classify(it, preprocess(Image.open(args.image), size))
        report(args.image.name, probs, labels, ms)

    if args.image_dir:
        files = sorted(p for p in args.image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        rows, correct, known = [], 0, 0
        for f in files:
            probs, ms = classify(it, preprocess(Image.open(f), size))
            pred, conf = report(str(f.relative_to(args.image_dir)), probs, labels, ms)
            truth = f.parent.name if f.parent.name in labels else ""   # <class_name>/photo.jpg layout
            known += bool(truth)
            correct += truth == pred
            rows.append({"file": str(f), "true": truth, "pred": pred, "confidence": round(conf, 4), "ms": round(ms, 2)})
        if known:
            print(f"\naccuracy on {known} labelled images: {100 * correct / known:.1f}%")
        if args.csv and rows:
            with open(args.csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"wrote {args.csv}")

    if args.camera:
        try:
            from picamera2 import Picamera2
        except ImportError:
            print("picamera2 is not installed: sudo apt install -y python3-picamera2 (and create the venv with --system-site-packages)")
            return 3
        cam = Picamera2()
        cam.configure(cam.create_still_configuration(main={"size": (1024, 1024), "format": "RGB888"}))
        cam.start()
        time.sleep(1.5)  # let exposure settle
        frame = cam.capture_array()
        cam.stop()
        probs, ms = classify(it, preprocess(Image.fromarray(frame), size))
        report("camera frame", probs, labels, ms)

    if not (args.benchmark or args.image or args.image_dir or args.camera):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
