"""Lightweight inference used by the Streamlit app, the export checks and the own-photo evaluation.

Depends only on numpy + Pillow + ONE runtime (LiteRT / tflite-runtime / TensorFlow Lite / ONNX
Runtime) so it also runs in the slim Docker image and on a Raspberry Pi.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

try:  # iPhones save HEIC by default; optional dependency
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


def load_image(src, img_size: int) -> np.ndarray:
    """Path / file-like / PIL image -> float32 (H, W, 3) in [0, 255].

    Phone photos are not square: fix the EXIF rotation, centre-crop to a square, then resize.
    """
    im = src if isinstance(src, Image.Image) else Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    side = min(im.size)
    left, top = (im.width - side) // 2, (im.height - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((img_size, img_size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32)


class Classifier:
    """Runs models/plant_disease.tflite (preferred) or models/plant_disease.onnx."""

    def __init__(self, model_path: str | Path | None = None, labels_path: str | Path | None = None, threads: int = 2):
        models = ROOT / "models"
        if model_path is None:
            # PLANTDOC_SUFFIX lets tests/screenshots use another profile's export (e.g. "_smoke").
            suffix = os.environ.get("PLANTDOC_SUFFIX", "")
            tfl, onnx = models / f"plant_disease{suffix}.tflite", models / f"plant_disease{suffix}.onnx"
            light_tflite = any(importlib.util.find_spec(m) for m in ("ai_edge_litert", "tflite_runtime"))
            has_ort = importlib.util.find_spec("onnxruntime") is not None
            # Prefer TFLite with a light runtime (Docker, Raspberry Pi). Where only full TensorFlow could
            # run the .tflite (e.g. Intel macOS), the verified-equivalent ONNX file starts ~10x faster.
            order = [tfl, onnx] if light_tflite or not has_ort else [onnx, tfl]
            model_path = next((c for c in order if c.exists()), None)
            if model_path is None:
                raise FileNotFoundError("No exported model in models/ - run `make export` first.")
        self.model_path = Path(model_path)
        meta = json.loads(Path(labels_path or models / "labels.json").read_text(encoding="utf-8"))
        self.class_names: list[str] = meta["class_names"]
        self.backend = None
        if self.model_path.suffix == ".tflite":
            self._init_tflite(threads)
        else:
            self._init_onnx(threads)
        assert self.num_outputs == len(self.class_names), (
            f"model has {self.num_outputs} outputs but labels.json lists {len(self.class_names)} classes")

    # -- backends ---------------------------------------------------------------------------
    def _init_tflite(self, threads: int) -> None:
        try:
            from ai_edge_litert.interpreter import Interpreter
            self.backend = "LiteRT"
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
                self.backend = "tflite-runtime"
            except ImportError:
                import tensorflow as tf

                Interpreter = tf.lite.Interpreter
                self.backend = "tensorflow.lite"
        self._it = Interpreter(model_path=str(self.model_path), num_threads=threads)
        self._it.allocate_tensors()
        self._inp, self._out = self._it.get_input_details()[0], self._it.get_output_details()[0]
        self.img_size = int(self._inp["shape"][1])
        self.num_outputs = int(self._out["shape"][-1])

    def _init_onnx(self, threads: int) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        self._in_name = inp.name
        self.img_size = int(inp.shape[1])
        self.num_outputs = int(self._sess.get_outputs()[0].shape[-1])
        self.backend = "onnxruntime"

    # -- prediction -------------------------------------------------------------------------
    def predict_array(self, x: np.ndarray) -> np.ndarray:
        """x: float32 (N, H, W, 3) in [0, 255] -> probabilities (N, K)."""
        x = np.asarray(x, dtype=np.float32)
        if self.backend == "onnxruntime":
            return np.concatenate([self._sess.run(None, {self._in_name: x[i:i + 1]})[0] for i in range(len(x))])
        out = []
        for img in x:
            self._it.set_tensor(self._inp["index"], img[None])
            self._it.invoke()
            out.append(self._it.get_tensor(self._out["index"])[0].copy())
        return np.asarray(out, dtype=np.float32)

    def predict_paths(self, paths) -> np.ndarray:
        return self.predict_array(np.stack([load_image(p, self.img_size) for p in paths]))

    def top_k(self, image, k: int = 3) -> list[tuple[str, float]]:
        probs = self.predict_array(load_image(image, self.img_size)[None])[0]
        order = np.argsort(-probs)[:k]
        return [(self.class_names[i], float(probs[i])) for i in order]
