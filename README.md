<h1 align="center">PlantDoc</h1>

<p align="center">
  Leaf photo in, plant disease out, on a phone-sized model.<br />
  <samp>PYTHON · TENSORFLOW / KERAS · TFLITE · ONNX · STREAMLIT · DOCKER</samp>
</p>

### <samp>01 — WHAT IT IS</samp>

Plant-leaf disease classification from photos. A photo of a leaf goes in; the plant
species and the disease come out (38 classes across 14 species), on a model small enough
for a phone. End-of-semester project for *Introduction to Machine Learning Lab* at Óbuda
University.

It covers the whole course pipeline: data collection, data processing, three model
families, performance analysis, packaging, device-style testing and an app.

### <samp>02 — HEADLINE RESULTS</samp>

- **Deployed model:** MobileNetV2, 96.7 % accuracy and macro-F1 on a leakage-safe hold-out,
  9.06 MB as TFLite, 4.9 ms per image on one CPU thread.
- **Leakage finding:** 61.8 % of the Kaggle `valid` images are flipped or rotated copies of
  a photo that is also in `train`. The project builds its own leakage-safe split and
  measures the difference.
- **Honest about the gap:** the models were trained at reduced scale on a laptop CPU, and
  real-world accuracy on field photos is still unmeasured. The limitations are spelled out
  next to the numbers.

These figures are copied from the generated project README, which is the source of truth
and has the full tables: model comparison, robustness under synthetic shifts, and export
verification across Keras, TFLite and ONNX.

### <samp>03 — WHERE EVERYTHING IS</samp>

Everything lives in [`plant-disease/`](plant-disease/):

- [`plant-disease/README.md`](plant-disease/README.md): setup, how to reproduce, results, limitations, GPU instructions
- [`plant-disease/reports/report.pdf`](plant-disease/reports/report.pdf): the report (Hungarian)
- [`plant-disease/reports/slides.pptx`](plant-disease/reports/slides.pptx): the presentation (Hungarian)

| Path | What it is |
|---|---|
| `plant-disease/src/` | Data pipeline, training, evaluation, export |
| `plant-disease/app/` | Streamlit app |
| `plant-disease/models/` | Trained runs, metrics, and the TFLite / ONNX exports |
| `plant-disease/edge/` | Raspberry Pi inference script |
| `plant-disease/mobile/` | Mobile integration notes |
| `plant-disease/notebooks/`, `plant-disease/tests/` | Notebooks and unit tests |

### <samp>04 — RUN IT</samp>

```bash
cd plant-disease
make setup
make test
```

The dataset is not stored here. `make download` inside `plant-disease/` fetches it.

<br />

<p align="center">
  <a href="https://github.com/Deatron01"><img src="https://raw.githubusercontent.com/Deatron01/Deatron01/main/assets/icon.png" width="56" alt="Dea" /></a><br />
  <sub><i>Little chaos in a quiet mind.</i></sub><br />
  <sub><samp>MORE WORK AT <a href="https://github.com/Deatron01">GITHUB.COM/DEATRON01</a></samp></sub>
</p>
