# PlantDoc — plant-leaf disease classification from photos



End-of-semester project for *Introduction to Machine Learning Lab* (Óbuda University).
A photo of a leaf goes in; the plant species and disease (38 classes, 14 species) come out, on a
phone-sized model. The project covers the full course pipeline: data collection → data processing →
three model families → performance analysis → packaging → device-style testing → app.

> **This README is generated** (`make report`) from `reports/templates/README.template.md`; every
> number below is injected from the metric files in `reports/tables/` and `models/runs/`.
> The Hungarian report is `reports/report.pdf` / `.docx` / `.md`, the slides `reports/slides.pptx`.

## Results in one screen

Profile `cpu_small` (laptop CPU, no GPU): 128×128 px input, 300 training images per class
(11,400 images), test set = **leakage-safe hold-out** of 13,136 images.

| Model | Accuracy (%) | Macro-F1 (%) | Top-3 (%) | Top-5 (%) | Params | Size (MB) | Latency (ms, 1 thread) | Train (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG+colour SVM | 90.7 | 90.7 | 97.9 | 99.0 | 2,487,676 | 14.68 | 39.0 | 5 |
| Custom CNN | 95.3 | 95.3 | 99.6 | 99.9 | 158,758 | 0.64 | 9.1 | 50 |
| MobileNetV3-Small | 95.7 | 95.6 | 99.5 | 99.8 | 961,046 | 3.82 | 1.1 | 17 |
| MobileNetV3-Small + robust aug. | 92.3 | 92.2 | 98.8 | 99.6 | 961,046 | 3.82 | 1.2 | 16 |
| MobileNetV2 | 96.7 | 96.7 | 99.8 | 99.9 | 2,306,662 | 9.06 | 4.9 | 33 |
| MobileNetV2 + robust aug. | 94.1 | 94.0 | 99.4 | 99.9 | 2,306,662 | 9.06 | 4.9 | 40 |

* **Deployed model:** MobileNetV2 (standard augmentation), run `mobilenetv2_safe` —
  accuracy **96.7 %**, macro-F1 **96.7 %**, top-3 99.8 %, 9.06 MB as TFLite,
  4.9 ms per image on one CPU thread. Chosen by an explicit rule (within 1 pp macro-F1 of the best
  model → lowest latency), not by accuracy alone: see `src/evaluate.py: select_model`.
* **Leakage finding:** 61.8 % of the Kaggle `valid` images are flipped/rotated copies of a photo that is also
  in `train`, and 33 of the 33 images in the Kaggle `test` folder are near-duplicates of train/valid images.
  Effect, same models and same training-set size (at this reduced scale only 19.5 % of the test images actually
  have a sibling among the training images used, so the overall numbers barely move; the within-split comparison isolates the effect):

| Model | Error, original Kaggle split (%) | Error, leakage-safe split (%) | Error on test images WITH a sibling in train (%) | Error WITHOUT a sibling, same class mix (%) |
|---|---:|---:|---:|---:|
| HOG+colour SVM | 8.30 | 9.33 | 5.07 | 8.90 |
| Custom CNN | 4.75 | 4.65 | 2.68 | 4.29 |
| MobileNetV3-Small | 4.50 | 4.33 | 2.10 | 4.68 |
| MobileNetV2 | 3.32 | 3.29 | 1.69 | 3.92 |

* **Domain gap:** own-photo evaluation — **not done yet** - `data/own_photos/` is empty, so the real-world accuracy is unknown.
  Controlled proxy (synthetic shifts applied to test images), deployed architecture:

| Condition | Standard augmentation (%) | Robust augmentation (%) |
|---|---:|---:|
| clean | 96.7 | 94.5 |
| dark | 91.2 | 92.2 |
| bright | 94.4 | 93.1 |
| warm light | 95.9 | 93.0 |
| blur | 54.8 | 88.1 |
| small offcentre | 73.2 | 63.7 |
| background clutter | 79.5 | 88.0 |
| combined | 44.6 | 81.4 |

* **Export:** TFLite and ONNX verified against the Keras model on 1,140 test images:

| Format | Size (MB) | Latency, 1 thread (ms) | Accuracy (%) | Top-1 agreement with Keras (%) | Max abs. prob. diff | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Keras (reference) | 25.71 | 16.8 | 96.9 | 100.00 | 0.0e+00 | TensorFlow 2.16.2 |
| TFLite float32 | 9.06 | 5.0 | 96.9 | 100.00 | 1.7e-05 | LiteRT |
| TFLite fp16 | 4.56 | 4.9 | 96.8 | 99.82 | 5.1e-02 | LiteRT |
| TFLite dynamic | 2.55 | 6.3 | 96.2 | 98.95 | 4.3e-01 | LiteRT |
| TFLite int8 | 2.76 | 2.7 | 91.9 | 92.37 | 9.9e-01 | LiteRT |
| ONNX | 9.13 | 4.9 | 96.9 | 100.00 | 7.4e-06 | onnxruntime |

All figures: `reports/figures/` (300 dpi). All tables: `reports/tables/`.

## Honest limitations (read before quoting the numbers)

* **Reduced-scale training.** No GPU was available, so models were trained on 300 images per class at
  128 px for a few epochs (settings in `configs/config.yaml`, profile `cpu_small`). The `full` profile
  (224 px, all images, more epochs) exists but **was not run**.
* **Leakage-safe is not leak-proof.** The split groups augmented copies and near-duplicates of one photo, but PlantVillage
  often contains several different photos of the *same leaf / same session*; those can still straddle the split.
* **Lab photos.** PlantVillage images have plain backgrounds. Expect clearly lower accuracy on field photos; the stress test is a
  proxy, only your own photos measure the real gap.
* **Own photos:** **not done yet** - `data/own_photos/` is empty, so the real-world accuracy is unknown.
* **Docker:** verified: image plantdoc-app:latest (274 MB) built; /_stcore/health returned 200 on http://localhost:8501 (checked 2026-10-08 07:17). A test image uploaded through the web UI of the running container gave the same prediction as the local model (runtime in the container: LiteRT).
* **Raspberry Pi:** the script `edge/raspberry_pi_infer.py` was run on this laptop only; no Pi hardware was available.
* **Mobile:** integration notes only (`mobile/README.md`); no Android/iOS build was made or run.
* The app always answers with one of the 38 classes, also for non-leaf images; the low-confidence warning mitigates but does not solve this.

## Setup

Requirements: Python 3.11 (TensorFlow 2.16 has no wheels for Python ≥ 3.13 on Intel macOS), `make`, ~6 GB free disk.

```bash
make setup            # creates .venv and installs pinned requirements.txt
make test             # unit tests on a synthetic stand-in dataset (no download needed)
```

If `python3.11` is missing: `pip install uv && uv python install 3.11 && uv venv --python 3.11 --seed .venv && .venv/bin/pip install -r requirements.txt`.

## Reproduce

```bash
make download         # 2.9 GB, public Kaggle dataset; no account needed (uses the Kaggle CLI if credentials exist)
make all              # data -> eda -> train -> eval -> export -> figures   (profile cpu_small: several hours on a laptop CPU)
make screenshots      # app screenshots with headless Chromium
make notebooks        # executes the five notebooks
make report slides    # Hungarian report (.md/.docx/.pdf), README, slides
```

Quick end-to-end proof on a tiny slice (≈ 15 minutes on a laptop, results are meaningless but every stage runs):

```bash
make all PROFILE=smoke
```

| target | what it does | main outputs |
|---|---|---|
| `make data` | index files, decode-check every image, md5 + perceptual hashes, group duplicates, build both splits | `data/interim/`, `reports/tables/data_quality*.{csv,json}` |
| `make eda` | figures 02–07 | `reports/figures/0[2-7]*.png` |
| `make train` | every model on both split protocols (finished runs are skipped) | `models/runs/<model>_<split>[_robust]/` |
| `make eval` | metrics, size/latency benchmark, stress test, model selection | `reports/tables/model_comparison.csv`, `model_selection.json` |
| `make export` | TFLite (fp32/fp16/dynamic/int8) + ONNX, parity check, own-photo evaluation | `models/plant_disease*.{tflite,onnx}`, `export_verification.csv` |
| `make figures` | figures 01, 08–15, 17 | `reports/figures/` |
| `make own` | re-run export + figures after adding own photos | figure 14, `own_photos_*.{csv,json}` |

Reproducibility: seed 42 everywhere (`src/utils.set_seed`), pinned `requirements.txt`, versions stored in every
`run_info.json` (this run: Python 3.11.17, TensorFlow 2.16.2, Keras 3.15.1, scikit-learn 1.9.1, macOS-26.5.2-x86_64-i386-64bit).
Multi-threaded CPU training is not bit-for-bit deterministic; expect differences in the last decimals.

## Bigger runs on a GPU PC (e.g. RTX 3070 Ti)

The reported results come from the laptop profile `cpu_small`. Two larger profiles are defined in `configs/config.yaml`
and were **not run** (so their run time and results are unknown):

| profile | input | training images | epochs (CNN / transfer head + fine-tune) |
|---|---|---|---|
| `gpu` | 160 px | 1,000 per class | 25 / 4 + 10 |
| `full` | 224 px | all (~61,000 in the leakage-safe split) | 40 / 5 + 20 |

Each non-default profile writes to its own folders (`data/interim_<profile>/`, `models/runs/*_<profile>`,
`models/plant_disease_<profile>.*`, `reports/<profile>/`), so the laptop results are never overwritten.

```bash
# Windows: use WSL2 (Ubuntu). TensorFlow >= 2.11 has no GPU support on native Windows.
git clone <your-repo-url> plant-disease && cd plant-disease
pip install uv && uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt "tensorflow[and-cuda]==2.16.2"
.venv/bin/python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"   # must list the GPU
.venv/bin/python -m playwright install chromium        # only needed for app screenshots / PDF report
make download                                          # the dataset is not in the repository (2.9 GB)
make all PROFILE=gpu                                   # data -> eda -> train -> eval -> export -> figures
scripts/finalize.sh gpu                                # screenshots, notebooks, report, slides -> reports/gpu/
```

Notes: `requirements.txt` was frozen on macOS and has not been installed on Linux by the author - if a pin fails to resolve,
install the core set instead (`tensorflow[and-cuda]==2.16.2 "numpy<2" scikit-learn scikit-image pandas matplotlib pillow pyyaml
streamlit onnx==1.16.2 onnxruntime tf2onnx "protobuf<4" ai-edge-litert nbformat nbconvert ipykernel playwright pytest`).
The generated `reports/<profile>/report.*` reuses the prose written for the laptop run and says so at the top: review the
interpretation against the new numbers. To demo a GPU-trained model: `PLANTDOC_SUFFIX=_gpu make app`.

## Run the app

```bash
make app              # http://localhost:8501  (upload / camera / example images, HU + EN)
make docker           # same app in a container: docker compose up --build -d
scripts/docker_check.sh   # builds, starts, checks the health endpoint, writes reports/tables/docker_check.json
```

The container contains only Streamlit + the LiteRT/ONNX runtime + the exported model (no TensorFlow).

## Edge and mobile

```bash
python edge/raspberry_pi_infer.py --benchmark 200 --threads 4     # latency
python edge/raspberry_pi_infer.py --image app/examples/<file>.jpg # one photo
python edge/raspberry_pi_infer.py --image-dir data/own_photos --csv out.csv
```

On a Raspberry Pi copy `edge/raspberry_pi_infer.py`, `models/plant_disease.tflite` and `models/labels.json`, then
`pip install numpy pillow ai-edge-litert`. Mobile notes: `mobile/README.md`.

## Real-world test set (your own photos)

The evaluation code is ready and skips cleanly while the folder is empty. To measure the real domain gap:

1. Photograph **5–8 classes that are easy to find**. Suggested (folder names must match `models/labels.json`):

   | folder | where to find it |
   |---|---|
   | `Tomato___healthy` | garden / balcony / supermarket tomato plant |
   | `Tomato___Early_blight` or `Tomato___Late_blight` | older lower leaves with brown ringed spots (late summer) |
   | `Apple___healthy` | any apple tree |
   | `Apple___Apple_scab` | apple leaves with olive-brown velvety spots (very common on untreated trees) |
   | `Grape___healthy` | grapevine |
   | `Pepper,_bell___healthy` | pepper plant |
   | `Potato___healthy` | potato plant |
   | `Strawberry___healthy`, `Cherry_(including_sour)___healthy`, `Peach___healthy`, `Raspberry___healthy` | garden |

   Only label a disease if you are reasonably sure of it; healthy leaves of known species are already a valid test.
2. **How many:** at least 10 photos per class (20 is better), of different leaves — not ten shots of one leaf.
3. **How:** for every leaf take two photos:
   * *neutral* — the picked leaf flat on plain paper or a table, daylight, no flash, leaf filling most of the frame
     (this imitates the training data and should work well);
   * *natural* — the leaf on the plant with its real background (this is the realistic case and shows the domain gap).
   Put them in sub-folders if you want to compare, e.g. `Tomato___healthy/neutral/…` and `Tomato___healthy/natural/…`
   (sub-folders are read recursively). Sharp focus, one leaf per photo, JPG/PNG/HEIC all work.
4. Run `make own`, then `make report slides`. Figure 14, the report and the slides pick up the result automatically.

## Repository layout

```
configs/config.yaml        profiles (smoke / cpu_small / full), thresholds, paths
src/                       data.py preprocessing.py losses.py models.py train.py evaluate.py export.py gradcam.py
                           infer.py (light runtime for app/edge), eda.py, figures.py, prepare_data.py,
                           report_values.py + build_report.py (report with injected numbers), utils.py, nbutils.py
notebooks/                 01–05, executed, generated by notebooks/_build_notebooks.py
app/                       streamlit_app.py, disease_info.json (HU/EN), examples/
edge/raspberry_pi_infer.py stand-alone TFLite inference + benchmark
mobile/README.md           Flutter / Android / iOS integration notes (not built)
models/                    labels.json, model_card.json, plant_disease*.tflite / .onnx, runs/
reports/                   report.{md,docx,pdf}, slides.pptx, demo_checklist, qa, figures/, tables/, templates/
scripts/                   train_queue.sh, screenshots.py, docker_check.sh, slides/build_slides.js
tests/                     unit tests (custom loss/activation, grouping, pipelines) on synthetic data
```

## Data and licence note

Dataset: Kaggle *New Plant Diseases Dataset (Augmented)* by Samir Bhattarai (`vipoooool/new-plant-diseases-dataset`),
derived from PlantVillage (Hughes & Salathé, 2015). The data is not redistributed here except for a handful of example
images in `app/examples/` used by the demo. `data/` is git-ignored.
