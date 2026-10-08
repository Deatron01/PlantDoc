# PlantDoc — plant-leaf disease classification from photos

{{note.profile_en}}

End-of-semester project for *Introduction to Machine Learning Lab* (Óbuda University).
A photo of a leaf goes in; the plant species and disease (38 classes, 14 species) come out, on a
phone-sized model. The project covers the full course pipeline: data collection → data processing →
three model families → performance analysis → packaging → device-style testing → app.

> **This README is generated** (`make report`) from `reports/templates/README.template.md`; every
> number below is injected from the metric files in `reports/tables/` and `models/runs/`.
> The Hungarian report is `reports/report.pdf` / `.docx` / `.md`, the slides `reports/slides.pptx`.

## Results in one screen

Profile `{{cfg.profile}}` (laptop CPU, no GPU): {{cfg.img_size}}×{{cfg.img_size}} px input, {{cfg.train_per_class}} training images per class
({{split.safe_train|en}} images), test set = **leakage-safe hold-out** of {{split.safe_test|en}} images.

{{table.model_comparison_en}}

* **Deployed model:** {{best.model_en}} ({{best.aug_en}} augmentation), run `{{best.run}}` —
  accuracy **{{best.acc|en}} %**, macro-F1 **{{best.f1|en}} %**, top-3 {{best.top3|en}} %, {{best.size|en}} MB as TFLite,
  {{best.lat|en}} ms per image on one CPU thread. Chosen by an explicit rule (within {{sel.f1_tol}} pp macro-F1 of the best
  model → lowest latency), not by accuracy alone: see `src/evaluate.py: select_model`.
* **Leakage finding:** {{dq.leak_pct|en}} % of the Kaggle `valid` images are flipped/rotated copies of a photo that is also
  in `train`, and {{dq.kaggle_test_near_dups_of_trainvalid}} of the {{dq.n_kaggle_test}} images in the Kaggle `test` folder are near-duplicates of train/valid images.
  Effect, same models and same training-set size (at this reduced scale only {{split.original_leak_subset_pct|en}} % of the test images actually
  have a sibling among the training images used, so the overall numbers barely move; the within-split comparison isolates the effect):

{{table.leakage_en}}

* **Domain gap:** own-photo evaluation — {{own.status_en}}.
  Controlled proxy (synthetic shifts applied to test images), deployed architecture:

{{table.stress_en}}

* **Export:** TFLite and ONNX verified against the Keras model on {{exp.n|en}} test images:

{{table.export_en}}

All figures: `reports/figures/` (300 dpi). All tables: `reports/tables/`.

## Honest limitations (read before quoting the numbers)

* **Reduced-scale training.** No GPU was available, so models were trained on {{cfg.train_per_class}} images per class at
  {{cfg.img_size}} px for a few epochs (settings in `configs/config.yaml`, profile `cpu_small`). The `full` profile
  ({{cfg.full_img_size}} px, all images, more epochs) exists but **was not run**.
* **Leakage-safe is not leak-proof.** The split groups augmented copies and near-duplicates of one photo, but PlantVillage
  often contains several different photos of the *same leaf / same session*; those can still straddle the split.
* **Lab photos.** PlantVillage images have plain backgrounds. Expect clearly lower accuracy on field photos; the stress test is a
  proxy, only your own photos measure the real gap.
* **Own photos:** {{own.status_en}}.
* **Docker:** {{docker.status_en}}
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

Reproducibility: seed {{cfg.seed}} everywhere (`src/utils.set_seed`), pinned `requirements.txt`, versions stored in every
`run_info.json` (this run: Python {{ver.python}}, TensorFlow {{ver.tf}}, Keras {{ver.keras}}, scikit-learn {{ver.sklearn}}, {{ver.platform}}).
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
