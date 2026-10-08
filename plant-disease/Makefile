# Plant-leaf disease classification - reproducible pipeline.
#   make setup && make all            full pipeline with the default profile (cpu_small)
#   make all PROFILE=smoke            end-to-end proof in a few minutes on a tiny slice
#   make all PROFILE=full             full-scale settings (GPU recommended)
PROFILE ?= cpu_small
PY      ?= .venv/bin/python
ZIP     := data/raw/kaggle_zip/new-plant-diseases-dataset.zip
RAW     := data/raw/extracted
QUIET   := 2>&1 | grep --line-buffered -v -E "cpu_feature_guard|To enable|I0000|W0000|local_rendezvous|epoch_iterator|data_adapters"

.PHONY: help setup download data eda train eval figures export own app screenshots docker test notebooks report slides all clean-smoke

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup: ## create .venv (Python 3.11) and install pinned requirements
	python3.11 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

download: ## download the Kaggle dataset (public, no account needed) - 2.9 GB
	mkdir -p data/raw/kaggle_zip
	@if [ -f ~/.kaggle/kaggle.json ] || [ -n "$$KAGGLE_KEY" ]; then \
	  $(PY) -m pip install -q kaggle && $(PY) -m kaggle datasets download -d vipoooool/new-plant-diseases-dataset -p data/raw/kaggle_zip; \
	else \
	  curl -L --fail --retry 5 -C - -o $(ZIP) https://www.kaggle.com/api/v1/datasets/download/vipoooool/new-plant-diseases-dataset; \
	fi

$(RAW)/train:
	@test -f $(ZIP) || (echo "Dataset zip missing: run 'make download' (or place the Kaggle zip at $(ZIP))" && exit 1)
	mkdir -p $(RAW)/_tmp
	# The archive contains the dataset twice; only one copy (+ the 33 test images) is extracted.
	unzip -q -o $(ZIP) 'New Plant Diseases Dataset(Augmented)/*' 'test/*' -d $(RAW)/_tmp
	mv "$(RAW)/_tmp/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train" $(RAW)/train
	mv "$(RAW)/_tmp/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/valid" $(RAW)/valid
	mv $(RAW)/_tmp/test/test $(RAW)/test_flat
	rm -rf $(RAW)/_tmp

data: $(RAW)/train ## index + quality scan + duplicate grouping + both split protocols
	$(PY) -m src.prepare_data --profile $(PROFILE) $(QUIET)

eda: ## EDA and data-quality figures (02-07) and tables
	$(PY) -m src.eda --profile $(PROFILE) $(QUIET)

train: ## train every model on both split protocols (finished runs are skipped)
	scripts/train_queue.sh $(PROFILE)

eval: ## aggregate metrics, benchmark latency/size, stress test, select the deployment model
	$(PY) -m src.evaluate --profile $(PROFILE) $(QUIET)

export: ## export the selected model to TFLite/ONNX, verify parity, evaluate own photos
	$(PY) -m src.export --profile $(PROFILE) $(QUIET)

figures: ## all result figures (01, 08-15) from saved metrics
	$(PY) -m src.figures --profile $(PROFILE) $(QUIET)

own: export figures ## re-run after adding photos to data/own_photos/<class_name>/

app: ## run the Streamlit app on http://localhost:8501
	$(PY) -m streamlit run app/streamlit_app.py

screenshots: ## headless-Chromium screenshots of the running app (figure 16)
	$(PY) scripts/screenshots.py --profile $(PROFILE)

docker: ## build and start the app container on http://localhost:8501
	docker compose up --build -d

test: ## unit tests (synthetic stand-in data, no download needed)
	$(PY) -m pytest tests -q

notebooks: ## rebuild and execute the five notebooks
	$(PY) notebooks/_build_notebooks.py --profile $(PROFILE)

report: ## README.md + reports/{report,demo_checklist,qa}.{md,docx,pdf} with numbers injected from the metric files
	$(PY) -m src.build_report --profile $(PROFILE)

slides: ## reports/slides.pptx (pptxgenjs; needs Node.js)
	$(PY) -m src.build_slides --profile $(PROFILE)

all: data eda train eval export figures ## the whole pipeline

clean-smoke: ## remove everything produced by PROFILE=smoke
	rm -rf data/interim_smoke reports/smoke models/runs/*_smoke models/*_smoke.*
