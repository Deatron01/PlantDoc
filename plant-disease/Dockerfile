# Slim inference image: Streamlit + LiteRT (TFLite) runtime, no TensorFlow. ~10x smaller than a TF image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /srv/plant-disease
COPY app/requirements-app.txt app/requirements-app.txt
RUN pip install -r app/requirements-app.txt

# Only what inference needs: the app, the light inference module and the exported model files.
COPY src/__init__.py src/infer.py src/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY models/labels.json models/model_card.json models/plant_disease.tflite models/plant_disease.onnx models/

RUN useradd --create-home appuser && chown -R appuser /srv/plant-disease
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
