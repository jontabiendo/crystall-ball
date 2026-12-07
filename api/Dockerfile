# Python image for both the API and the offline pipeline. Build context: repo root.
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY crystalball ./crystalball
COPY pipeline ./pipeline
COPY api ./api
RUN pip install --no-cache-dir ".[api]"

ENV CB_DATA_DIR=/app/data CB_MODELS_DIR=/app/models
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
