FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY scripts ./scripts
COPY data ./data
COPY models ./models

RUN python -m pip install --upgrade pip \
    && python -m pip install .

EXPOSE 8000 8501

CMD ["uvicorn", "fraud_detection.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
