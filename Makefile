.PHONY: install install-dev format lint type-check test train api dashboard docker-build docker-up

install:
	python -m pip install --upgrade pip
	python -m pip install .

install-dev:
	python -m pip install --upgrade pip
	python -m pip install ".[dev]"

format:
	isort src tests scripts
	black src tests scripts

lint:
	ruff check src tests scripts

type-check:
	mypy src

test:
	pytest

train:
	python scripts/train.py --config config/config.yaml --data data/raw/transactions.csv

api:
	uvicorn fraud_detection.api.main:create_app --factory --host 0.0.0.0 --port 8000

dashboard:
	streamlit run src/fraud_detection/dashboard/app.py

docker-build:
	docker build -t ai-fraud-detection-platform:latest .

docker-up:
	docker compose up --build
