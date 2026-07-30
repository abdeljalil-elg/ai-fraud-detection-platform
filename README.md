# AI Fraud Detection Platform

Production-grade Python 3.12 machine learning platform for transaction fraud detection. The project includes data ingestion, validation, cleaning, feature engineering, model training, Optuna tuning, MLflow tracking, SHAP explanations, FastAPI serving, Streamlit analytics, SQLite persistence, JWT authentication, tests, Docker, Docker Compose, and GitHub Actions CI.

## Highlights

- Clean Architecture with explicit domain ports and infrastructure adapters
- sklearn `Pipeline` for feature engineering, cleaning, scaling, encoding, and model execution
- Multiple model families: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, Gradient Boosting, Extra Trees
- Optuna hyperparameter tuning and automatic model comparison
- MLflow experiment tracking and filesystem model registry
- SHAP integration with feature-importance fallback
- FastAPI backend with JWT authentication
- Streamlit dashboard for online prediction, CSV scoring, charts, curves, confusion matrix, SHAP output, feature importance, and comparison reporting
- SQLite persistence for prediction history, model versions, and operational logs
- Pytest, coverage, Black, Ruff, isort, mypy, Docker, Docker Compose, and CI

## Architecture

```mermaid
flowchart LR
  Client["API Client or Dashboard"] --> API["FastAPI Routes"]
  API --> App["Application Services"]
  App --> Domain["Domain Entities and Ports"]
  App --> Predictor["FraudPredictor"]
  Predictor --> Registry["Joblib Model Registry"]
  Predictor --> Explainer["SHAP and Feature Importance"]
  App --> Repos["SQLAlchemy Repositories"]
  Repos --> SQLite["SQLite"]
  Trainer["Training Pipeline"] --> Validation["Validation and Cleaning"]
  Trainer --> Pipeline["sklearn Pipeline"]
  Pipeline --> Models["Model Candidates"]
  Trainer --> Optuna["Optuna Tuning"]
  Trainer --> MLflow["MLflow Tracking"]
  Trainer --> Registry
  Trainer --> Repos
```

## Project Structure

```text
ai-fraud-detection-platform/
  .github/workflows/ci.yml
  .env.example
  .gitignore
  .python-version
  Dockerfile
  Makefile
  README.md
  config/
    config.yaml
    logging.yaml
  data/
    raw/.gitkeep
    processed/.gitkeep
  docker-compose.yml
  docs/images/.gitkeep
  models/.gitkeep
  pyproject.toml
  reports/figures/.gitkeep
  scripts/
    create_demo_data.py
    seed_database.py
    train.py
  src/fraud_detection/
    __init__.py
    __main__.py
    api/
    application/
    common/
    config/
    dashboard/
    domain/
    infrastructure/
    ml/
    monitoring/
  tests/
    conftest.py
    integration/
    unit/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
cp .env.example .env
```

Alternative classique:

```bash
python -m pip install -r requirements-dev.txt
```

Edit `.env` and replace `FRAUD_API__JWT_SECRET_KEY` before running outside local development.

## Configuration

Base configuration lives in `config/config.yaml`. Environment variables use the `FRAUD_` prefix and nested keys use double underscores.

Examples:

```bash
export FRAUD_DATABASE__URL="sqlite:///./fraud_detection.db"
export FRAUD_API__JWT_SECRET_KEY="replace-with-a-long-random-secret"
export FRAUD_MLFLOW__TRACKING_URI="file:./mlruns"
```

## Create Demo Data

```bash
python scripts/create_demo_data.py --rows 5000 --output data/raw/transactions.csv
```

## Train Models

```bash
python scripts/train.py --config config/config.yaml --data data/raw/transactions.csv
```

Training performs:

- ingestion from CSV, Parquet, JSON, or JSONL
- deterministic cleaning
- validation of target and schema contracts
- missing value handling
- IQR-based outlier clipping
- feature engineering
- numeric scaling and categorical encoding
- stratified cross validation
- Optuna tuning
- MLflow tracking
- model comparison report generation
- best model registration in `models/`
- SQLite model version persistence

## Run the API

```bash
uvicorn fraud_detection.api.main:create_app --factory --host 0.0.0.0 --port 8000
```

Interactive docs are available at:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Authentication

```bash
curl -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"change-me"}'
```

Use the returned token:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "amount": 129.90,
      "hour": 2,
      "day_of_week": 5,
      "country": "US",
      "merchant_category": "electronics",
      "device_type": "mobile"
    },
    "include_explanations": true
  }'
```

## API Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| POST | `/auth/token` | No | Issue JWT token |
| GET | `/health` | No | Service and database health |
| GET | `/metrics` | No | Prometheus metrics |
| POST | `/predict` | Yes | Predict one transaction |
| POST | `/predict_batch` | Yes | Predict many transactions |
| GET | `/model_info` | Yes | Active model metadata |
| GET | `/model_versions` | Yes | Registered model versions |

## Run the Dashboard

```bash
streamlit run src/fraud_detection/dashboard/app.py
```

Dashboard features:

- CSV upload and batch scoring
- Online JSON prediction
- Interactive prediction distribution
- ROC curve
- Precision-recall curve
- Confusion matrix
- SHAP-style prediction explanation
- Feature importance
- Model comparison

## Screenshots

Place production screenshots in `docs/images/`.

![Dashboard batch scoring placeholder](docs/images/dashboard-batch-scoring.svg)
![Online prediction placeholder](docs/images/online-prediction.svg)
![Model analytics placeholder](docs/images/model-analytics.svg)

## Docker Usage

Create `.env` first:

```bash
cp .env.example .env
```

Build and run:

```bash
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

## Quality Gates

```bash
make format
make lint
make type-check
make test
```

The test suite is configured with `--cov-fail-under=90`. CI runs formatting checks, Ruff, mypy, pytest, and Docker build.

## MLflow

Training logs model candidate metrics and parameters to MLflow.

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open `http://localhost:5000`.

## Database

SQLite is configured by default:

```text
sqlite:///./fraud_detection.db
```

Tables:

- `prediction_history`
- `model_versions`
- `logs`

Initialize the database manually:

```bash
python scripts/seed_database.py --config config/config.yaml
```

Fast smoke check before a demo:

```bash
python scripts/smoke_check.py --config config/config.yaml
```

## Deployment

Recommended production deployment flow:

1. Train and register a model in a controlled environment.
2. Store model artifacts in a durable volume or artifact store.
3. Set strong JWT secrets through environment variables.
4. Run the API container behind an HTTPS ingress or API gateway.
5. Expose `/metrics` to Prometheus.
6. Persist SQLite on a managed disk for small deployments or replace the SQLAlchemy URL with PostgreSQL for higher concurrency.
7. Run MLflow against a remote tracking server.

## Future Improvements

- Add drift detection and scheduled retraining
- Add model approval workflow before promotion
- Replace local model registry with object storage
- Add asynchronous batch scoring jobs
- Add role-based access control
- Add feature store integration
- Add data contract validation with Great Expectations or Pandera
- Add monitoring for calibration, false positive rate, and fraud analyst feedback

## License

MIT
