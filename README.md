# Flight Delay Severity Prediction: an end-to-end MLOps pipeline

The system predicts how late a US domestic flight will arrive, using only information known
**before its scheduled departure**. A model trained on BTS On-Time Performance data (2022–2023)
assigns each flight one of three classes:

| Class | Arrival delay |
|---|---|
| `on_time` | < 15 min |
| `moderate_delay` | 15 to < 60 min |
| `severe_delay` | ≥ 60 min |

The project was built for the *Advanced AI Laboratory* course (University of Coimbra, 2026/27);
the assignment is in [docs/mlops_project_flight.v1.1.pdf](docs/mlops_project_flight.v1.1.pdf).
The focus is the engineering around the model:
- reproducible data and training
- experiment and model versioning
- CI/CD with quality gates
- containerised serving
- monitoring under delayed labels

## Architecture

```mermaid
flowchart LR
    dev[Developer] -->|push / PR| gh[GitHub Actions]
    gh -->|images| ghcr[(GHCR)]
    subgraph VM1[VM1]
        dvc[(DVC remote)]
        mlflow[MLflow :5050<br/>tracking + registry]
        train[Training job]
    end
    subgraph VM2[VM2]
        api[FastAPI /classify :8080]
        db[(Prediction store<br/>SQLite)]
        mon[Monitor + Prometheus]
    end
    gh --> train
    dvc --> train --> mlflow
    ghcr --> api
    mlflow -->|"loads models:/name@production"| api
    api <--> db --> mon
    mon -->|alarms| issues[GitHub issues]
    mon -->|remote write| grafana[Grafana Cloud]
    client[Evaluation server] -->|instances / labels| api
```

There are two VMs, each with a self-hosted GitHub Actions runner:
- **VM1 builds models.** It holds the data (DVC), the experiments (MLflow) and the training.
- **VM2 runs production.** It holds the API, the prediction store and monitoring.

The full picture is in [docs/architecture.md](docs/architecture.md).

## Pipeline at a glance

| # | Workflow | Runs on | What it does | Gate |
|---|---|---|---|---|
| 1 | Continuous Integration | GitHub-hosted | Unit tests (API, training, monitoring, notifier), build the training and serving images, push `:<sha>` to GHCR | Tests pass, images build |
| 2 | Continuous Delivery | VM1 | `dvc pull` of the data pinned by the commit, train a 5-config LightGBM sweep, register the best model with alias `<sha>`, E2E tests on the real model, promote to `staging` | Clean `dvc status`; beats the majority baseline; E2E green; **macro-F1 ≥ 0.95 × production** |
| 3 | Continuous Staging | VM2 → VM1 | Replay `staging` and `production` on recent **labelled live** flights, promote to `production` | **staging macro-F1 ≥ production** on the same flights |
| 4 | Continuous Deployment | VM2 | Restart `serving-prod` from `serving:production` | – |
| 5 | Monitoring | VM2, hourly | Performance, drift and prediction mix; GitHub issues for alarms; metrics to Grafana | – |

Details: [docs/cicd.md](docs/cicd.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/eda/` | EDA notebook, findings, CSV → Parquet helpers |
| `src/preprocessing/` | Cleaning and feature engineering (`rotation.py` and `recency.py` are shared with serving) |
| `src/training/` | Training sweep (`train_model.py`), the served model wrapper (`flight_model.py`), training image |
| `src/model-promotion/` | Promotion gates and alias promotion |
| `src/serving/` | FastAPI app, prediction store, serving image |
| `src/monitoring/` | Drift and performance monitor, GitHub issue notifier, drift reference |
| `src/infra/` | MLflow server (VM1) and monitoring stack (VM2): Docker Compose files |
| `src/tests/` | Unit, E2E, monitoring and notifier tests |
| `.github/workflows/` | The five workflows |
| `dvc.yaml`, `dvc.lock`, `data/*.dvc` | Data pipeline and data versions |
| `docs/` | Documentation (index below) |

## Tech stack

| Concern | Tool |
|---|---|
| Language and environments | Python 3.13, [uv](https://docs.astral.sh/uv/) (`uv.lock` pins every dependency) |
| Data versioning | DVC (SSH remote on VM1) |
| Model | LightGBM, scikit-learn metrics |
| Experiment tracking and registry | MLflow 3 (aliases `<sha>` → `staging` → `production`) |
| Serving | FastAPI and uvicorn in Docker, images in GHCR |
| CI/CD | GitHub Actions with self-hosted runners |
| Monitoring | Custom monitor (PSI, KS, macro-F1), Prometheus Pushgateway, Grafana Cloud, GitHub issues |

## Quickstart

Install the dependencies:

```bash
uv sync
```

```bash
uv sync --project src/serving
```

Run the unit tests:

```bash
uv run --project src/serving pytest src/tests/test_api.py
```

```bash
uv run pytest src/tests/test_train.py
```

Run the API locally in dummy mode. It answers `on_time` for every flight and needs no MLflow:

```bash
cd src/serving && SERVING_DUMMY_MODE=true MLFLOW_MODEL_NAME=flight-model MODEL_ALIAS=production SERVING_DB_PATH=/tmp/serving.db PYTHONPATH=.. uv run uvicorn app:app --port 8080
```

```bash
curl -s -X POST localhost:8080/classify -H 'Content-Type: application/json' -d '{"instances":[{"FL_DATE":"2025-05-15","OP_UNIQUE_CARRIER":"DL","ORIGIN":"ATL","DEST":"JFK","CRS_DEP_TIME":1435}]}'
```

To get the data, you need access to VM1, which is only reachable inside DEI's network.
The one-time SSH setup is in [docs/DATA_VERSIONING.md](docs/DATA_VERSIONING.md):

```bash
uv run --group data dvc pull
```

## Assignment requirements → implementation

| Requirement | Implementation | Docs |
|---|---|---|
| Reproducible preprocessing pipeline | DVC stages `preprocess` and `reference`; `uv.lock`; data mounted read-only in training | [data.md](docs/data.md), [DATA_VERSIONING.md](docs/DATA_VERSIONING.md) |
| Experiment tracking and model versioning | MLflow: params, metrics, plots, datasets and lineage tags per run; registry versions; aliases as stages | [training.md](docs/training.md) |
| Git and GitHub collaboration | Feature branches, PRs into `main`, CI on every PR | – |
| Automated testing and training (GitHub Actions) | WF1 unit tests; WF2 training and E2E tests | [cicd.md](docs/cicd.md), [testing.md](docs/testing.md) |
| Inference service in Docker | Multi-stage, non-root serving image with a healthcheck | [serving.md](docs/serving.md) |
| Automated deployment of the service and its model | WF2 → WF3 → WF4, with the same image and model aliases end to end | [cicd.md](docs/cicd.md) |
| `/classify`: batch input, order kept, 3 labels | `POST /classify` with `instances` → `classifications` | [serving.md](docs/serving.md#classify-contract) |
| Input validation, unseen categories | 422 for malformed bodies; lenient coercion per record; unseen categories → missing | [serving.md](docs/serving.md#how-it-works) |
| Overall performance monitoring | macro-F1 and accuracy per day and per model version, with delayed labels | [monitoring.md](docs/monitoring.md) |
| Subgroup performance (airlines, airports) | Per-carrier and per-origin macro-F1 gaps on the dashboard | [monitoring.md](docs/monitoring.md#limitations) |
| Input and prediction drift detection | PSI and KS on the inputs, prediction-mix tracking | [monitoring.md](docs/monitoring.md) |
| Alerting | 3 alarm types → GitHub issues (deduplicated) | [monitoring.md](docs/monitoring.md#alarms) |
| Bonus: DVC integrated into CI/CD | WF2 pulls the data pinned by the commit and fails on a stale `dvc.lock` | [DATA_VERSIONING.md](docs/DATA_VERSIONING.md#cd-integration) |
| Bonus: Continuous training | **Not implemented.** Retraining is triggered by code changes or manually, not by alarms | [monitoring.md](docs/monitoring.md#limitations) |

Beyond the course baseline, the pipeline adds:
- data versioning wired into CD
- an offline quality gate against production
- a live replay gate on real labelled traffic
- a prediction store with delayed-label joins
- context features computed at serving time from that store
- automated monitoring with issue alerts

## Documentation

| Document | Covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | VMs, runners, network constraints, end-to-end flow |
| [docs/data.md](docs/data.md) | Dataset, EDA, preprocessing, features, leakage control |
| [docs/DATA_VERSIONING.md](docs/DATA_VERSIONING.md) | DVC setup, daily use, lineage from a model to its data |
| [docs/training.md](docs/training.md) | Training strategy, validation design, MLflow logging, registry |
| [docs/serving.md](docs/serving.md) | API contract, validation, prediction store, configuration |
| [docs/cicd.md](docs/cicd.md) | The five workflows, promotion gates, versioning, rollback |
| [docs/monitoring.md](docs/monitoring.md) | Metrics, drift detection, alarms, dashboard |
| [docs/testing.md](docs/testing.md) | Test suites and how to run them |
| [src/infra/monitoring/README.md](src/infra/monitoring/README.md) | Setting up Prometheus, Grafana Cloud and the hourly trigger on VM2 |
| [src/eda/EDA_FINDINGS.md](src/eda/EDA_FINDINGS.md) | EDA findings |
| [src/preprocessing/PREPROCESSING.md](src/preprocessing/PREPROCESSING.md) | Feature list and features removed after the gain analysis |
| [docs/columns_description.md](docs/columns_description.md) | BTS column dictionary |
| [docs/Tutorial.md](docs/Tutorial.md) | *Course baseline tutorial (Iris example), not this pipeline* |
