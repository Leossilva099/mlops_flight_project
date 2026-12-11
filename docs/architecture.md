# Architecture and infrastructure

## Purpose

How the system is laid out across machines, which component runs where, and how data,
models and container images move between them.

## Components and where they run

```mermaid
flowchart LR
    dev[Developer laptop] -->|git push / PR| gh[GitHub<br/>repo + Actions]
    gh -->|images| ghcr[(GHCR<br/>training / serving images)]

    subgraph VM1["VM1 (MLflow + data)"]
        r1[Self-hosted runner<br/>label vm1]
        mlflow[MLflow server :5050<br/>SQLite backend + artifact store]
        dvc[(DVC remote<br/>/srv/dvc-store)]
    end

    subgraph VM2["VM2 (production + monitoring)"]
        r2[Self-hosted runner<br/>label vm2]
        api[serving-prod :8080<br/>FastAPI + LightGBM]
        db[(Prediction store<br/>/srv/serving-data/serving.db)]
        prom[Pushgateway :9091<br/>+ Prometheus]
    end

    gh --> r1
    gh --> r2
    r1 -->|dvc pull| dvc
    r1 -->|train, register, promote| mlflow
    r1 <-->|pull / push tags| ghcr
    r2 <-->|pull production image| ghcr
    api -->|load models:/name@production| mlflow
    api <--> db
    evaluator[Course evaluation server] -->|POST /classify, /labels| api
    r2 -->|monitor.py on the store| prom
    r2 -->|alarms| issues[GitHub issues]
    prom -->|remote write| grafana[Grafana Cloud dashboard]
```

| Component | Host | Code |
|---|---|---|
| Source control, CI/CD orchestration | GitHub | `.github/workflows/` |
| Container registry | GHCR | built in WF1 |
| Unit tests, image build | GitHub-hosted runner (`ubuntu-latest`) | WF1 |
| Data pull, training, offline gate, promotion | Self-hosted runner on VM1 | WF2, WF3 (`promote`) |
| Experiment tracking and model registry | MLflow 3 server on VM1, port 5050 | `src/infra/mlflow/` |
| Data versioning remote | `/srv/dvc-store` on VM1 | `.dvc/config`, `dvc.yaml` |
| Production inference API | Container `serving-prod` on VM2, port 8080 | `src/serving/` |
| Prediction and label store | SQLite at `/srv/serving-data/serving.db` on VM2 | `src/serving/store.py` |
| Replay gate, live monitoring | Run inside `serving-prod` by the VM2 runner | WF3 (`replay-gate`), WF5 |
| Metrics pipeline | Pushgateway + Prometheus on VM2 → Grafana Cloud | `src/infra/monitoring/` |

## Decisions and rationale

- **Two VMs, split by role.** This follows the assignment's reference architecture:
  - VM1 builds models: it holds the data, MLflow and training.
  - VM2 serves them: it holds the API, the prediction store and monitoring.

  Training load therefore never slows down production inference.
- **Self-hosted runners.** The VMs are only reachable inside DEI's network. GitHub-hosted runners
  cannot reach MLflow or the VMs, and they are too small to train on 13M rows. A runner on each VM
  pulls jobs from GitHub, so no inbound port is needed. Jobs pick their machine with
  `runs-on: [self-hosted, vm1|vm2]`.
- **GHCR as the hand-off between workflows.** WF1 pushes `training:<sha>` and `serving:<sha>`.
  Later workflows pull exactly those images, so the image that was tested is the one that is
  promoted.
- **Only port 8080 is reachable from outside**, and it serves the API. This is why the dashboard
  lives in Grafana Cloud: VM2 only sends data out and never serves the dashboard itself.
- **SQLite for the prediction store.** There is a single writer (the API), the volume is modest,
  and it needs no extra service. The database is mounted from the host, so it survives redeploys.
- **Fail-fast MLflow client in the serving image** (`MLFLOW_HTTP_REQUEST_MAX_RETRIES=2`, 20 s
  timeout). When MLflow is down, the API starts without a model in seconds instead of blocking for
  about 4 minutes. `POST /reload` then retries loading the model.

## Configuration

GitHub **variables**:

| Variable | Used for |
|---|---|
| `REGISTRY` | Container registry (`ghcr.io`) |
| `MLFLOW_TRACKING_URI` | MLflow server on VM1 |
| `MLFLOW_EXPERIMENT_NAME` | Experiment the training runs log to |
| `MLFLOW_MODEL_NAME` | Registered model name |

GitHub **secrets**:

| Secret | Used for |
|---|---|
| `MLFLOW_USERNAME`, `MLFLOW_PASSWORD` | MLflow authentication; passed to the containers as `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` |
| `GITHUB_TOKEN` | Provided automatically; used to log in to GHCR and to open issues |

## Run / verify

MLflow server on VM1. It keeps runs in `./mlflow/mlflow.db` and artifacts in `./mlflow/mlruns`,
and listens on port 5050:

```bash
cd src/infra/mlflow
```

```bash
cp .env.example .env
```

```bash
docker compose up -d
```

DVC remote on VM1: see [DATA_VERSIONING.md](DATA_VERSIONING.md#one-time-setup-on-vm1).

Monitoring stack on VM2: see [src/infra/monitoring/README.md](../src/infra/monitoring/README.md).

Production API on VM2:

```bash
curl http://<vm2>:8080/health
```

## Limitations

- **Single production instance.** There is no load balancer and no blue/green deployment:
  WF4 replaces the container, which causes a few seconds of downtime.
- **Unauthenticated MLflow server.** It runs with `--allowed-hosts '*'` and has no
  authentication of its own; it relies on DEI's private network.
- **No high availability for the SQLite store.** Back up `/srv/serving-data` if the history matters.
