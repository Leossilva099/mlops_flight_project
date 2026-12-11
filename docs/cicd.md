# CI/CD pipeline

## Purpose

The CI/CD pipeline takes every change to `main` through testing, training, two quality gates and
deployment. It is automatic and traceable, and the same tested artifacts move from step to step.

## Overview

```mermaid
flowchart LR
    push[push / PR to main] --> WF1
    subgraph WF1["1 · Continuous Integration (GitHub-hosted)"]
        t[Unit tests: API + training] --> b[Build training and serving images]
        b --> p["Push training:sha, serving:sha (not on PRs)"]
    end
    WF1 --> WF2
    subgraph WF2["2 · Continuous Delivery (VM1)"]
        d[dvc pull + dvc status clean] --> tr["Train, register alias = commit sha"]
        tr --> e2e[Serving container + E2E tests]
        e2e --> g1{"Gate 1: macro-F1 ≥ 0.95 × production"}
        g1 --> st[Alias + image tag: staging]
    end
    WF2 --> WF3
    subgraph WF3["3 · Continuous Staging"]
        g2{"Gate 2 (VM2): replay on labelled live flights,<br/>staging macro-F1 ≥ production"} --> pr[Promote alias + image tag: production]
    end
    WF3 --> WF4
    subgraph WF4["4 · Continuous Deployment (VM2)"]
        dep[Replace serving-prod container on :8080]
    end
    cron[VM2 cron, hourly dispatch] --> WF5
    subgraph WF5["5 · Monitoring (VM2)"]
        m[monitor.py] --> i[GitHub issues] & pg[Pushgateway → Grafana]
    end
```

The workflows are chained with `workflow_run`. Each one starts only when the previous one
finished **successfully on `main`**. Every workflow also has `workflow_dispatch`, so any stage can
be run on its own.

| Workflow | File | Trigger | Runner | Does | Fails when |
|---|---|---|---|---|---|
| 1 · CI | `1_continuous_integration.yml` | push or PR to `main`, manual | `ubuntu-latest` | `test_api.py`, `test_train.py`; builds both images; pushes `training:<sha>` and `serving:<sha>` to GHCR (not for PRs) | a test fails, or a Dockerfile is broken |
| 2 · CD | `2_continuous_delivery.yml` | WF1 succeeded on `main`, manual | `self-hosted, vm1` | DVC pull, training, E2E tests against the real model, offline gate, promotion to `staging` | data not pushed or `dvc.lock` stale; model does not beat the majority baseline; E2E tests fail; gate 1 fails |
| 3 · Staging | `3_continuous_staging.yml` | WF2 succeeded, manual | `vm2` (gate), `vm1` (promote) | Live replay gate, then `staging` → `production` for the alias and the image | gate 2 fails |
| 4 · Deployment | `4_continuous_deployment.yml` | WF3 succeeded, manual | `self-hosted, vm2` | Pulls `serving:production` and restarts `serving-prod` on :8080 with `/srv/serving-data` mounted | pull or startup fails |
| 5 · Monitoring | `5_monitoring.yml` | hourly dispatch from VM2 cron, manual | `self-hosted, vm2` | See [monitoring.md](monitoring.md) | the monitor crashes |

## The two promotion gates

Promotion requires both gates: an offline check on the 2023 test set, then a check on real
production traffic.

**Gate 1, offline** (WF2, `src/model-promotion/check_candidate.py`)
- The candidate is the model with the alias `<sha>`.
- Its `f1_macro` on the 2023 test set must be at least `GATE_THRESHOLD` × the `f1_macro` logged for the current `production` model.
  `GATE_THRESHOLD` is 0.95.
- If there is no production model yet, the candidate passes.
- The 5 % tolerance accepts models that are statistically equivalent. Such models may still bring
  other changes: new features, fixes, or fresher data.

**Gate 2, live replay** (WF3, `src/model-promotion/replay_gate.py`)
- **Data.** The script runs inside the production container, which has the libraries and
  read-only access to the store. It loads the **labelled live** flights of the last **14** flight
  dates and samples at most **50,000** of them.
- **Replay.** Each model (`staging` and `production`) predicts those flights in its own Python
  process, through the exact `/classify` code path (`records_to_frame`, `attach_context`,
  `predict_labels`). Each model therefore uses its own bundled feature code.
- **Decision.** Staging is promoted only if its macro-F1 is **at least production's** on the same
  flights.
- **Passes without comparing** when there are fewer than **1,000** labelled flights (not enough
  evidence), when there is no production model, or when both aliases point to the same version.

Gate 2 catches what the offline test cannot: drift between 2023 and the current evaluation rounds.

## Artifacts and versioning

| Artifact | Immutable tag | Moving tags | Where |
|---|---|---|---|
| Training image | `training:<sha>` | – | GHCR |
| Serving image | `serving:<sha>` | `serving:staging`, `serving:production` | GHCR |
| Model | registry version N, alias `<sha>` | aliases `staging`, `production` | MLflow on VM1 |
| Data | md5 in `dvc.lock` at `<sha>` | – | DVC remote on VM1 |

One commit SHA ties all of them together: the code, the images, the model alias, and the data
pinned by `dvc.lock`.

## Decisions and rationale

- **Four chained workflows instead of one.**
  - Each stage has one job, and a failure shows which stage broke.
  - Any stage can be re-run on its own with `workflow_dispatch`.
  - Each job runs on the machine that has the resources it needs.
  - This structure extends the course baseline, which had no data versioning, no quality gates
    and no live replay.
- **PRs build images but never push them**: a broken Dockerfile is caught before the merge,
  without filling the registry.
- **The commit tested by CI is the commit trained in CD** (`workflow_run.head_sha`). This rules out a race with later pushes.
- **Data is mounted read-only into training, and `dvc status` must be clean.** A stale or missing
  file fails the job, so training never rebuilds the data silently.
- **E2E tests run against the newly trained model** before any promotion. Startup, model loading
  from MLflow, the batch contract and `/labels` are tested in a real container.

## Configuration

The repository variables and secrets are listed in [architecture.md](architecture.md#configuration).

| Setting | Where | Value |
|---|---|---|
| `GATE_METRIC` / `GATE_THRESHOLD` | WF2 | `f1_macro` / `0.95` |
| Training knobs | WF2 | `SAMPLE_FRAC=0.1`, `WEIGHT_POWER=0.75`, `BALANCE_STRATEGY=none` ([training.md](training.md#configuration)) |
| Replay window | WF3 | `--days 14 --max-flights 50000` (`--min-flights` defaults to 1000) |

## Run / verify

- **Full pipeline:** merge a PR to `main`, or open Actions → *1 - Continuous Integration* → *Run workflow*.
- **One stage:** open Actions → the workflow → *Run workflow*.
- **Rollback:**
  1. Point the `production` alias back to an earlier version. Run the promotion script with
     `FROM_ALIAS=<old sha>` and `TO_ALIAS=production`, or set the alias in the MLflow UI.
  2. Re-tag `serving:<old sha>` as `serving:production`.
  3. Run WF4, or call `POST /reload` if only the model changed.

## Limitations

- **Short downtime on deploy.** WF4 replaces the container in place, with no blue/green switch.
- **`permissions: write-all`.** WF1–WF4 run with broad token permissions. Narrowing them per job
  would follow least privilege.
- **Not every test suite runs in CI.** WF1 runs only the API and training tests (see
  [testing.md](testing.md)).
- **No continuous training.** Retraining is triggered by code changes, not by drift alarms.
