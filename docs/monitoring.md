# Monitoring and drift detection

## Purpose

Monitoring detects, while the system is live, three problems:
- performance degradation
- shifts in the input distribution
- changes in what the model predicts

Labels arrive late, so it works on two kinds of data:
- the predictions themselves, available immediately
- the labels delivered later through `POST /labels`

It raises alerts and feeds a dashboard.

## Inputs and outputs

| | What |
|---|---|
| Input | The prediction store on VM2 (`predictions` rows with `mode = 'live'`, read-only) |
| Input | `src/monitoring/reference.json`: 2022 training distributions, built by the DVC stage `reference` |
| Output | A text report on the run's page in GitHub Actions |
| Output | One GitHub issue per new alarm (label `monitoring`) |
| Output | `flight_monitor_*` gauges → Pushgateway → Prometheus → Grafana Cloud |

Code: `src/monitoring/monitor.py` (report, alarms, metrics), `src/monitoring/notify.py` (issues),
and `.github/workflows/5_monitoring.yml`. The setup of the stack (Docker Compose, Grafana Cloud
token, hourly cron) is described in [src/infra/monitoring/README.md](../src/infra/monitoring/README.md).

## What is monitored

Every hour the workflow runs `monitor.py report` inside the production container, over the last
**14** flight dates.

| Signal | Granularity | Metric |
|---|---|---|
| Predictive performance | per flight date; per model version | macro-F1 (main metric) and accuracy (the leaderboard's metric), against the macro-F1 of always predicting `on_time` (the floor) |
| Subgroup performance | per airline (`carrier`) and per origin airport, last 7 labelled days, groups with ≥ 1,000 flights | macro-F1, accuracy, and the gap to the overall macro-F1; the 10 weakest groups are exported |
| Input drift | per flight date and over the whole window | PSI for `CRS_DEP_TIME_MINUTES`, `CRS_ELAPSED_TIME`, `DISTANCE`, carrier, origin and destination; two-sample KS test for the numeric inputs |
| Prediction drift | per flight date | share of flights predicted as delayed, and the true delayed share once labelled |
| Label coverage | per flight date | share of rows labelled; a date counts as labelled at ≥ 95 % |

**How PSI is computed** (as in the course notebook):
- **Numeric inputs:** 10 bins at the 2022 deciles. Values outside the reference range go to the edge bins.
- **Categorical inputs:** the 30 largest reference categories plus one "other" bucket, which also
  catches unseen categories.
- **Smoothing:** ε = 1e-4.

## Alarms

| Alarm | Fires when | Evaluated on |
|---|---|---|
| **performance** | macro-F1 is below always-`on_time`'s, **or** more than **0.05** below the median of up to 7 previous labelled days (at least 3 needed), on **2 labelled days in a row** | days ≥ 95 % labelled |
| **input drift** | any input has PSI > **0.25** | finished days |
| **prediction mix** | the predicted-delayed share moves more than **0.10** away from its median over up to 7 previous days | finished days |

Each alarm fires once per run of bad days, and again only after a normal day. `notify.py` opens
one issue per alarm and date (title `[monitoring] <alarm>: <date>`), and never twice, even after
the issue is closed. A *finished* day is one that is ≥ 95 % labelled, or one with a newer date
after it. The newest date is often still being filled, and treating it as finished would look
like drift.

## Decisions and rationale

- **Macro-F1 as the main metric, with accuracy alongside.** These are the same reasons as in training
  (see [training.md](training.md#decisions-and-rationale)). Comparing against the
  always-`on_time` macro-F1 gives a floor that does not depend on the class mix of the day.
- **Two consecutive bad days before a performance alarm.** One day of a few thousand flights is
  noisy, and weather can hit a single day. Two days in a row separates real degradation from noise.
- **A relative baseline (median of previous days) instead of a fixed threshold.** Seasonality
  moves the achievable macro-F1. The median is robust to a single outlier day.
- **PSI 0.25.** This is the usual rule of thumb for a significant shift. KS is reported as well,
  but it is not alarmed on: with this many rows its p-value is always tiny.
- **The prediction-mix alarm needs no labels.** It is the earliest warning available, hours or
  days before the labels arrive, and it also catches a new model that behaves differently.
- **Issues as the alert channel.** They are visible to the whole team, deduplicated, closable, and
  they link to the run. They need no extra infrastructure inside DEI's network.
- **The monitor runs inside the production container.** It reuses the same Python, the same
  libraries and the same access to `/data`. There is no second environment to maintain.
- **Grafana Cloud, fed by remote write.** VM2 accepts no inbound traffic except on :8080, so the
  dashboard has to live outside it.

## Configuration

The thresholds are constants at the top of `monitor.py`: `CONSECUTIVE_DAYS=2`,
`F1_DROP_LIMIT=0.05`, `PSI_LIMIT=0.25`, `MIX_JUMP_LIMIT=0.10`, `HISTORY_DAYS=7`, `MIN_HISTORY=3`,
`LABELLED_COMPLETE=0.95`, `RECENT_DAYS=7`, `MIN_GROUP_FLIGHTS=1000`.

## Run / verify

Run against a copy of the store:

```bash
uv run python src/monitoring/monitor.py report --db serving.db --reference src/monitoring/reference.json --days 14 --out monitor-out
```

Rebuild the reference after the training data changes (the DVC stage `reference` does this):

```bash
uv run --group data dvc repro reference
```

Check which issues would be opened, without creating them:

```bash
python3 src/monitoring/notify.py alarms.json --dry-run
```

Tests: `src/tests/test_monitor.py` and `src/tests/test_notify.py` (see [testing.md](testing.md)).

## Limitations

- **Subgroup degradation is not alarmed.** Airlines and airports are ranked by their gap on the
  dashboard, and the 10 weakest are exported to Prometheus, but no alarm fires. The assignment
  asks to *identify* subgroup degradation, which the dashboard does. An automatic alert would be
  the next step, for example a gap of more than 0.10 over 2 days for groups with at least 1,000 flights.
- **No automated retraining (CT).** Alarms open issues; retraining is started by a person (WF2
  dispatch or a merge).
- **Six inputs are watched for drift.** The context features (rotation, recency) are not.
- **The hourly schedule is driven by VM2's cron.** GitHub never fired the `schedule` trigger for
  this repository, so a crontab entry on VM2 calls the `workflow_dispatch` API. If the token
  expires, monitoring stops; `~/monitoring/dispatch.log` shows `401`.
