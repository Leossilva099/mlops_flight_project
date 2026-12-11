# Model training and experiment tracking

## Purpose

This document describes how the LightGBM model is trained and selected, and how it is logged
and registered in MLflow so that every production model can be traced back to its code, data
and parameters.

## Inputs and outputs

| | What |
|---|---|
| Input | `data/train_flights.parquet` and `data/lookups.json`, pulled with DVC and mounted **read-only** at `/app/data` |
| Input | Env vars: `COMMIT_SHA`, `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME` (required), plus the tuning knobs below |
| Output | One parent MLflow run (the sweep) with 5 nested trial runs |
| Output | A new version of the registered model, with the alias `<commit sha>` |

The code is in `src/training/train_model.py` (the training loop) and `src/training/flight_model.py` (the model served at inference).
It runs in the `training:<sha>` image (`src/training/Dockerfile`) during workflow 2.

## How it works

1. **Load the data.** The 2022–2023 parquet is read in batches, and each batch is sampled
   at `SAMPLE_FRAC` (default 0.10, also set to 0.1 in WF2), so the class mix stays the same.
   The 4 categorical columns become pandas categories.
2. **Add target encoding** (out-of-fold; see below).
3. **Split by time.** The model trains on **2022** and is tested on **2023**.
4. **Weight the classes.** The weight of class *c* is `(n / (3 · count_c)) ^ WEIGHT_POWER`,
   normalised to mean 1. WF2 uses `WEIGHT_POWER=0.75`, which sits between no weighting
   (0) and fully balanced weighting (1). Undersampling is available
   (`BALANCE_STRATEGY=undersample`) but is not used in CD.
5. **Build a baseline.** The baseline always predicts the majority class (`on_time`) and is scored on the test set.
6. **Sweep 5 LightGBM configurations** (`HYPERPARAMS`): `n_estimators` 200–500,
   `num_leaves` 31/47, `learning_rate` 0.03–0.08. Each trial is a nested MLflow run.
7. **Select the model.** The trial with the highest **test macro-F1** wins.
8. **Register and tag it.** The winning run's model is registered under `MLFLOW_MODEL_NAME`
   and gets the alias `<commit sha>`. The script fails (`assert`) if the best macro-F1
   does not beat the majority baseline.

### Target encoding (out-of-fold)

Four features encode the smoothed rate of moderate and severe delays per route (`ORIGIN|DEST`) and
per origin-hour (`ORIGIN|hour`), with smoothing `m = 20` towards the global rate:

- **2022 rows:** for each month, the rates are computed from the *other* 2022 months. A row's own
  label never feeds its own encoding.
- **2023 rows (test):** the rates are computed from all of 2022, which is exactly what happens at
  inference time.
- **Unseen keys:** they fall back to the global prior.

The same tables (`te.json`) are logged with the model and used by `FlightDelayModel`.

### The served model: `FlightDelayModel`

The served model is an `mlflow.pyfunc.PythonModel`. It is logged together with `flight_model.py`,
`rotation.py` and `recency.py` (passed as `code_paths`), so **feature engineering is versioned
with the model**. The model holds:

- the fitted `LGBMClassifier`
- the category lists seen in training
- `lookups.json`, the TE tables, and the list of features

`predict()` accepts raw BTS records and returns the label strings. **Unseen categories** (a new
airline or airport) become NaN in the frozen categorical, so they cannot break the prediction.

## What is logged to MLflow

| Kind | Content |
|---|---|
| Params | Hyperparameters, `sample_frac`, class weights, `weight_power`, `balance_strategy`, train and test sizes, number of features, `rotation_lookback_days`, `drop_features` |
| Metrics | macro / weighted F1, precision, recall, accuracy, balanced accuracy, log loss; per-class F1, precision, recall and support; one-vs-rest ROC-AUC and average precision; baseline scores and the gain over the baseline; fit and predict time; learning curve (`train/test_multi_logloss` per iteration); system metrics |
| Plots | Confusion matrices (counts, by recall, by precision); per-class F1 against the baseline; PR, ROC and calibration curves; class distribution; feature importance (gain and split); learning curve |
| Tables / files | `classification_report`, `per_class_metrics`, `feature_importance_*`, `features.json`, `sweep_summary.json`, `lookups.json`, `te.json`, the training script itself |
| Datasets | `mlflow.log_input` for the 2022 train set and the 2023 test set |
| Tags | `commit_sha`, `data_md5`, `lookups_md5`, library versions, hostname, `run_type` (sweep or trial), `best_model` |

`data_md5` is the same hash DVC writes in `dvc.lock`. It lets you go from a model to its exact
data version; see [DATA_VERSIONING.md](DATA_VERSIONING.md#from-a-model-to-its-data).

## Model registry: versions and stages

The model stages are MLflow **aliases** on versions of one registered model:

```
version N  ── alias <commit sha>   (set by training, WF2)
           ── alias staging        (WF2, after E2E tests + offline gate)
           ── alias production     (WF3, after the live replay gate)
```

The serving container loads `models:/<name>@production`. Promotion moves an alias, so no model is
copied, and every earlier version stays in the registry, ready for a rollback. The promotion scripts
are described in [cicd.md](cicd.md).

## Decisions and rationale

- **LightGBM.** The data is tabular, mostly categorical, and has many missing values (the context
  features). LightGBM handles categoricals and NaN natively and trains on a 10 % sample (about 1.3M flights over both years) on a
  small VM, which matters because the assignment asks for computationally efficient models.
- **Temporal split (2022 train, 2023 test).** The evaluation rounds send *future* flights, so a
  random split would overstate performance: seasonality and recency features leak across a random
  split. Training on one year and testing on the next mimics production.
- **Macro-F1 as the selection metric.** The three classes make up 79 %, 14 % and 7 % of flights,
  so a constant `on_time` already scores high accuracy. Macro-F1 weights each class equally and
  exposes that baseline. Accuracy is still logged and monitored.
- **Partial class weighting (power 0.75).** No weighting barely predicts `severe_delay`. Fully
  balanced weights over-predict delays and cost a lot of `on_time` precision. The power is a knob
  for that trade-off, and the trials are compared in MLflow.
- **10 % sample.** It keeps training within the VM's memory and the time budget of a CI run. Sampling is done per batch,
  so the class mix and the months are kept.

## Configuration

| Env var | Default (code) | Value in WF2 | Effect |
|---|---|---|---|
| `SAMPLE_FRAC` | 0.10 | 0.1 | Fraction of rows used |
| `BALANCE_STRATEGY` | `none` | `none` | `undersample` or `none` |
| `UNDERSAMPLE_RATIO` | 1 | – | Cap per class as a multiple of the smallest class |
| `CLASS_WEIGHT` | `balanced` (if not undersampling) | `none` | Used only when `WEIGHT_POWER` is 0 |
| `WEIGHT_POWER` | 0 | 0.75 | Partial inverse-frequency weights |
| `DROP_FEATURES` | empty | – | Comma-separated features to leave out (for ablations) |
| `FEATURES_PARQUET_PATH` | `data/train_flights.parquet` | – | Input file |

## Run / verify

Locally, without an MLflow server, training falls back to `./mlruns`:

```bash
COMMIT_SHA=local MLFLOW_EXPERIMENT_NAME=flight-dev MLFLOW_MODEL_NAME=flight-dev uv run python src/training/train_model.py
```

Results: open the MLflow UI (VM1, port 5050) → the experiment `MLFLOW_EXPERIMENT_NAME` → the
latest `sweep_sf0.1_<sha>` run. In the **Models** tab, the version that carries the `production` alias is the model being served.

> **Results.** The model metrics are not copied here: they change with every training run.
> The source of truth is the MLflow run that holds the `production` alias, through its
> `f1_macro`, per-class F1 and `baseline_f1_macro`. Quote them from there in the technical report.

## Limitations

- **Model selection uses the 2023 test set.** The best trial is chosen by its test macro-F1, so
  that score is slightly optimistic. A separate validation split (for example the last months of
  2022) would remove the bias.
- **Small, fixed hyperparameter grid** (5 configurations). There is no Bayesian search and no early stopping.
- **Argmax decision rule.** There is no per-class threshold tuning: class weights are the only lever on the
  balance between precision and recall.
- **No automated retraining.** Training runs on every merge to `main` or on a manual dispatch, not
  when drift is detected (see [monitoring.md](monitoring.md#limitations)).
