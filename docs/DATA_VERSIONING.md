# Data versioning (DVC)

Git stores small pointers and hashes; the data itself lives in a DVC remote on VM1.

```
data/data.csv  ->  preprocess  ->  data.parquet, train_flights.parquet, lookups.json
                                   train_flights.parquet -> reference -> src/monitoring/reference.json
```

| File | What it is |
|---|---|
| `data/data.csv.dvc` | pointer (md5) to the BTS 2022-2023 flights (see Origin below) |
| `dvc.yaml` | the pipeline: command, inputs and outputs of each stage |
| `dvc.lock` | md5 of every input and output of the last run |
| `.dvc/config` | the two remotes |

## Origin of `data.csv`

`data.csv` is not the raw download. It is byte-identical (md5 `0b2d94c9...`) to
`data/features.csv` of the `bosscat` branch:

```
combined.csv (6.1 GB, md5 3ddb0999...)  ->  src/build_features.py  ->  features.csv = data.csv
```

That script (commit `e212fd2`) drops cancelled and diverted flights and rows without an
arrival delay, removes post-departure columns and renames to the API field names.
`combined.csv` is not in this pipeline.

## Setup (once per person)

The remotes use the SSH host name `vm1`, so no address or user is committed. Add it to
`~/.ssh/config` (VM1 is only reachable inside DEI's network / VPN):

```
Host vm1
    HostName <VM1 address>
    User <your user>
```

```bash
uv sync --group data
```

```bash
uv run --group data dvc pull
```

## Daily use

After changing preprocessing code or the raw data:

```bash
uv run --group data dvc repro
```

```bash
uv run --group data dvc push
```

Then commit `dvc.lock` (and `reference.json` / `data/data.csv.dvc` if they changed).
Push the data **before** merging: CD can only pull what is in the remote.

A new `data.csv` is registered with `uv run --group data dvc add data/data.csv`.

## Going back to an older version

```bash
git checkout <commit>
```

```bash
uv run --group data dvc pull
```

## From a model to its data

Every MLflow run has the tags `commit_sha`, `data_md5` and `lookups_md5`. Check out that
commit: `data_md5` is the md5 of `data/train_flights.parquet` in its `dvc.lock`. If it
differs, the model was not trained on the committed data.

## First push

The first version was built on one machine and its cache is in `~/.cache/dvc-flight`
there. Until it is pushed, that is the only copy. In a clone of this branch on that machine:

```bash
uv run --group data dvc config --local cache.dir ~/.cache/dvc-flight
```

```bash
uv run --group data dvc push
```

## One-time setup on VM1

```bash
sudo mkdir -p /srv/dvc-store /srv/dvc-cache
```

The GitHub runner user must be able to write `/srv/dvc-cache` and read `/srv/dvc-store`;
whoever runs `dvc push` must be able to write `/srv/dvc-store`. `Permission denied` on
`/srv/dvc-cache/files` means the folder still belongs to `root`:

```bash
sudo chown -R <runner user>:<runner user> /srv/dvc-cache
```

With different Unix users sharing a folder, use a shared group, `chmod g+rwX` and `chmod g+s`.

To test by hand on VM1 (installs only DVC):

```bash
uv run --only-group data dvc pull -r vm1-local
```

## CD integration

Job `train-model` in `.github/workflows/2_continuous_delivery.yml` pulls the data pinned by the
commit (cache in `/srv/dvc-cache`), fails if `dvc status` is not clean, and mounts `data/`
read-only into the training container, so training cannot silently rebuild it.
The repository variable `TRAIN_DATA_DIR` is no longer used.

## Why it is built this way

- **`data.csv` tracked, not just the parquet**: the CSV to parquet conversion is part of the history.
- **`/data/*.*` in `.gitignore`, not `/data/*`**: DVC reads the latter as "`data/` is ignored"
  and silently skips `data.csv.dvc` on push and pull.
- **No training stage**: GitHub Actions and MLflow already run and record training.
- **`reference.json` stays in git** (`cache: false`): the monitoring workflow reads it from
  the checkout; DVC still records which training data produced it.
- **`uv run` in stage commands**: library versions come from `uv.lock`.
- **Cache outside the runner workspace**: `actions/checkout` wipes the workspace each run.
- **Read-only data in training**: a stale or missing file fails the job instead of being
  silently rebuilt.
- **No DVC in the training or serving images**: data is pulled by the runner and mounted.
