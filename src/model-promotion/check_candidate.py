import os
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

candidate_alias = os.getenv('CANDIDATE_ALIAS')
if not candidate_alias:
    raise EnvironmentError("Missing required env var: CANDIDATE_ALIAS")

champion_alias = os.getenv('CHAMPION_ALIAS')
if not champion_alias:
    raise EnvironmentError("Missing required env var: CHAMPION_ALIAS")

metric = os.getenv('GATE_METRIC')
if not metric:
    raise EnvironmentError("Missing required env var: GATE_METRIC")

gate_threshold = os.getenv('GATE_THRESHOLD')
if not gate_threshold:
    raise EnvironmentError("Missing required env var: GATE_THRESHOLD")
gate_threshold = float(gate_threshold)

model_name = os.getenv('MLFLOW_MODEL_NAME')
if not model_name:
    raise EnvironmentError("Missing required env var: MLFLOW_MODEL_NAME")


def metric_of(client, alias):
    try:
        version = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None
    value = client.get_run(version.run_id).data.metrics.get(metric)
    if value is None:
        raise RuntimeError(f"Model {model_name}@{alias} (version {version.version}) has no metric '{metric}'")
    return version.version, value


def check_candidate():
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not mlflow_uri:
        raise RuntimeError("Missing env var MLFLOW_TRACKING_URI")

    print(f"Connecting to MLflow at {mlflow_uri}")
    client = MlflowClient(tracking_uri=mlflow_uri)

    candidate = metric_of(client, candidate_alias)
    if candidate is None:
        raise RuntimeError(f"No model tagged '{candidate_alias}' found for {model_name}")
    cand_version, cand_value = candidate
    print(f"Candidate:  {model_name} version {cand_version} ('{candidate_alias}') {metric} = {cand_value:.4f}")

    champion = metric_of(client, champion_alias)
    if champion is None:
        print(f"No model tagged '{champion_alias}' yet: candidate passes the gate")
        return
    champ_version, champ_value = champion
    print(f"Production: {model_name} version {champ_version} ('{champion_alias}') {metric} = {champ_value:.4f}")

    floor = champ_value * gate_threshold
    if cand_value < floor:
        raise RuntimeError(
            f"Candidate {metric} {cand_value:.4f} < {gate_threshold} x production {champ_value:.4f} = {floor:.4f}: not promoted, production keeps version {champ_version}"
        )

    print(f"Candidate {metric} {cand_value:.4f} >= {gate_threshold} x production {champ_value:.4f} = {floor:.4f}: passes the gate")
    
if __name__ == "__main__":
    check_candidate()