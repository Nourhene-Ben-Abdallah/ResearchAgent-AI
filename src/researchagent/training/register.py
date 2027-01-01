"""Trace les essais du reranker dans MLflow et enregistre le modèle retenu."""

import os

import mlflow
from mlflow import MlflowClient

NAME = "reranker"
BASE = "BAAI/bge-reranker-v2-m3"
MINILM = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Valeurs relevées dans les sorties Kaggle (benchmark : 44 questions).
RUNS = {
    "pretraine": ({"model": BASE},
                  {"val_mrr": 0.6571, "val_recall_at_5": 0.8828, "bench_mrr": 0.6667, "bench_recall_at_5": 0.8295}),
    "finetuning-v1": ({"epochs": 2, "lr": 2e-5, "negatifs": "meme article"},
                      {"val_mrr": 0.8723, "val_recall_at_5": 0.9634, "bench_mrr": 0.2441, "bench_recall_at_5": 0.3409}),
    "finetuning-v2": ({"epochs": 1, "lr": 6e-6, "negatifs": "meme article + autres questions"},
                      {"val_mrr": 0.8167, "val_recall_at_5": 0.9431, "bench_mrr": 0.4757, "bench_recall_at_5": 0.6705}),
    "minilm": ({"model": MINILM, "candidats": 10},
               {"bench_mrr": 0.6438, "bench_recall_at_5": 0.7841}),
}


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("reranker")
    ids = {}
    for name, (params, metrics) in RUNS.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if name == "minilm":
                mlflow.log_dict({"model": MINILM}, "reranker/model.json")
            ids[name] = run.info.run_id

    client = MlflowClient()
    if not client.search_registered_models(f"name='{NAME}'"):
        client.create_registered_model(NAME)
    run_id = ids["minilm"]
    uri = client.get_run(run_id).info.artifact_uri
    version = client.create_model_version(NAME, f"{uri}/reranker", run_id=run_id).version
    client.set_registered_model_alias(NAME, "staging", version)
    print(f"{MINILM} enregistré : version {version}, alias @staging")


if __name__ == "__main__":
    main()