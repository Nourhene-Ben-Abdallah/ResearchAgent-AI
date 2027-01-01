"""Métriques de retrieval et évaluation de la recherche hybride sur le benchmark."""

import json
import logging
import os
import statistics
import time
from pathlib import Path

BENCHMARK = Path("data/benchmark/questions.jsonl")
REPORT = Path("reports/metrics.json")

log = logging.getLogger(__name__)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def score(results: list[tuple[list[str], set[str]]], prefix: str) -> dict:
    return {
        f"{prefix}_recall_at_5": statistics.mean(recall_at_k(r, g, 5) for r, g in results),
        f"{prefix}_recall_at_10": statistics.mean(recall_at_k(r, g, 10) for r, g in results),
        f"{prefix}_mrr": statistics.mean(reciprocal_rank(r, g) for r, g in results),
    }


def main() -> None:
    import mlflow
    from qdrant_client import QdrantClient

    from researchagent.indexing.embed import MODEL, embed
    from researchagent.indexing.qdrant_store import URL, search

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with BENCHMARK.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    answerable = [q for q in questions if q["relevant_chunks"]]
    client = QdrantClient(url=URL, timeout=60)
    embed(["warm-up"])  # le chargement du modèle ne compte pas dans la latence

    chunks, papers, latencies, details = [], [], [], []
    for q in answerable:
        start = time.perf_counter()
        hits = search(client, embed([q["question"]])[0], limit=10)
        latencies.append(time.perf_counter() - start)
        found = [h.payload["chunk_id"] for h in hits]
        # articles dans l'ordre de leur premier passage, sans doublons
        found_papers = list(dict.fromkeys(h.payload["paper_id"] for h in hits))
        chunks.append((found, set(q["relevant_chunks"])))
        papers.append((found_papers, set(q["relevant_papers"])))
        details.append({"id": q["id"], "retrieved": found})
        log.info("%s traité", q["id"])

    metrics = score(chunks, "chunk") | score(papers, "paper")
    metrics["latency_p95_s"] = statistics.quantiles(latencies, n=20)[-1]
    metrics = {k: round(v, 4) for k, v in metrics.items()}

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("retrieval")
    with mlflow.start_run(run_name="baseline-hybride-sans-reranker"):
        mlflow.log_params(
            {"embedding": MODEL, "fusion": "rrf", "reranker": "aucun", "questions": len(answerable)}
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(details, "resultats.json")
    log.info(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
