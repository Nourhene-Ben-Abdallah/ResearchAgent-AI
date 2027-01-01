"""Indexe les chunks dans Qdrant et fait une recherche hybride."""

import argparse
import json
import logging
import os
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from researchagent.indexing.embed import OUTPUT, embed

COLLECTION = "chunks"
URL = os.getenv("QDRANT_URL", "http://localhost:6333")

log = logging.getLogger(__name__)


def to_sparse(weights: dict) -> models.SparseVector:
    return models.SparseVector(
        indices=[int(k) for k in weights], values=list(weights.values())
    )


def to_point(record: dict) -> models.PointStruct:
    payload = {k: v for k, v in record.items() if k not in ("dense", "sparse")}
    return models.PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, record["chunk_id"])),
        vector={"dense": record["dense"], "sparse": to_sparse(record["sparse"])},
        payload=payload,
    )


def upsert(client: QdrantClient, path: Path = OUTPUT) -> int:
    with path.open(encoding="utf-8") as f:
        points = [to_point(json.loads(line)) for line in f]
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=len(points[0].vector["dense"]), distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    client.upload_points(COLLECTION, points, batch_size=64, wait=True)
    return len(points)


def search(client: QdrantClient, vector: dict, limit: int = 5) -> list:
    """Fusion RRF des 30 meilleurs résultats dense et sparse."""
    return client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=vector["dense"], using="dense", limit=30),
            models.Prefetch(
                query=to_sparse(vector["sparse"]), using="sparse", limit=30
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
    ).points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", help="question à tester (sinon : indexation)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    client = QdrantClient(url=URL, timeout=60)

    if not args.query:
        log.info("%d chunks indexés", upsert(client))
        return
    for hit in search(client, embed([args.query])[0]):
        p = hit.payload
        print(f"\n{p['paper_id']} p.{p['page']} | {p['section']}\n{p['text'][:250]}")


if __name__ == "__main__":
    main()
