"""Exporte les 30 passages retrouvés pour chaque question du benchmark (à reclasser sur Kaggle)."""

import json
from pathlib import Path

from qdrant_client import QdrantClient

from researchagent.indexing.embed import embed
from researchagent.indexing.qdrant_store import URL, search

client = QdrantClient(url=URL, timeout=60)
with Path("data/benchmark/questions.jsonl").open(encoding="utf-8") as f:
    questions = [q for q in map(json.loads, f) if q["relevant_chunks"]]

with Path("reports/candidates.jsonl").open("w", encoding="utf-8") as out:
    for q in questions:
        hits = search(client, embed([q["question"]])[0], limit=30)
        candidates = [
            {"chunk_id": h.payload["chunk_id"], "text": "\n".join(h.payload[k] for k in ("title", "section", "text"))}
            for h in hits
        ]
        record = {"query": q["question"], "relevant": q["relevant_chunks"], "candidates": candidates}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(q["id"], len(candidates))
