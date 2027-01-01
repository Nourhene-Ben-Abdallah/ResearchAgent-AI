"""Calcule les embeddings dense et sparse des chunks avec bge-m3."""

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path

MODEL = "BAAI/bge-m3"
CHUNKS = Path("data/processed/chunks.jsonl")
OUTPUT = Path("data/processed/embeddings.jsonl")

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model():
    import torch
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel(MODEL, use_fp16=torch.cuda.is_available())


def embed(texts: list[str], batch_size: int = 12) -> list[dict]:
    out = load_model().encode(
        texts,
        batch_size=batch_size,
        max_length=1024,
        return_dense=True,
        return_sparse=True,
    )
    return [
        {
            "dense": [round(float(x), 6) for x in dense],
            "sparse": {str(k): round(float(v), 6) for k, v in sparse.items()},
        }
        for dense, sparse in zip(out["dense_vecs"], out["lexical_weights"], strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=CHUNKS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    with args.input.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    texts = [f"{c['title']}\n{c['section']}\n{c['text']}" for c in chunks]
    vectors = embed(texts)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for chunk, vector in zip(chunks, vectors, strict=True):
            out.write(json.dumps({**chunk, **vector}, ensure_ascii=False) + "\n")
    log.info("%d embeddings écrits dans %s", len(vectors), args.output)


if __name__ == "__main__":
    main()
