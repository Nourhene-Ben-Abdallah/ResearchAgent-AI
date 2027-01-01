"""Agent de synthèse : réponse citée [n] à partir des passages retrouvés."""

import argparse
import gc
import os
import re
import time
from pathlib import Path

import requests
import yaml

PROMPT = Path("configs/prompts/synthesis.txt")
CONFIG = Path(f"configs/{os.getenv('APP_ENV', 'dev')}.yaml")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MAX_CHARS = 2800  # par passage, pour que le contexte tienne dans num_ctx
TOP_K = 3  # passages envoyés au LLM


def build_context(passages: list[dict]) -> str:
    return "\n\n".join(
        f"[{n}] {p['title']} | {p['section']} | page {p['page']}\n{p['text'][:MAX_CHARS]}"
        for n, p in enumerate(passages, start=1)
    )


def cited_numbers(answer: str) -> list[int]:
    """Numéros cités, y compris sous la forme [1, 2]."""
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
    return sorted({int(n) for group in groups for n in group.split(",")})


def generate(question: str, passages: list[dict], model: str) -> str:
    system = PROMPT.read_text(encoding="utf-8") + "\nRéponds en trois phrases au plus, dans la langue de la question."
    user = f"Passages :\n{build_context(passages)}\n\nQuestion : {question}"
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1, "num_ctx": 6144, "num_predict": 300},
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def synthesize(question: str, passages: list[dict], model: str | None = None) -> dict:
    model = model or yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["llm_model"]
    answer = generate(question, passages, model)
    numbers = cited_numbers(answer)
    sources = [
        {"n": n, **{k: passages[n - 1][k] for k in ("chunk_id", "title", "section", "page")}}
        for n in numbers
        if 1 <= n <= len(passages)
    ]
    invalid = [n for n in numbers if not 1 <= n <= len(passages)]
    return {"answer": answer, "sources": sources, "invalid_citations": invalid}


def main() -> None:
    from qdrant_client import QdrantClient

    from researchagent.indexing.embed import embed, load_model
    from researchagent.indexing.qdrant_store import URL, search
    from researchagent.retrieval import rerank as reranker

    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--candidates", type=int, default=10, help="passages à reclasser")
    parser.add_argument("--no-rerank", action="store_true", help="pour comparer sans reranker")
    args = parser.parse_args()

    start = time.perf_counter()
    limit = TOP_K if args.no_rerank else args.candidates
    hits = search(QdrantClient(url=URL, timeout=60), embed([args.question])[0], limit=limit)
    retrieval_s = time.perf_counter() - start
    # libère bge-m3 avant de charger le reranker (peu de RAM disponible)
    load_model.cache_clear()
    gc.collect()

    start = time.perf_counter()
    if not args.no_rerank:
        hits = reranker.rerank(args.question, hits, top_k=TOP_K)
        reranker._load.cache_clear()
        gc.collect()
    rerank_s = time.perf_counter() - start

    start = time.perf_counter()
    result = synthesize(args.question, [h.payload for h in hits])
    generation_s = time.perf_counter() - start

    print(f"\n{result['answer']}\n")
    for s in result["sources"]:
        print(f"[{s['n']}] {s['title']} | {s['section']} | page {s['page']} ({s['chunk_id']})")
    if not result["sources"]:
        print("Attention : aucune citation valide.")
    if result["invalid_citations"]:
        print(f"Citations inexistantes : {result['invalid_citations']}")
    print(
        f"\nRecherche (avec chargement) : {retrieval_s:.1f} s | "
        f"Reranking (avec chargement) : {rerank_s:.1f} s | Génération : {generation_s:.1f} s"
    )


if __name__ == "__main__":
    main()