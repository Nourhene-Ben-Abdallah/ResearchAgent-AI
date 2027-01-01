"""Reclasse les passages retrouvés avec le reranker (fine-tuné si présent)."""

import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

LOCAL = Path("artifacts/reranker")
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"

@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = os.getenv("RERANKER_MODEL") or (str(LOCAL) if LOCAL.exists() else BASE)
    # float() : les poids fp16 sont trop lents (ou non gérés) sur CPU
    model = AutoModelForSequenceClassification.from_pretrained(name).float().eval()
    return AutoTokenizer.from_pretrained(name), model


def score(query: str, passages: list[str]) -> list[float]:
    import torch

    tokenizer, model = _load()
    scores: list[float] = []
    with torch.no_grad():
        for i in range(0, len(passages), 8):
            part = passages[i : i + 8]
            batch = tokenizer(
                [query] * len(part), part, padding=True, truncation="only_second", max_length=512,
                return_tensors="pt",
            )
            scores += model(**batch).logits.view(-1).tolist()
    return scores


def rerank(query: str, hits: list, top_k: int = 5, scorer: Callable = score) -> list:
    """Retourne les top_k résultats Qdrant, du plus pertinent au moins pertinent."""
    if not hits:
        return []
    texts = ["\n".join(h.payload[k] for k in ("title", "section", "text")) for h in hits]
    scores = scorer(query, texts)
    order = sorted(range(len(hits)), key=scores.__getitem__, reverse=True)
    return [hits[i] for i in order[:top_k]]
