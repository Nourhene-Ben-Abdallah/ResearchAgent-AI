from types import SimpleNamespace

from researchagent.retrieval.rerank import rerank


def hit(text: str):
    return SimpleNamespace(payload={"title": "t", "section": "s", "text": text})


def test_rerank_orders_by_score():
    hits = [hit("a"), hit("b"), hit("c")]
    result = rerank("q", hits, top_k=2, scorer=lambda q, passages: [0.1, 0.9, 0.5])
    assert result == [hits[1], hits[2]]


def test_rerank_empty():
    assert rerank("q", []) == []
