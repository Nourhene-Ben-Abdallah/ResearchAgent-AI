from researchagent.evaluation.retrieval_metrics import recall_at_k, reciprocal_rank
from researchagent.ingestion.chunk import chunk_text


def test_chunk_overlap():
    assert chunk_text("a b c d e", size=3, overlap=1) == ["a b c", "c d e"]


def test_metrics():
    assert recall_at_k(["x", "y"], {"y", "z"}, k=2) == 0.5
    assert reciprocal_rank(["x", "y"], {"y"}) == 0.5
