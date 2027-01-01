from researchagent.agents import synthesis


def test_cited_numbers():
    assert synthesis.cited_numbers("A [2]. B [1, 2]. C [x].") == [1, 2]


def test_synthesize_flags_invalid_citations(monkeypatch):
    monkeypatch.setattr(synthesis, "generate", lambda *args: "Oui [1] [7].")
    passage = {"chunk_id": "p_0001", "title": "T", "section": "S", "page": 1, "text": "x"}
    result = synthesis.synthesize("q ?", [passage], model="test")
    assert [s["chunk_id"] for s in result["sources"]] == ["p_0001"]
    assert result["invalid_citations"] == [7]
