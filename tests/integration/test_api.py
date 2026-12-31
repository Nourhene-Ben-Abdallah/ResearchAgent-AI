from fastapi.testclient import TestClient

from researchagent.api.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_invalid_payload():
    assert client.post("/ask", json={"question": ""}).status_code == 422
