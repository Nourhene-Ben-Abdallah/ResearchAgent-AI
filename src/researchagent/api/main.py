from fastapi import FastAPI, HTTPException
from prometheus_client import make_asgi_app

from researchagent.api.metrics import REQUESTS
from researchagent.api.schemas import AskRequest

app = FastAPI(title="ResearchAgent AI")
app.mount("/metrics", make_asgi_app())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    REQUESTS.labels(request.mode).inc()
    raise HTTPException(status_code=501, detail="Pipeline à implémenter")
