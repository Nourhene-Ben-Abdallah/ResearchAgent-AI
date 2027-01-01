"""Extraction des entités (Method, Dataset, Metric, Task) des chunks avec GLiNER."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "urchade/gliner_medium-v2.1"
LABELS = {
    "research method or model": "Method",
    "dataset": "Dataset",
    "evaluation metric": "Metric",
    "research task": "Task",
}
WINDOW, STEP = 350, 300  # en tokens GLiNER, dont la limite est 384
TOKEN = re.compile(r"\w+(?:[-_]\w+)*|\S")  # même découpage que GLiNER
NOISE = {"external documents", "curated corpus", "baseline", "baselines", "performance", "your task",
         "model", "models", "method", "methods", "dataset", "datasets", "task", "tasks", "metric", "metrics"}
ALIASES = {"retrieval-augmented generation": "rag", "retrieval augmented generation": "rag",
           "llms": "llm", "large language model": "llm", "large language models": "llm",
           "multihop qa": "multi-hop qa", "natural questions": "nq", "llama 2": "llama2"}


def windows(text: str) -> list[str]:
    spans = [m.span() for m in TOKEN.finditer(text)]
    parts = []
    for start in range(0, len(spans), STEP):
        last = min(start + WINDOW, len(spans)) - 1
        parts.append(text[spans[start][0] : spans[last][1]])
        if start + WINDOW >= len(spans):
            break
    return parts


def normalize(name: str) -> str | None:
    """Nom unifié, ou None si c'est du bruit."""
    key = name.lower()
    if key in NOISE:
        return None
    key = re.sub(r"\s+tasks?$", "", key)
    key = ALIASES.get(key, key)
    return key if len(key) > 1 and key not in NOISE else None


def clean(entities: list[dict]) -> list[dict]:
    """Retire le bruit, unifie les synonymes et donne un seul type à chaque nom."""
    kept = [{**e, "key": key} for e in entities if (key := normalize(e["name"]))]
    votes = defaultdict(Counter)
    for e in kept:
        votes[e["key"]][e["type"]] += 1
    return [{**e, "type": votes[e["key"]].most_common(1)[0][0]} for e in kept]


def extract(model, chunk: dict, threshold: float) -> list[dict]:
    found = {}
    for part in windows(chunk["text"]):
        for e in model.predict_entities(part, list(LABELS), threshold=threshold):
            name = " ".join(e["text"].split())
            key = (LABELS[e["label"]], name.lower())
            if key not in found or e["score"] > found[key]["confidence"]:
                found[key] = {
                    "type": key[0],
                    "name": name,
                    "confidence": round(float(e["score"]), 3),
                    **{k: chunk[k] for k in ("paper_id", "chunk_id", "page")},
                }
    return list(found.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/entities.jsonl"))
    parser.add_argument("--papers", type=int, default=5, help="nombre d'articles à traiter")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    import torch
    from gliner import GLiNER

    with args.input.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    papers = set(sorted({c["paper_id"] for c in chunks})[: args.papers])
    model = GLiNER.from_pretrained(MODEL).to("cuda" if torch.cuda.is_available() else "cpu")

    entities = [e for c in chunks if c["paper_id"] in papers for e in extract(model, c, args.threshold)]
    entities = clean(entities)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for entity in entities:
            out.write(json.dumps(entity, ensure_ascii=False) + "\n")

    print(f"{len(papers)} articles, {len(entities)} mentions")
    for label in LABELS.values():
        top = Counter(e["key"] for e in entities if e["type"] == label).most_common(10)
        print(label, top)


if __name__ == "__main__":
    main()