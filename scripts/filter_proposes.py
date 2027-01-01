"""Garde PROPOSES seulement si la méthode est dans le titre ou dans une phrase de contribution."""

import csv
import json
import random
import re
import shutil
from pathlib import Path

DATA = Path("data/processed")
GENERIC = {"rag", "retriever", "reranker", "reranking", "critique", "lora", "faiss",
           "our method", "empirical validations"}
CUE = re.compile(r"\b(we\s+(\w+\s+)?(propose|introduce|present|develop)|this\s+(paper|work)\s+"
                 r"(proposes|introduces|presents)|is\s+proposed)\b", re.IGNORECASE)

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mentions(text: str, name: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE))


def is_proposed(method: str, chunks: list[dict]) -> bool:
    if method in GENERIC or not chunks:
        return False
    if mentions(chunks[0]["title"], method):
        return True
    start = " ".join(" ".join(c["text"] for c in chunks[:3]).split())
    return any(CUE.search(s) and mentions(s, method) for s in re.split(r"(?<=[.!?])\s+", start))

JUNK = re.compile(r"experiment|future|challenge|vlsp|"
                  r"^(training|fine-tuning|complex|queries|nlp|term matching)$")


def keep(r: dict, chunks: list[dict]) -> bool:
    if r["type"] == "PROPOSES":
        return is_proposed(r["target"], chunks)
    if r["type"] == "ADDRESSES":
        task = r["target"]
        if JUNK.search(task) or not chunks:
            return False
        return mentions(chunks[0]["title"], task) or mentions(chunks[0]["text"], task)
    return True
def main() -> None:
    relations = read_jsonl(DATA / "relations.jsonl")
    chunks = read_jsonl(DATA / "chunks.jsonl")
    papers = {}
    for c in chunks:
        papers.setdefault(c["paper_id"], []).append(c)
    kept = [r for r in relations if keep(r, papers.get(r["paper_id"], []))]
    if len(kept) < len(relations):
        shutil.copy(DATA / "relations.jsonl", DATA / "relations_brutes.jsonl")
        with (DATA / "relations.jsonl").open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)

    sample = random.Random(42).sample(kept, min(50, len(kept)))
    fields = ["type", "source", "target", "paper_id", "page", "excerpt", "correct"]
    with (DATA / "relations_controle_filtre.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sample)
    for r in kept:
        if r["type"] == "PROPOSES":
            print(r["paper_id"], r["target"])
    print(len(relations), "->", len(kept), "relations")


if __name__ == "__main__":
    main()
