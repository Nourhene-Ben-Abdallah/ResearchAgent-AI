"""Paires (question, passages pertinents, négatifs difficiles) à partir de QASPER."""

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path

OUTPUTS = {
    "train": Path("data/processed/pairs.jsonl"),
    "validation": Path("data/processed/pairs_val.jsonl"),
}
REVISION = "refs/pr/4"  # version Parquet de QASPER (sans script de chargement)
N_NEGATIVES = 4

log = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25_rank(query: str, passages: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Indices des passages, du plus proche au moins proche de la question."""
    docs = [Counter(tokenize(p)) for p in passages]
    lengths = [sum(d.values()) for d in docs]
    mean_length = sum(lengths) / len(docs) or 1
    df = Counter(term for d in docs for term in d)
    terms = set(tokenize(query))

    def score(i: int) -> float:
        norm = k1 * (1 - b + b * lengths[i] / mean_length)
        return sum(
            math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5)) * docs[i][t] * (k1 + 1) / (docs[i][t] + norm)
            for t in terms
            if t in docs[i]
        )

    return sorted(range(len(passages)), key=score, reverse=True)


def paper_pairs(paper: dict, n_negatives: int = N_NEGATIVES) -> list[dict]:
    """Les négatifs sont les passages du même article les plus proches de la question."""
    passages = [p.strip() for section in paper["full_text"]["paragraphs"] for p in section if p.strip()]
    records = []
    for question, answers in zip(paper["qas"]["question"], paper["qas"]["answers"], strict=True):
        evidence = {e.strip() for a in answers["answer"] for e in a["evidence"]}
        # les preuves tirées de tableaux (FLOAT SELECTED) ne sont pas des paragraphes : ignorées
        positives = [p for p in passages if p in evidence]
        if not positives:
            continue
        negatives = [passages[i] for i in bm25_rank(question, passages) if passages[i] not in evidence]
        if negatives:
            records.append({"query": question, "pos": positives, "neg": negatives[:n_negatives]})
    return records


def build_pairs() -> None:
    from datasets import load_dataset

    for split, path in OUTPUTS.items():
        papers = load_dataset("allenai/qasper", split=split, revision=REVISION)
        records = [r for paper in papers for r in paper_pairs(paper)]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        log.info("%s : %d articles, %d questions écrites dans %s", split, len(papers), len(records), path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_pairs()
