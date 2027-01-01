"""Tire un passage par article, dans 45 articles, pour rédiger le benchmark."""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
OUTPUT = Path("reports/echantillon.txt")
N_PAPERS = 45
SECTIONS = re.compile(
    r"abstract|introduction|method|approach|experiment|result|evaluation|conclusion",
    re.IGNORECASE,
)


def main() -> None:
    by_paper = defaultdict(list)
    with CHUNKS.open(encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            long_enough = len(chunk["text"].split()) >= 150
            if chunk["type"] == "text" and long_enough and SECTIONS.search(chunk["section"]):
                by_paper[chunk["paper_id"]].append(chunk)

    rng = random.Random(42)  # même échantillon à chaque exécution
    papers = rng.sample(sorted(by_paper), min(N_PAPERS, len(by_paper)))
    blocks = []
    for paper in sorted(papers):
        c = rng.choice(by_paper[paper])
        blocks.append(f"### {c['chunk_id']} | {c['title']} | {c['section']}\n{c['text']}")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text("\n\n".join(blocks), encoding="utf-8")
    print(f"{len(blocks)} passages écrits dans {OUTPUT}")


if __name__ == "__main__":
    main()
