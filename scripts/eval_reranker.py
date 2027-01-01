import json
from pathlib import Path

from researchagent.retrieval.rerank import score

text = Path("reports/candidates.jsonl").read_text(encoding="utf-8")
rows = [json.loads(line) for line in text.split("\n") if line]


def evaluate(n, use_reranker):
    mrr = recall = 0.0
    for r in rows:
        cands = r["candidates"][:n]
        if use_reranker:
            s = score(r["query"], [c["text"] for c in cands])
            cands = [cands[i] for i in sorted(range(len(cands)), key=s.__getitem__, reverse=True)]
        flags = [c["chunk_id"] in r["relevant"] for c in cands]
        mrr += next((1 / i for i, ok in enumerate(flags, 1) if ok), 0)
        recall += sum(flags[:5]) / len(r["relevant"])
    label = "avec reranker" if use_reranker else "sans reranker"
    print(f"{n} candidats, {label} : MRR={mrr / len(rows):.4f} Recall@5={recall / len(rows):.4f}")


for n in (10, 30):
    evaluate(n, False)
    evaluate(n, True)