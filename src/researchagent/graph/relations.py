"""Relations PROPOSES, ADDRESSES et EVALUATED_ON avec un LLM, limitées aux entités de GLiNER."""

import argparse
import csv
import json
import random
import re
from pathlib import Path

MODEL = "Qwen/Qwen2.5-3B-Instruct"
IGNORE = {"llm", "lm", "issup", "bm25", "error analysis", "experiments", "ablation study",
          "corpora", "bert-based"}
# autres écritures d'un nom unifié, pour le retrouver dans le texte
VARIANTS = {"rag": ["retrieval-augmented generation", "retrieval augmented generation"],
            "multi-hop qa": ["multihop qa"], "nq": ["natural questions"], "llama2": ["llama 2"]}
PROMPT = """You extract facts about ONE research paper. Use only names from the candidate lists.
Answer with JSON only:
{{"proposes": [methods introduced by THIS paper, not cited ones],
  "addresses": [tasks this paper works on],
  "evaluations": [[method, dataset], ...]}}
List each pair only once.

Title: {title}
Methods: {methods}
Tasks: {tasks}
Datasets: {datasets}

Excerpts:
{excerpts}"""


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def select_chunks(chunks: list[dict], entities: list[dict]) -> list[dict]:
    """Début de l'article, plus les trois passages qui citent le plus de datasets."""
    counts = {}
    for e in entities:
        if e["type"] == "Dataset":
            counts[e["chunk_id"]] = counts.get(e["chunk_id"], 0) + 1
    best = sorted(chunks[3:], key=lambda c: counts.get(c["chunk_id"], 0), reverse=True)[:3]
    return chunks[:3] + best


def parse_answer(answer: str) -> dict:
    """Lit le JSON ; s'il est incomplet, récupère ce qui est lisible."""
    try:
        return json.loads(re.search(r"\{.*\}", answer, re.DOTALL).group())
    except (AttributeError, json.JSONDecodeError):
        print("JSON incomplet, récupération partielle")
    data = {}
    for field in ("proposes", "addresses"):
        if m := re.search(rf'"{field}"\s*:\s*\[([^\[\]]*)\]', answer):
            data[field] = re.findall(r'"([^"]*)"', m.group(1))
    tail = answer.partition('"evaluations"')[2]
    pairs = re.findall(r'\[\s*"([^"]*)"\s*,\s*"([^"]*)"\s*\]', tail)
    data["evaluations"] = [list(p) for p in dict.fromkeys(pairs)]
    return data


def locate(text: str, key: str) -> int:
    """Position du nom (mot entier) dans le texte, ou -1."""
    for name in [key, *VARIANTS.get(key, [])]:
        if m := re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE):
            return m.start()
    return -1


def evidence(chunks: list[dict], names: list[str]) -> tuple[dict, str]:
    """Chunk qui contient la cible et le plus de noms, avec un extrait centré sur la cible."""
    best = max(chunks, key=lambda c: (locate(c["text"], names[-1]) >= 0,
                                      sum(locate(c["text"], n) >= 0 for n in names)))
    pos = max(locate(best["text"], names[-1]), 0)
    return best, best["text"][max(pos - 300, 0) : pos + 300]


def build_relations(paper_id: str, chunks: list[dict], entities: list[dict], answer: str) -> list[dict]:
    """Garde uniquement les noms proposés par GLiNER, avec un passage justificatif."""
    data = parse_answer(answer)
    known = {(e["type"], e["key"]): e for e in entities}

    def find(label: str, name) -> dict | None:
        return known.get((label, str(name).lower()))

    def record(kind: str, source: str, target: dict, confidence: float) -> dict:
        names = [source, target["key"]] if kind == "EVALUATED_ON" else [target["key"]]
        chunk, excerpt = evidence(chunks, names)
        return {"type": kind, "source": source, "target": target["key"], "paper_id": paper_id,
                "chunk_id": chunk["chunk_id"], "page": chunk["page"], "confidence": confidence,
                "excerpt": excerpt}

    found = {}
    for field, kind, label in (("proposes", "PROPOSES", "Method"), ("addresses", "ADDRESSES", "Task")):
        for name in data.get(field) or []:
            if e := find(label, name):
                found[kind, paper_id, e["key"]] = record(kind, paper_id, e, e["confidence"])
    for pair in data.get("evaluations") or []:
        if isinstance(pair, list) and len(pair) == 2:
            method, dataset = find("Method", pair[0]), find("Dataset", pair[1])
            if method and dataset:
                confidence = min(method["confidence"], dataset["confidence"])
                key = ("EVALUATED_ON", method["key"], dataset["key"])
                found[key] = record("EVALUATED_ON", method["key"], dataset, confidence)
    return list(found.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--entities", type=Path, default=Path("data/processed/entities.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/relations.jsonl"))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype="auto", device_map="auto")
    chunks = read_jsonl(args.chunks)
    entities = [e for e in read_jsonl(args.entities) if e["key"] not in IGNORE]

    relations = []
    for paper_id in sorted({e["paper_id"] for e in entities}):
        own = [c for c in chunks if c["paper_id"] == paper_id]
        mine = [e for e in entities if e["paper_id"] == paper_id]
        selected = select_chunks(own, mine)

        def names(label: str, entities: list[dict] = mine) -> str:
            return ", ".join(sorted({e["key"] for e in entities if e["type"] == label}))

        prompt = PROMPT.format(
            title=own[0]["title"], methods=names("Method"), tasks=names("Task"), datasets=names("Dataset"),
            excerpts="\n\n".join(c["text"][:2000] for c in selected),
        )
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        output = model.generate(**inputs, max_new_tokens=2000, do_sample=False)
        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        result = build_relations(paper_id, own, mine, answer)
        print(paper_id, len(result), "relations")
        relations += result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for relation in relations:
            out.write(json.dumps(relation, ensure_ascii=False) + "\n")

    sample = random.Random(42).sample(relations, min(50, len(relations)))
    fields = ["type", "source", "target", "paper_id", "page", "excerpt", "correct"]
    with args.output.with_name("relations_controle.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sample)
    print(len(relations), "relations au total,", len(sample), "à contrôler")


if __name__ == "__main__":
    main()