import csv
import json
from pathlib import Path

data = Path("data/processed")


def key(r):
    return r["type"], r["source"], r["target"], r["paper_id"].rstrip("0")


with (data / "relations_controle_final.csv").open(encoding="utf-8-sig") as f:
    wrong = {key(r) for r in csv.DictReader(f, delimiter=";") if r["correct"] == "0"}
path = data / "relations.jsonl"
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
kept = [r for r in rows if key(r) not in wrong]
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
print(len(rows), "->", len(kept))