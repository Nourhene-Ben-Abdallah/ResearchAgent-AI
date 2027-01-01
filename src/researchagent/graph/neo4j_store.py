"""Stockage Neo4j : schéma, articles, auteurs et relations extraites."""

import csv
import json
import logging
import os
from pathlib import Path

from neo4j import GraphDatabase

INVENTORY = Path("data/raw/inventory.csv")
RELATIONS = Path("data/processed/relations.jsonl")
# MERGE des deux extrémités puis de la relation, qui garde son origine
PATTERNS = {
    "PROPOSES": "MERGE (a:Paper {id: row.source}) MERGE (b:Method {name: row.target})",
    "ADDRESSES": "MERGE (a:Paper {id: row.source}) MERGE (b:Task {name: row.target})",
    "EVALUATED_ON": "MERGE (a:Method {name: row.source}) MERGE (b:Dataset {name: row.target})",
}
UNIQUE = {"Paper": "id", "Author": "name", "Method": "name", "Task": "name", "Dataset": "name",
          "Metric": "name", "Result": "id"}

log = logging.getLogger(__name__)


def load_env(path: Path = Path(".env")) -> None:
    """Charge les variables du fichier .env sans écraser celles déjà définies."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


def get_driver():
    load_env()
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )


def read_papers(path: Path = INVENTORY) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            {
                "id": row["file"].removesuffix(".pdf"),  # même identifiant que paper_id des chunks
                "title": row["title"],
                "published": row["published"],
                "authors": [a.strip() for a in row["authors"].split(";") if a.strip()],
            }
            for row in csv.DictReader(f)
        ]


def load_relations(driver, path: Path = RELATIONS) -> None:
    if not path.exists():
        log.info("%s absent : relations non chargées", path)
        return
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for kind, merge in PATTERNS.items():
        driver.execute_query(
            f"UNWIND $rows AS row {merge} "
            f"MERGE (a)-[r:{kind} {{paper_id: row.paper_id}}]->(b) "
            "SET r.chunk_id = row.chunk_id, r.page = row.page, r.confidence = row.confidence",
            rows=[r for r in rows if r["type"] == kind],
        )


def build_graph() -> None:
    with get_driver() as driver:
        driver.verify_connectivity()
        for label, key in UNIQUE.items():
            driver.execute_query(
                f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
            )
        # MERGE : le script peut être relancé sans créer de doublons
        driver.execute_query(
            """
            UNWIND $papers AS row
            MERGE (p:Paper {id: row.id})
            SET p.title = row.title, p.published = row.published
            FOREACH (name IN row.authors |
                MERGE (a:Author {name: name})
                MERGE (p)-[:WRITTEN_BY]->(a))
            """,
            papers=read_papers(),
        )
        load_relations(driver)
        records, _, _ = driver.execute_query(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS total ORDER BY label"
        )
        for record in records:
            log.info("%s : %d", record["label"], record["total"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_graph()