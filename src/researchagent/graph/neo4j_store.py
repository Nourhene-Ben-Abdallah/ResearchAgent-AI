"""Stockage Neo4j : contraintes du schéma et chargement des articles et auteurs."""

import csv
import logging
import os
from pathlib import Path

from neo4j import GraphDatabase

INVENTORY = Path("data/raw/inventory.csv")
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
        records, _, _ = driver.execute_query(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS total ORDER BY label"
        )
        for record in records:
            log.info("%s : %d", record["label"], record["total"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_graph()
