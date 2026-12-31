"""Collecte arXiv : PDF + inventaire (licence, SHA-256). Relançable sans doublons."""

import csv
import hashlib
import logging
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import yaml

API_URL = "https://export.arxiv.org/api/query"
OAI_URL = "https://oaipmh.arxiv.org/oai"
PDF_URL = "https://arxiv.org/pdf/{}"
RAW = Path("data/raw")
QUARANTINE = Path("data/quarantine")
INVENTORY = RAW / "inventory.csv"
FIELDS = ["arxiv_id", "title", "authors", "published", "categories", "license", "sha256", "file"]
ATOM = "{http://www.w3.org/2005/Atom}"
DELAY = 3.0  # limite arXiv : 1 requête toutes les 3 s

log = logging.getLogger("collect")
session = requests.Session()
session.headers["User-Agent"] = "ResearchAgent-AI (projet universitaire)"


def get(url, params=None, retries=4):
    for attempt in range(1, retries + 1):
        time.sleep(DELAY)
        try:
            response = session.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt == retries:
                raise
            log.warning("Essai %s échoué : %s", attempt, error)
            time.sleep(30 * attempt)


def arxiv_id(entry_url):
    """http://arxiv.org/abs/2005.11401v4 -> 2005.11401"""
    return entry_url.split("/abs/")[-1].rsplit("v", 1)[0]


def parse_feed(xml):
    papers = []
    for entry in ET.fromstring(xml).findall(f"{ATOM}entry"):
        papers.append({
            "arxiv_id": arxiv_id(entry.findtext(f"{ATOM}id")),
            "title": " ".join(entry.findtext(f"{ATOM}title").split()),
            "authors": "; ".join(a.findtext(f"{ATOM}name") for a in entry.findall(f"{ATOM}author")),
            "published": entry.findtext(f"{ATOM}published")[:10],
            "categories": " ".join(c.get("term") for c in entry.findall(f"{ATOM}category")),
        })
    return papers


def fetch_license(paper_id):
    params = {"verb": "GetRecord", "metadataPrefix": "arXiv",
              "identifier": f"oai:arXiv.org:{paper_id}"}
    node = ET.fromstring(get(OAI_URL, params).content).find(".//{*}license")
    return node.text.strip() if node is not None and node.text else "unknown"


def load_inventory():
    if not INVENTORY.exists():
        return []
    with INVENTORY.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_inventory(rows):
    with INVENTORY.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["collect"]
    RAW.mkdir(parents=True, exist_ok=True)
    QUARANTINE.mkdir(parents=True, exist_ok=True)

    rows = load_inventory()
    seen_ids = {r["arxiv_id"] for r in rows}
    seen_hashes = {r["sha256"] for r in rows}
    start = 0

    while len(rows) < config["max_papers"]:
        params = {"search_query": config["query"], "start": start,
                  "max_results": 50, "sortBy": "relevance"}
        papers = parse_feed(get(API_URL, params).content)
        if not papers:
            log.warning("Plus de résultats pour cette requête.")
            break
        start += len(papers)

        for paper in papers:
            if len(rows) >= config["max_papers"]:
                break
            pid = paper["arxiv_id"]
            if pid in seen_ids:
                continue
            try:
                pdf = get(PDF_URL.format(pid)).content
                name = pid.replace("/", "_") + ".pdf"
                if not pdf.startswith(b"%PDF"):
                    (QUARANTINE / name).write_bytes(pdf)
                    log.warning("%s : pas un PDF, mis en quarantaine", pid)
                    continue
                digest = hashlib.sha256(pdf).hexdigest()
                if digest in seen_hashes:
                    continue
                paper.update(license=fetch_license(pid), sha256=digest, file=name)
            except (requests.RequestException, ET.ParseError) as error:
                log.error("%s ignoré : %s", pid, error)
                continue
            (RAW / name).write_bytes(pdf)
            rows.append(paper)
            seen_ids.add(pid)
            seen_hashes.add(digest)
            save_inventory(rows)
            log.info("[%s/%s] %s", len(rows), config["max_papers"], paper["title"][:70])


if __name__ == "__main__":
    main()
