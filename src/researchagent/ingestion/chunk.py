"""Découpe les articles parsés en chunks, section par section."""

import json
import logging
import re
from pathlib import Path

import yaml
from docling_core.types.doc import DoclingDocument, TableItem, TextItem

PARSED = Path("data/interim/parsed")
OUTPUT = Path("data/processed/chunks.jsonl")
MIN_WORDS = 75  # environ 100 tokens
EXCLUDED = re.compile(
    r"^\W*(?:(?:\d+|[IVX]+)(?:\.\d+)*\.?\s+)?"
    r"(?:references|bibliography|acknowledge?ments?)\b",
    re.IGNORECASE,
)

log = logging.getLogger(__name__)


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Découpe un texte en fenêtres de mots avec recouvrement."""
    if not 0 <= overlap < size:
        raise ValueError("il faut 0 <= overlap < size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def page_of(item) -> int | None:
    return item.prov[0].page_no if item.prov else None


def read_document(doc: DoclingDocument) -> tuple[str, list[dict], list[dict]]:
    """Retourne le titre, les sections et les tableaux, dans l'ordre de lecture."""
    table_captions = {ref.cref for table in doc.tables for ref in table.captions}
    title, section, skip = "", "", False
    sections, tables = [{"title": "", "words": []}], []
    for item, _ in doc.iterate_items():
        if isinstance(item, TableItem):
            if not skip:
                table_md = item.export_to_markdown(doc=doc)
                caption = item.caption_text(doc)
                parts = [table_md] if caption in table_md else [caption, table_md]
                text = "\n".join(p for p in parts if p)
                if text:
                    tables.append(
                        {"section": section, "page": page_of(item), "text": text}
                    )
        elif isinstance(item, TextItem):
            if item.label in ("section_header", "title"):
                section = item.text
                title = title or section
                skip = bool(EXCLUDED.match(section))
                if not skip:
                    sections.append({"title": section, "words": []})
            elif not skip and item.self_ref not in table_captions:
                page = page_of(item)
                sections[-1]["words"] += [(w, page) for w in item.text.split()]
    return title, [s for s in sections if s["words"]], tables


def merge_small(sections: list[dict]) -> list[dict]:
    """Fusionne les sections trop courtes avec la suivante (ou la précédente)."""
    merged, pending = [], []
    for section in sections:
        page = section["words"][0][1]
        heading = [(w, page) for w in section["title"].split()]
        words = pending + heading + section["words"]
        if len(words) < MIN_WORDS:
            pending = words
        else:
            merged.append({"title": section["title"], "words": words})
            pending = []
    if pending:
        if merged:
            merged[-1]["words"] += pending
        else:
            merged.append({"title": "", "words": pending})
    return merged


def chunk_paper(doc: DoclingDocument, paper_id: str, size: int, overlap: int) -> list:
    title, sections, tables = read_document(doc)
    records = []
    for section in merge_small(sections):
        text = " ".join(word for word, _ in section["words"])
        for i, piece in enumerate(chunk_text(text, size, overlap)):
            page = section["words"][i * (size - overlap)][1]
            records.append(
                {
                    "type": "text",
                    "section": section["title"],
                    "page": page,
                    "text": piece,
                }
            )
    records += [{"type": "table", **table} for table in tables]
    return [
        {
            "chunk_id": f"{paper_id}_{n:04d}",
            "paper_id": paper_id,
            "title": title,
            **record,
        }
        for n, record in enumerate(records)
    ]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["chunk"]
    paths = sorted(PARSED.glob("*.json"))
    if not paths:
        raise SystemExit(f"Aucun JSON dans {PARSED}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with OUTPUT.open("w", encoding="utf-8") as out:
        for path in paths:
            doc = DoclingDocument.model_validate_json(path.read_text(encoding="utf-8"))
            records = chunk_paper(doc, path.stem, params["size"], params["overlap"])
            if not records:
                log.warning("%s : aucun chunk", path.stem)
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += len(records)
    log.info("%d articles, %d chunks", len(paths), total)


if __name__ == "__main__":
    main()
