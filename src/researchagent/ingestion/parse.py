"""Parse les PDF de data/raw avec Docling vers data/interim/parsed."""

import argparse
import json
import logging
import shutil
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

RAW = Path("data/raw")
OUT = Path("data/interim/parsed")
QUARANTINE = Path("data/quarantine")
REPORT = Path("reports/parsing.json")
MIN_CHARS = 2000  # en dessous, le PDF est considéré comme mal extrait

log = logging.getLogger(__name__)


def build_converter() -> DocumentConverter:
    # Les PDF arXiv contiennent déjà du texte : l'OCR est inutile.
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def parse_one(converter: DocumentConverter, pdf: Path) -> dict:
    result = converter.convert(pdf, raises_on_error=False)
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f"statut Docling : {result.status}")
    doc = result.document
    n_chars = len(doc.export_to_markdown())
    if n_chars < MIN_CHARS:
        raise ValueError(f"texte trop court ({n_chars} caractères)")
    target = OUT / f"{pdf.stem}.json"
    target.write_text(
        json.dumps(doc.export_to_dict(), ensure_ascii=False), encoding="utf-8"
    )
    return {"pages": len(doc.pages), "chars": n_chars, "tables": len(doc.tables)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="nombre de PDF pour un essai")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for folder in (OUT, QUARANTINE, REPORT.parent):
        folder.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(RAW.rglob("*.pdf"))[: args.limit]
    if not pdfs:
        raise SystemExit(f"Aucun PDF dans {RAW}")

    converter = build_converter()
    report = {"ok": {}, "failed": {}}
    for i, pdf in enumerate(pdfs, 1):
        log.info("[%d/%d] %s", i, len(pdfs), pdf.name)
        try:
            report["ok"][pdf.stem] = parse_one(converter, pdf)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s en quarantaine : %s", pdf.name, exc)
            report["failed"][pdf.stem] = str(exc)
            shutil.copy2(pdf, QUARANTINE / pdf.name)

    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("%d réussis, %d en échec", len(report["ok"]), len(report["failed"]))


if __name__ == "__main__":
    main()
