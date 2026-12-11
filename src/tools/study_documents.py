"""Resolve local study documents referenced by existing experiments and receipts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def study_document(path, *, original=False):
    path = Path(path).resolve()
    if path.is_file() or not path.is_relative_to(ROOT / "bird_baseline"):
        return path
    document = ROOT / "doc" / path.relative_to(ROOT)
    if original:
        archived = document.with_name(document.stem + ".original" + document.suffix)
        if archived.is_file():
            return archived
    return document


def receipt_document(path):
    path = ROOT / path
    if path.is_relative_to(ROOT / "docs"):
        return ROOT / "doc" / path.relative_to(ROOT / "docs")
    return path
