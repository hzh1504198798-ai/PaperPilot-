from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from config import Settings
from schemas import Block, BlockSpan, Chunk


SIMPLE_HEADINGS = {
    "abstract", "introduction", "related work", "background", "method", "methods",
    "approach", "experiments", "experimental setup", "results", "discussion",
    "conclusion", "conclusions", "limitations", "references", "appendix",
}


def normalize_heading(text: str) -> str:
    return re.sub(r"\s+", "", text).strip(".:").upper()


_NORMALIZED_HEADINGS = {normalize_heading(value) for value in SIMPLE_HEADINGS}


def load_blocks(pdf_path: str | Path, doc_id: str) -> tuple[list[Block], int]:
    blocks: list[Block] = []
    with pymupdf.open(pdf_path) as document:
        page_count = document.page_count
        for page_no, page in enumerate(document):
            page_height = page.rect.height
            for index, raw in enumerate(page.get_text("dict").get("blocks", [])):
                if raw.get("type") != 0:
                    continue
                spans = [
                    span for line in raw.get("lines", [])
                    for span in line.get("spans", [])
                    if span.get("text", "").strip()
                ]
                if not spans:
                    continue
                text = re.sub(r"\s+", " ", " ".join(s["text"].strip() for s in spans)).strip()
                if len(text) < 3:
                    continue
                bbox = [float(value) for value in raw["bbox"]]
                if (bbox[1] < page_height * 0.04 or bbox[3] > page_height * 0.96) and len(text) < 80:
                    continue
                blocks.append(Block(
                    block_id=f"{doc_id}:{page_no}:{index}", text=text, page=page_no,
                    bbox=bbox, size=max(float(s.get("size", 0)) for s in spans),
                    bold=any("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16) for s in spans),
                ))
    return blocks, page_count


def _body_size(blocks: list[Block]) -> float:
    histogram: Counter[int] = Counter()
    for block in blocks:
        histogram[round(block.size)] += len(block.text)
    return float(max(histogram, key=histogram.get)) if histogram else 10.0


def is_heading(block: Block, body_size: float) -> bool:
    text = block.text.strip()
    if len(text) > 110 or len(text.split()) > 14 or block.size > body_size * 1.6:
        return False
    if block.size < body_size * 0.95:
        return False
    normalized = normalize_heading(text)
    if normalized in _NORMALIZED_HEADINGS:
        return True
    if re.match(r"^\d+(?:\.\d+)*\s", text) and block.size >= body_size * 1.02:
        return True
    letters = [char for char in text if char.isalpha()]
    uppercase_ratio = sum(char.isupper() for char in letters) / max(1, len(letters))
    return block.size >= body_size * 1.12 and uppercase_ratio > 0.72


def _clean_heading(text: str) -> str:
    text = re.sub(r"(?<=\b[A-Z]) (?=[A-Z]{2,})", "", text)
    return re.sub(r"\s+", " ", text).strip()[:100]


def _make_chunk(doc_id: str, title: str, section: str, blocks: list[Block], number: int,
                kind: str = "text", text: str | None = None) -> Chunk:
    chunk_key = f"c{number:04d}" if kind == "text" else f"tbl{number:04d}"
    return Chunk(
        chunk_id=f"{doc_id}#{chunk_key}", doc_id=doc_id, title=title,
        section=section, pages=sorted({block.page for block in blocks}),
        spans=[BlockSpan(page=block.page, bbox=block.bbox, text=block.text) for block in blocks],
        text=text if text is not None else "\n".join(block.text for block in blocks), kind=kind,
    )


def extract_tables(pdf_path: str | Path, doc_id: str, title: str) -> list[Chunk]:
    tables: list[Chunk] = []
    try:
        with pymupdf.open(pdf_path) as document:
            for page_no, page in enumerate(document):
                try:
                    found = page.find_tables()
                except Exception:
                    continue
                for table_no, table in enumerate(found.tables):
                    markdown = table.to_markdown()
                    if not markdown or len(markdown.strip()) < 30:
                        continue
                    bbox = [float(value) for value in table.bbox]
                    span = BlockSpan(page=page_no, bbox=bbox, text=markdown)
                    tables.append(Chunk(
                        chunk_id=f"{doc_id}#tbl{page_no:03d}-{table_no:02d}",
                        doc_id=doc_id, title=title, section="表格", pages=[page_no],
                        spans=[span], text=markdown, kind="table",
                    ))
    except Exception:
        return tables
    return tables


def to_chunks(blocks: list[Block], doc_id: str, title: str,
              chunk_chars: int | None = None, overlap_blocks: int | None = None,
              max_block_chars: int = 1800) -> list[Chunk]:
    if not blocks:
        return []
    target = chunk_chars or Settings.chunk_chars
    overlap = max(0, Settings.chunk_overlap_blocks if overlap_blocks is None else overlap_blocks)
    body = _body_size(blocks)
    output: list[Chunk] = []
    current: list[Block] = []
    current_length = 0
    section = "正文"
    reference_section = False
    number = 0

    def emit(group: list[Block]) -> None:
        nonlocal number
        if group:
            output.append(_make_chunk(doc_id, title, section, group, number))
            number += 1

    def flush(keep_overlap: bool = True) -> None:
        nonlocal current, current_length
        if not current:
            return
        emit(current)
        current = current[-overlap:] if keep_overlap and overlap else []
        current_length = sum(len(block.text) for block in current)

    for block in blocks:
        if is_heading(block, body):
            heading = _clean_heading(block.text)
            if normalize_heading(heading) in {"REFERENCES", "BIBLIOGRAPHY"}:
                flush(keep_overlap=False)
                reference_section = True
                break
            flush(keep_overlap=False)
            section = heading
            current, current_length = [], 0
            continue
        if len(block.text) > max_block_chars:
            flush(keep_overlap=False)
            pieces = [block.text[i:i + max_block_chars] for i in range(0, len(block.text), max_block_chars)]
            for piece in pieces:
                sliced = block.model_copy(update={"text": piece})
                output.append(_make_chunk(doc_id, title, section, [sliced], number))
                number += 1
            continue
        if current and current_length + len(block.text) > target:
            flush()
        current.append(block)
        current_length += len(block.text)
    if not reference_section:
        flush(keep_overlap=False)
    return output


def parse_pdf(pdf_path: str | Path, doc_id: str, title: str, include_tables: bool = True) -> tuple[list[Chunk], int, int]:
    blocks, pages = load_blocks(pdf_path, doc_id)
    chunks = to_chunks(blocks, doc_id, title)
    if include_tables:
        chunks.extend(extract_tables(pdf_path, doc_id, title))
    return chunks, pages, len(blocks)
