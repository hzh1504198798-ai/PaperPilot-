from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf

from schemas import Chunk, Citation, RawCitation


MIN_QUOTE_CHARS = 8
FUZZY_THRESHOLD = 0.72


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _page_spans(chunk: Chunk) -> dict[int, list]:
    grouped: dict[int, list] = defaultdict(list)
    for span in chunk.spans:
        grouped[span.page].append(span)
    return grouped


def _bbox_union(spans: list) -> list[float] | None:
    if not spans:
        return None
    return [
        min(span.bbox[0] for span in spans), min(span.bbox[1] for span in spans),
        max(span.bbox[2] for span in spans), max(span.bbox[3] for span in spans),
    ]


def _page_index(spans: list) -> tuple[str, list[tuple[int, int, object]]]:
    """Normalized page text plus the character range every span occupies."""
    pieces: list[str] = []
    ranges: list[tuple[int, int, object]] = []
    cursor = 0
    for span in spans:
        text = normalize(span.text)
        if not text:
            continue
        if pieces:
            cursor += 1
        pieces.append(text)
        ranges.append((cursor, cursor + len(text), span))
        cursor += len(text)
    return " ".join(pieces), ranges


def _spans_in_range(ranges: list[tuple[int, int, object]], start: int, end: int) -> list:
    return [span for first, last, span in ranges if last > start and first < end]


def _best_window(quote: str, page_text: str) -> tuple[float, int, int]:
    """Slide a same-length word window over the page and report the closest one."""
    words = [(match.start(), match.end()) for match in re.finditer(r"\S+", page_text)]
    if not words:
        return 0.0, 0, 0
    width = max(1, len(quote.split()))
    best = (0.0, 0, 0)
    for index in range(max(1, len(words) - width + 1)):
        start = words[index][0]
        end = words[min(index + width, len(words)) - 1][1]
        matcher = SequenceMatcher(None, quote, page_text[start:end])
        # quick_ratio is an upper bound, so it safely filters most windows.
        if matcher.quick_ratio() <= best[0]:
            continue
        ratio = matcher.ratio()
        if ratio > best[0]:
            best = (ratio, start, end)
            if ratio >= 0.995:
                break
    return best


def verify_citations(raw_citations: list[RawCitation | dict], sid_map: dict[str, dict],
                     retrieved_ids: set[str]) -> list[dict]:
    verified: list[dict] = []
    for raw in raw_citations:
        citation = raw if isinstance(raw, RawCitation) else RawCitation.model_validate(raw)
        raw_chunk = sid_map.get(citation.sid)
        quote = normalize(citation.quote)
        if not raw_chunk or len(quote) < MIN_QUOTE_CHARS:
            verified.append(Citation(sid=citation.sid, quote=citation.quote).model_dump())
            continue
        chunk = Chunk.model_validate(raw_chunk)
        if chunk.chunk_id not in retrieved_ids:
            verified.append(Citation(sid=citation.sid, quote=citation.quote).model_dump())
            continue

        exact: tuple[int, list] | None = None
        best: tuple[float, int, list] = (0.0, -1, [])
        for page_no, spans in _page_spans(chunk).items():
            page_text, ranges = _page_index(spans)
            position = page_text.find(quote)
            if position >= 0:
                exact = (page_no, _spans_in_range(ranges, position, position + len(quote)) or spans)
                break
            ratio, start, end = _best_window(quote, page_text)
            if ratio > best[0]:
                best = (ratio, page_no, _spans_in_range(ranges, start, end) or spans)

        if exact:
            page_no, matched_spans = exact
            verified.append(Citation(
                sid=citation.sid, quote=citation.quote, chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id, page=page_no, bbox=_bbox_union(matched_spans),
                status="exact", location="quote",
            ).model_dump())
        elif best[0] >= FUZZY_THRESHOLD:
            _, page_no, matched_spans = best
            verified.append(Citation(
                sid=citation.sid, quote=citation.quote, chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id, page=page_no, bbox=_bbox_union(matched_spans),
                status="fuzzy", location="paragraph",
            ).model_dump())
        else:
            verified.append(Citation(
                sid=citation.sid, quote=citation.quote, chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id, status="invalid", location="unavailable",
            ).model_dump())
    return verified


def render_highlight(pdf_path: str | Path, page_no: int, quote: str,
                     fallback_bbox: list[float] | None = None, zoom: float = 1.5) -> tuple[bytes, str]:
    with pymupdf.open(pdf_path) as document:
        if page_no < 0 or page_no >= document.page_count:
            raise ValueError("页码超出 PDF 范围。")
        page = document[page_no]
        rects = page.search_for(re.sub(r"\s+", " ", quote).strip()) if quote else []
        location = "quote" if rects else "unavailable"
        if not rects and quote:
            words = quote.split()
            for window in (12, 9, 6, 4):
                if len(words) < window:
                    continue
                rects = page.search_for(" ".join(words[:window]))
                if rects:
                    location = "partial_quote"
                    break
        if not rects and fallback_bbox:
            rects = [pymupdf.Rect(*fallback_bbox)]
            location = "paragraph"
        for rect in rects:
            rect = pymupdf.Rect(rect.x0 - 2, rect.y0 - 1.5, rect.x1 + 2, rect.y1 + 1.5)
            page.draw_rect(rect, color=(0.92, 0.55, 0.08), width=1.4,
                           fill=(1.0, 0.86, 0.30), fill_opacity=0.32)
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png"), location
