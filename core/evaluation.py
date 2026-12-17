from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from config import Settings
from core.index import HybridIndex
from core.providers import embed_query
from core.services import read_metadata


def _contains_gold(text: str, terms: list[str]) -> bool:
    normalized = " ".join(text.lower().replace("\uFB01", "fi").split())
    return bool(terms) and all(" ".join(term.lower().split()) in normalized for term in terms)


def run_evaluation(index: HybridIndex, questions_path: str | Path | None = None,
                   k: int = 5) -> dict[str, Any]:
    path = Path(questions_path or Settings.eval_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到评测集：{path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("评测集为空。")
    if not index.chunks or index.bm25 is None:
        raise ValueError("索引为空，无法评测。请先运行 python -m scripts.ingest。")
    metric_names = ("dense", "bm25", "rrf")
    hits = {name: 0 for name in metric_names}
    reciprocal_ranks = {name: [] for name in metric_names}
    latencies: list[float] = []
    pdf_location_hits = pdf_location_total = 0
    metadata = read_metadata()
    open_pdfs: dict[str, Any] = {}
    details: list[dict[str, Any]] = []
    dense_available = True

    required_gold = {gold_id for row in rows for gold_id in row.get("gold_chunk_ids", [])}
    missing_gold = required_gold.difference(index.by_id)
    if missing_gold:
        raise ValueError(f"评测 gold chunk 与当前索引不匹配，请重新标注：{sorted(missing_gold)[:5]}")

    try:
        for row in rows:
            # Query embedding is a network call for Qwen, so it stays outside the
            # latency timer; the reported numbers cover local ranking only.
            query_vector = embed_query([row["question"]], provider=index.provider)
            dense_available = dense_available and query_vector is not None
            started = time.perf_counter()
            rankings = index.candidate_rankings(query_vector, row["question"], row.get("doc_ids"))
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            expected = row.get("gold_terms", [])
            gold_chunk_ids = set(row.get("gold_chunk_ids", []))
            detail = {"id": row.get("id", ""), "question": row["question"], "latency_ms": elapsed * 1000}
            for name, ranking in zip(metric_names, rankings):
                top = ranking[:k]
                ranked_chunks = [index.by_id[chunk_id] for chunk_id in top]
                first_rank = next((position for position, chunk in enumerate(ranked_chunks, 1)
                                   if (chunk.chunk_id in gold_chunk_ids if gold_chunk_ids
                                       else _contains_gold(chunk.text, expected))), None)
                hits[name] += int(first_rank is not None)
                reciprocal_ranks[name].append(1 / first_rank if first_rank else 0.0)
                detail[f"{name}_hit"] = first_rank is not None
                if name == "rrf":
                    if ranked_chunks:
                        chunk = ranked_chunks[0]
                        quote_span = next((span for span in chunk.spans if len(span.text.strip()) >= 30), None)
                        if quote_span:
                            pdf_path = Settings.papers_dir / metadata.get(chunk.doc_id, {}).get("file", "")
                            if pdf_path.is_file():
                                try:
                                    if chunk.doc_id not in open_pdfs:
                                        open_pdfs[chunk.doc_id] = pymupdf.open(pdf_path)
                                    document = open_pdfs[chunk.doc_id]
                                    quote = " ".join(quote_span.text.split())
                                    pdf_location_total += 1
                                    page = document[quote_span.page]
                                    pdf_location_hits += int(bool(page.search_for(quote)))
                                except Exception:
                                    pass
            details.append(detail)
    finally:
        for document in open_pdfs.values():
            document.close()

    count = len(rows)
    return {
        "question_count": count,
        "k": k,
        "retrieval_mode": index.retrieval_mode,
        "dense_available": dense_available,
        "latency_scope": "local ranking only; query embedding excluded",
        "recall_at_k": {name: hits[name] / count for name in metric_names},
        "mrr_at_k": {name: float(np.mean(reciprocal_ranks[name])) for name in metric_names},
        "pdf_quote_location_rate": pdf_location_hits / max(1, pdf_location_total),
        "pdf_quote_location_sample_count": pdf_location_total,
        "median_latency_ms": float(np.median(latencies) * 1000),
        "p95_latency_ms": float(np.percentile(latencies, 95) * 1000),
        "latency_sample_count": count,
        "details": details,
    }
