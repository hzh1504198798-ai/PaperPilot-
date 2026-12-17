from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from config import Settings
from core.providers import embed_texts, provider_available, rerank_chunk_ids
from schemas import Chunk


def tokenize(text: str) -> list[str]:
    import jieba

    text = text.lower()
    english = re.findall(r"[a-z0-9][a-z0-9.\-]*", text)
    chinese = [token for token in jieba.lcut(text) if re.search(r"[\u4e00-\u9fff]", token)]
    return english + chinese


def reciprocal_rank_fusion(*rankings: list[str], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))


class HybridIndex:
    def __init__(self, index_dir: str | Path | None = None, load_existing: bool = True):
        self.directory = Path(index_dir or Settings.index_dir)
        self.chunks: list[Chunk] = []
        self.by_id: dict[str, Chunk] = {}
        self.embeddings: np.ndarray | None = None
        self.provider = Settings.selected_embedding_provider()
        self.bm25: BM25Okapi | None = None
        self.tokens: list[list[str]] = []
        self.doc_ids: np.ndarray | None = None
        self.metadata: dict = {}
        if load_existing:
            self.load()

    @property
    def retrieval_mode(self) -> str:
        """Whether dense retrieval can actually run with the current settings."""
        ready = (
            self.embeddings is not None
            and getattr(self.embeddings, "size", 0) > 0
            and provider_available(self.provider)
        )
        return "hybrid" if ready else "lexical"

    def load(self) -> None:
        chunk_file = self.directory / "chunks.jsonl"
        vector_file = self.directory / "embeddings.npy"
        meta_file = self.directory / "index_meta.json"
        if not (chunk_file.exists() and vector_file.exists() and meta_file.exists()):
            return
        self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        if self.metadata.get("pipeline_version") != 2:
            raise ValueError("索引格式已更新，请运行 python -m scripts.ingest 重新入库。")
        self.provider = self.metadata["provider"]
        with chunk_file.open("r", encoding="utf-8") as stream:
            self.chunks = [Chunk.model_validate_json(line) for line in stream if line.strip()]
        self.embeddings = np.load(vector_file, allow_pickle=False)
        if len(self.chunks) != len(self.embeddings):
            raise ValueError("索引 chunks 与向量数量不一致，请重新构建索引。")
        if self.embeddings.shape[1] != int(self.metadata["dimension"]):
            raise ValueError("索引向量维度与元数据不一致，请重新构建索引。")
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.doc_ids = np.asarray([chunk.doc_id for chunk in self.chunks])
        self.tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokens) if self.tokens else None

    def build(self, chunks: Iterable[Chunk], provider: str | None = None) -> None:
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("没有可建立索引的文本块。")
        chosen = provider or Settings.selected_embedding_provider()
        vectors = embed_texts([chunk.text for chunk in chunk_list], provider=chosen)
        if vectors.ndim != 2 or len(vectors) != len(chunk_list):
            raise ValueError("嵌入响应的形状无效。")

        self.directory.mkdir(parents=True, exist_ok=True)
        chunk_tmp = self.directory / "chunks.jsonl.tmp"
        vector_tmp = self.directory / "embeddings.npy.tmp"
        meta_tmp = self.directory / "index_meta.json.tmp"
        with chunk_tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for chunk in chunk_list:
                stream.write(chunk.model_dump_json() + "\n")
        with vector_tmp.open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        metadata = {
            "provider": chosen,
            "model": Settings.embedding_model if chosen == "qwen" else "local-hash-v1",
            "pipeline_version": 2,
            "dimension": int(vectors.shape[1]),
            "chunk_count": len(chunk_list),
            "doc_ids": sorted({chunk.doc_id for chunk in chunk_list}),
        }
        meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        chunk_tmp.replace(self.directory / "chunks.jsonl")
        vector_tmp.replace(self.directory / "embeddings.npy")
        meta_tmp.replace(self.directory / "index_meta.json")
        self.load()

    def _mask(self, doc_ids: list[str] | None) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype=bool)
        if doc_ids:
            return np.isin(self.doc_ids, doc_ids)
        return np.ones(len(self.chunks), dtype=bool)

    def candidate_rankings(self, query_vector: np.ndarray | None, lexical_query: str,
                           doc_ids: list[str] | None = None) -> tuple[list[str], list[str], list[str]]:
        """Dense, sparse and fused rankings, shared by search and evaluation."""
        mask = self._mask(doc_ids)
        if not mask.any():
            return [], [], []
        dense_ids: list[str] = []
        if self.embeddings is not None and query_vector is not None:
            vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
            if vector.shape[0] != self.embeddings.shape[1]:
                raise ValueError("查询嵌入维度与索引不匹配，请重新入库或统一嵌入模型。")
            similarities = self.embeddings @ vector
            similarities[~mask] = -np.inf
            order = np.argsort(-similarities)[:Settings.dense_top]
            dense_ids = [self.chunks[i].chunk_id for i in order if mask[i]]

        sparse_ids: list[str] = []
        query_tokens = tokenize(lexical_query)
        if self.bm25 is not None and query_tokens:
            scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=np.float64)
            scores[~mask] = -np.inf
            order = np.argsort(-scores)[:Settings.sparse_top]
            sparse_ids = [self.chunks[i].chunk_id for i in order if mask[i] and scores[i] > 0]

        fused = reciprocal_rank_fusion(dense_ids, sparse_ids, k=Settings.rrf_k)
        return dense_ids, sparse_ids, fused

    def search(self, query_vector: np.ndarray | None, lexical_query: str, k: int | None = None,
               doc_ids: list[str] | None = None) -> list[Chunk]:
        if not self.chunks:
            return []
        result_count = k or Settings.top_k
        _, _, fused = self.candidate_rankings(query_vector, lexical_query, doc_ids)
        # Collapse duplicate chunks that share most of their text due to ingestion overlap.
        selected: list[Chunk] = []
        seen_text: set[str] = set()
        candidate_limit = max(result_count, min(Settings.rerank_pool_size, len(fused)))
        for chunk_id in fused:
            chunk = self.by_id[chunk_id]
            signature = re.sub(r"\W+", "", chunk.text.lower())[:180]
            if signature and signature in seen_text:
                continue
            seen_text.add(signature)
            selected.append(chunk)
            if len(selected) >= candidate_limit:
                break
        if Settings.llm_rerank_enabled() and len(selected) > result_count:
            ordered_ids = rerank_chunk_ids(lexical_query, selected)
            selected_by_id = {chunk.chunk_id: chunk for chunk in selected}
            selected = [selected_by_id[chunk_id] for chunk_id in ordered_ids if chunk_id in selected_by_id]
        return selected[:result_count]
