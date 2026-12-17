from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _first(*names: str, default: str = "") -> str:
    return next((os.getenv(name, "").strip() for name in names if os.getenv(name, "").strip()), default)


class Settings:
    papers_dir = ROOT / "data" / "papers"
    index_dir = ROOT / "data" / "index"
    cache_dir = ROOT / "data" / "cache"
    db_path = ROOT / "data" / "paperpilot.sqlite"
    eval_path = ROOT / "eval" / "questions.jsonl"

    chat_api_key = _first("DEEPSEEK_API_KEY", "DEEPSEEK_KEY")
    chat_base_url = _first("DEEPSEEK_BASE_URL", default="https://api.deepseek.com")
    chat_model = _first("DEEPSEEK_MODEL", default="deepseek-chat")
    embedding_api_key = _first("QWEN_API_KEY", "DASHSCOPE_API_KEY")
    embedding_model = _first("QWEN_EMBEDDING_MODEL", default="text-embedding-v4")
    embedding_dim = int(_first("QWEN_EMBEDDING_DIM", default="1024"))
    embedding_provider = _first("EMBEDDING_PROVIDER", default="auto").lower()
    demo_mode = _first("DEMO_MODE", default="live").lower()

    chunk_chars = int(_first("CHUNK_CHARS", default="900"))
    chunk_overlap_blocks = int(_first("CHUNK_OVERLAP_BLOCKS", default="1"))
    dense_top = int(_first("DENSE_TOP", default="30"))
    sparse_top = int(_first("SPARSE_TOP", default="30"))
    top_k = int(_first("TOP_K", default="8"))
    rrf_k = int(_first("RRF_K", default="60"))
    max_retries = int(_first("MAX_RETRIES", default="1"))
    min_exact_rate = float(_first("MIN_EXACT_RATE", default="0.6"))
    llm_rerank = _first("LLM_RERANK", default="false").lower() in {"1", "true", "yes", "on"}
    rerank_pool_size = int(_first("RERANK_POOL_SIZE", default="12"))

    @classmethod
    def live_chat_enabled(cls) -> bool:
        return bool(cls.chat_api_key)

    @classmethod
    def llm_rerank_enabled(cls) -> bool:
        return cls.llm_rerank and cls.live_chat_enabled()

    @classmethod
    def selected_embedding_provider(cls) -> str:
        if cls.embedding_provider in {"qwen", "hash"}:
            return cls.embedding_provider
        return "qwen" if cls.embedding_api_key else "hash"
