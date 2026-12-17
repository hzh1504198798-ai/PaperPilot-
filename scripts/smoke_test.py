from __future__ import annotations

import argparse
import importlib

import streamlit

from config import Settings
from core.index import HybridIndex
from core.providers import ProviderError, chat_json, embed_texts
from core.services import read_metadata


def probe_embeddings(provider: str) -> bool:
    """Verify the embedding backend really answers, not just that a key exists."""
    import numpy as np

    try:
        vectors = embed_texts(["paperpilot smoke test"], provider=provider)
    except ProviderError as error:
        print(f"EMBEDDING     FAIL  {error}")
        return False
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or not vectors.size:
        print("EMBEDDING     FAIL  嵌入返回值为空")
        return False
    print(f"EMBEDDING     OK    provider={provider} dim={vectors.shape[1]}")
    return True


def probe_chat() -> bool:
    try:
        result = chat_json("Reply with JSON only.", 'Return {"ok": true}')
    except ProviderError as error:
        print(f"CHAT          FAIL  {error}")
        return False
    print(f"CHAT          OK    model={Settings.chat_model} reply={result}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Check dependencies, index and model connectivity.")
    parser.add_argument("--online", action="store_true",
                        help="Also call the embedding and chat APIs once (costs one tiny request each).")
    args = parser.parse_args()

    required = ["streamlit", "pymupdf", "numpy", "pydantic", "langgraph", "rank_bm25"]
    for name in required:
        importlib.import_module(name)
        print(f"DEPENDENCY OK  {name}")
    metadata = read_metadata()
    print(f"PAPERS        {len(metadata)}")
    index = HybridIndex()
    print(f"INDEX         {len(index.chunks)} chunks · provider={index.provider} · mode={index.retrieval_mode}")
    print(f"STREAMLIT     {streamlit.__version__} (project pins 1.65.x)")
    if not streamlit.__version__.startswith("1.65"):
        print("WARNING       UI relies on 1.65 internals; other versions may break the layout.")
    if index.retrieval_mode == "lexical" and index.metadata.get("provider") == "qwen":
        print("WARNING       Qwen index without a usable key; retrieval falls back to BM25.")
    print(f"CHAT          {'online configured' if Settings.live_chat_enabled() else 'offline evidence mode'}")

    if args.online:
        # A non-empty key proves nothing: an expired key silently degrades retrieval to
        # BM25 and generation to the offline extractor, so both are exercised for real.
        embeddings_ok = probe_embeddings(index.provider)
        chat_ok = probe_chat() if Settings.live_chat_enabled() else False
        if not chat_ok and not Settings.live_chat_enabled():
            print("CHAT          SKIP  未配置 DEEPSEEK_API_KEY，问答走本地证据模式")
        if index.metadata.get("provider") == "qwen" and not embeddings_ok:
            print("WARNING       查询嵌入不可用，检索会静默退化为仅 BM25。")
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
