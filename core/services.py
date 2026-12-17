from __future__ import annotations

import json
import hashlib
import logging
import re
from pathlib import Path
from typing import Any

from config import Settings
from core.card_evidence import card_evidence, select_card_chunks
from core.index import HybridIndex
from core.parsing import parse_pdf
from core.providers import ProviderError, chat_json, embed_query, english_query
from schemas import CardModel, Chunk


LOGGER = logging.getLogger(__name__)

# Every prompt below asks for Simplified Chinese so generated cards, comparison cells and
# review sections stay in the same language as the UI and as the offline fallbacks.
CHINESE_OUTPUT = "所有文字内容使用简体中文；论文标题、数据集、模型和指标名称保留原文。"


def read_metadata() -> dict[str, dict[str, Any]]:
    path = Settings.papers_dir / "meta.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_metadata(metadata: dict[str, dict[str, Any]]) -> None:
    Settings.papers_dir.mkdir(parents=True, exist_ok=True)
    path = Settings.papers_dir / "meta.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def list_documents() -> dict[str, dict[str, Any]]:
    metadata = read_metadata()
    return {
        doc_id: {**entry, "available": (Settings.papers_dir / entry.get("file", "")).is_file()}
        for doc_id, entry in metadata.items()
    }


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", Path(name).name).strip("._")
    return (cleaned or "paper.pdf")[:120]


def import_pdf_bytes(filename: str, content: bytes, title: str | None = None,
                     author: str = "", year: str = "", arxiv_id: str = "") -> tuple[str, bool]:
    if not filename.lower().endswith(".pdf") or not content.startswith(b"%PDF"):
        raise ValueError(f"{filename}: 仅接受有效 PDF 文件。")
    if len(content) > 100 * 1024 * 1024:
        raise ValueError(f"{filename}: 文件超过 100 MB 限制。")
    doc_id = hashlib.sha256(content).hexdigest()[:12]
    metadata = read_metadata()
    if doc_id in metadata and (Settings.papers_dir / metadata[doc_id]["file"]).exists():
        return doc_id, False
    safe_name = _safe_filename(filename)
    target = Settings.papers_dir / f"{doc_id}_{safe_name}"
    temporary = target.with_suffix(target.suffix + ".tmp")
    Settings.papers_dir.mkdir(parents=True, exist_ok=True)
    temporary.write_bytes(content)
    temporary.replace(target)
    metadata[doc_id] = {
        "file": target.name,
        "title": (title or Path(filename).stem).strip(),
        "author": author.strip(), "year": str(year).strip(),
        "arxiv_id": arxiv_id.strip(), "source_name": filename,
    }
    write_metadata(metadata)
    return doc_id, True


def remove_document(doc_id: str) -> None:
    metadata = read_metadata()
    entry = metadata.pop(doc_id, None)
    if not entry:
        return
    path = Settings.papers_dir / entry.get("file", "")
    if path.is_file():
        path.unlink()
    write_metadata(metadata)


def rebuild_index(include_tables: bool = True, provider: str | None = None) -> dict[str, Any]:
    metadata = read_metadata()
    chunks: list[Chunk] = []
    inventory: list[dict[str, Any]] = []
    errors: list[str] = []
    for doc_id, entry in metadata.items():
        path = Settings.papers_dir / entry.get("file", "")
        if not path.is_file():
            errors.append(f"{entry.get('title', doc_id)}：找不到 PDF 文件")
            continue
        try:
            parsed, pages, blocks = parse_pdf(path, doc_id, entry.get("title", doc_id), include_tables)
            if not parsed:
                errors.append(f"{entry.get('title', doc_id)}：未提取到文本，可能是扫描件")
                continue
            chunks.extend(parsed)
            inventory.append({"doc_id": doc_id, "title": entry.get("title", doc_id),
                              "pages": pages, "blocks": blocks, "chunks": len(parsed)})
        except Exception as error:
            errors.append(f"{entry.get('title', doc_id)}：解析失败 ({type(error).__name__})")
    if not chunks:
        raise ValueError("没有可建立索引的有效文献。" + ("\n" + "\n".join(errors) if errors else ""))
    index = HybridIndex(load_existing=False)
    index.build(chunks, provider=provider)
    return {"documents": inventory, "chunk_count": len(chunks), "provider": index.provider, "errors": errors}


def _query_terms(question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return english_query(question, history)


def retrieve(index: HybridIndex, question: str, doc_ids: list[str] | None,
             history: list[dict[str, str]] | None = None, k: int = 8,
             rewritten: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[Chunk]]:
    rewritten = dict(rewritten) if rewritten else _query_terms(question, history)
    search_text = str(rewritten.get("en_query") or question)
    keywords = [str(term) for term in (rewritten.get("keywords") or [])]
    # embed_query returns None when the embedding backend is unavailable, so the
    # search degrades to BM25 instead of failing the whole request.
    vector = embed_query([question], provider=index.provider)
    if vector is None and index.provider != "hash":
        # Keep the degradation visible in the server log: a stale key makes Dense
        # retrieval disappear without any UI error.
        LOGGER.warning("查询嵌入不可用（provider=%s），本次检索仅使用 BM25：%s",
                       index.provider, question[:60])
    lexical = " ".join([question, search_text, *keywords])
    chunks = index.search(vector, lexical, k=k, doc_ids=doc_ids)
    return rewritten, chunks


def suggest_dimensions(question: str) -> list[str]:
    default = ["核心方法", "数据集/任务", "评价指标/结果", "局限性"]
    if not Settings.live_chat_enabled():
        return default
    try:
        result = chat_json(
            "你负责设计学术论文的对比维度。所有维度标签必须使用简体中文，简洁明确。仅返回 JSON。",
            f'对比主题：{question}\n返回 3 到 5 个中文维度，例如：'
            '{"dims":["核心方法","数据集/任务","评价指标/结果","局限性"]}。',
        )
        values = result.get("dims") if isinstance(result, dict) else None
        if not isinstance(values, list):
            return default
        dims = list(dict.fromkeys(value.strip() for value in values
                                 if isinstance(value, str) and re.search(r"[\u4e00-\u9fff]", value)))
        return dims[:5] if len(dims) >= 3 else default
    except ProviderError:
        return default


def _format_evidence(chunks: list[Chunk], limit: int = 6000, id_mode: str = "sid") -> str:
    """Label each evidence block. Review text must cite doc IDs (they become the
    bibliography entries), so that path switches the label to the doc_id."""
    pieces: list[str] = []
    used = 0
    for index, chunk in enumerate(chunks, start=1):
        text = chunk.text.strip()
        label = f"S{index}" if id_mode == "sid" else chunk.doc_id
        entry = f"[{label}] {chunk.title} · {chunk.section} · pages {', '.join(str(p + 1) for p in chunk.pages)}\n{text}"
        if used + len(entry) > limit:
            entry = entry[:max(0, limit - used)]
        if entry:
            pieces.append(entry)
            used += len(entry)
        if used >= limit:
            break
    return "\n\n".join(pieces)


def _offline_card(chunks: list[Chunk], title: str) -> dict[str, Any]:
    joined = "\n".join(chunk.text for chunk in chunks)
    first_sentences = re.split(r"(?<=[.!?])\s+", joined)
    dataset_names = [name for name in ("HotPotQA", "FEVER", "ALFWorld", "WebShop", "Wikipedia")
                     if name.lower() in joined.lower()]
    metrics = [name for name in ("exact match", "EM", "accuracy", "Acc", "success rate")
               if name.lower() in joined.lower()]
    method = [sentence.strip() for sentence in first_sentences
              if any(term in sentence.lower() for term in ("react", "reasoning", "acting", "approach"))][:4]
    findings = [sentence.strip() for sentence in first_sentences
                if any(term in sentence.lower() for term in ("outperform", "improvement", "results", "demonstrate"))][:4]
    limitations = [sentence.strip() for sentence in first_sentences
                   if any(term in sentence.lower() for term in ("limitation", "however", "challenge", "failure"))][:3]
    return {
        "paper_title": title,
        "research_problem": "研究问题需结合论文摘要与引言核对；以下字段由检索到的正文证据整理。",
        "method": method, "datasets": dataset_names, "metrics": metrics,
        "main_findings": findings, "limitations": limitations,
        "evidence": card_evidence(chunks),
        "generation_mode": "offline-extractive",
    }


def make_card(index: HybridIndex, doc_id: str, title: str) -> dict[str, Any]:
    chunks = [chunk for chunk in index.chunks if chunk.doc_id == doc_id]
    selected = select_card_chunks(chunks)
    if not selected:
        raise ValueError("所选文献没有可读的速读卡证据，请检查 PDF 的文本解析质量。")
    if Settings.live_chat_enabled():
        try:
            result = chat_json(
                "你是学术论文阅读助手，负责从论文中抽取速读卡字段。"
                "只使用给定的证据，不得引入外部知识；没有依据的字段留空数组。"
                "所有文字内容必须使用简体中文（论文标题、数据集、模型与指标名保留原文）。"
                "仅返回 JSON。",
                f"论文：{title}\n证据：\n{_format_evidence(selected, 12000)}\n"
                '返回 {"research_problem":"文字或 null", "method":["文字"], '
                '"datasets":["文字"], "metrics":["文字"], "main_findings":["文字"], '
                '"limitations":["文字"]}。除 research_problem 外都必须是字符串数组；'
                '未知字段用 []。' + CHINESE_OUTPUT,
            )
            result = CardModel.model_validate(result).model_dump()
            result["paper_title"] = title
            result["evidence"] = card_evidence(selected)
            result["generation_mode"] = "deepseek"
            return result
        except (ProviderError, ValueError):
            pass
    return _offline_card(selected, title)


def extract_comparison_row(index: HybridIndex, doc_id: str, dims: list[str], question: str,
                           title: str) -> dict[str, Any]:
    query = question + " " + " ".join(dims)
    _, chunks = retrieve(index, query, [doc_id], k=6)
    if not chunks:
        chunks = [chunk for chunk in index.chunks if chunk.doc_id == doc_id][:6]
    evidence = _format_evidence(chunks, 8000)
    cells: dict[str, Any] = {}
    generation_mode = "offline-extractive"
    if Settings.live_chat_enabled():
        try:
            result = chat_json(
                "你是学术论文对比助手，负责按给定维度抽取单篇论文的对比单元格。"
                "只使用给定证据，不得推断未提及的信息；没有依据就写「未提及」。"
                "所有文字内容必须使用简体中文（论文标题、数据集、模型与指标名保留原文）。"
                "仅返回 JSON。",
                f"论文：{title}\n对比主题：{question}\n维度：{dims}\n证据：\n{evidence}\n"
                '返回 {"cells":{"维度":"取值或 未提及"}}。'
                "cells 的键必须使用给定的维度名称。" + CHINESE_OUTPUT,
            )
            cells = result.get("cells", {})
            generation_mode = "deepseek"
        except ProviderError:
            cells = {}
    for dimension in dims:
        if cells.get(dimension):
            continue
        key = dimension.lower()
        terms = {
            "方法": ("method", "approach", "react", "reasoning", "action"),
            "数据集": ("dataset", "benchmark", "hotpotqa", "fever", "alfworld", "webshop"),
            "指标": ("metric", "evaluation", "exact match", "accuracy", "success rate"),
            "局限": ("limitation", "challenge", "failure", "however"),
            "结果": ("result", "outperform", "improvement", "accuracy"),
        }
        match_terms = next((values for label, values in terms.items() if label in key), tuple(key.split()))
        candidates = [chunk for chunk in chunks if any(term in chunk.section.lower() or term in chunk.text.lower()
                                                       for term in match_terms)]
        source = candidates[0] if candidates else (chunks[0] if chunks else None)
        cells[dimension] = source.text[:220].replace("\n", " ") if source else "未提及"
    return {
        "doc_id": doc_id, "title": title, "cells": cells,
        "generation_mode": generation_mode,
        "evidence": [{"chunk_id": c.chunk_id, "page": c.pages[0] if c.pages else -1,
                      "section": c.section, "text": c.text[:350]} for c in chunks[:4]],
    }


def comparison_markdown(question: str, dims: list[str], rows: list[dict[str, Any]]) -> str:
    header = "| 论文 | " + " | ".join(dims) + " |\n|---|" + "|".join("---" for _ in dims) + "|"
    lines = [header]
    for row in rows:
        values = [str(row.get("cells", {}).get(dim, "未提及")).replace("|", "\\|").replace("\n", " ")[:220]
                 for dim in dims]
        lines.append("| " + row.get("title", row["doc_id"]) + " | " + " | ".join(values) + " |")
    conclusions = [f"- “{dimension}”维度的差异应以表格所列原文证据为准；空缺项表示当前检索片段未提及。"
                   for dimension in dims[:3]]
    return f"### 对比问题\n{question}\n\n" + "\n".join(lines) + "\n\n### 对比结论\n" + "\n".join(conclusions)


def make_outline(question: str, doc_ids: list[str], titles: dict[str, str]) -> list[dict[str, Any]]:
    if Settings.live_chat_enabled():
        try:
            result = chat_json(
                "你是学术论文综述编辑，负责设计三节综述大纲：研究背景与问题、方法比较、研究空白与未来方向。"
                "所有章节标题与要点必须使用简体中文（论文标题保留原文）。仅返回 JSON。",
                f"综述主题：{question}\n可用文献：{titles}\n"
                '返回 {"outline":[{"title":"章节标题","points":["要点"],"papers":["doc_id"]}]}。'
                + CHINESE_OUTPUT,
            )
            outline = result.get("outline", [])
            if outline:
                allowed = set(doc_ids)
                for section in outline:
                    section["papers"] = [doc for doc in section.get("papers", []) if doc in allowed] or doc_ids
                return outline[:3]
        except ProviderError:
            pass
    papers = list(doc_ids)
    return [
        {"title": "研究背景与问题", "points": [question, "研究任务与动机"], "papers": papers},
        {"title": "方法与实验设计", "points": ["核心方法", "数据集与评价方式"], "papers": papers},
        {"title": "结果、局限与研究空白", "points": ["主要发现", "局限及后续方向"], "papers": papers},
    ]


def write_review_section(index: HybridIndex, section: dict[str, Any], outline: list[dict[str, Any]],
                         question: str, doc_ids: list[str], titles: dict[str, str]) -> dict[str, Any]:
    section_docs = [doc for doc in section.get("papers", []) if doc in doc_ids] or doc_ids
    query = question + " " + section.get("title", "") + " " + " ".join(section.get("points", []))
    _, chunks = retrieve(index, query, section_docs, k=6)
    evidence = _format_evidence(chunks, 7000, id_mode="doc")
    generation_mode = "offline-extractive"
    text = ""
    if Settings.live_chat_enabled() and chunks:
        try:
            text = chat_json(
                "你是学术论文综述作者，负责撰写综述中的一节。"
                "只依据给定证据写作，只能引用给定的文献 ID，不得编造结论。"
                "正文必须全部使用简体中文（论文标题、数据集、模型与指标名保留原文）。"
                "仅返回 JSON。",
                f"综述主题：{question}\n本章节：{section.get('title')}\n要点：{section.get('points')}\n"
                f"可引用文献 ID：{section_docs}\n"
                "证据每行开头的方括号里就是该段的文献 ID，引用时直接照抄这个 ID。\n"
                f"证据：\n{evidence}\n"
                '返回 {"markdown":"带 [文献ID] 引用的段落，简体中文，不要写标题"}。'
                + CHINESE_OUTPUT,
                temperature=0.2,
            ).get("markdown", "")
            if text:
                generation_mode = "deepseek"
                # 模型常把本章节标题一起写进正文；assemble_review 还会再补一次标题，
                # 这里先去掉正文开头的重复标题，避免综述里出现两个同级标题。
                text = re.sub(r"^\s*#{1,6}\s+[^\n]*\n+", "", text, count=1)
        except ProviderError:
            text = ""
    if not text:
        passages = []
        for chunk in chunks[:3]:
            quote = re.sub(r"\s+", " ", chunk.text).strip()[:420]
            if quote:
                passages.append(f"{quote} [{chunk.doc_id}, p.{chunk.pages[0] + 1 if chunk.pages else '?'}]")
        text = "\n\n".join(passages) or "所选文献中未检索到可支持本节论点的证据。"
    return {
        "title": section["title"], "markdown": text,
        "generation_mode": generation_mode,
        "evidence": [{"doc_id": c.doc_id, "chunk_id": c.chunk_id,
                      "page": c.pages[0] if c.pages else -1, "text": c.text[:400]} for c in chunks],
    }


def assemble_review(question: str, outline: list[dict[str, Any]], sections: list[dict[str, Any]],
                     metadata: dict[str, dict[str, Any]]) -> str:
    by_title = {section["title"]: section["markdown"] for section in sections}
    by_index = {section.get("index"): section["markdown"] for section in sections
                if isinstance(section.get("index"), int) and section.get("index", -1) >= 0}
    parts = [f"# {question}：文献综述草稿"]
    for position, section in enumerate(outline):
        body = by_index.get(position)
        if body is None:
            body = by_title.get(section["title"], "")
        parts.extend([f"## {section['title']}", body])
    cited = sorted({doc_id for section in outline for doc_id in section.get("papers", [])})
    references = []
    for doc_id in cited:
        item = metadata.get(doc_id, {})
        # "Shunyu Yao et al." already ends with a full stop; appending another one
        # produced "et al.." in every exported bibliography.
        authors = (item.get("author") or "作者未录入").strip().rstrip(".。;；,，")
        year = item.get("year") or "年份未录入"
        title = item.get("title") or doc_id
        arxiv_id = f" arXiv:{item['arxiv_id']}" if item.get("arxiv_id") else ""
        references.append(f"- {authors}. {title}. {year}.{arxiv_id} [{doc_id}]")
    parts.extend(["## 参考文献", "\n".join(references) if references else "- 暂无元数据"])
    return "\n\n".join(parts)
