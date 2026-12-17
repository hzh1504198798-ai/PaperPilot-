from __future__ import annotations

import operator
import sqlite3
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from config import Settings
from core.citations import verify_citations
from core.index import HybridIndex
from core.providers import ProviderError, cache_key, chat_json, english_query
from core.services import (
    assemble_review, comparison_markdown, extract_comparison_row, make_card,
    make_outline, read_metadata, retrieve, write_review_section,
)
from core.storage import Store
from schemas import AnswerPayload, Chunk


class AgentState(TypedDict, total=False):
    mode: str
    question: str
    doc_ids: list[str]
    conversation_id: str
    history: list[dict[str, str]]
    suggested_dims: list[str]
    en_query: str
    keywords: list[str]
    chunks: list[dict[str, Any]]
    sid_map: dict[str, dict[str, Any]]
    retrieved_ids: list[str]
    answer: str
    answer_mode: str
    raw_citations: list[dict[str, str]]
    citations: list[dict[str, Any]]
    verify: dict[str, float]
    retries: int
    card: dict[str, Any]
    compare_dims: list[str]
    per_paper: Annotated[list[dict[str, Any]], operator.add]
    matrix_md: str
    outline: list[dict[str, Any]]
    sections: Annotated[list[dict[str, Any]], operator.add]
    survey_md: str


def unique_doc_ids(doc_ids: list[str] | None) -> list[str]:
    """De-duplicate while keeping the user's selection order."""
    return list(dict.fromkeys(doc_ids or []))


def _chunk_dicts(state: dict[str, Any]) -> list[Chunk]:
    return [Chunk.model_validate(item) for item in state.get("chunks", [])]


def _build_context(chunks: list[Chunk]) -> tuple[str, dict[str, dict[str, Any]]]:
    lines: list[str] = []
    sid_map: dict[str, dict[str, Any]] = {}
    for index, chunk in enumerate(chunks, start=1):
        sid = f"S{index}"
        sid_map[sid] = chunk.model_dump(mode="json")
        pages = ", ".join(str(page + 1) for page in chunk.pages) or "?"
        lines.append(f"[{sid}] {chunk.title} · {chunk.section} · p.{pages}\n{chunk.text}")
    return "\n\n".join(lines), sid_map


def _offline_answer(question: str, chunks: list[Chunk]) -> tuple[str, list[dict[str, str]]]:
    citations: list[dict[str, str]] = []
    lines = ["当前为本地离线模式，以下内容列出检索证据，不调用云端生成模型。"]
    for index, chunk in enumerate(chunks[:3], start=1):
        sid = f"S{index}"
        passage = next((span.text for span in chunk.spans if len(span.text.strip()) >= 40), chunk.text)
        quote = " ".join(passage.split())[:260]
        if not quote:
            continue
        citations.append({"sid": sid, "quote": quote})
        lines.append(f"- {quote} [{sid}]")
    if not citations:
        lines.append("文献库中没有检索到可用证据。")
    return "\n\n".join(lines), citations


def store_key(state: AgentState) -> str:
    """Cache identity: question plus the selected documents, independent of retries."""
    return cache_key("qa", state.get("question", ""),
                     ",".join(sorted(unique_doc_ids(state.get("doc_ids")))))


def build_graph(index: HybridIndex, store: Store):
    def route_node(state: AgentState) -> dict[str, Any]:
        return {"mode": state.get("mode", "qa")}

    def branch(state: AgentState) -> str:
        return state.get("mode", "qa")

    def rewrite_node(state: AgentState) -> dict[str, Any]:
        rewritten = english_query(state["question"], state.get("history"))
        return {"en_query": rewritten["en_query"], "keywords": rewritten.get("keywords", [])}

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        # Reuse the query rewrite from the previous node instead of paying for it twice.
        rewritten = {"en_query": state.get("en_query") or state["question"],
                     "keywords": state.get("keywords", [])}
        _, chunks = retrieve(index, state["question"], unique_doc_ids(state.get("doc_ids")),
                             k=Settings.top_k, rewritten=rewritten)
        _, sid_map = _build_context(chunks)
        return {"chunks": [chunk.model_dump(mode="json") for chunk in chunks],
                "sid_map": sid_map, "retrieved_ids": [chunk.chunk_id for chunk in chunks]}

    def answer_node(state: AgentState) -> dict[str, Any]:
        chunks = _chunk_dicts(state)
        context, sid_map = _build_context(chunks)
        raw_citations: list[dict[str, str]] = []
        answer = ""
        answer_mode = "deepseek"
        cached = store.get_cache(store_key(state)) if Settings.demo_mode == "cached" else None
        if not chunks:
            answer, raw_citations = _offline_answer(state["question"], chunks)
            answer_mode = "offline-extractive"
        elif cached:
            answer = cached.get("answer", "")
            raw_citations = cached.get("citations", [])
            answer_mode = "cached"
        elif Settings.live_chat_enabled() and Settings.demo_mode != "cached":
            retry_text = "" if not state.get("retries") else "\n上次引文未能核对。请从片段中逐字复制连续原文，不能改写。"
            try:
                result = chat_json(
                    "You are a careful academic paper assistant. Answer only from supplied evidence. Return JSON.",
                    f"Question: {state['question']}\nEvidence:\n{context}\n{retry_text}\n"
                    "Write a concise Chinese answer. Put source markers such as [S1] after claims. "
                    "Return {\"answer\":\"...\",\"citations\":[{\"sid\":\"S1\",\"quote\":\"exact source text\"}],"
                    "\"confidence\":\"high|medium|low\"}. Use only valid SID values.",
                    temperature=0.1,
                )
                payload = AnswerPayload.model_validate(result)
                answer = payload.answer
                raw_citations = [citation.model_dump() for citation in payload.citations]
            except (ProviderError, ValueError):
                answer, raw_citations = _offline_answer(state["question"], chunks)
                answer_mode = "offline-fallback"
        else:
            answer, raw_citations = _offline_answer(state["question"], chunks)
            answer_mode = "offline-extractive"
        return {"answer": answer, "raw_citations": raw_citations,
                "sid_map": sid_map, "answer_mode": answer_mode}

    def verify_node(state: AgentState) -> dict[str, Any]:
        citations = verify_citations(
            state.get("raw_citations", []), state.get("sid_map", {}), set(state.get("retrieved_ids", [])),
        )
        total = len(citations)
        exact = sum(item["status"] == "exact" for item in citations)
        invalid = sum(item["status"] == "invalid" for item in citations)
        exact_rate = exact / max(1, total)
        # Only verified live answers are worth replaying later; offline extracts and
        # failed generations must not masquerade as cached model output.
        if state.get("answer_mode") == "deepseek" and total and exact_rate >= Settings.min_exact_rate:
            store.set_cache(store_key(state), {"answer": state.get("answer", ""),
                                               "citations": state.get("raw_citations", [])})
        return {
            "citations": citations,
            "verify": {"total": total, "exact": exact, "invalid": invalid, "exact_rate": exact_rate},
            "retries": int(state.get("retries", 0)) + 1,
        }

    def after_verify(state: AgentState) -> str:
        stats = state.get("verify", {})
        if (stats.get("total", 0) and stats.get("exact_rate", 0) < Settings.min_exact_rate
                and state.get("retries", 0) <= Settings.max_retries):
            return "retry"
        return "end"

    def card_node(state: AgentState) -> dict[str, Any]:
        doc_id = unique_doc_ids(state.get("doc_ids"))[0]
        title = read_metadata().get(doc_id, {}).get("title", doc_id)
        return {"card": make_card(index, doc_id, title)}

    def compare_plan_node(state: AgentState) -> dict[str, Any]:
        suggested = state.get("suggested_dims") or ["核心方法", "数据集/任务", "评价指标/结果", "局限性"]
        response = interrupt({"type": "confirm_dimensions", "dims": suggested})
        chosen = response.get("dims", suggested) if isinstance(response, dict) else suggested
        return {"compare_dims": list(chosen)}

    def fan_out_papers(state: AgentState) -> list[Send]:
        metadata = read_metadata()
        return [Send("extract_paper", {
            "doc_id": doc_id, "question": state["question"],
            "dims": state["compare_dims"], "title": metadata.get(doc_id, {}).get("title", doc_id),
        }) for doc_id in unique_doc_ids(state["doc_ids"])]

    def extract_paper_node(payload: dict[str, Any]) -> dict[str, Any]:
        row = extract_comparison_row(index, payload["doc_id"], payload["dims"],
                                     payload["question"], payload["title"])
        return {"per_paper": [row]}

    def merge_matrix_node(state: AgentState) -> dict[str, Any]:
        order = {doc_id: position for position, doc_id in enumerate(unique_doc_ids(state["doc_ids"]))}
        rows = sorted(state.get("per_paper", []), key=lambda row: order.get(row["doc_id"], 999))
        return {"matrix_md": comparison_markdown(state["question"], state["compare_dims"], rows)}

    def survey_outline_node(state: AgentState) -> dict[str, Any]:
        metadata = read_metadata()
        titles = {doc_id: metadata.get(doc_id, {}).get("title", doc_id) for doc_id in state["doc_ids"]}
        return {"outline": make_outline(state["question"], unique_doc_ids(state["doc_ids"]), titles)}

    def fan_out_sections(state: AgentState) -> list[Send]:
        return [Send("write_section", {
            "section": section, "outline": state["outline"], "question": state["question"],
            "doc_ids": unique_doc_ids(state["doc_ids"]), "index": position,
        }) for position, section in enumerate(state["outline"])]

    def write_section_node(payload: dict[str, Any]) -> dict[str, Any]:
        metadata = read_metadata()
        titles = {doc_id: metadata.get(doc_id, {}).get("title", doc_id) for doc_id in payload["doc_ids"]}
        section = write_review_section(index, payload["section"], payload["outline"],
                                       payload["question"], payload["doc_ids"], titles)
        # Sections finish out of order; the outline index keeps assembly deterministic
        # even when the model repeats a section title.
        return {"sections": [{**section, "index": payload["index"]}]}

    def merge_survey_node(state: AgentState) -> dict[str, Any]:
        survey = assemble_review(state["question"], state["outline"], state.get("sections", []),
                                 read_metadata())
        return {"survey_md": survey}

    workflow = StateGraph(AgentState)
    workflow.add_node("route", route_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("answer", answer_node)
    workflow.add_node("verify", verify_node)
    workflow.add_node("card", card_node)
    workflow.add_node("compare_plan", compare_plan_node)
    workflow.add_node("extract_paper", extract_paper_node)
    workflow.add_node("merge_matrix", merge_matrix_node)
    workflow.add_node("survey_outline", survey_outline_node)
    workflow.add_node("write_section", write_section_node)
    workflow.add_node("merge_survey", merge_survey_node)
    workflow.add_edge(START, "route")
    workflow.add_conditional_edges("route", branch, {
        "qa": "rewrite", "card": "card", "compare": "compare_plan", "survey": "survey_outline",
    })
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("retrieve", "answer")
    workflow.add_edge("answer", "verify")
    workflow.add_conditional_edges("verify", after_verify, {"retry": "answer", "end": END})
    workflow.add_edge("card", END)
    workflow.add_conditional_edges("compare_plan", fan_out_papers, ["extract_paper"])
    workflow.add_edge("extract_paper", "merge_matrix")
    workflow.add_edge("merge_matrix", END)
    workflow.add_conditional_edges("survey_outline", fan_out_sections, ["write_section"])
    workflow.add_edge("write_section", "merge_survey")
    workflow.add_edge("merge_survey", END)

    store.path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(store.path, timeout=30, check_same_thread=False)
    saver = SqliteSaver(connection)
    saver.setup()
    return workflow.compile(checkpointer=saver), connection


__all__ = ["AgentState", "Command", "build_graph"]
