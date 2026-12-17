from __future__ import annotations

import shutil
import uuid
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
import pymupdf
from langgraph.types import Command

from config import Settings
from core.card_evidence import readable_text
from core.citations import render_highlight
from core.evaluation import run_evaluation
from core.exports import markdown_to_docx
from core.index import HybridIndex
from core.providers import last_chat_error
from core.services import (
    import_pdf_bytes, list_documents, read_metadata, rebuild_index,
    remove_document, suggest_dimensions,
)
from core.storage import Store
from graph import build_graph


st.set_page_config(page_title="PaperPilot · 论文领航", page_icon="📄", layout="wide")
st.html(f"<style>{Path(__file__).with_name('ui.css').read_text(encoding='utf-8')}</style>")

STEP_LABELS = {
    "route": "任务路由", "rewrite": "检索式改写", "retrieve": "混合检索",
    "answer": "生成答案", "verify": "引用核验", "card": "生成速读卡",
    "compare_plan": "等待确认对比维度", "extract_paper": "逐篇抽取",
    "merge_matrix": "合并对比表", "survey_outline": "生成综述大纲",
    "write_section": "并行撰写分节", "merge_survey": "组装综述",
}
PAGE_LABELS = {"qa": "问答", "card": "速读卡", "compare": "方法对比", "survey": "文献综述"}
EXPECTED_STREAMLIT = "1.65"

# Everything a conversation switch has to forget; new keyed widgets belong here.
SESSION_KEYS = (
    "latest_card", "latest_compare", "latest_survey", "pending_compare", "replay_output",
    "active_citation", "active_citation_key", "qa_doc_ids", "compare_doc_ids", "survey_doc_ids",
    "card_doc_id", "source_doc", "source_page", "replay_compare_doc_ids",
)


@st.cache_resource(show_spinner=False)
def runtime():
    store = Store()
    index = HybridIndex()
    if not index.chunks and read_metadata():
        rebuild_index()
        index = HybridIndex()
    graph, checkpoint_connection = build_graph(index, store)
    return store, index, graph, checkpoint_connection


def _source_splitter():
    return st.components.v2.component(
        "source_splitter",
        js=Path(__file__).with_name("source_splitter.js").read_text(encoding="utf-8"),
    )


def _thread_id() -> str:
    conversation_id = st.query_params.get("thread")
    if not conversation_id:
        conversation_id = uuid.uuid4().hex[:16]
        st.query_params["thread"] = conversation_id
    return conversation_id


def _open_conversation(store: Store, conversation_id: str, mode: str | None = None) -> None:
    st.query_params["thread"] = conversation_id
    for key in SESSION_KEYS:
        st.session_state.pop(key, None)
    runs = store.list_runs(conversation_id, 1000)
    st.session_state["active_page"] = PAGE_LABELS.get(mode or (runs[-1]["mode"] if runs else "qa"), "问答")
    for mode in ("qa", "card", "compare", "survey"):
        latest = next((run for run in runs if run["mode"] == mode), None)
        if not latest:
            continue
        if mode == "card":
            if latest["doc_ids"]:
                st.session_state["card_doc_id"] = latest["doc_ids"][0]
        else:
            st.session_state[f"{mode}_doc_ids"] = latest["doc_ids"]
        if mode == "compare" and latest["status"] == "pending":
            st.session_state["pending_compare"] = {
                "run_id": latest["run_id"], "question": latest["question"], "doc_ids": latest["doc_ids"],
                "dims": latest["inputs"].get("suggested_dims", ["核心方法", "数据集/任务", "局限性"]),
            }
        complete = next((run for run in runs if run["mode"] == mode and run["status"] == "complete"), None)
        if complete and mode != "qa":
            st.session_state[f"latest_{mode}"] = (
                {**complete["output"], "doc_ids": complete["doc_ids"]} if mode == "card" else complete
            )
    st.session_state["loaded_conversation"] = conversation_id


def _run_graph(store: Store, graph: Any, state: dict[str, Any], mode: str,
               conversation_id: str, stream: bool = True) -> tuple[str, dict[str, Any]]:
    run_id = uuid.uuid4().hex
    inputs = {**state, "mode": mode, "conversation_id": conversation_id}
    store.start_run(run_id, conversation_id, mode, state.get("question", ""),
                    state.get("doc_ids", []), inputs)
    config = {"configurable": {"thread_id": run_id}}
    try:
        if stream:
            with st.status("工作流运行中…", expanded=True) as status:
                for update in graph.stream(inputs, config=config, stream_mode="updates"):
                    for node in update:
                        status.write(f"✓ {STEP_LABELS.get(node, node)}")
        else:
            graph.invoke(inputs, config=config)
        snapshot = graph.get_state(config)
        values = dict(snapshot.values)
        if snapshot.tasks and any(getattr(task, "interrupts", ()) for task in snapshot.tasks):
            store.finish_run(run_id, {"pending": True}, status="pending")
            return run_id, {"__interrupt__": True, **values}
        output = _public_output(mode, values)
        store.finish_run(run_id, output)
        return run_id, {**values, "_run_id": run_id}
    except Exception as error:
        store.finish_run(run_id, {"error": f"{type(error).__name__}: {error}"}, status="failed")
        raise


def _public_output(mode: str, values: dict[str, Any]) -> dict[str, Any]:
    keys = {
        "qa": ("answer", "citations", "verify", "answer_mode"),
        "card": ("card",),
        "compare": ("matrix_md", "compare_dims", "per_paper"),
        "survey": ("survey_md", "outline", "sections"),
    }[mode]
    return {key: values[key] for key in keys if key in values}


def _resume_compare(store: Store, graph: Any, pending: dict[str, Any], dims: list[str]) -> dict[str, Any]:
    config = {"configurable": {"thread_id": pending["run_id"]}}
    graph.invoke(Command(resume={"dims": dims}), config=config)
    values = dict(graph.get_state(config).values)
    output = _public_output("compare", values)
    store.finish_run(pending["run_id"], output)
    return {**values, "_run_id": pending["run_id"]}


def _selected_labels(doc_ids: list[str], documents: dict[str, dict[str, Any]]) -> str:
    return ", ".join(documents.get(doc_id, {}).get("title", doc_id) for doc_id in doc_ids)


def _short_title(title: str, limit: int = 28) -> str:
    """Switch-item labels must not be clipped mid-word by the narrow column."""
    title = (title or "").strip()
    return title if len(title) <= limit else title[:limit].rstrip() + "…"


_ERROR_LABELS = {
    "OpenAIAuthenticationError": "API Key 无效或已过期",
    "AuthenticationError": "API Key 无效或已过期",
    "PermissionDeniedError": "该 Key 无权调用此模型",
    "APIConnectionError": "无法连接模型服务",
    "APITimeoutError": "模型响应超时",
    "RateLimitError": "调用频率超限",
    "InternalServerError": "模型服务端错误",
    "模型返回不是有效 JSON": "模型返回格式无效",
}


def _offline_reason() -> str:
    """Why generation did not reach the model, in one short human phrase."""
    if not Settings.live_chat_enabled():
        return "未配置 DEEPSEEK_API_KEY"
    raw = last_chat_error() or ""
    return _ERROR_LABELS.get(raw, raw or "模型调用失败")


def _offline_notice(what: str) -> None:
    """One shared banner: every generation surface must admit it fell back."""
    st.warning(f"当前为离线证据模式 · 未调用模型（{_offline_reason()}）。"
               f"{what}直接来自检索到的原文片段，未经模型生成；"
               "换上可用的 DEEPSEEK_API_KEY 后重新生成即可。")


def _qa_is_offline(output: dict[str, Any]) -> bool:
    mode = output.get("answer_mode")
    return mode == "offline-fallback" or (
        mode == "offline-extractive" and not Settings.live_chat_enabled()
    )


def _report_index_result(result: dict[str, Any]) -> None:
    """Surface papers that were skipped: rebuild_index keeps going on purpose."""
    st.success(f"索引完成：{result['chunk_count']} 个块，{len(result['documents'])} 篇文献。")
    errors = result.get("errors") or []
    if errors:
        st.warning("以下文献未进入索引（多为扫描件或解析失败），问答与对比中暂时检索不到它们：\n\n"
                   + "\n".join(f"- {error}" for error in errors))


def _select_documents(mode: str, label: str, doc_ids: list[str],
                      documents: dict[str, dict[str, Any]]) -> list[str]:
    key = f"{mode}_doc_ids"
    if mode == "compare" and "replay_compare_doc_ids" in st.session_state:
        st.session_state[key] = st.session_state.pop("replay_compare_doc_ids")
    if key not in st.session_state:
        st.session_state[key] = doc_ids[:5]
    else:
        st.session_state[key] = [doc_id for doc_id in st.session_state[key] if doc_id in doc_ids]
    return st.multiselect(label, doc_ids, key=key,
                          format_func=lambda value: documents.get(value, {}).get("title", value))


def _select_citation(citation: dict[str, Any], key: str) -> None:
    st.session_state["source_collapsed"] = False
    st.session_state["active_citation"] = citation
    st.session_state["active_citation_key"] = key
    st.session_state["source_doc"] = citation.get("doc_id", "")
    st.session_state["source_page"] = max(1, citation.get("page", 0) + 1)


def _show_citations(citations: list[dict[str, Any]],
                    documents: dict[str, dict[str, Any]], *, scope: str) -> None:
    if not citations:
        st.info("本次答案没有可核验引用。")
        return
    st.markdown("**原文引用**")
    for position, citation in enumerate(citations):
        status = {"exact": "已核对", "fuzzy": "近似待核对", "invalid": "未核实"}.get(citation["status"], "未核实")
        page = citation.get("page", -1)
        title = documents.get(citation.get("doc_id", ""), {}).get("title", citation.get("doc_id", "未知文献"))
        caption = f"{citation['sid']} · {status} · {title} · 第 {page + 1 if page >= 0 else '?'} 页"
        with st.expander(caption, expanded=False):
            st.write(citation.get("quote", ""))
            if citation.get("status") == "invalid":
                st.warning("摘录未能在本轮检索证据中找到，不提供精确定位。")
                continue
            key = f"locate_{scope}_{position}_{citation['sid']}_{citation.get('chunk_id', '')}"
            st.button("定位原文", key=key, on_click=_select_citation, args=(citation, key))
            if st.session_state.get("active_citation_key") == key:
                st.caption("引用已选中，原文显示在右侧面板。")


def _turn_source_page(delta: int, page_count: int) -> None:
    st.session_state["source_page"] = min(page_count, max(1, st.session_state.get("source_page", 1) + delta))


def _reset_source_page() -> None:
    st.session_state["source_page"] = 1


def _set_source_collapsed(collapsed: bool) -> None:
    st.session_state["source_collapsed"] = collapsed


def _render_source_preview(documents: dict[str, dict[str, Any]]) -> None:
    with st.container(key="source_heading"):
        if st.session_state.get("source_collapsed", False):
            # The panel collapses to a zero-width column; CSS needs an in-tree marker
            # to switch the grid. The expand button itself lives outside the column so
            # it stays visible, mirroring the sidebar's floating expand control.
            st.html('<span class="source-collapsed-marker"></span>')
        st.subheader("原文核对")
        st.button("", icon=":material/keyboard_double_arrow_right:", help="收起原文核对",
                  key="source_collapse", on_click=_set_source_collapsed, args=(True,))
    # Keep the document/page widgets mounted so collapsing preserves the current PDF.
    with st.container(key="source_body"):
        _render_source_body(documents)


def _render_source_body(documents: dict[str, dict[str, Any]]) -> None:
    citation = st.session_state.get("active_citation")
    available = [key for key, item in documents.items()
                 if (Settings.papers_dir / item.get("file", "")).is_file()]
    if not available:
        st.info("暂无可用 PDF")
        return
    if st.session_state.get("source_doc") not in available:
        st.session_state["source_doc"] = available[0]
    # 切换用的下拉只显示短名，完整标题在下方单独一行给出，避免同一文献名重复。
    doc_id = st.selectbox("原文文献", available, key="source_doc",
                          format_func=lambda key: _short_title(documents[key].get("title", key)),
                          on_change=_reset_source_page)
    metadata = documents[doc_id]
    pdf_path = Settings.papers_dir / metadata.get("file", "")
    with pymupdf.open(pdf_path) as pdf:
        page_count = len(pdf)
    st.session_state["source_page"] = min(page_count, max(1, st.session_state.get("source_page", 1)))
    page = st.session_state["source_page"] - 1
    matching = bool(citation) and citation.get("doc_id") == doc_id and citation.get("page") == page
    title = metadata.get("title", doc_id)
    st.markdown(f"**{title}**")
    st.caption(f"第 {page + 1 if page >= 0 else '?'} / {page_count} 页")
    if matching:
        st.caption(citation.get("quote", ""))
    if pdf_path.is_file() and page >= 0:
        try:
            image_bytes, location = render_highlight(
                pdf_path, page, citation.get("quote", "") if matching else "",
                citation.get("bbox") if matching else None,
            )
            st.image(image_bytes, width="stretch")
            if matching and location != "quote":
                st.caption("当前显示段落位置；标框不是逐字匹配结果。")
        except Exception as error:
            st.error(f"PDF 页面无法渲染：{type(error).__name__}")
    else:
        st.caption("当前引用没有可用的 PDF 坐标。")
    with st.container(key="source_pagination"):
        previous, current, following = st.columns([1, 2, 1], gap="small", vertical_alignment="center")
        previous.button("", icon=":material/chevron_left:", help="上一页", key="source_previous",
                        disabled=page == 0, on_click=_turn_source_page, args=(-1, page_count),
                        width="stretch")
        current.number_input("页码", min_value=1, max_value=page_count, step=1, key="source_page",
                             label_visibility="collapsed", help=f"共 {page_count} 页")
        following.button("", icon=":material/chevron_right:", help="下一页", key="source_next",
                         disabled=page == page_count - 1, on_click=_turn_source_page, args=(1, page_count),
                         width="stretch")


def _display_run(run: dict[str, Any], documents: dict[str, dict[str, Any]], *, scope: str) -> None:
    mode = run["mode"]
    output = run["output"]
    scope = f"{scope}_{run.get('run_id', 'latest')}"
    st.caption(f"{run['created_at']} · {_selected_labels(run['doc_ids'], documents)}")
    if mode == "qa":
        st.markdown(output.get("answer", ""))
        if _qa_is_offline(output):
            _offline_notice("以下回答")
        elif output.get("answer_mode") == "cached":
            st.caption("演示缓存结果")
        _show_citations(output.get("citations", []), documents, scope=scope)
    elif mode == "card":
        card = output.get("card", {})
        if card.get("generation_mode") != "deepseek":
            _offline_notice("以下字段由检索结果整理，")
        st.subheader(card.get("paper_title", "速读卡"))
        st.markdown(f"**研究问题**\n\n{card.get('research_problem') or '未提及'}")
        fields = [
            ("方法", card.get("method", [])), ("数据集", card.get("datasets", [])),
            ("指标", card.get("metrics", [])), ("主要发现", card.get("main_findings", [])),
            ("局限", card.get("limitations", [])),
        ]
        for label, values in fields:
            # Older saved cards may contain a single string instead of a list.
            if isinstance(values, str):
                values = [values.strip()] if values.strip() else []
            st.markdown(f"**{label}**")
            st.write("\n".join(f"- {value}" for value in values) if values else "未在检索证据中提及")
        _show_evidence(output.get("card", {}).get("evidence", []), documents,
                       fallback_doc_id=run["doc_ids"][0] if len(run["doc_ids"]) == 1 else "", scope=scope)
    elif mode == "compare":
        rows = output.get("per_paper", [])
        if rows and all(row.get("generation_mode") != "deepseek" for row in rows):
            _offline_notice("以下对比表格的单元格")
        st.markdown(output.get("matrix_md", ""))
        _show_rows_evidence(rows, documents, scope=scope)
    elif mode == "survey":
        markdown = output.get("survey_md", "")
        sections = output.get("sections", [])
        if sections and all(section.get("generation_mode") != "deepseek" for section in sections):
            _offline_notice("以下综述正文")
        st.markdown(markdown)
        for position, section in enumerate(sections):
            _show_evidence(section.get("evidence", []), documents, scope=f"{scope}_section_{position}")
        st.download_button("下载 Markdown", markdown, file_name="paper_review.md", mime="text/markdown",
                           key=f"download_md_{scope}")
        st.download_button("下载 Word", markdown_to_docx(markdown), file_name="paper_review.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           key=f"download_docx_{scope}")


def _show_evidence(evidence: list[dict[str, Any]], documents: dict[str, dict[str, Any]],
                   fallback_doc_id: str = "", scope: str = "evidence") -> None:
    if not evidence:
        return
    with st.expander("查看支持证据", expanded=False):
        seen: set[tuple[str, str]] = set()
        unreadable = 0
        for position, item in enumerate(evidence):
            text = readable_text(item.get("text", ""))
            if not text:
                unreadable += 1
                continue
            chunk_id = item.get("chunk_id", "")
            doc_id = item.get("doc_id") or (chunk_id.rsplit("#", 1)[0] if "#" in chunk_id else fallback_doc_id)
            signature = (doc_id, text.casefold())
            if signature in seen:
                continue
            seen.add(signature)
            title = documents.get(doc_id, {}).get("title") or item.get("title") or doc_id or "来源文献"
            page = item.get("page", -1)
            st.markdown(f"**{title} · {item.get('section', '')} · p.{page + 1 if page >= 0 else '?'}**")
            st.write(text)
            if doc_id and page >= 0:
                citation = {"doc_id": doc_id, "chunk_id": chunk_id, "page": page, "quote": text}
                key = f"evidence_{scope}_{position}"
                st.button("查看原文", icon=":material/open_in_new:", key=key,
                          on_click=_select_citation, args=(citation, key))
        if unreadable:
            st.warning(f"{unreadable} 条证据因 PDF 文本编码异常或内容为空无法展示，请核对原 PDF。")


def _show_rows_evidence(rows: list[dict[str, Any]], documents: dict[str, dict[str, Any]], scope: str) -> None:
    for position, row in enumerate(rows):
        _show_evidence(row.get("evidence", []), documents, fallback_doc_id=row["doc_id"],
                       scope=f"{scope}_row_{position}")


def _render_qa(store: Store, index: HybridIndex, graph: Any, conversation_id: str,
               doc_ids: list[str], documents: dict[str, dict[str, Any]]) -> None:
    st.subheader("文献问答")
    selected_docs = _select_documents("qa", "问答文献", doc_ids, documents)
    runs = [run for run in store.list_runs(conversation_id, 1000)
            if run["mode"] == "qa" and run["status"] == "complete"]
    # 一次提示就够：最新一轮是离线兜底时，在会话顶部说明原因
    if runs and _qa_is_offline(runs[0]["output"]):
        _offline_notice("以下回答")
    history = st.container(height=480, border=False, autoscroll=True, key="chat_history")
    with history:
        if not runs:
            st.html('<div class="welcome"><h2>今天，从哪篇论文开始？</h2><p>PaperPilot · 论文领航</p></div>')
        for run in reversed(runs):
            with st.chat_message("user"):
                st.write(run["question"])
            with st.chat_message("assistant"):
                st.caption(f"来源文献：{_selected_labels(run['doc_ids'], documents)}")
                st.markdown(run["output"].get("answer", ""))
                if _qa_is_offline(run["output"]):
                    st.caption("本地证据模式 · 未调用云端生成模型")
                _show_citations(run["output"].get("citations", []), documents,
                                scope=f"qa_{run['run_id']}")

    question = st.chat_input("向 PaperPilot 提问", key="qa_prompt", disabled=not selected_docs)
    if question and question.strip():
        state = {"question": question.strip(), "doc_ids": selected_docs,
                 "history": store.history(conversation_id)}
        with history:
            with st.chat_message("user"):
                st.write(question.strip())
            try:
                run_id, values = _run_graph(store, graph, state, "qa", conversation_id)
                st.session_state["last_qa_run"] = run_id
                st.rerun()
            except Exception as error:
                st.error(f"问答未完成：{type(error).__name__}: {error}")


def _render_card(store: Store, index: HybridIndex, graph: Any, conversation_id: str,
                 doc_ids: list[str], documents: dict[str, dict[str, Any]]) -> None:
    st.subheader("论文速读卡")
    eligible = [doc_id for doc_id in doc_ids if any(c.doc_id == doc_id for c in index.chunks)]
    if st.session_state.get("card_doc_id") not in eligible:
        st.session_state.pop("card_doc_id", None)
    if eligible:
        doc_id = st.selectbox("速读文献", eligible, key="card_doc_id",
                              format_func=lambda value: documents.get(value, {}).get("title", value))
        with st.form("card_form"):
            submit = st.form_submit_button("生成速读卡", type="primary")
        if submit:
            try:
                _, values = _run_graph(store, graph, {"question": "抽取论文核心信息", "doc_ids": [doc_id]},
                                       "card", conversation_id)
                st.session_state["latest_card"] = values
                st.rerun()
            except Exception as error:
                st.error(f"速读卡生成失败：{type(error).__name__}: {error}")
    else:
        st.info("先选择一篇已建立索引的文献。")
    if st.session_state.get("latest_card") and eligible:
        _display_run({"mode": "card", "created_at": "",
                      "doc_ids": st.session_state["latest_card"].get("doc_ids", []),
                      "output": _public_output("card", st.session_state["latest_card"])}, documents,
                     scope="card")


def _render_compare(store: Store, index: HybridIndex, graph: Any, conversation_id: str,
                    doc_ids: list[str], documents: dict[str, dict[str, Any]]) -> None:
    st.subheader("多篇方法对比")
    selected_docs = _select_documents("compare", "对比文献", doc_ids, documents)
    pending = st.session_state.get("pending_compare")
    if pending and set(pending["doc_ids"]) != set(selected_docs):
        st.session_state.pop("pending_compare", None)
    if len(selected_docs) < 2:
        st.info("至少选择两篇已入库文献后即可对比。")
        return
    with st.form("compare_form"):
        question = st.text_input("对比主题", "比较这些论文的研究方法与实验设计")
        submit = st.form_submit_button("提出对比维度", type="primary")
    if submit:
        dims = suggest_dimensions(question)
        state = {"question": question, "doc_ids": selected_docs, "suggested_dims": dims}
        try:
            run_id, values = _run_graph(store, graph, state, "compare", conversation_id, stream=False)
            st.session_state["pending_compare"] = {
                "run_id": run_id, "question": question, "doc_ids": selected_docs, "dims": dims,
            }
            st.rerun()
        except Exception as error:
            st.error(f"对比任务未能启动：{type(error).__name__}: {error}")

    pending = st.session_state.get("pending_compare")
    if pending:
        st.caption(f"本次对比文献：{_selected_labels(pending['doc_ids'], documents)}")
        with st.form("confirm_compare_dims"):
            chosen = st.multiselect("确认或调整维度", pending["dims"], default=pending["dims"])
            confirm = st.form_submit_button("确认并开始并行抽取", type="primary", disabled=not chosen)
        if confirm:
            try:
                values = _resume_compare(store, graph, pending, chosen)
                st.session_state["latest_compare"] = {
                    "mode": "compare", "created_at": "", "doc_ids": pending["doc_ids"],
                    "output": _public_output("compare", values),
                }
                st.session_state.pop("pending_compare", None)
                st.rerun()
            except Exception as error:
                st.error(f"并行对比失败：{type(error).__name__}: {error}")
    if st.session_state.get("latest_compare"):
        _display_run(st.session_state["latest_compare"], documents, scope="compare")


def _render_survey(store: Store, index: HybridIndex, graph: Any, conversation_id: str,
                   doc_ids: list[str], documents: dict[str, dict[str, Any]]) -> None:
    st.subheader("文献综述草稿")
    selected_docs = _select_documents("survey", "综述文献", doc_ids, documents)
    with st.form("survey_form"):
        question = st.text_input("综述主题", "推理与行动结合的语言模型研究")
        submit = st.form_submit_button("生成大纲并撰写", type="primary", disabled=not selected_docs)
    if submit:
        try:
            _, values = _run_graph(store, graph, {"question": question, "doc_ids": selected_docs},
                                   "survey", conversation_id)
            st.session_state["latest_survey"] = {
                "mode": "survey", "created_at": "", "doc_ids": selected_docs,
                "output": _public_output("survey", values),
            }
            st.rerun()
        except Exception as error:
            st.error(f"综述生成失败：{type(error).__name__}: {error}")
    if st.session_state.get("latest_survey"):
        _display_run(st.session_state["latest_survey"], documents, scope="survey")


def _render_eval(index: HybridIndex) -> None:
    st.subheader("检索评测")
    st.caption("固定金标证据集；分别比较 Dense、BM25、RRF。运行时延来自当前设备和当前索引。")
    if st.button("运行评测", type="primary", disabled=not index.chunks):
        with st.spinner("评测中…"):
            try:
                report = run_evaluation(index)
                st.session_state["eval_report"] = report
            except Exception as error:
                st.error(f"评测失败：{type(error).__name__}: {error}")
    report = st.session_state.get("eval_report")
    if report:
        k = report.get("k", 5)
        metric_cols = st.columns(4)
        metric_cols[0].metric("问题数", report["question_count"])
        metric_cols[1].metric(f"RRF Recall@{k}", f"{report['recall_at_k']['rrf']:.3f}")
        metric_cols[2].metric(f"RRF MRR@{k}", f"{report['mrr_at_k']['rrf']:.3f}")
        metric_cols[3].metric("检索 P95", f"{report['p95_latency_ms']:.1f} ms")
        st.dataframe([
            {"检索策略": name.upper(), f"Recall@{k}": report["recall_at_k"][name],
             f"MRR@{k}": report["mrr_at_k"][name]}
            for name in ("dense", "bm25", "rrf")
        ], hide_index=True, width="stretch")
        if not report.get("dense_available", True):
            st.warning("嵌入服务不可用，本次 Dense 检索为空，Dense 指标不代表实际检索质量。")
        st.caption(f"时延样本数 {report['latency_sample_count']}（仅本地排序，不含查询嵌入）；PDF 原句定位样本 "
                   f"{report['pdf_quote_location_sample_count']}；原句精确定位率 "
                   f"{report['pdf_quote_location_rate']:.3f}。这不是答案主张的语义支持率。")
        with st.expander("逐题结果"):
            st.dataframe(report["details"], hide_index=True, width="stretch")


def _render_activity(store: Store, index: HybridIndex, graph: Any,
                     conversation_id: str, documents: dict[str, dict[str, Any]]) -> None:
    st.subheader("运行记录与回放")
    runs = store.list_runs(conversation_id, 30)
    complete = [run for run in runs if run["status"] == "complete"]
    if not complete:
        st.info("此会话还没有可回放的运行记录。")
        return
    options = {run["run_id"]: run for run in complete}
    selected_id = st.selectbox(
        "选择一次请求", list(options),
        format_func=lambda key: f"{options[key]['created_at']} · {options[key]['mode']} · {options[key]['question'][:70]}",
    )
    selected = options[selected_id]
    _display_run(selected, documents, scope="activity")
    if st.button("重新运行这次请求"):
        replay = dict(selected["inputs"])
        replay.pop("conversation_id", None)
        mode = selected["mode"]
        if mode == "compare":
            replay["suggested_dims"] = replay.get("suggested_dims") or ["核心方法", "数据集/任务", "评价指标/结果"]
        try:
            replay_run_id, values = _run_graph(store, graph, replay, mode, conversation_id,
                                               stream=mode != "compare")
            if values.get("__interrupt__"):
                st.session_state["replay_compare_doc_ids"] = replay["doc_ids"]
                st.session_state["pending_compare"] = {
                    "run_id": replay_run_id, "question": replay["question"],
                    "doc_ids": replay["doc_ids"], "dims": replay["suggested_dims"],
                }
                st.rerun()
            else:
                st.session_state["replay_output"] = {
                    "run_id": replay_run_id,
                    "mode": mode, "created_at": "刚刚", "doc_ids": replay.get("doc_ids", []),
                    "output": _public_output(mode, values),
                }
                st.success("已用当前索引和当前模型设置重新运行。")
        except Exception as error:
            st.error(f"回放失败：{type(error).__name__}: {error}")
    if st.session_state.get("replay_output"):
        _display_run(st.session_state["replay_output"], documents, scope="replay")


@st.fragment(run_every="3s")
def _render_conversation_history(store: Store, search: str) -> None:
    documents = list_documents()
    conversation_id = _thread_id()
    conversations = store.list_conversations()
    filtered = [item for item in conversations if search.casefold() in
                (item["title"] + _selected_labels(item["doc_ids"], documents)).casefold()]
    with st.container(height=430, border=False, key="conversation_history"):
        if not filtered:
            st.caption("暂无匹配的会话" if search else "暂无历史会话")
        for item in filtered:
            title = item["title"]
            if st.button(title[:60], key=f"conversation_{item['conversation_id']}", help=title,
                         type="primary" if item["conversation_id"] == conversation_id else "tertiary",
                         width="stretch", on_click=_open_conversation,
                         args=(store, item["conversation_id"], item.get("mode"))):
                st.rerun(scope="app")
            tags = []
            for doc_id in item["doc_ids"]:
                full_title = documents.get(doc_id, {}).get("title", doc_id)
                short_title = full_title.split(":", 1)[0]
                if len(short_title) > 26:
                    short_title = short_title[:26].rstrip() + "…"
                tags.append(f'<span class="paper-tag" title="{escape(full_title, quote=True)}">{escape(short_title)}</span>')
            st.html('<div class="paper-tags">' + ''.join(tags) + '</div>')


with st.spinner("正在载入文献索引与会话状态…"):
    store, index, graph, _checkpoint_connection = runtime()
documents = list_documents()
conversation_id = _thread_id()
indexed_doc_ids = list(index.metadata.get("doc_ids", []))
if st.session_state.get("loaded_conversation") != conversation_id:
    _open_conversation(store, conversation_id)

with st.sidebar:
    with st.container(key="sidebar_header"):
        st.html('<div class="brand">PaperPilot<span>论文领航</span></div>')
        st.button("开启新对话", icon=":material/add_comment:", width="stretch",
                  on_click=_open_conversation, args=(store, uuid.uuid4().hex[:16]))
        search = st.text_input("搜索会话", placeholder="搜索主题或论文", label_visibility="collapsed")
        st.caption("聊天记录")
    _render_conversation_history(store, search)


@st.dialog("文献库管理", width="large", position="center")
def _manage_library():
    provider_label = "Qwen 在线嵌入" if index.provider == "qwen" else "本地哈希嵌入 · 离线可用"
    chat_label = "DeepSeek 对话已配置" if Settings.live_chat_enabled() else "本地证据模式"
    retrieval_label = "混合检索（Dense + BM25）" if index.retrieval_mode == "hybrid" else "仅 BM25 检索"
    st.caption(f"{provider_label}  ·  {chat_label}  ·  {retrieval_label}")
    if not st.__version__.startswith(EXPECTED_STREAMLIT):
        st.warning(f"当前 Streamlit {st.__version__} 与项目锁定版本 {EXPECTED_STREAMLIT} 不一致；"
                   "界面依赖其内部结构，升级后样式与布局可能失效。")
    if index.retrieval_mode == "lexical" and index.metadata.get("provider") == "qwen":
        st.warning("索引使用 Qwen 嵌入，但当前无法调用 QWEN_API_KEY，问答已自动退化为 BM25。"
                   "配置 Key，或运行 python -m scripts.ingest --provider hash 重建离线索引。")
    if Settings.demo_mode == "cached":
        st.info("演示缓存模式")
    st.caption(f"{len(indexed_doc_ids)} 篇 · {len(index.chunks)} 个文本/表格块")
    unindexed = [doc_id for doc_id in documents if doc_id not in set(indexed_doc_ids)]
    if unindexed:
        titles = "、".join(documents[doc_id].get("title", doc_id) for doc_id in unindexed)
        st.warning(f"有 {len(unindexed)} 篇文献尚未进入索引（{titles}），问答与对比检索不到它们。"
                   "请在上传后点击“导入并重建索引”，或运行 python -m scripts.ingest 重建。")
    uploaded = st.file_uploader("导入 PDF", type=["pdf"], accept_multiple_files=True,
                                help="支持文本型 PDF；扫描件 OCR 不在当前版本范围内。")
    include_tables = st.checkbox("提取 PDF 表格", value=True)
    if st.button("导入并重建索引", type="primary", disabled=not uploaded):
        try:
            imported = []
            for file in uploaded or []:
                doc_id, created = import_pdf_bytes(file.name, file.getvalue())
                if created:
                    imported.append(doc_id)
            with st.spinner("解析文献并构建索引…"):
                result = rebuild_index(include_tables=include_tables)
            _report_index_result(result)
            st.cache_resource.clear()
            st.rerun()
        except Exception as error:
            st.error(f"入库失败：{type(error).__name__}: {error}")
    with st.expander("索引与文件管理"):
        st.write(f"嵌入模型：{index.metadata.get('model', '未建立索引')}")
        st.write(f"索引维度：{index.metadata.get('dimension', '—')}")
        st.write(f"索引文献：{', '.join(indexed_doc_ids) or '—'}")
        if documents:
            delete_id = st.selectbox("移除文献", list(documents),
                                     format_func=lambda value: documents[value].get("title", value))
            if st.button("删除所选 PDF 并重建"):
                try:
                    remove_document(delete_id)
                    with st.spinner("重建剩余文献索引…"):
                        if read_metadata():
                            _report_index_result(rebuild_index(include_tables=include_tables))
                        else:
                            shutil_path = Settings.index_dir
                            if shutil_path.exists():
                                shutil.rmtree(shutil_path)
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as error:
                    st.error(f"删除/重建失败：{type(error).__name__}: {error}")
        else:
            st.info("文献库为空，可通过上方导入 PDF。")


with st.sidebar.container(key="sidebar_footer"):
    if st.button("文献库管理", icon=":material/library_books:", width="stretch"):
        _manage_library()

main_column, source_column = st.columns([68, 32], gap="large")
with main_column, st.container(key="main_panel"):
    tabs = st.tabs([*PAGE_LABELS.values(), "评测与回放"], key="active_page", on_change="rerun")
    with tabs[0], st.container(key="qa_view"):
        _render_qa(store, index, graph, conversation_id, indexed_doc_ids, documents)
    with tabs[1]:
        _render_card(store, index, graph, conversation_id, indexed_doc_ids, documents)
    with tabs[2]:
        _render_compare(store, index, graph, conversation_id, indexed_doc_ids, documents)
    with tabs[3]:
        _render_survey(store, index, graph, conversation_id, indexed_doc_ids, documents)
    with tabs[4]:
        _render_eval(index)
        st.divider()
        _render_activity(store, index, graph, conversation_id, documents)
with source_column:
    with st.container(key="source_panel"):
        _render_source_preview(documents)

with st.container(key="source_expand_host"):
    if st.session_state.get("source_collapsed", False):
        st.button("", icon=":material/keyboard_double_arrow_left:", help="展开原文核对",
                  key="source_expand", on_click=_set_source_collapsed, args=(False,))

_source_splitter()(key="source_splitter")
