from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import streamlit as st
import pymupdf
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


class RepeatedOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        st.cache_resource.clear()
        self.store = Mock()
        self.store.list_conversations.return_value = []
        self.index = index = SimpleNamespace(
            chunks=[SimpleNamespace(doc_id="react")], by_id={}, provider="hash",
            metadata={"doc_ids": ["react"]},
        )
        for target, value in (
            ("core.storage.Store", self.store),
            ("core.index.HybridIndex", index),
            ("graph.build_graph", (Mock(), Mock())),
            ("core.services.list_documents", {"react": {"title": "ReAct"}}),
        ):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(st.cache_resource.clear)

    def make_app(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params["thread"] = "test-session"
        app.session_state["loaded_conversation"] = "test-session"
        return app

    def test_document_selection_is_local_to_each_page(self) -> None:
        self.store.list_runs.return_value = []
        self.index.metadata["doc_ids"] = ["react", "other"]
        self.index.chunks.append(SimpleNamespace(doc_id="other"))
        app = self.make_app().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.sidebar.multiselect), 0)
        self.assertEqual(app.tabs[0].multiselect[0].label, "问答文献")
        self.assertEqual(app.tabs[1].selectbox[0].label, "速读文献")
        self.assertEqual(app.tabs[2].multiselect[0].label, "对比文献")
        self.assertEqual(app.tabs[3].multiselect[0].label, "综述文献")
        app.multiselect(key="qa_doc_ids").set_value([]).run()
        app.selectbox(key="card_doc_id").set_value("other").run()
        app.multiselect(key="survey_doc_ids").set_value(["other"]).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect(key="compare_doc_ids").value, ["react", "other"])
        self.assertEqual(app.multiselect(key="qa_doc_ids").value, [])
        self.assertEqual(app.selectbox(key="card_doc_id").value, "other")
        self.assertTrue(app.chat_input[0].disabled)
        app.session_state["pending_compare"] = {
            "run_id": "pending", "doc_ids": ["react", "other"], "dims": ["核心方法"],
        }
        app.multiselect(key="compare_doc_ids").set_value(["react"]).run()
        self.assertFalse(app.exception)
        self.assertNotIn("pending_compare", app.session_state)
        self.assertEqual(app.multiselect(key="survey_doc_ids").value, ["other"])
        self.index.metadata["doc_ids"] = ["react"]
        self.index.chunks = [SimpleNamespace(doc_id="react")]
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect(key="survey_doc_ids").value, [])
        self.assertEqual(app.selectbox(key="card_doc_id").value, "react")

    def run_record(self, run_id: str, mode: str, output: dict) -> dict:
        return {
            "run_id": run_id, "mode": mode, "created_at": "2026-11-12",
            "doc_ids": ["react"], "question": f"What is ReAct? ({run_id})", "status": "complete",
            "inputs": {}, "output": output,
        }

    def test_citations_can_repeat_across_history_activity_and_replay(self) -> None:
        citation = {"sid": "S5", "chunk_id": "react#c0013", "doc_id": "react",
                    "status": "exact", "page": 2, "quote": "ReAct combines reasoning and acting."}
        output = {"answer": "ReAct [S5]", "citations": [citation, dict(citation)]}
        run = self.run_record("one", "qa", output)
        self.store.list_runs.return_value = [run, self.run_record("two", "qa", output)]
        app = self.make_app()
        app.session_state["replay_output"] = run
        app.run()
        self.assertFalse(app.exception)
        buttons = [button for button in app.button if button.label == "定位原文"]
        self.assertEqual(len(buttons), 8)
        self.assertEqual(len({button.key for button in buttons}), 8)
        keys = [button.key for button in buttons]
        replay_button = next(button for button in buttons if "replay_" in button.key)
        replay_button.click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["active_citation"], citation)
        self.assertEqual(app.session_state["active_citation_key"], replay_button.key)
        self.assertEqual(sum("引用已选中" in item.value for item in app.caption), 1)
        self.assertEqual([button.key for button in app.button if button.label == "定位原文"], keys)

    def test_survey_downloads_can_repeat_across_views(self) -> None:
        run = self.run_record("survey-one", "survey", {"survey_md": "# Review\n\nEvidence."})
        self.store.list_runs.return_value = [run]
        app = self.make_app()
        app.session_state["latest_survey"] = run
        app.session_state["replay_output"] = run
        app.run()
        self.assertFalse(app.exception)
        downloads = app.get("download_button")
        self.assertEqual(len(downloads), 6)
        self.assertEqual(len({item.proto.id for item in downloads}), 6)

    def test_saved_card_string_fields_render_as_whole_items(self) -> None:
        card = {
            "paper_title": "ReAct", "research_problem": "Combine reasoning and acting.",
            "method": "ReAct: interleave reasoning and actions.",
            "datasets": ["HotpotQA", "Fever"], "metrics": "success rate",
            "main_findings": "Improved interpretability.", "limitations": None,
        }
        run = self.run_record("card-one", "card", {"card": card})
        self.store.list_runs.return_value = [run]
        app = self.make_app()
        app.session_state["latest_card"] = {"card": card}
        app.session_state["replay_output"] = run
        app.run()
        self.assertFalse(app.exception)
        text = [item.value for item in app.markdown]
        self.assertEqual(text.count("- " + card["method"]), 3)
        self.assertEqual(text.count("- success rate"), 3)
        self.assertEqual(text.count("- HotpotQA\n- Fever"), 3)
        self.assertEqual(text.count("- Improved interpretability."), 3)
        self.assertEqual(text.count("未在检索证据中提及"), 3)
        self.assertNotIn("- R\n- e\n- A\n- c\n- t", "\n".join(text))

    def test_legacy_evidence_titles_duplicates_and_broken_pdf_text(self) -> None:
        evidence = {"chunk_id": "react#c0001", "page": 0, "section": "ABSTRACT",
                    "text": "The study combines reasoning and acting in language models."}
        card = {"paper_title": "ReAct", "evidence": [
            evidence, {**evidence, "chunk_id": "react#overlap"},
            {**evidence, "text": "7KRXJKW\x03\x14 " * 20},
        ]}
        run = self.run_record("legacy-card", "card", {"card": card})
        self.store.list_runs.return_value = [run]
        app = self.make_app().run()
        self.assertFalse(app.exception)
        text = [item.value for item in app.markdown]
        self.assertIn("**ReAct · ABSTRACT · p.1**", text)
        self.assertEqual(text.count(evidence["text"]), 1)
        self.assertNotIn("ABSTRACT · ABSTRACT", "\n".join(text))
        self.assertNotIn("\x03", "\n".join(text))
        self.assertTrue(any("PDF 文本编码异常" in item.value for item in app.warning))

    def test_switching_and_new_conversations_restore_only_their_own_results(self) -> None:
        qa = self.run_record("qa-a", "qa", {"answer": "Answer from session A", "citations": []})
        card = self.run_record("card-a", "card", {"card": {"paper_title": "Saved card A"}})
        self.store.list_runs.side_effect = lambda conversation_id, *args, **kwargs: (
            [card, qa] if conversation_id == "session-a" else []
        )
        self.store.list_conversations.return_value = [{
            "conversation_id": "session-a", "title": "Saved topic A", "doc_ids": ["react"],
            "updated_at": "2026-11-12", "run_count": 2,
            "mode": "card",
        }]
        app = self.make_app().run()
        app.button(key="conversation_session-a").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["loaded_conversation"], "session-a")
        self.assertEqual(app.session_state["active_page"], "速读卡")
        self.assertEqual(app.session_state["latest_card"]["card"]["paper_title"], "Saved card A")
        self.assertTrue(any(item.value == "Answer from session A" for item in app.markdown))
        self.assertEqual(len(app.chat_message), 2)
        new_button = next(button for button in app.button if button.label == "开启新对话")
        new_button.click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("latest_card", app.session_state)
        self.assertEqual(app.session_state["active_page"], "问答")
        self.assertEqual(len(app.chat_message), 0)
        self.assertNotEqual(app.session_state["loaded_conversation"], "session-a")
        refreshed = AppTest.from_file(str(APP), default_timeout=30)
        refreshed.query_params["thread"] = "session-a"
        refreshed.run()
        self.assertFalse(refreshed.exception)
        self.assertEqual(len(refreshed.chat_message), 2)
        self.assertEqual(refreshed.session_state["latest_card"]["card"]["paper_title"], "Saved card A")

    def test_source_paging_buttons_and_direct_page_entry(self) -> None:
        self.store.list_runs.return_value = []
        with tempfile.TemporaryDirectory() as folder:
            with pymupdf.open() as pdf:
                for _ in range(3):
                    pdf.new_page()
                pdf.save(str(Path(folder) / "paper.pdf"))
            with patch("config.Settings.papers_dir", Path(folder)), patch(
                "core.services.list_documents", return_value={"react": {"title": "ReAct", "file": "paper.pdf"}}
            ):
                app = self.make_app().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.button(key="source_previous").disabled)
                app.button(key="source_next").click().run()
                self.assertEqual(app.number_input(key="source_page").value, 2)
                # 文献名与页码分行显示：标题在 markdown，页码在 caption
                self.assertTrue(any("ReAct" in item.value for item in app.markdown))
                self.assertTrue(any("第 2 / 3 页" in item.value for item in app.caption))
                app.number_input(key="source_page").set_value(3).run()
                self.assertTrue(app.button(key="source_next").disabled)
                self.assertNotIn("source_expand", [button.key for button in app.button])
                app.button(key="source_collapse").click().run()
                self.assertTrue(app.session_state["source_collapsed"])
                self.assertIn("source_expand", [button.key for button in app.button])
                app.button(key="source_expand").click().run()
                self.assertFalse(app.session_state["source_collapsed"])
                self.assertEqual(app.number_input(key="source_page").value, 3)
                app.button(key="source_previous").click().run()
                self.assertEqual(app.number_input(key="source_page").value, 2)
                self.assertFalse(app.exception)

    def test_card_completion_immediately_updates_history(self) -> None:
        self.store.list_runs.return_value = []
        run = self.run_record("new-card", "card", {"card": {"paper_title": "Generated card"}})
        def finish_run(*args, **kwargs):
            self.store.list_runs.return_value = [run]
            self.store.list_conversations.return_value = [{
                "conversation_id": "test-session", "title": "New card history", "mode": "card",
                "doc_ids": ["react"], "run_count": 1, "updated_at": "2026-11-12",
            }]
        self.store.finish_run.side_effect = finish_run
        graph = Mock()
        graph.stream.return_value = iter([{"card": {}}])
        graph.get_state.return_value = SimpleNamespace(
            values={"card": {"paper_title": "Generated card"}, "doc_ids": ["react"]}, tasks=[],
        )
        with patch("graph.build_graph", return_value=(graph, Mock())):
            app = self.make_app().run()
            next(button for button in app.button if button.label == "生成速读卡").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.button(key="conversation_test-session").label, "New card history")
            self.assertEqual(app.session_state["latest_card"]["card"]["paper_title"], "Generated card")


if __name__ == "__main__":
    unittest.main()
