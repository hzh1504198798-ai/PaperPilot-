from __future__ import annotations

import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest.mock import patch

from core.citations import verify_citations
from core.exports import markdown_to_docx
from core.index import HybridIndex, reciprocal_rank_fusion
from core.parsing import parse_pdf
from core.providers import embed_texts
from core.storage import Store
from graph import Command, build_graph, store_key
from schemas import BlockSpan, Chunk


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = ROOT / "data" / "papers" / "react.pdf"


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks, cls.pages, cls.blocks = parse_pdf(SAMPLE_PDF, "react-test", "ReAct", include_tables=False)
        cls.temp = tempfile.TemporaryDirectory()
        # Tests must not depend on the checked-in (Qwen) index or on the network:
        # build a small deterministic hash index from the parsed sample instead.
        twin = [chunk.model_copy(update={
            "doc_id": "react-twin",
            "chunk_id": chunk.chunk_id.replace("react-test", "react-twin"),
            "title": "ReAct (twin)",
        }) for chunk in cls.chunks[10:20]]
        cls.index = HybridIndex(Path(cls.temp.name) / "index", load_existing=False)
        cls.index.build(cls.chunks[:20] + twin, provider="hash")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_parser_preserves_page_coordinates_and_sections(self) -> None:
        self.assertGreater(self.pages, 1)
        self.assertGreater(self.blocks, 10)
        self.assertTrue(self.chunks)
        self.assertTrue(any("INTRODUCTION" in chunk.section.upper() for chunk in self.chunks))
        self.assertTrue(all(span.page >= 0 and len(span.bbox) == 4 for c in self.chunks for span in c.spans))
        self.assertTrue(all("#c" in chunk.chunk_id for chunk in self.chunks))

    def test_citation_uses_page_containing_the_quote(self) -> None:
        chosen = next(chunk for chunk in self.chunks if len(chunk.spans) >= 2)
        later_span = chosen.spans[-1]
        quote = later_span.text[:100]
        sid_map = {"S1": chosen.model_dump(mode="json")}
        result = verify_citations([{"sid": "S1", "quote": quote}], sid_map, {chosen.chunk_id})[0]
        self.assertEqual(result["status"], "exact")
        self.assertEqual(result["page"], later_span.page)
        self.assertEqual(result["bbox"], later_span.bbox)

    def test_citation_bbox_covers_only_the_matching_span(self) -> None:
        chunk = Chunk(
            chunk_id="paper#c0001", doc_id="paper", title="Paper", section="Abstract", pages=[0],
            spans=[
                BlockSpan(page=0, bbox=[10, 10, 200, 30],
                          text="Unrelated opening sentence about widgets and datasets."),
                BlockSpan(page=0, bbox=[10, 40, 200, 60],
                          text="ReAct interleaves reasoning traces with task specific actions."),
            ],
            text="Unrelated opening sentence about widgets and datasets. "
                 "ReAct interleaves reasoning traces with task specific actions.",
        )
        result = verify_citations(
            [{"sid": "S1", "quote": "ReAct interleaves reasoning traces with task specific actions."}],
            {"S1": chunk.model_dump(mode="json")}, {chunk.chunk_id},
        )[0]
        self.assertEqual(result["status"], "exact")
        self.assertEqual(result["bbox"], [10, 40, 200, 60])

    def test_fuzzy_citation_stays_inside_the_matching_paragraph(self) -> None:
        chunk = Chunk(
            chunk_id="paper#c0002", doc_id="paper", title="Paper", section="Method", pages=[0],
            spans=[
                BlockSpan(page=0, bbox=[10, 10, 200, 30],
                          text="Unrelated opening sentence about widgets and datasets."),
                BlockSpan(page=0, bbox=[10, 40, 200, 60],
                          text="ReAct interleaves reasoning traces with task specific actions."),
            ],
            text="Unrelated opening sentence about widgets and datasets. "
                 "ReAct interleaves reasoning traces with task specific actions.",
        )
        result = verify_citations(
            [{"sid": "S1", "quote": "ReAct interleaves reasoning traces with task actions."}],
            {"S1": chunk.model_dump(mode="json")}, {chunk.chunk_id},
        )[0]
        self.assertEqual(result["status"], "fuzzy")
        self.assertEqual(result["bbox"], [10, 40, 200, 60])

    def test_rrf_combines_rankings_without_duplicates(self) -> None:
        self.assertEqual(reciprocal_rank_fusion(["a", "b"], ["b", "c"], k=60)[0], "b")

    def test_hash_index_build_and_search(self) -> None:
        query_vector = embed_texts(["reasoning action HotPotQA"], provider="hash")[0]
        result = self.index.search(query_vector, "reasoning action HotPotQA", k=5, doc_ids=["react-test"])
        self.assertTrue(result)
        self.assertEqual(len(self.index.embeddings), 30)
        self.assertEqual(self.index.retrieval_mode, "hybrid")

    def test_search_without_query_embedding_degrades_to_bm25(self) -> None:
        result = self.index.search(None, "reasoning action HotPotQA", k=5, doc_ids=["react-test"])
        self.assertTrue(result)
        self.assertTrue(all(chunk.doc_id == "react-test" for chunk in result))

    def test_optional_llm_reranker_only_reorders_valid_candidates(self) -> None:
        query_vector = embed_texts(["reasoning action HotPotQA"], provider="hash")[0]
        with patch("config.Settings.llm_rerank_enabled", return_value=True), \
             patch("core.index.rerank_chunk_ids", side_effect=lambda _query, rows:
                   [rows[-1].chunk_id, "not-a-candidate", *[row.chunk_id for row in rows[:-1]]]) as rerank:
            result = self.index.search(query_vector, "reasoning action HotPotQA", k=5, doc_ids=["react-test"])
        self.assertEqual(result[0].chunk_id, rerank.call_args.args[1][-1].chunk_id)
        self.assertEqual(len(result), 5)
        self.assertEqual(len({chunk.chunk_id for chunk in result}), 5)

    def test_word_export_is_a_valid_package(self) -> None:
        docx = markdown_to_docx("# Title\n\nA source-backed paragraph.\n")
        with zipfile.ZipFile(io.BytesIO(docx)) as archive:
            self.assertIsNone(archive.testzip())
            ET.fromstring(archive.read("word/document.xml"))

    def test_run_history_can_be_replayed_from_saved_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "test.sqlite")
            store.start_run("run-1", "conv-1", "qa", "question", ["react"], {"question": "question"})
            store.finish_run("run-1", {"answer": "answer", "citations": []})
            self.assertEqual(store.history("conv-1")[-1]["content"], "answer")
            self.assertEqual(store.get_run("run-1")["inputs"]["question"], "question")
            store.set_cache("cache-1", {"answer": "cached"})
            self.assertEqual(store.get_cache("cache-1"), {"answer": "cached"})

    def test_cache_key_ignores_the_retry_counter(self) -> None:
        base = {"question": "What is ReAct?", "doc_ids": ["b", "a"]}
        self.assertEqual(store_key(base), store_key({**base, "doc_ids": ["a", "b"], "retries": 2}))

    @patch("config.Settings.demo_mode", "live")
    @patch("config.Settings.live_chat_enabled", return_value=False)
    def test_langgraph_qa_compare_interrupt_and_survey(self, _live_chat) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "graph.sqlite")
            graph, connection = build_graph(self.index, store)
            try:
                qa_config = {"configurable": {"thread_id": "qa-test"}}
                graph.invoke({"mode": "qa", "question": "What is ReAct?", "doc_ids": ["react-test"]},
                             config=qa_config)
                qa_state = graph.get_state(qa_config).values
                self.assertIn("offline", qa_state["answer_mode"])
                self.assertTrue(qa_state["citations"])
                # Offline extracts must not be stored as replayable model answers.
                self.assertIsNone(store.get_cache(store_key(qa_state)))

                compare_config = {"configurable": {"thread_id": "compare-test"}}
                graph.invoke({"mode": "compare", "question": "Compare approaches",
                              "doc_ids": ["react-test", "react-twin", "react-test"],
                              "suggested_dims": ["核心方法"]}, config=compare_config)
                interrupted = graph.get_state(compare_config)
                self.assertTrue(any(task.interrupts for task in interrupted.tasks))
                graph.invoke(Command(resume={"dims": ["核心方法"]}), config=compare_config)
                compare_state = graph.get_state(compare_config).values
                self.assertIn("核心方法", compare_state["matrix_md"])
                self.assertEqual(len(compare_state["per_paper"]), 2)

                survey_config = {"configurable": {"thread_id": "survey-test"}}
                graph.invoke({"mode": "survey", "question": "Reasoning and acting",
                              "doc_ids": ["react-test"]}, config=survey_config)
                survey_state = graph.get_state(survey_config).values
                self.assertEqual(len(survey_state["sections"]), 3)
                self.assertIn("参考文献", survey_state["survey_md"])
                for section in survey_state["outline"]:
                    self.assertIn(section["title"], survey_state["survey_md"])
            finally:
                connection.close()


if __name__ == "__main__":
    unittest.main()
