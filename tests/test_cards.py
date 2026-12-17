from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.services import make_card
from core.card_evidence import card_evidence, select_card_chunks
from schemas import BlockSpan, CardModel, Chunk


class CardTests(unittest.TestCase):
    def test_evidence_is_readable_diverse_deduplicated_and_keeps_its_page(self) -> None:
        chunks = [Chunk(chunk_id=f"paper#c{i}", doc_id="paper", title="Paper",
                        section="Introduction", pages=[0], text=f"Introduction passage {i}: research motivation.")
                  for i in range(15)]
        good = BlockSpan(page=5, bbox=[1, 2, 3, 4], text="A limitation is failure to retrieve relevant evidence.")
        bad = BlockSpan(page=0, bbox=[1, 2, 3, 4], text="7KRXJKW\x03\x14 " * 15)
        chunks.append(Chunk(chunk_id="paper#mixed", doc_id="paper", title="Paper",
                            section="Discussion", pages=[0, 5], spans=[bad, good],
                            text=bad.text + good.text))
        chunks.append(chunks[-1].model_copy(update={"chunk_id": "paper#overlap"}))
        selected = select_card_chunks(chunks)
        evidence = card_evidence(selected)
        texts = [item["text"] for item in evidence]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertNotIn("\x03", "".join(texts))
        limitation = next(item for item in evidence if "limitation" in item["text"])
        self.assertEqual(limitation["page"], 5)
        self.assertEqual(limitation["doc_id"], "paper")
        self.assertEqual(limitation["title"], "Paper")
        self.assertLessEqual(len(evidence), 10)

    def test_all_list_fields_accept_string_array_null_and_missing(self) -> None:
        fields = ("method", "datasets", "metrics", "main_findings", "limitations")
        for field in fields:
            for value, expected in (
                ("ReAct combines reasoning and acting.", ["ReAct combines reasoning and acting."]),
                (["one", "two"], ["one", "two"]), (None, []), ("  ", []),
            ):
                with self.subTest(field=field, value=value):
                    self.assertEqual(getattr(CardModel.model_validate({field: value}), field), expected)
            self.assertEqual(getattr(CardModel(), field), [])

    def test_generated_card_is_validated_and_keeps_evidence(self) -> None:
        chunk = Chunk(chunk_id="react#c0001", doc_id="react", title="ReAct",
                      section="Abstract", pages=[0], text="ReAct combines reasoning and acting.")
        index = SimpleNamespace(chunks=[chunk])
        with patch("core.services.Settings.live_chat_enabled", return_value=True), \
             patch("core.services.chat_json", return_value={"method": chunk.text, "limitations": None}):
            card = make_card(index, "react", "ReAct")
        self.assertEqual(card["method"], [chunk.text])
        self.assertEqual(card["limitations"], [])
        self.assertEqual(card["generation_mode"], "deepseek")
        self.assertEqual(card["evidence"][0]["chunk_id"], chunk.chunk_id)

        with patch("core.services.Settings.live_chat_enabled", return_value=True), \
             patch("core.services.chat_json", return_value={"method": {"invalid": "shape"}}):
            fallback = make_card(index, "react", "ReAct")
        self.assertEqual(fallback["generation_mode"], "offline-extractive")
        CardModel.model_validate(fallback)


if __name__ == "__main__":
    unittest.main()
