import tempfile
import unittest
from pathlib import Path

from core.storage import Store


class ConversationTests(unittest.TestCase):
    def test_conversations_group_requests_and_collect_paper_tags(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "history.sqlite")
            store.start_run("a1", "a", "qa", "First question", ["react"], {})
            store.finish_run("a1", {"answer": "First answer"})
            store.start_run("a2", "a", "qa", "Follow-up question", ["react", "other"], {})
            store.start_run("b1", "b", "survey", "Another topic", ["third"], {})
            conversations = store.list_conversations()
            self.assertEqual([item["conversation_id"] for item in conversations], ["b", "a"])
            self.assertEqual(conversations[1]["title"], "First question")
            self.assertEqual(conversations[1]["doc_ids"], ["react", "other"])
            self.assertEqual(conversations[1]["run_count"], 2)
            self.assertEqual(conversations[0]["mode"], "survey")
            self.assertEqual(conversations[1]["mode"], "qa")
            reopened = Store(store.path)
            self.assertEqual(reopened.list_conversations(), conversations)
            self.assertEqual(reopened.history("a")[-1]["content"], "First answer")
            self.assertEqual(reopened.history("b"), [])
