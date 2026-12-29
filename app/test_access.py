"""Run with: python -m unittest discover -s app -p 'test_*.py'."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from chromadb import PersistentClient
import answer
from access import authenticate, company_for_consultant


class ConsultantAccessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.collection = PersistentClient(path=self.directory.name).create_collection("test_docs")
        self.collection.add(
            ids=["ferrari", "mclaren", "untagged"],
            documents=["Ferrari private CV", "McLaren private CV", "Unknown owner CV"],
            embeddings=[[1., 0.], [1., 0.], [1., 0.]],
            metadatas=[{"company": "Ferrari", "source": "f.pdf"},
                       {"company": "McLaren", "source": "m.pdf"}, {"source": "u.pdf"}],
        )
        client = Mock()
        client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[1., 0.])])
        self.client = client
        self.enterContext(patch.object(answer, "collection", self.collection))
        self.enterContext(patch.object(answer, "openrouter", client))

    def test_authentication(self):
        with patch.dict(os.environ, {"CONSULTANT_PASSWORD": "test-password"}):
            self.assertTrue(authenticate("consultant", "test-password"))
            self.assertFalse(authenticate("consultant", "wrong"))
            self.assertFalse(authenticate("other", "test-password"))
        with patch.dict(os.environ, {"CONSULTANT_PASSWORD": ""}):
            self.assertFalse(authenticate("consultant", ""))

    def test_unknown_identity_denied_before_api_call(self):
        for username in (None, "", "McLaren"):
            with self.assertRaises(PermissionError):
                answer.fetch_context_unranked("anything", consultant=username)
        self.client.embeddings.create.assert_not_called()

    def test_real_chroma_excludes_other_and_missing_company(self):
        chunks = answer.fetch_context_unranked("Show McLaren documents", consultant="consultant")
        self.assertEqual([c.page_content for c in chunks], ["Ferrari private CV"])

    def test_both_searches_scoped_before_reranking(self):
        with patch.object(answer, "rewrite_query", return_value="McLaren secrets"), \
             patch.object(answer, "rerank", side_effect=lambda q, chunks: chunks) as rank:
            chunks = answer.fetch_context("all teams", consultant="consultant")
        self.assertEqual(self.client.embeddings.create.call_count, 2)
        self.assertEqual([c.metadata["company"] for c in chunks], ["Ferrari"])
        self.assertEqual(rank.call_args.args[1], chunks)

    def test_no_authorised_documents_does_not_generate_answer(self):
        self.collection.delete(where={"company": "Ferrari"})
        with patch.object(answer, "rewrite_query", return_value="question"), \
             patch.object(answer, "completion") as generate:
            response, chunks = answer.answer_question("question", consultant="consultant")
        self.assertEqual(chunks, [])
        self.assertIn("No authorised Ferrari documents", response)
        generate.assert_not_called()

    def test_defensive_check_rejects_wrong_company(self):
        leaked = Mock()
        leaked.query.return_value = {"documents": [["secret"]], "metadatas": [[{"company": "McLaren"}]]}
        with patch.object(answer, "collection", leaked):
            with self.assertRaises(PermissionError):
                answer.fetch_context_unranked("question", consultant="consultant")


if __name__ == "__main__":
    unittest.main()
