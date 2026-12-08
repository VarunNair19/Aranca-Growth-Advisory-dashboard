"""Tests Q&A retrieval and citation numbering when article passages are available.

These checks help identify missing article evidence or mismatches between the
source numbers in the generated answer context and the evidence shown to users.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.graph import run_hybrid_qa


class _FakeDatabase:
    def __init__(self):
        self.event = {
            "event_id": 1,
            "company": "Example Advisory",
            "region": "US",
            "published_date": "2026-11-25",
            "tracking_pillar": "Business Updates",
            "aranca_segment": "Strategy",
            "title": "Strategy practice launch",
            "executive_summary": "The firm launched a strategy practice.",
            "strategic_implication": "This may increase competition.",
            "source_url": "https://publisher.example/story",
        }

    def query_events(self, **kwargs):
        return [self.event]

    def get_active_competitors(self):
        return [{"name": "Example Advisory"}]

    def get_pending_duplicate_event_ids(self):
        return set()

    def fts_search_ids(self, query, limit):
        return [1]

    def get_embeddings_by_ids(self, event_ids):
        return {1: np.asarray([0.1, 0.2], dtype=np.float32)}

    def get_article_chunk_candidates(self, event_ids, limit):
        return [{
            "chunk_id": 10,
            "event_id": 1,
            "embedding_json": json.dumps([0.1, 0.2]),
            "publisher_url": "https://publisher.example/story",
            "canonical_url": "https://publisher.example/story",
            "original_url": "https://news.google.com/wrapper",
            "source_title": "Strategy practice launch",
            "published_date": "2026-11-25",
            "company": "Example Advisory",
            "region": "US",
            "chunk_text": "The firm launched a new strategy practice.",
            "extraction_status": "FULL_TEXT",
        }]

    def article_chunk_fts_search_ids(self, query, event_ids, limit):
        return [10]


class _FakeLLM:
    def generate_structured(self, **kwargs):
        return SimpleNamespace(
            regions=None,
            company=None,
            pillar=None,
            days_back=90,
            semantic_query="strategy practice",
        )

    def generate_text(self, **kwargs):
        self.prompt = kwargs["prompt"]
        return "The launch may create a competitive opportunity."


class ArticleQATests(unittest.TestCase):
    def test_article_evidence_and_event_sources_have_consistent_indices(self):
        llm = _FakeLLM()
        with patch("src.graph.embed_single", return_value=[0.1, 0.2]):
            answer, cited_events, evidence = run_hybrid_qa(
                question="What does this strategy launch mean?",
                db=_FakeDatabase(),
                llm=llm,
            )

        self.assertIn("competitive opportunity", answer)
        self.assertEqual(evidence[0]["source_index"], 1)
        self.assertEqual(evidence[0]["event_ids"], [1])
        self.assertEqual(cited_events[0]["source_index"], 2)
        self.assertEqual(cited_events[0]["evidence_status"], "ARTICLE_AND_SUMMARY")
        self.assertIn("[Source 1] Article evidence", llm.prompt)
        self.assertIn("[Source 2] Event summary", llm.prompt)

    def test_each_article_passage_and_event_summary_gets_a_distinct_source_number(self):
        db = _FakeDatabase()
        second_chunk = {
            **db.get_article_chunk_candidates([], limit=1)[0],
            "chunk_id": 11,
            "chunk_text": "The strategy practice targets a new market.",
        }
        db.get_article_chunk_candidates = lambda event_ids, limit: [
            {**second_chunk, "chunk_id": 10},
            second_chunk,
        ]
        db.article_chunk_fts_search_ids = lambda query, event_ids, limit: [10, 11]
        llm = _FakeLLM()

        with patch("src.graph.embed_single", return_value=[0.1, 0.2]):
            _, cited_events, evidence = run_hybrid_qa(
                question="What does this strategy launch mean?",
                db=db,
                llm=llm,
            )

        self.assertEqual([item["source_index"] for item in evidence], [1, 2])
        self.assertEqual([event["source_index"] for event in cited_events], [3])
        self.assertIn("[Source 1] Article evidence", llm.prompt)
        self.assertIn("[Source 2] Article evidence", llm.prompt)
        self.assertIn("[Source 3] Event summary", llm.prompt)

    def test_pending_duplicate_events_are_not_used_as_qa_evidence(self):
        db = _FakeDatabase()
        db.get_pending_duplicate_event_ids = lambda: {1}
        with patch("src.graph.embed_single") as embed:
            answer, cited_events, evidence = run_hybrid_qa(
                question="What does this strategy launch mean?",
                db=db,
                llm=_FakeLLM(),
            )

        self.assertIn("Review pending signals and possible duplicates", answer)
        self.assertEqual(cited_events, [])
        self.assertEqual(evidence, [])
        embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
