"""Tests scan behavior when filtering or article analysis fails.

These checks help identify lost retry opportunities, incorrectly marked URLs, or
changes to the review/approval behavior for successfully analyzed articles.
"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.graph import _node_extract_and_store, _node_gate_and_dedupe
from src.schemas import RawArticle


class _FakeDatabase:
    def __init__(self):
        self.seen: set[str] = set()
        self.events = []
        self.article_sources = []
        self.known_contents = []
        self.duplicate_reviews = []

    def update_run_stage(self, run_id: int, stage: str) -> None:
        pass

    def is_url_seen(self, url: str) -> bool:
        return url in self.seen

    def mark_url_seen(self, url: str) -> None:
        self.seen.add(url)

    def get_recent_candidate_embeddings(self, days_back: int):
        return []

    def get_aranca_context_summary(self, max_chars: int) -> str:
        return ""

    def get_recent_article_contents(self, limit: int):
        return self.known_contents

    def save_article_source(self, **source):
        self.article_sources.append(source)

    def create_article_duplicate_review(self, **review):
        self.duplicate_reviews.append(review)
        return len(self.duplicate_reviews)

    def get_event_id_by_canonical_url(self, canonical_url: str):
        return None

    def append_additional_source(self, event_id: int, source_url: str) -> None:
        pass

    def insert_event(self, event, canonical_url: str, embedding):
        self.events.append(event)
        self.mark_url_seen(canonical_url)
        return len(self.events)


class _FakeLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if (
            kwargs["response_schema"].__name__ == "BatchAnalysisOutput"
            and response is not None
            and not hasattr(response, "analyses")
        ):
            response = SimpleNamespace(
                analyses=[SimpleNamespace(index=0, **vars(response))]
            )
        return response


def _article() -> RawArticle:
    return RawArticle(
        company="Example Advisory",
        region="US",
        title="Example Advisory launches a new strategy practice",
        snippet="The firm announced a new strategy practice.",
        source_url="https://example.com/news?utm_source=feed",
        published_date="2026-11-25",
        source_type="rss",
    )


def _state(article: RawArticle) -> dict:
    return {"run_id": 1, "raw_articles": [article], "gated_articles": []}


class GraphFailureHandlingTests(unittest.TestCase):
    def test_gate_failure_does_not_mark_url_seen(self):
        article = _article()
        db = _FakeDatabase()
        llm = _FakeLLM([None])

        with patch("src.graph.embed_texts", return_value=[[]]):
            result = _node_gate_and_dedupe(_state(article), db, llm)

        self.assertNotIn("https://example.com/news", db.seen)
        self.assertEqual(result["gated_articles"], [(article, 3, False)])

    def test_explicit_irrelevant_decision_marks_url_seen(self):
        article = _article()
        db = _FakeDatabase()
        decision = SimpleNamespace(
            index=0,
            is_relevant=False,
            materiality_score=1,
            reason="No material business update",
        )
        llm = _FakeLLM([SimpleNamespace(decisions=[decision])])

        result = _node_gate_and_dedupe(_state(article), db, llm)

        self.assertIn("https://example.com/news", db.seen)
        self.assertEqual(result["gated_articles"], [])

    def test_extraction_failure_leaves_url_eligible_for_retry(self):
        article = _article()
        db = _FakeDatabase()
        state = {
            "run_id": 1,
            "gated_articles": [(article, 3, False)],
        }

        result = _node_extract_and_store(state, db, _FakeLLM([None]))

        self.assertNotIn("https://example.com/news", db.seen)
        self.assertEqual(result["inserted_count"], 0)
        self.assertEqual(db.events, [])
        self.assertEqual(len(db.article_sources), 1)
        self.assertIsNone(db.article_sources[0]["event_id"])

    def test_gate_failure_with_successful_extraction_requires_review(self):
        article = _article()
        db = _FakeDatabase()
        state = {
            "run_id": 1,
            "gated_articles": [(article, 3, False)],
        }
        analysis = SimpleNamespace(
            aranca_segment="Business Transformation & PMO Advisory",
            tracking_pillar="Business Updates",
            executive_summary="Example Advisory launched a strategy practice.",
            strategic_implication="This may increase competition for strategy work.",
            confidence=0.99,
        )

        with patch("src.graph.embed_single", return_value=[]):
            result = _node_extract_and_store(state, db, _FakeLLM([analysis]))

        self.assertEqual(result["inserted_count"], 1)
        self.assertEqual(db.events[0].review_status, "PENDING_REVIEW")
        self.assertIn("https://example.com/news", db.seen)

    def test_successful_gate_and_extraction_preserve_auto_approval(self):
        article = _article()
        db = _FakeDatabase()
        state = {
            "run_id": 1,
            "gated_articles": [(article, 4, True)],
        }
        analysis = SimpleNamespace(
            aranca_segment="Business Transformation & PMO Advisory",
            tracking_pillar="Business Updates",
            executive_summary="Example Advisory launched a strategy practice.",
            strategic_implication="This may increase competition for strategy work.",
            confidence=0.99,
        )

        with patch("src.graph.embed_single", return_value=[]):
            result = _node_extract_and_store(state, db, _FakeLLM([analysis]))

        self.assertEqual(result["inserted_count"], 1)
        self.assertEqual(db.events[0].review_status, "APPROVED")
        self.assertIn("https://example.com/news", db.seen)

    def test_analysis_is_batched_after_candidates_are_ready(self):
        first = _article()
        second = first.model_copy(update={
            "title": "Example Advisory expands its market research team",
            "snippet": "The firm expanded its market research team.",
            "source_url": "https://example.com/research",
        })
        analysis = {
            "aranca_segment": "Business Transformation & PMO Advisory",
            "tracking_pillar": "Business Updates",
            "executive_summary": "Example Advisory expanded its team.",
            "strategic_implication": "This may increase competition.",
            "confidence": 0.99,
        }
        llm = _FakeLLM([
            SimpleNamespace(analyses=[
                SimpleNamespace(index=0, **analysis),
                SimpleNamespace(index=1, **analysis),
            ])
        ])
        db = _FakeDatabase()

        with patch("src.graph.embed_single", return_value=[]):
            _node_extract_and_store(
                {"run_id": 1, "gated_articles": [(first, 4, True), (second, 4, True)]},
                db,
                llm,
            )

        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0]["response_schema"].__name__, "BatchAnalysisOutput")
        self.assertIn("[Article index=0]", llm.calls[0]["prompt"])
        self.assertIn("[Article index=1]", llm.calls[0]["prompt"])
        self.assertEqual(len(db.events), 2)

    def test_exact_duplicate_in_batch_is_analyzed_once_and_linked_to_same_event(self):
        body = "The firm announced a material strategy update. " * 35
        first = _article().model_copy(update={
            "full_text": body,
            "extraction_status": "FULL_TEXT",
        })
        second = first.model_copy(update={
            "source_url": "https://example.com/copy",
            "original_url": "https://example.com/copy",
        })
        analysis = {
            "aranca_segment": "Business Transformation & PMO Advisory",
            "tracking_pillar": "Business Updates",
            "executive_summary": "Example Advisory launched a strategy practice.",
            "strategic_implication": "This may increase competition.",
            "confidence": 0.99,
        }
        llm = _FakeLLM([
            SimpleNamespace(analyses=[SimpleNamespace(index=0, **analysis)])
        ])
        db = _FakeDatabase()

        with (
            patch("src.graph.embed_single", return_value=[]),
            patch("src.graph.chunk_article_text", return_value=["article chunk"]),
            patch("src.graph.embed_texts", return_value=[[0.1, 0.2]]),
        ):
            _node_extract_and_store(
                {"run_id": 1, "gated_articles": [(first, 4, True), (second, 4, True)]},
                db,
                llm,
            )

        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(len(db.events), 1)
        self.assertEqual(len(db.article_sources), 2)
        self.assertEqual(
            {source["event_id"] for source in db.article_sources},
            {1},
        )

    def test_high_confidence_article_copy_merges_without_creating_an_event(self):
        article = _article().model_copy(update={
            "full_text": "A full article about a significant strategy update. " * 35,
            "extraction_status": "FULL_TEXT",
        })
        db = _FakeDatabase()
        db.known_contents = [{
            "content_hash": "existing-hash",
            "normalized_text": "A full article about a significant strategy update. " * 35,
            "event_id": 42,
        }]

        with patch("src.graph.article_text_similarity", return_value=0.98):
            _node_extract_and_store(
                {"run_id": 1, "gated_articles": [(article, 4, True)]},
                db,
                _FakeLLM([]),
            )

        self.assertEqual(db.events, [])
        self.assertEqual(db.article_sources[0]["event_id"], 42)
        self.assertEqual(db.article_sources[0]["content_hash"], "existing-hash")
        self.assertEqual(db.duplicate_reviews, [])

    def test_borderline_article_copy_is_held_for_duplicate_review(self):
        article = _article().model_copy(update={
            "full_text": "A full article about a significant strategy update. " * 35,
            "extraction_status": "FULL_TEXT",
        })
        db = _FakeDatabase()
        db.known_contents = [{
            "content_hash": "existing-hash",
            "normalized_text": "A related full article with overlapping strategic details. " * 35,
            "event_id": 42,
        }]
        analysis = SimpleNamespace(
            aranca_segment="Business Transformation & PMO Advisory",
            tracking_pillar="Business Updates",
            executive_summary="Example Advisory launched a strategy practice.",
            strategic_implication="This may increase competition for strategy work.",
            confidence=0.99,
        )

        with (
            patch("src.graph.article_text_similarity", return_value=0.82),
            patch("src.graph.chunk_article_text", return_value=["candidate article chunk"]),
            patch("src.graph.embed_texts", return_value=[[0.1, 0.2]]),
            patch("src.graph.embed_single", return_value=[]),
        ):
            _node_extract_and_store(
                {"run_id": 1, "gated_articles": [(article, 4, True)]},
                db,
                _FakeLLM([analysis]),
            )

        self.assertEqual(len(db.events), 1)
        self.assertEqual(db.events[0].review_status, "PENDING_REVIEW")
        self.assertEqual(len(db.duplicate_reviews), 1)
        self.assertEqual(db.duplicate_reviews[0]["existing_event_id"], 42)
        self.assertEqual(db.duplicate_reviews[0]["similarity"], 0.82)
        self.assertEqual(db.duplicate_reviews[0]["proposed_review_status"], "APPROVED")


if __name__ == "__main__":
    unittest.main()
