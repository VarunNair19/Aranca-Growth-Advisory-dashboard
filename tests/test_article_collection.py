"""Tests article collection limits, fallback behavior, and URL safety checks.

These checks help identify regressions in feed deduplication, bounded fetching,
snippet fallback, and robots/redirect safeguards.
"""

import unittest
from unittest.mock import patch

from src.collectors import (
    _fetch_public_article_text,
    _parse_iso_date,
    collect_competitor_articles,
    enrich_relevant_articles,
)
from src.schemas import RawArticle


def _article(company: str, url: str) -> RawArticle:
    return RawArticle(
        company=company,
        region="US",
        title=f"{company} announces a material strategy update",
        snippet="The company announced a material strategy update.",
        source_url=url,
        published_date="2026-12-01",
        source_type="rss",
    )


class ArticleCollectionTests(unittest.TestCase):
    def test_missing_or_future_feed_dates_are_not_replaced_with_fetch_date(self):
        self.assertEqual(_parse_iso_date(None), "")
        self.assertEqual(_parse_iso_date("not a date"), "")
        self.assertEqual(_parse_iso_date("2999-01-01"), "")
        self.assertEqual(_parse_iso_date("2026-12-01"), "2026-12-01")

    def test_fetch_caps_preserve_candidates_with_fallback_status(self):
        candidates = [
            (_article("Firm A", "https://a.example/one"), 4, True),
            (_article("Firm A", "https://a.example/two"), 3, True),
            (_article("Firm A", "https://a.example/three"), 3, True),
            (_article("Firm B", "https://b.example/one"), 3, True),
        ]

        with patch(
            "src.collectors._fetch_public_article_text",
            return_value=("Extracted full article text.", "https://publisher.example/story", "FULL_TEXT"),
        ) as fetch:
            enriched, stats = enrich_relevant_articles(
                candidates,
                max_fetches=3,
                per_competitor_cap=2,
            )

        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(len(enriched), 4)
        self.assertEqual(enriched[0][0].extraction_status, "FULL_TEXT")
        self.assertEqual(enriched[0][0].publisher_url, "https://publisher.example/story")
        self.assertEqual(enriched[2][0].extraction_status, "CAP_REACHED")
        self.assertEqual(enriched[3][0].extraction_status, "FULL_TEXT")
        self.assertEqual(stats["fetch_attempted"], 3)
        self.assertEqual(stats["fetch_succeeded"], 3)
        self.assertEqual(stats["cap_fallback"], 1)

    def test_failed_fetch_keeps_snippet(self):
        candidate = (_article("Firm A", "https://a.example/one"), 3, True)

        with patch(
            "src.collectors._fetch_public_article_text",
            return_value=("", "", "ROBOTS_DENIED"),
        ):
            enriched, _ = enrich_relevant_articles([candidate], max_fetches=1, per_competitor_cap=2)

        self.assertEqual(enriched[0][0].snippet, candidate[0].snippet)
        self.assertEqual(enriched[0][0].extraction_status, "ROBOTS_DENIED")
        self.assertIsNone(enriched[0][0].full_text)

    def test_feed_collection_is_ordered_and_deduplicates_canonical_urls(self):
        competitors = [
            {"name": "Firm A", "region": "US"},
            {"name": "Firm B", "region": "US"},
        ]
        rss_a = _article("Firm A", "https://publisher.example/story?utm_source=google")
        ddgs_a = _article("Firm A", "https://publisher.example/story")
        rss_b = _article("Firm B", "https://other.example/story")

        def fake_rss(competitor, **kwargs):
            return [rss_a] if competitor["name"] == "Firm A" else [rss_b]

        def fake_ddgs(competitor, **kwargs):
            return [ddgs_a] if competitor["name"] == "Firm A" else []

        with (
            patch("src.collectors.fetch_google_news_rss", side_effect=fake_rss),
            patch("src.collectors.fetch_ddgs_news", side_effect=fake_ddgs),
        ):
            collected = collect_competitor_articles(competitors, max_articles=10)

        self.assertEqual([article.source_url for article in collected], [rss_a.source_url, rss_b.source_url])

    def test_page_fetch_honors_robots_and_validates_redirect_targets(self):
        with (
            patch("src.collectors.is_safe_public_url", return_value=True),
            patch("src.collectors.resolve_safe_public_url", return_value="https://publisher.example/story"),
            patch("src.collectors.is_allowed_by_robots", return_value=True),
            patch(
                "src.collectors.fetch_safe_public_url",
                return_value=("<html><body>Full article text</body></html>", "https://publisher.example/story"),
            ) as fetch,
            patch("src.collectors.extract", return_value="Full article text"),
            patch("src.collectors.settings.scrape_delay_sec", 0),
        ):
            text, final_url, status = _fetch_public_article_text(
                "https://news.google.com/wrapper",
                max_chars=500,
            )

        self.assertEqual((text, final_url, status), (
            "Full article text",
            "https://publisher.example/story",
            "FULL_TEXT",
        ))
        self.assertTrue(callable(fetch.call_args.kwargs["validate_url"]))

        with (
            patch("src.collectors.is_safe_public_url", return_value=True),
            patch("src.collectors.resolve_safe_public_url", return_value="https://publisher.example/story"),
            patch("src.collectors.is_allowed_by_robots", return_value=False),
            patch("src.collectors.fetch_safe_public_url") as blocked_fetch,
        ):
            _, _, blocked_status = _fetch_public_article_text(
                "https://news.google.com/wrapper",
                max_chars=500,
            )

        self.assertEqual(blocked_status, "ROBOTS_DENIED")
        blocked_fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
