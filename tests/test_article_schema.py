"""Tests SQLite storage and cleanup for article text, source aliases, and chunks.

These checks help identify schema migration, search-index, deduplication-storage,
or event-retention regressions without modifying the live project database.
"""

import gc
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from src.database import IntelDatabase
from src.schemas import IntelEvent


@contextmanager
def _connection(db: IntelDatabase, read_only: bool = False):
    conn = db._connect(read_only=read_only)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _event() -> IntelEvent:
    return IntelEvent(
        company="Example Advisory",
        region="US",
        title="Example Advisory launches a new strategy practice",
        tracking_pillar="Business Updates",
        aranca_segment="Market Intelligence & Competitive Benchmarking",
        published_date="2026-11-25",
        source_url="https://publisher.example/news",
        executive_summary="The firm launched a strategy practice.",
        strategic_implication="This may increase competition for strategy work.",
        materiality_score=3,
    )


class ArticleSchemaTests(unittest.TestCase):
    def test_article_tables_and_chunk_fts_are_created(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            with _connection(db, read_only=True) as conn:
                tables = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                    )
                }

            self.assertTrue(
                {
                    "article_contents",
                    "article_sources",
                    "event_sources",
                    "article_chunks",
                    "article_chunks_fts",
                    "article_duplicate_reviews",
                }.issubset(tables)
            )
            del db
            gc.collect()

    def test_article_aliases_share_content_and_chunks_cascade(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            event_id = db.insert_event(
                _event(),
                canonical_url="https://publisher.example/news",
                embedding=[],
            )
            self.assertIsNotNone(event_id)
            now = "2026-12-07T00:00:00+00:00"

            with _connection(db) as conn:
                article_id = conn.execute(
                    """
                    INSERT INTO article_contents (
                        content_hash, normalized_text, text_length, created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    ("same-content-hash", "The firm signed a major client contract.", 42, now),
                ).lastrowid
                source_ids = []
                for idx, url in enumerate(
                    (
                        "https://publisher-one.example/story",
                        "https://publisher-two.example/story",
                    )
                ):
                    source_id = conn.execute(
                        """
                        INSERT INTO article_sources (
                            article_id, canonical_url, original_url, publisher_url, title,
                            published_date, source_type, extraction_status, fetched_at, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            article_id,
                            url,
                            url,
                            url,
                            f"Example contract announcement {idx}",
                            "2026-11-25",
                            "rss",
                            "FULL_TEXT",
                            now,
                            now,
                        ),
                    ).lastrowid
                    source_ids.append(source_id)
                    conn.execute(
                        "INSERT INTO event_sources (event_id, source_id) VALUES (?, ?)",
                        (event_id, source_id),
                    )

                conn.execute(
                    """
                    INSERT INTO article_chunks (
                        article_id, chunk_index, title, chunk_text, embedding_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        article_id,
                        0,
                        "Example contract announcement",
                        "The firm signed a major client contract.",
                        "[]",
                        now,
                    ),
                )

                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM article_sources WHERE article_id = ?",
                        (article_id,),
                    ).fetchone()[0],
                    2,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM article_chunks_fts WHERE article_chunks_fts MATCH ?",
                        ("contract",),
                    ).fetchone()[0],
                    1,
                )

                conn.execute("DELETE FROM article_contents WHERE article_id = ?", (article_id,))
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM article_chunks WHERE article_id = ?",
                        (article_id,),
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM article_chunks_fts WHERE article_chunks_fts MATCH ?",
                        ("contract",),
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM event_sources WHERE source_id IN (?, ?)",
                        source_ids,
                    ).fetchone()[0],
                    2,
                )
            del db
            gc.collect()

    def test_reinitializing_legacy_database_preserves_events(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "intel.db"
            db = IntelDatabase(db_path=db_path)
            event_id = db.insert_event(
                _event(),
                canonical_url="https://publisher.example/news",
                embedding=[0.1, 0.2],
            )
            self.assertIsNotNone(event_id)

            with _connection(db) as conn:
                conn.executescript(
                    """
                    DROP TRIGGER article_chunks_ai;
                    DROP TRIGGER article_chunks_ad;
                    DROP TRIGGER article_chunks_au;
                    DROP TABLE article_chunks_fts;
                    DROP TABLE event_sources;
                    DROP TABLE article_sources;
                    DROP TABLE article_chunks;
                    DROP TABLE article_contents;
                    """
                )
            del db
            gc.collect()

            migrated = IntelDatabase(db_path=db_path)
            with _connection(migrated, read_only=True) as conn:
                event = conn.execute(
                    """
                    SELECT company, title, embedding_json, review_status
                    FROM intel_events WHERE event_id = ?
                    """,
                    (event_id,),
                ).fetchone()
                existing_fts_hits = conn.execute(
                    "SELECT COUNT(*) FROM intel_fts WHERE intel_fts MATCH ?",
                    ("strategy",),
                ).fetchone()[0]
                article_tables = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE name LIKE 'article_%' OR name = 'event_sources'"
                    )
                }

            self.assertEqual(event["company"], "Example Advisory")
            self.assertEqual(event["title"], _event().title)
            self.assertEqual(event["embedding_json"], "[0.1, 0.2]")
            self.assertEqual(event["review_status"], "APPROVED")
            self.assertEqual(existing_fts_hits, 1)
            self.assertIn("article_chunks_fts", article_tables)
            del migrated
            gc.collect()

    def test_persisted_article_chunks_are_searchable_and_follow_event_retention(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            event_id = db.insert_event(
                _event(),
                canonical_url="https://publisher.example/news",
                embedding=[],
            )
            self.assertIsNotNone(event_id)
            source_id, article_id = db.save_article_source(
                event_id=event_id,
                canonical_url="https://publisher.example/news",
                original_url="https://news.google.com/rss/articles/example",
                publisher_url="https://publisher.example/news",
                title="Example strategy announcement",
                published_date="2026-11-25",
                source_type="rss",
                extraction_status="FULL_TEXT",
                content_hash="example-hash",
                normalized_text="The firm announced a new strategy practice.",
                chunks=[("The firm announced a new strategy practice.", [0.1, 0.2])],
            )

            self.assertGreater(source_id, 0)
            self.assertGreater(article_id, 0)
            self.assertEqual(
                db.article_chunk_fts_search_ids("strategy practice", [event_id]),
                [1],
            )
            chunks = db.get_article_chunk_candidates([event_id])
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["publisher_url"], "https://publisher.example/news")

            with _connection(db) as conn:
                conn.execute("DELETE FROM intel_events WHERE event_id = ?", (event_id,))
                remaining = {
                    table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("event_sources", "article_sources", "article_contents", "article_chunks")
                }

            self.assertEqual(remaining, {
                "event_sources": 0,
                "article_sources": 0,
                "article_contents": 0,
                "article_chunks": 0,
            })
            del db
            gc.collect()

    def test_syndicated_url_alias_reuses_one_content_and_chunk_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            event_id = db.insert_event(
                _event(),
                canonical_url="https://publisher.example/news",
                embedding=[],
            )
            for url in (
                "https://publisher-one.example/story",
                "https://publisher-two.example/story",
            ):
                db.save_article_source(
                    event_id=event_id,
                    canonical_url=url,
                    original_url=url,
                    publisher_url=url,
                    title="Example strategy announcement",
                    published_date="2026-11-25",
                    source_type="rss",
                    extraction_status="FULL_TEXT",
                    content_hash="shared-content-hash",
                    normalized_text="The firm announced a new strategy practice.",
                    chunks=[("The firm announced a new strategy practice.", [0.1, 0.2])],
                )

            with _connection(db, read_only=True) as conn:
                counts = {
                    table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("article_contents", "article_sources", "article_chunks")
                }

            self.assertEqual(counts, {
                "article_contents": 1,
                "article_sources": 2,
                "article_chunks": 1,
            })
            del db
            gc.collect()

    def test_replacing_chunks_rebuilds_fts_without_old_chunks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            event_id = db.insert_event(
                _event(),
                canonical_url="https://publisher.example/news",
                embedding=[],
            )
            db.save_article_source(
                event_id=event_id,
                canonical_url="https://publisher.example/news",
                original_url="https://publisher.example/news",
                publisher_url="https://publisher.example/news",
                title="Example strategy announcement",
                published_date="2026-11-25",
                source_type="rss",
                extraction_status="FULL_TEXT",
                content_hash="rechunk-content",
                normalized_text="Full article text remains stored.",
                chunks=[("old chunk wording", [])],
            )
            article = db.get_article_contents_for_reindex()[0]
            inserted = db.replace_article_chunks({
                article["article_id"]: [("new sentence-aware chunk", [0.1, 0.2])]
            })

            with _connection(db, read_only=True) as conn:
                row = conn.execute(
                    "SELECT chunk_text FROM article_chunks WHERE article_id = ?",
                    (article["article_id"],),
                ).fetchone()
                old_matches = conn.execute(
                    "SELECT COUNT(*) FROM article_chunks_fts WHERE article_chunks_fts MATCH ?",
                    ('"old chunk wording"',),
                ).fetchone()[0]
                new_matches = conn.execute(
                    "SELECT COUNT(*) FROM article_chunks_fts WHERE article_chunks_fts MATCH ?",
                    ('"sentence-aware"',),
                ).fetchone()[0]

            self.assertEqual(inserted, 1)
            self.assertEqual(row["chunk_text"], "new sentence-aware chunk")
            self.assertEqual(old_matches, 0)
            self.assertEqual(new_matches, 1)
            del db
            gc.collect()

    def test_duplicate_review_can_merge_sources_or_keep_articles_distinct(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            existing_event = db.insert_event(
                _event(),
                canonical_url="https://publisher-one.example/story",
                embedding=[],
            )
            candidate_event = db.insert_event(
                _event().model_copy(update={
                    "title": "Strategy practice expansion",
                    "source_url": "https://publisher-two.example/story",
                }),
                canonical_url="https://publisher-two.example/story",
                embedding=[],
            )
            for event_id, url, content_hash in (
                (existing_event, "https://publisher-one.example/story", "old-copy"),
                (candidate_event, "https://publisher-two.example/story", "new-copy"),
            ):
                db.save_article_source(
                    event_id=event_id,
                    canonical_url=url,
                    original_url=url,
                    publisher_url=url,
                    title="Strategy practice announcement",
                    published_date="2026-11-25",
                    source_type="rss",
                    extraction_status="FULL_TEXT",
                    content_hash=content_hash,
                    normalized_text=f"Article text for {content_hash}",
                    chunks=[(f"Chunk for {content_hash}", [0.1])],
                )
            review_id = db.create_article_duplicate_review(
                candidate_event_id=candidate_event,
                existing_event_id=existing_event,
                candidate_content_hash="new-copy",
                existing_content_hash="old-copy",
                similarity=0.82,
                proposed_review_status="APPROVED",
            )

            self.assertEqual(db.get_pending_article_duplicate_review_count(), 1)
            self.assertEqual(len(db.get_pending_article_duplicate_reviews()), 1)
            db.resolve_article_duplicate_review(review_id, "SAME_ARTICLE")

            with _connection(db, read_only=True) as conn:
                event_count = conn.execute("SELECT COUNT(*) FROM intel_events").fetchone()[0]
                content_count = conn.execute("SELECT COUNT(*) FROM article_contents").fetchone()[0]
                chunk_count = conn.execute("SELECT COUNT(*) FROM article_chunks").fetchone()[0]
                source_count = conn.execute("SELECT COUNT(*) FROM article_sources").fetchone()[0]
                event_source_count = conn.execute(
                    "SELECT COUNT(*) FROM event_sources WHERE event_id = ?",
                    (existing_event,),
                ).fetchone()[0]
                review_status = conn.execute(
                    "SELECT status FROM article_duplicate_reviews WHERE review_id = ?",
                    (review_id,),
                ).fetchone()["status"]

            self.assertEqual(event_count, 1)
            self.assertEqual(content_count, 1)
            self.assertEqual(chunk_count, 1)
            self.assertEqual(source_count, 2)
            self.assertEqual(event_source_count, 2)
            self.assertEqual(review_status, "SAME_ARTICLE")
            del db
            gc.collect()

        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            existing_event = db.insert_event(
                _event(),
                canonical_url="https://publisher-one.example/story",
                embedding=[],
            )
            candidate_event = db.insert_event(
                _event().model_copy(update={
                    "title": "Another strategy practice update",
                    "source_url": "https://publisher-two.example/story",
                    "review_status": "PENDING_REVIEW",
                }),
                canonical_url="https://publisher-two.example/story",
                embedding=[],
            )
            for event_id, url, content_hash in (
                (existing_event, "https://publisher-one.example/story", "old-copy"),
                (candidate_event, "https://publisher-two.example/story", "new-copy"),
            ):
                db.save_article_source(
                    event_id=event_id,
                    canonical_url=url,
                    original_url=url,
                    publisher_url=url,
                    title="Strategy practice announcement",
                    published_date="2026-11-25",
                    source_type="rss",
                    extraction_status="FULL_TEXT",
                    content_hash=content_hash,
                    normalized_text=f"Article text for {content_hash}",
                    chunks=[],
                )
            review_id = db.create_article_duplicate_review(
                candidate_event_id=candidate_event,
                existing_event_id=existing_event,
                candidate_content_hash="new-copy",
                existing_content_hash="old-copy",
                similarity=0.82,
                proposed_review_status="APPROVED",
            )
            db.resolve_article_duplicate_review(review_id, "DISTINCT_ARTICLES")

            with _connection(db, read_only=True) as conn:
                event = conn.execute(
                    "SELECT review_status FROM intel_events WHERE event_id = ?",
                    (candidate_event,),
                ).fetchone()
                review_status = conn.execute(
                    "SELECT status FROM article_duplicate_reviews WHERE review_id = ?",
                    (review_id,),
                ).fetchone()["status"]

            self.assertEqual(event["review_status"], "APPROVED")
            self.assertEqual(review_status, "DISTINCT_ARTICLES")
            del db
            gc.collect()


if __name__ == "__main__":
    unittest.main()
