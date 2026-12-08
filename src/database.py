import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.config import get_logger, settings
from src.schemas import IntelEvent

logger = get_logger(__name__)

_FTS5_RESERVED = {"AND", "OR", "NOT", "NEAR"}


class IntelDatabase:
    """SQLite storage layer with WAL mode, FTS5 full-text index, vector storage, and retention policy."""

    def __init__(self, db_path: Path = settings.db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        logger.info("Initialized IntelDatabase at %s", self.db_path)

    def _connect(self, read_only: bool = False) -> sqlite3.Connection:
        if read_only and not self.db_path.exists():
            self._init_schema()

        if read_only:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=30.0)
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        try:
            with self._connect(read_only=False) as conn:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")

                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS intel_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        company TEXT NOT NULL,
                        region TEXT NOT NULL,
                        title TEXT NOT NULL,
                        tracking_pillar TEXT NOT NULL,
                        aranca_segment TEXT NOT NULL,
                        published_date TEXT NOT NULL,
                        source_url TEXT NOT NULL,
                        canonical_url TEXT NOT NULL UNIQUE,
                        additional_sources_json TEXT NOT NULL DEFAULT '[]',
                        executive_summary TEXT NOT NULL,
                        strategic_implication TEXT NOT NULL,
                        materiality_score INTEGER NOT NULL DEFAULT 3,
                        review_status TEXT NOT NULL DEFAULT 'APPROVED',
                        embedding_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_events_date ON intel_events(published_date);
                    CREATE INDEX IF NOT EXISTS idx_events_region ON intel_events(region);
                    CREATE INDEX IF NOT EXISTS idx_events_company ON intel_events(company);
                    CREATE INDEX IF NOT EXISTS idx_events_status ON intel_events(review_status);

                    CREATE VIRTUAL TABLE IF NOT EXISTS intel_fts USING fts5(
                        title,
                        company,
                        region,
                        tracking_pillar,
                        aranca_segment,
                        executive_summary,
                        strategic_implication,
                        content='intel_events',
                        content_rowid='event_id'
                    );

                    CREATE TRIGGER IF NOT EXISTS intel_events_ai AFTER INSERT ON intel_events BEGIN
                        INSERT INTO intel_fts(
                            rowid, title, company, region, tracking_pillar,
                            aranca_segment, executive_summary, strategic_implication
                        ) VALUES (
                            new.event_id, new.title, new.company, new.region, new.tracking_pillar,
                            new.aranca_segment, new.executive_summary, new.strategic_implication
                        );
                    END;

                    CREATE TRIGGER IF NOT EXISTS intel_events_ad AFTER DELETE ON intel_events BEGIN
                        INSERT INTO intel_fts(
                            intel_fts, rowid, title, company, region, tracking_pillar,
                            aranca_segment, executive_summary, strategic_implication
                        ) VALUES (
                            'delete', old.event_id, old.title, old.company, old.region, old.tracking_pillar,
                            old.aranca_segment, old.executive_summary, old.strategic_implication
                        );
                    END;

                    CREATE TRIGGER IF NOT EXISTS intel_events_au AFTER UPDATE ON intel_events BEGIN
                        INSERT INTO intel_fts(
                            intel_fts, rowid, title, company, region, tracking_pillar,
                            aranca_segment, executive_summary, strategic_implication
                        ) VALUES (
                            'delete', old.event_id, old.title, old.company, old.region, old.tracking_pillar,
                            old.aranca_segment, old.executive_summary, old.strategic_implication
                        );
                        INSERT INTO intel_fts(
                            rowid, title, company, region, tracking_pillar,
                            aranca_segment, executive_summary, strategic_implication
                        ) VALUES (
                            new.event_id, new.title, new.company, new.region, new.tracking_pillar,
                            new.aranca_segment, new.executive_summary, new.strategic_implication
                        );
                    END;

                    CREATE TABLE IF NOT EXISTS seen_urls (
                        canonical_url TEXT PRIMARY KEY,
                        first_seen_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS article_contents (
                        article_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        content_hash TEXT NOT NULL UNIQUE,
                        normalized_text TEXT NOT NULL,
                        text_length INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS article_sources (
                        source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        article_id INTEGER REFERENCES article_contents(article_id) ON DELETE SET NULL,
                        canonical_url TEXT NOT NULL UNIQUE,
                        original_url TEXT NOT NULL,
                        publisher_url TEXT NOT NULL,
                        title TEXT NOT NULL,
                        published_date TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        extraction_status TEXT NOT NULL,
                        extraction_error TEXT NOT NULL DEFAULT '',
                        fetched_at TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_article_sources_article
                        ON article_sources(article_id);
                    CREATE INDEX IF NOT EXISTS idx_article_sources_published
                        ON article_sources(published_date);
                    CREATE INDEX IF NOT EXISTS idx_article_sources_status
                        ON article_sources(extraction_status);

                    CREATE TABLE IF NOT EXISTS event_sources (
                        event_id INTEGER NOT NULL REFERENCES intel_events(event_id) ON DELETE CASCADE,
                        source_id INTEGER NOT NULL REFERENCES article_sources(source_id) ON DELETE CASCADE,
                        PRIMARY KEY (event_id, source_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_event_sources_source
                        ON event_sources(source_id);

                    CREATE TRIGGER IF NOT EXISTS event_sources_ad
                    AFTER DELETE ON event_sources BEGIN
                        DELETE FROM article_sources
                        WHERE source_id = old.source_id
                          AND NOT EXISTS (
                              SELECT 1 FROM event_sources WHERE source_id = old.source_id
                          );
                    END;

                    CREATE TRIGGER IF NOT EXISTS article_sources_ad
                    AFTER DELETE ON article_sources BEGIN
                        DELETE FROM article_contents
                        WHERE article_id = old.article_id
                          AND NOT EXISTS (
                              SELECT 1 FROM article_sources WHERE article_id = old.article_id
                          );
                    END;

                    CREATE TABLE IF NOT EXISTS article_chunks (
                        chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        article_id INTEGER NOT NULL REFERENCES article_contents(article_id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        chunk_text TEXT NOT NULL,
                        embedding_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL,
                        UNIQUE (article_id, chunk_index)
                    );
                    CREATE INDEX IF NOT EXISTS idx_article_chunks_article
                        ON article_chunks(article_id, chunk_index);

                    CREATE VIRTUAL TABLE IF NOT EXISTS article_chunks_fts USING fts5(
                        title,
                        chunk_text,
                        content='article_chunks',
                        content_rowid='chunk_id'
                    );

                    CREATE TRIGGER IF NOT EXISTS article_chunks_ai
                    AFTER INSERT ON article_chunks BEGIN
                        INSERT INTO article_chunks_fts(rowid, title, chunk_text)
                        VALUES (new.chunk_id, new.title, new.chunk_text);
                    END;

                    CREATE TRIGGER IF NOT EXISTS article_chunks_ad
                    AFTER DELETE ON article_chunks BEGIN
                        INSERT INTO article_chunks_fts(article_chunks_fts, rowid, title, chunk_text)
                        VALUES ('delete', old.chunk_id, old.title, old.chunk_text);
                    END;

                    CREATE TRIGGER IF NOT EXISTS article_chunks_au
                    AFTER UPDATE ON article_chunks BEGIN
                        INSERT INTO article_chunks_fts(article_chunks_fts, rowid, title, chunk_text)
                        VALUES ('delete', old.chunk_id, old.title, old.chunk_text);
                        INSERT INTO article_chunks_fts(rowid, title, chunk_text)
                        VALUES (new.chunk_id, new.title, new.chunk_text);
                    END;

                    CREATE TABLE IF NOT EXISTS article_duplicate_reviews (
                        review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        candidate_event_id INTEGER REFERENCES intel_events(event_id) ON DELETE SET NULL,
                        existing_event_id INTEGER REFERENCES intel_events(event_id) ON DELETE SET NULL,
                        candidate_content_hash TEXT NOT NULL,
                        existing_content_hash TEXT NOT NULL,
                        similarity REAL NOT NULL,
                        proposed_review_status TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'PENDING',
                        created_at TEXT NOT NULL,
                        resolved_at TEXT,
                        CHECK (
                            candidate_event_id IS NULL OR existing_event_id IS NULL
                            OR candidate_event_id != existing_event_id
                        ),
                        CHECK (status IN ('PENDING', 'SAME_ARTICLE', 'DISTINCT_ARTICLES')),
                        UNIQUE (candidate_event_id, existing_event_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_duplicate_reviews_status
                        ON article_duplicate_reviews(status, created_at);

                    CREATE TABLE IF NOT EXISTS aranca_context (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_type TEXT NOT NULL,
                        source_label TEXT NOT NULL,
                        content_text TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS competitors (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        region TEXT NOT NULL,
                        peer_tier TEXT NOT NULL DEFAULT 'Boutique (<300 consultants)',
                        hq TEXT NOT NULL DEFAULT '',
                        focus TEXT NOT NULL DEFAULT '',
                        rss_query TEXT NOT NULL DEFAULT '',
                        website TEXT NOT NULL DEFAULT '',
                        active INTEGER NOT NULL DEFAULT 1
                    );

                    CREATE TABLE IF NOT EXISTS run_logs (
                        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_type TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        articles_fetched INTEGER NOT NULL DEFAULT 0,
                        events_inserted INTEGER NOT NULL DEFAULT 0,
                        duplicates_skipped INTEGER NOT NULL DEFAULT 0,
                        llm_calls_used INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'RUNNING',
                        current_stage TEXT NOT NULL DEFAULT 'Starting scan',
                        notes TEXT NOT NULL DEFAULT ''
                    );
                    """
                )
                run_log_columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(run_logs)").fetchall()
                }
                if "current_stage" not in run_log_columns:
                    conn.execute(
                        "ALTER TABLE run_logs ADD COLUMN current_stage TEXT NOT NULL DEFAULT 'Starting scan'"
                    )
        except Exception:
            logger.exception("Failed to initialize SQLite schema at %s", self.db_path)
            raise

    def sync_competitors(self, competitors: list[dict[str, Any]]) -> None:
        try:
            with self._connect(read_only=False) as conn:
                for comp in competitors:
                    conn.execute(
                        """
                        INSERT INTO competitors (name, region, peer_tier, hq, focus, rss_query, website, active)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(name) DO UPDATE SET
                            region = excluded.region,
                            peer_tier = excluded.peer_tier,
                            hq = excluded.hq,
                            focus = excluded.focus,
                            rss_query = excluded.rss_query,
                            website = excluded.website,
                            active = excluded.active
                        """,
                        (
                            comp["name"],
                            comp["region"],
                            comp.get("peer_tier", "Boutique (<300 consultants)"),
                            comp.get("hq", ""),
                            comp.get("focus", ""),
                            comp.get("rss_query", ""),
                            comp.get("website", ""),
                            1 if comp.get("active", True) else 0,
                        ),
                    )
            logger.info("Synced %d competitor records into SQLite", len(competitors))
        except Exception:
            logger.exception("Failed to sync competitors")
            raise

    def get_active_competitors(self) -> list[dict[str, Any]]:
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    "SELECT * FROM competitors WHERE active = 1 ORDER BY region, name"
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            logger.exception("Failed to fetch active competitors")
            return []

    def is_url_seen(self, canonical_url: str) -> bool:
        try:
            with self._connect(read_only=True) as conn:
                row = conn.execute(
                    "SELECT 1 FROM seen_urls WHERE canonical_url = ?", (canonical_url,)
                ).fetchone()
                return row is not None
        except Exception:
            logger.exception("Failed to check seen_urls for %s", canonical_url)
            return False

    def mark_url_seen(self, canonical_url: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO seen_urls (canonical_url, first_seen_at) VALUES (?, ?)",
                    (canonical_url, now_iso),
                )
        except Exception:
            logger.exception("Failed to mark URL seen: %s", canonical_url)

    def insert_event(
        self,
        event: IntelEvent,
        canonical_url: str,
        embedding: Optional[list[float]] = None,
    ) -> Optional[int]:
        now_iso = datetime.now(timezone.utc).isoformat()
        emb_json = json.dumps(embedding or [])
        sources_json = json.dumps(event.additional_sources or [])
        try:
            with self._connect(read_only=False) as conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO intel_events (
                        company, region, title, tracking_pillar, aranca_segment,
                        published_date, source_url, canonical_url, additional_sources_json,
                        executive_summary, strategic_implication, materiality_score,
                        review_status, embedding_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.company,
                        event.region,
                        event.title,
                        event.tracking_pillar,
                        event.aranca_segment,
                        event.published_date,
                        event.source_url,
                        canonical_url,
                        sources_json,
                        event.executive_summary,
                        event.strategic_implication,
                        event.materiality_score,
                        event.review_status,
                        emb_json,
                        now_iso,
                    ),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO seen_urls (canonical_url, first_seen_at) VALUES (?, ?)",
                    (canonical_url, now_iso),
                )
                if cur.rowcount > 0:
                    event_id = int(cur.lastrowid)
                    logger.info(
                        "Inserted intel_event id=%d company=%s region=%s pillar=%s status=%s",
                        event_id,
                        event.company,
                        event.region,
                        event.tracking_pillar,
                        event.review_status,
                    )
                    return event_id

                logger.debug("Skipped duplicate canonical_url=%s", canonical_url)
                return None
        except Exception:
            logger.exception("Failed to insert intel_event for company=%s", event.company)
            raise

    def append_additional_source(self, event_id: int, new_url: str) -> bool:
        try:
            with self._connect(read_only=False) as conn:
                row = conn.execute(
                    "SELECT additional_sources_json FROM intel_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                if not row:
                    logger.warning("append_additional_source: event_id=%d not found", event_id)
                    return False
                sources: list[str] = json.loads(row["additional_sources_json"] or "[]")
                if new_url not in sources:
                    sources.append(new_url)
                    conn.execute(
                        "UPDATE intel_events SET additional_sources_json = ? WHERE event_id = ?",
                        (json.dumps(sources), event_id),
                    )
                    logger.info("Appended secondary source to event_id=%d: %s", event_id, new_url)
                return True
        except Exception:
            logger.exception("Failed to append additional source for event_id=%d", event_id)
            return False

    def get_event_id_by_canonical_url(self, canonical_url: str) -> Optional[int]:
        try:
            with self._connect(read_only=True) as conn:
                row = conn.execute(
                    "SELECT event_id FROM intel_events WHERE canonical_url = ?",
                    (canonical_url,),
                ).fetchone()
                return int(row["event_id"]) if row else None
        except Exception:
            logger.exception("Failed fetching event id for canonical_url=%s", canonical_url)
            raise

    def get_recent_article_contents(self, limit: int = 1000) -> list[dict[str, Any]]:
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT ac.article_id, ac.content_hash, ac.normalized_text,
                           (
                               SELECT MIN(es.event_id)
                               FROM article_sources s
                               JOIN event_sources es ON es.source_id = s.source_id
                               JOIN intel_events e ON e.event_id = es.event_id
                               WHERE s.article_id = ac.article_id AND e.review_status = 'APPROVED'
                           ) AS event_id
                    FROM article_contents ac
                    WHERE EXISTS (
                        SELECT 1
                        FROM article_sources s
                        JOIN event_sources es ON es.source_id = s.source_id
                        JOIN intel_events e ON e.event_id = es.event_id
                        WHERE s.article_id = ac.article_id
                          AND e.review_status = 'APPROVED'
                    )
                    ORDER BY ac.article_id DESC
                    LIMIT ?
                    """,
                    (max(1, min(limit, 5000)),),
                ).fetchall()
                return [dict(row) for row in rows]
        except Exception:
            logger.exception("Failed fetching recent article contents")
            raise

    def get_article_contents_for_reindex(self) -> list[dict[str, Any]]:
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT ac.article_id, ac.normalized_text
                    FROM article_contents ac
                    ORDER BY ac.article_id
                    """
                ).fetchall()
                return [dict(row) for row in rows]
        except Exception:
            logger.exception("Failed fetching article text for chunk reindexing")
            raise

    def replace_article_chunks(
        self,
        chunks_by_article: dict[int, list[tuple[str, list[float]]]],
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                valid_ids = {
                    int(row["article_id"])
                    for row in conn.execute("SELECT article_id FROM article_contents").fetchall()
                }
                unknown_ids = set(chunks_by_article) - valid_ids
                if unknown_ids:
                    raise ValueError(f"Unknown article IDs for chunk replacement: {sorted(unknown_ids)}")

                conn.execute("DELETE FROM article_chunks")
                inserted = 0
                for article_id, chunks in chunks_by_article.items():
                    for index, (chunk_text, embedding) in enumerate(chunks):
                        conn.execute(
                            """
                            INSERT INTO article_chunks (
                                article_id, chunk_index, title, chunk_text, embedding_json, created_at
                            )
                            SELECT ?, ?, COALESCE(MIN(title), ''), ?, ?, ?
                            FROM article_sources
                            WHERE article_id = ?
                            """,
                            (
                                article_id,
                                index,
                                chunk_text,
                                json.dumps(embedding),
                                now_iso,
                                article_id,
                            ),
                        )
                        inserted += 1
            logger.info(
                "Replaced article chunk index: articles=%d chunks=%d",
                len(chunks_by_article),
                inserted,
            )
            return inserted
        except Exception:
            logger.exception("Failed replacing article chunks")
            raise

    def create_article_duplicate_review(
        self,
        candidate_event_id: int,
        existing_event_id: int,
        candidate_content_hash: str,
        existing_content_hash: str,
        similarity: float,
        proposed_review_status: str,
    ) -> Optional[int]:
        if candidate_event_id == existing_event_id:
            return None
        if proposed_review_status not in {"APPROVED", "PENDING_REVIEW"}:
            raise ValueError(f"Invalid proposed review status: {proposed_review_status}")
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                hashes_exist = conn.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM article_contents
                    WHERE content_hash IN (?, ?)
                    """,
                    (candidate_content_hash, existing_content_hash),
                ).fetchone()["count"]
                if hashes_exist != (1 if candidate_content_hash == existing_content_hash else 2):
                    raise ValueError("Both article contents must be stored before creating a duplicate review.")
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO article_duplicate_reviews (
                        candidate_event_id, existing_event_id, candidate_content_hash,
                        existing_content_hash, similarity, proposed_review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate_event_id,
                        existing_event_id,
                        candidate_content_hash,
                        existing_content_hash,
                        similarity,
                        proposed_review_status,
                        now_iso,
                    ),
                )
                if cur.rowcount:
                    review_id = int(cur.lastrowid)
                else:
                    row = conn.execute(
                        """
                        SELECT review_id FROM article_duplicate_reviews
                        WHERE candidate_event_id = ? AND existing_event_id = ? AND status = 'PENDING'
                        """,
                        (candidate_event_id, existing_event_id),
                    ).fetchone()
                    review_id = int(row["review_id"]) if row else None
            return review_id
        except Exception:
            logger.exception(
                "Failed creating duplicate review candidate_event_id=%d existing_event_id=%d",
                candidate_event_id,
                existing_event_id,
            )
            raise

    def get_pending_article_duplicate_reviews(self) -> list[dict[str, Any]]:
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT r.review_id, r.similarity, r.created_at,
                           r.candidate_event_id, r.existing_event_id,
                           candidate.company AS candidate_company,
                           candidate.region AS candidate_region,
                           candidate.published_date AS candidate_date,
                           candidate.title AS candidate_title,
                           candidate.executive_summary AS candidate_summary,
                           candidate.source_url AS candidate_url,
                           existing.company AS existing_company,
                           existing.region AS existing_region,
                           existing.published_date AS existing_date,
                           existing.title AS existing_title,
                           existing.executive_summary AS existing_summary,
                           existing.source_url AS existing_url,
                           (SELECT substr(normalized_text, 1, 700)
                            FROM article_contents
                            WHERE content_hash = r.candidate_content_hash) AS candidate_excerpt,
                           (SELECT substr(normalized_text, 1, 700)
                            FROM article_contents
                            WHERE content_hash = r.existing_content_hash) AS existing_excerpt
                    FROM article_duplicate_reviews r
                    JOIN intel_events candidate ON candidate.event_id = r.candidate_event_id
                    JOIN intel_events existing ON existing.event_id = r.existing_event_id
                    WHERE r.status = 'PENDING'
                    ORDER BY r.created_at DESC
                    """
                ).fetchall()
                return [dict(row) for row in rows]
        except Exception:
            logger.exception("Failed fetching pending article duplicate reviews")
            raise

    def get_pending_article_duplicate_review_count(self) -> int:
        try:
            with self._connect(read_only=True) as conn:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM article_duplicate_reviews
                    WHERE status = 'PENDING'
                      AND candidate_event_id IS NOT NULL
                      AND existing_event_id IS NOT NULL
                    """
                ).fetchone()
                return int(row["count"])
        except Exception:
            logger.exception("Failed counting pending article duplicate reviews")
            raise

    def resolve_article_duplicate_review(self, review_id: int, decision: str) -> None:
        if decision not in {"SAME_ARTICLE", "DISTINCT_ARTICLES"}:
            raise ValueError(f"Invalid duplicate review decision: {decision}")
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                review = conn.execute(
                    "SELECT * FROM article_duplicate_reviews WHERE review_id = ? AND status = 'PENDING'",
                    (review_id,),
                ).fetchone()
                if review is None or review["candidate_event_id"] is None or review["existing_event_id"] is None:
                    raise ValueError(f"Pending article duplicate review {review_id} was not found.")

                if decision == "SAME_ARTICLE":
                    candidate_article = conn.execute(
                        "SELECT article_id FROM article_contents WHERE content_hash = ?",
                        (review["candidate_content_hash"],),
                    ).fetchone()
                    existing_article = conn.execute(
                        "SELECT article_id FROM article_contents WHERE content_hash = ?",
                        (review["existing_content_hash"],),
                    ).fetchone()
                    if not candidate_article or not existing_article:
                        raise RuntimeError("Article content needed for duplicate merge is missing.")
                    candidate_article_id = int(candidate_article["article_id"])
                    existing_article_id = int(existing_article["article_id"])

                    source_rows = conn.execute(
                        """
                        SELECT s.source_id, s.publisher_url
                        FROM event_sources es
                        JOIN article_sources s ON s.source_id = es.source_id
                        WHERE es.event_id = ?
                        """,
                        (review["candidate_event_id"],),
                    ).fetchall()
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO event_sources (event_id, source_id)
                        SELECT ?, source_id FROM event_sources WHERE event_id = ?
                        """,
                        (review["existing_event_id"], review["candidate_event_id"]),
                    )
                    conn.execute(
                        "UPDATE article_sources SET article_id = ? WHERE article_id = ?",
                        (existing_article_id, candidate_article_id),
                    )
                    event = conn.execute(
                        "SELECT additional_sources_json FROM intel_events WHERE event_id = ?",
                        (review["existing_event_id"],),
                    ).fetchone()
                    if event:
                        sources = json.loads(event["additional_sources_json"] or "[]")
                        for source in source_rows:
                            publisher_url = source["publisher_url"]
                            if publisher_url and publisher_url not in sources:
                                sources.append(publisher_url)
                        conn.execute(
                            "UPDATE intel_events SET additional_sources_json = ? WHERE event_id = ?",
                            (json.dumps(sources), review["existing_event_id"]),
                        )
                    conn.execute(
                        "DELETE FROM event_sources WHERE event_id = ?",
                        (review["candidate_event_id"],),
                    )
                    conn.execute(
                        "DELETE FROM intel_events WHERE event_id = ?",
                        (review["candidate_event_id"],),
                    )
                    conn.execute(
                        """
                        DELETE FROM article_contents
                        WHERE article_id = ?
                          AND NOT EXISTS (
                              SELECT 1 FROM article_sources WHERE article_id = ?
                          )
                        """,
                        (candidate_article_id, candidate_article_id),
                    )

                conn.execute(
                    """
                    UPDATE article_duplicate_reviews
                    SET status = ?, resolved_at = ?
                    WHERE review_id = ?
                    """,
                    (decision, now_iso, review_id),
                )
                if decision == "DISTINCT_ARTICLES":
                    still_pending = conn.execute(
                        """
                        SELECT 1 FROM article_duplicate_reviews
                        WHERE candidate_event_id = ? AND status = 'PENDING'
                        LIMIT 1
                        """,
                        (review["candidate_event_id"],),
                    ).fetchone()
                    if not still_pending:
                        conn.execute(
                            "UPDATE intel_events SET review_status = ? WHERE event_id = ?",
                            (review["proposed_review_status"], review["candidate_event_id"]),
                        )
            logger.info("Resolved article duplicate review_id=%d decision=%s", review_id, decision)
        except Exception:
            logger.exception("Failed resolving article duplicate review_id=%d", review_id)
            raise

    def get_pending_duplicate_event_ids(self) -> set[int]:
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT candidate_event_id FROM article_duplicate_reviews
                    WHERE status = 'PENDING' AND candidate_event_id IS NOT NULL
                    """
                ).fetchall()
                return {int(row["candidate_event_id"]) for row in rows}
        except Exception:
            logger.exception("Failed fetching events pending duplicate review")
            raise

    def save_article_source(
        self,
        event_id: Optional[int],
        canonical_url: str,
        original_url: str,
        publisher_url: str,
        title: str,
        published_date: str,
        source_type: str,
        extraction_status: str,
        extraction_error: str = "",
        content_hash: Optional[str] = None,
        normalized_text: Optional[str] = None,
        chunks: Optional[list[tuple[str, list[float]]]] = None,
    ) -> tuple[int, Optional[int]]:
        """Persists a source alias and, for new content, its chunks and event association."""
        now_iso = datetime.now(timezone.utc).isoformat()
        text = (normalized_text or "").strip()
        try:
            with self._connect(read_only=False) as conn:
                article_id: Optional[int] = None
                if content_hash and text:
                    existing = conn.execute(
                        "SELECT article_id FROM article_contents WHERE content_hash = ?",
                        (content_hash,),
                    ).fetchone()
                    if existing:
                        article_id = int(existing["article_id"])
                    else:
                        cur = conn.execute(
                            """
                            INSERT INTO article_contents (
                                content_hash, normalized_text, text_length, created_at
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (content_hash, text, len(text), now_iso),
                        )
                        article_id = int(cur.lastrowid)
                        for chunk_index, (chunk_text, embedding) in enumerate(chunks or []):
                            conn.execute(
                                """
                                INSERT INTO article_chunks (
                                    article_id, chunk_index, title, chunk_text,
                                    embedding_json, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    article_id,
                                    chunk_index,
                                    title,
                                    chunk_text,
                                    json.dumps(embedding),
                                    now_iso,
                                ),
                            )

                previous_source = conn.execute(
                    "SELECT article_id FROM article_sources WHERE canonical_url = ?",
                    (canonical_url,),
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO article_sources (
                        article_id, canonical_url, original_url, publisher_url, title,
                        published_date, source_type, extraction_status, extraction_error,
                        fetched_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(canonical_url) DO UPDATE SET
                        article_id = COALESCE(excluded.article_id, article_sources.article_id),
                        original_url = excluded.original_url,
                        publisher_url = excluded.publisher_url,
                        title = excluded.title,
                        published_date = excluded.published_date,
                        source_type = excluded.source_type,
                        extraction_status = excluded.extraction_status,
                        extraction_error = excluded.extraction_error,
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        article_id,
                        canonical_url,
                        original_url,
                        publisher_url,
                        title,
                        published_date,
                        source_type,
                        extraction_status,
                        extraction_error[:300],
                        now_iso if text else None,
                        now_iso,
                    ),
                )
                source_row = conn.execute(
                    "SELECT source_id, article_id FROM article_sources WHERE canonical_url = ?",
                    (canonical_url,),
                ).fetchone()
                if source_row is None:
                    raise RuntimeError("Article source upsert did not produce a source record.")
                source_id = int(source_row["source_id"])
                resolved_article_id = source_row["article_id"]
                previous_article_id = previous_source["article_id"] if previous_source else None
                if (
                    previous_article_id is not None
                    and previous_article_id != resolved_article_id
                ):
                    conn.execute(
                        """
                        DELETE FROM article_contents
                        WHERE article_id = ?
                          AND NOT EXISTS (
                              SELECT 1 FROM article_sources WHERE article_id = ?
                          )
                        """,
                        (previous_article_id, previous_article_id),
                    )
                if event_id is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO event_sources (event_id, source_id) VALUES (?, ?)",
                        (event_id, source_id),
                    )

            return source_id, int(resolved_article_id) if resolved_article_id is not None else None
        except Exception:
            logger.exception(
                "Failed saving article source for event_id=%s canonical_url=%s",
                event_id,
                canonical_url,
            )
            raise

    def get_article_chunk_candidates(
        self,
        event_ids: list[int],
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        if not event_ids:
            return []
        placeholders = ",".join("?" for _ in event_ids)
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    f"""
                    SELECT c.chunk_id, c.article_id, c.chunk_index, c.title, c.chunk_text,
                           c.embedding_json, es.event_id, s.source_id, s.publisher_url,
                           s.canonical_url, s.original_url, s.title AS source_title,
                           s.published_date, s.extraction_status, e.company, e.region,
                           e.review_status
                    FROM article_chunks c
                    JOIN article_contents ac ON ac.article_id = c.article_id
                    JOIN article_sources s ON s.article_id = ac.article_id
                    JOIN event_sources es ON es.source_id = s.source_id
                    JOIN intel_events e ON e.event_id = es.event_id
                    WHERE es.event_id IN ({placeholders})
                      AND e.review_status = 'APPROVED'
                    ORDER BY c.article_id DESC, c.chunk_index, s.source_id
                    LIMIT ?
                    """,
                    [*event_ids, max(1, min(limit, 10000))],
                ).fetchall()
                return [dict(row) for row in rows]
        except Exception:
            logger.exception("Failed fetching article chunk candidates")
            raise

    def article_chunk_fts_search_ids(
        self,
        keywords: str,
        event_ids: list[int],
        limit: int = 50,
    ) -> list[int]:
        if not event_ids:
            return []
        raw_tokens = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in keywords).split()
        tokens = [word for word in raw_tokens if len(word) > 1 and word.upper() not in _FTS5_RESERVED]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{word}"' for word in tokens[:8])
        placeholders = ",".join("?" for _ in event_ids)
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    f"""
                    SELECT c.chunk_id
                    FROM article_chunks_fts f
                    JOIN article_chunks c ON c.chunk_id = f.rowid
                    JOIN article_sources s ON s.article_id = c.article_id
                    JOIN event_sources es ON es.source_id = s.source_id
                    JOIN intel_events e ON e.event_id = es.event_id
                    WHERE article_chunks_fts MATCH ?
                      AND es.event_id IN ({placeholders})
                      AND e.review_status = 'APPROVED'
                    GROUP BY c.chunk_id
                    ORDER BY MIN(rank)
                    LIMIT ?
                    """,
                    [fts_query, *event_ids, limit],
                ).fetchall()
                return [int(row["chunk_id"]) for row in rows]
        except sqlite3.OperationalError as exc:
            logger.warning("Article chunk FTS5 MATCH failed for query=%r: %s", fts_query, exc)
            return []
        except Exception:
            logger.exception("Failed searching article chunk FTS")
            raise

    def get_recent_candidate_embeddings(
        self, days_back: int = 90
    ) -> list[tuple[int, str, str, np.ndarray]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
        results: list[tuple[int, str, str, np.ndarray]] = []
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    """
                    SELECT event_id, company, title, embedding_json
                    FROM intel_events
                    WHERE published_date >= ? AND review_status != 'REJECTED'
                    """,
                    (cutoff,),
                ).fetchall()
                for r in rows:
                    vec = json.loads(r["embedding_json"] or "[]")
                    if vec:
                        results.append(
                            (r["event_id"], r["company"], r["title"], np.array(vec, dtype=np.float32))
                        )
            logger.debug("Loaded %d candidate embeddings from last %d days", len(results), days_back)
        except Exception:
            logger.exception("Failed to load recent candidate embeddings")
        return results

    def get_embeddings_by_ids(self, event_ids: list[int]) -> dict[int, np.ndarray]:
        if not event_ids:
            return {}

        placeholders = ",".join("?" for _ in event_ids)
        results: dict[int, np.ndarray] = {}
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    f"""
                    SELECT event_id, embedding_json
                    FROM intel_events
                    WHERE event_id IN ({placeholders})
                    """,
                    event_ids,
                ).fetchall()
                for row in rows:
                    vec = json.loads(row["embedding_json"] or "[]")
                    if vec:
                        results[int(row["event_id"])] = np.array(vec, dtype=np.float32)
        except Exception:
            logger.exception("Failed to load embeddings for %d candidate events", len(event_ids))
        return results

    def query_events(
        self,
        regions: Optional[list[str]] = None,
        company: Optional[str] = None,
        pillar: Optional[str] = None,
        days_back: int = 90,
        include_pending: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
        clauses = ["published_date >= ?"]
        params: list[Any] = [cutoff]

        if include_pending:
            clauses.append("review_status IN ('APPROVED', 'PENDING_REVIEW')")
        else:
            clauses.append("review_status = 'APPROVED'")

        if regions:
            placeholders = ",".join("?" for _ in regions)
            clauses.append(f"region IN ({placeholders})")
            params.extend(regions)

        if company and company != "All":
            clauses.append("company = ?")
            params.append(company)

        if pillar and pillar != "All":
            clauses.append("tracking_pillar = ?")
            params.append(pillar)

        sql = f"""
            SELECT * FROM intel_events
            WHERE {' AND '.join(clauses)}
            ORDER BY published_date DESC, materiality_score DESC, event_id DESC
            LIMIT ?
        """
        params.append(limit)

        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(sql, params).fetchall()
                out = []
                for r in rows:
                    d = dict(r)
                    d["additional_sources"] = json.loads(d.pop("additional_sources_json") or "[]")
                    d.pop("embedding_json", None)
                    out.append(d)
                return out
        except Exception:
            logger.exception("Failed querying intel_events")
            return []

    def fts_search_ids(self, keywords: str, limit: int = 20) -> list[int]:
        raw_tokens = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in keywords).split()
        tokens = [w for w in raw_tokens if len(w) > 1 and w.upper() not in _FTS5_RESERVED]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:8])
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    "SELECT rowid FROM intel_fts WHERE intel_fts MATCH ? ORDER BY rank LIMIT ?",
                    (fts_query, limit),
                ).fetchall()
                return [int(r["rowid"]) for r in rows]
        except sqlite3.OperationalError as exc:
            logger.warning("FTS5 MATCH failed for query=%r: %s", fts_query, exc)
            return []
        except Exception:
            logger.exception("Unexpected error during FTS5 search")
            return []

    def update_review_status(self, event_id: int, status: str) -> None:
        if status not in {"APPROVED", "PENDING_REVIEW", "REJECTED"}:
            raise ValueError(f"Invalid review status: {status}")
        try:
            with self._connect(read_only=False) as conn:
                conn.execute(
                    "UPDATE intel_events SET review_status = ? WHERE event_id = ?",
                    (status, event_id),
                )
            logger.info("Updated event_id=%d review_status=%s", event_id, status)
        except Exception:
            logger.exception("Failed updating review_status for event_id=%d", event_id)
            raise

    def purge_old_events(self, older_than_days: int, confirmed: bool = False) -> int:
        if not confirmed:
            logger.warning("purge_old_events blocked because confirmed=False")
            return 0
        if older_than_days < 30:
            raise ValueError("older_than_days must be at least 30 days")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).strftime("%Y-%m-%d")
        try:
            with self._connect(read_only=False) as conn:
                cur = conn.execute("DELETE FROM intel_events WHERE published_date < ?", (cutoff,))
                deleted = cur.rowcount
                conn.execute(
                    """
                    DELETE FROM article_sources
                    WHERE published_date < ?
                      AND NOT EXISTS (
                          SELECT 1 FROM event_sources
                          WHERE event_sources.source_id = article_sources.source_id
                      )
                    """,
                    (cutoff,),
                )
            logger.warning(
                "Purged %d intel_events older than %d days (cutoff=%s)",
                deleted,
                older_than_days,
                cutoff,
            )
            return deleted
        except Exception:
            logger.exception("Failed purging old events older than %d days", older_than_days)
            raise

    def get_last_run_date(self) -> Optional[str]:
        try:
            with self._connect(read_only=True) as conn:
                row = conn.execute(
                    """
                    SELECT started_at FROM run_logs
                    WHERE status = 'COMPLETED'
                    ORDER BY run_id DESC LIMIT 1
                    """
                ).fetchone()
                return row["started_at"][:10] if row and row["started_at"] else None
        except Exception:
            logger.exception("Failed fetching last completed run date")
            return None

    def start_run_log(self, run_type: str) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                cur = conn.execute(
                    "INSERT INTO run_logs (run_type, started_at, status) VALUES (?, ?, 'RUNNING')",
                    (run_type, now_iso),
                )
                run_id = int(cur.lastrowid)
            logger.info("Started run_log run_id=%d run_type=%s", run_id, run_type)
            return run_id
        except Exception:
            logger.exception("Failed starting run_log for run_type=%s", run_type)
            raise

    def update_run_stage(self, run_id: int, stage: str) -> None:
        try:
            with self._connect(read_only=False) as conn:
                conn.execute(
                    "UPDATE run_logs SET current_stage = ? WHERE run_id = ? AND status = 'RUNNING'",
                    (stage, run_id),
                )
            logger.info("Updated run_log run_id=%d stage=%s", run_id, stage)
        except Exception:
            logger.exception("Failed updating stage for run_log run_id=%d", run_id)
            raise

    def get_run_status(self, run_id: int) -> Optional[dict[str, Any]]:
        try:
            with self._connect(read_only=True) as conn:
                row = conn.execute(
                    """
                    SELECT run_id, status, current_stage, articles_fetched, events_inserted,
                           duplicates_skipped, notes
                    FROM run_logs WHERE run_id = ?
                    """,
                    (run_id,),
                ).fetchone()
            return dict(row) if row else None
        except Exception:
            logger.exception("Failed fetching status for run_log run_id=%d", run_id)
            raise

    def finish_run_log(
        self,
        run_id: int,
        articles_fetched: int,
        events_inserted: int,
        duplicates_skipped: int,
        llm_calls_used: int,
        status: str = "COMPLETED",
        notes: str = "",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                conn.execute(
                    """
                    UPDATE run_logs
                    SET finished_at = ?, articles_fetched = ?, events_inserted = ?,
                        duplicates_skipped = ?, llm_calls_used = ?, status = ?, current_stage = ?, notes = ?
                    WHERE run_id = ?
                    """,
                    (
                        now_iso,
                        articles_fetched,
                        events_inserted,
                        duplicates_skipped,
                        llm_calls_used,
                        status,
                        "Completed" if status == "COMPLETED" else "Failed",
                        notes,
                        run_id,
                    ),
                )
            logger.info(
                "Finished run_log run_id=%d status=%s fetched=%d inserted=%d dupes=%d llm_calls=%d",
                run_id,
                status,
                articles_fetched,
                events_inserted,
                duplicates_skipped,
                llm_calls_used,
            )
        except Exception:
            logger.exception("Failed finishing run_log run_id=%d", run_id)
            raise

    def upsert_aranca_context(self, source_type: str, source_label: str, content_text: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect(read_only=False) as conn:
                existing = conn.execute(
                    "SELECT id FROM aranca_context WHERE source_type = ? AND source_label = ?",
                    (source_type, source_label),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE aranca_context SET content_text = ?, updated_at = ? WHERE id = ?",
                        (content_text, now_iso, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO aranca_context (source_type, source_label, content_text, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (source_type, source_label, content_text, now_iso),
                    )
            logger.info("Upserted aranca_context source_type=%s label=%s", source_type, source_label)
        except Exception:
            logger.exception("Failed upserting aranca_context for label=%s", source_label)
            raise

    def get_aranca_context_summary(self, max_chars: int = 3500) -> str:
        try:
            with self._connect(read_only=True) as conn:
                rows = conn.execute(
                    "SELECT source_label, content_text FROM aranca_context ORDER BY id DESC"
                ).fetchall()
                parts = [f"[{r['source_label']}]\n{r['content_text']}" for r in rows]
                return "\n\n".join(parts)[:max_chars]
        except Exception:
            logger.exception("Failed fetching aranca_context summary")
            return ""