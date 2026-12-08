"""Rebuild stored article chunks with LlamaIndex and refresh their embeddings.

Run once after installing requirements with ``python -m scripts.rechunk_articles``.
All new chunks and embeddings are prepared before the database transaction replaces
the old chunk rows, so a failed embedding run leaves the existing index intact.
"""

from src.article_index import chunk_article_text
from src.config import get_logger
from src.database import IntelDatabase

logger = get_logger(__name__)
EMBEDDING_BATCH_SIZE = 64


def main() -> int:
    db = IntelDatabase()
    articles = db.get_article_contents_for_reindex()
    chunks_by_article: dict[int, list[tuple[str, list[float]]]] = {}
    pending: list[tuple[int, str]] = []

    for article in articles:
        article_id = int(article["article_id"])
        chunks = chunk_article_text(article["normalized_text"])
        chunks_by_article[article_id] = []
        pending.extend((article_id, chunk) for chunk in chunks)

    if pending:
        from src.embeddings import embed_texts

    total_batches = (len(pending) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE
    if pending:
        for start in range(0, len(pending), EMBEDDING_BATCH_SIZE):
            batch = pending[start : start + EMBEDDING_BATCH_SIZE]
            vectors = embed_texts([chunk for _, chunk in batch])
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(batch)}, received {len(vectors)}."
                )
            for (article_id, chunk), vector in zip(batch, vectors):
                chunks_by_article[article_id].append((chunk, vector))
            logger.info(
                "Prepared rechunk embeddings batch=%d/%d",
                start // EMBEDDING_BATCH_SIZE + 1,
                total_batches,
            )

    inserted = db.replace_article_chunks(chunks_by_article)
    print(f"Rebuilt chunks for {len(articles)} stored articles ({inserted} chunks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
