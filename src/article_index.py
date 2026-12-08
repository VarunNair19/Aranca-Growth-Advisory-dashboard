import hashlib
from functools import lru_cache
import re

from src.config import settings

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def normalize_article_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def article_content_hash(text: str) -> str:
    normalized = normalize_article_text(text).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _article_splitter():
    if (
        settings.article_chunk_tokens <= 0
        or settings.article_chunk_overlap_tokens < 0
        or settings.article_chunk_overlap_tokens >= settings.article_chunk_tokens
        or settings.max_article_chunks <= 0
    ):
        raise ValueError("Invalid article chunk token size, overlap, or chunk count.")
    from llama_index.core.node_parser import SentenceSplitter

    return SentenceSplitter(
        chunk_size=settings.article_chunk_tokens,
        chunk_overlap=settings.article_chunk_overlap_tokens,
    )


def chunk_article_text(text: str) -> list[str]:
    """Split article text at sentence boundaries using token-sized overlapping chunks."""
    normalized = normalize_article_text(text)
    if not normalized:
        return []
    return [
        chunk.strip()
        for chunk in _article_splitter().split_text(normalized)[: settings.max_article_chunks]
        if chunk.strip()
    ]


def article_text_similarity(left: str, right: str, shingle_words: int = 5) -> float:
    """Conservative Jaccard similarity over word shingles for syndicated full-text copies."""
    left_words = _WORD_RE.findall(normalize_article_text(left).casefold())
    right_words = _WORD_RE.findall(normalize_article_text(right).casefold())
    if min(len(left_words), len(right_words)) < shingle_words:
        return 0.0
    length_ratio = min(len(left_words), len(right_words)) / max(len(left_words), len(right_words))
    if length_ratio < 0.75:
        return 0.0

    left_shingles = {
        tuple(left_words[index : index + shingle_words])
        for index in range(len(left_words) - shingle_words + 1)
    }
    right_shingles = {
        tuple(right_words[index : index + shingle_words])
        for index in range(len(right_words) - shingle_words + 1)
    }
    if not left_shingles or not right_shingles:
        return 0.0
    return len(left_shingles & right_shingles) / len(left_shingles | right_shingles)
