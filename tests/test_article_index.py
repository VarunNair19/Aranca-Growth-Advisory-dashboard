"""Tests text normalization, content hashing, article chunking, and similarity.

These checks help identify regressions in duplicate detection and preparation of
article passages for search.
"""

import unittest
import re

from src.article_index import (
    article_content_hash,
    article_text_similarity,
    chunk_article_text,
)


class ArticleIndexTests(unittest.TestCase):
    def test_hash_normalizes_whitespace_and_case(self):
        self.assertEqual(
            article_content_hash("A  news story\nwith details."),
            article_content_hash("a news story with details."),
        )

    def test_chunks_are_bounded_and_overlap(self):
        text = " ".join(
            f"Sentence {index} contains several words describing a meaningful business development."
            for index in range(100)
        )
        chunks = chunk_article_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertLessEqual(len(chunks), 12)
        self.assertTrue(all(chunk.endswith(".") for chunk in chunks[:-1]))
        first_ids = set(re.findall(r"Sentence (\d+)", chunks[0]))
        second_ids = set(re.findall(r"Sentence (\d+)", chunks[1]))
        self.assertTrue(first_ids & second_ids)

    def test_syndicated_text_similarity_is_high_but_distinct_text_is_low(self):
        base = " ".join(f"word{index}" for index in range(500))
        edited = base.replace("word250", "revised250")
        unrelated = " ".join(f"other{index}" for index in range(500))

        self.assertGreater(article_text_similarity(base, edited), 0.9)
        self.assertLess(article_text_similarity(base, unrelated), 0.1)
        self.assertEqual(article_text_similarity("short text", "short text"), 0.0)


if __name__ == "__main__":
    unittest.main()
