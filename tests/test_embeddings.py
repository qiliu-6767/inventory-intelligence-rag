from __future__ import annotations

import math
import unittest

from inventory_rag.embeddings import HashingEmbeddingProvider


class HashingEmbeddingProviderTest(unittest.TestCase):
    def test_embedding_has_expected_dimension_and_norm(self) -> None:
        provider = HashingEmbeddingProvider(dimensions=64)
        vector = provider.embed_query("low stock risk for electronics SKU")

        self.assertEqual(len(vector), 64)
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in vector)), 1.0, places=6)

    def test_same_text_is_deterministic(self) -> None:
        provider = HashingEmbeddingProvider(dimensions=64)

        first = provider.embed_query("reorder point breached")
        second = provider.embed_query("reorder point breached")

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
