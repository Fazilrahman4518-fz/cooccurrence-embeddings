import unittest
from embeddings.model import CooccurrenceEmbeddings, tokenize


CORPUS = "cats chase mice. cats like milk. dogs chase balls. dogs like food. cats and dogs play."


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.model = CooccurrenceEmbeddings(window=2).fit(CORPUS)

    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, AI!"), ["hello", "ai"])

    def test_vocabulary(self):
        self.assertIn("cats", self.model.vocabulary)
        self.assertIn("dogs", self.model.vocabulary)

    def test_similar_returns_ranked_unseen_words(self):
        similar = self.model.most_similar("cats", 3)
        self.assertEqual(len(similar), 3)
        self.assertNotEqual(similar[0][0], "cats")
        self.assertGreaterEqual(similar[0][1], similar[-1][1])

    def test_unknown_word(self):
        with self.assertRaises(KeyError):
            self.model.most_similar("unknown")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            CooccurrenceEmbeddings(window=0)
        with self.assertRaises(ValueError):
            self.model.most_similar("cats", 0)


if __name__ == "__main__":
    unittest.main()
