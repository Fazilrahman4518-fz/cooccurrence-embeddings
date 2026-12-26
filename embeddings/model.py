"""PPMI co-occurrence word embeddings."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def tokenize(text: str) -> list[str]:
    """Lowercase text and keep alphabetic word tokens."""
    return re.findall(r"[a-z]+", text.lower())


class CooccurrenceEmbeddings:
    """Represent words by positive pointwise mutual information vectors."""

    def __init__(self, window: int = 2) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.vocabulary: list[str] = []
        self.vectors: dict[str, dict[str, float]] = {}
        self._fitted = False

    def fit(self, text: str) -> "CooccurrenceEmbeddings":
        tokens = tokenize(text)
        if len(tokens) < 2:
            raise ValueError("text must contain at least two words")
        word_counts = Counter(tokens)
        pair_counts: Counter[tuple[str, str]] = Counter()
        context_counts: Counter[str] = Counter()
        for index, word in enumerate(tokens):
            start = max(0, index - self.window)
            end = min(len(tokens), index + self.window + 1)
            for neighbor_index in range(start, end):
                if neighbor_index == index:
                    continue
                neighbor = tokens[neighbor_index]
                pair_counts[(word, neighbor)] += 1
                context_counts[neighbor] += 1
        self.vocabulary = sorted(word_counts)
        total_pairs = sum(pair_counts.values())
        self.vectors = {word: {} for word in self.vocabulary}
        if total_pairs == 0:
            raise ValueError("corpus must contain distinct neighboring words")
        for (word, context), count in pair_counts.items():
            probability = count / total_pairs
            expected = (word_counts[word] / len(tokens)) * (context_counts[context] / total_pairs)
            self.vectors[word][context] = max(0.0, math.log(probability / expected)) if expected else 0.0
        self._fitted = True
        return self

    def _cosine(self, left: str, right: str) -> float:
        left_vector, right_vector = self.vectors[left], self.vectors[right]
        keys = set(left_vector) | set(right_vector)
        dot = sum(left_vector.get(key, 0.0) * right_vector.get(key, 0.0) for key in keys)
        left_norm = math.sqrt(sum(value * value for value in left_vector.values()))
        right_norm = math.sqrt(sum(value * value for value in right_vector.values()))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

    def most_similar(self, word: str, top_n: int = 5) -> list[tuple[str, float]]:
        if not self._fitted:
            raise RuntimeError("fit must be called before most_similar")
        if word not in self.vectors:
            raise KeyError(f"unknown word: {word}")
        if top_n <= 0:
            raise ValueError("top_n must be positive")
        scores = [(candidate, self._cosine(word, candidate)) for candidate in self.vocabulary if candidate != word]
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:top_n]
