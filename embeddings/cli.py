"""Command-line interface for co-occurrence embeddings."""
from __future__ import annotations

import argparse
from pathlib import Path
from .model import CooccurrenceEmbeddings


def main() -> None:
    parser = argparse.ArgumentParser(description="Find similar words from co-occurrence statistics")
    parser.add_argument("--corpus", required=True, help="Plain-text corpus")
    parser.add_argument("--word", required=True)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()
    model = CooccurrenceEmbeddings(args.window).fit(Path(args.corpus).read_text(encoding="utf-8"))
    similar = model.most_similar(args.word, args.top_n)
    print(f"Vocabulary size: {len(model.vocabulary)}")
    print(f"Window: {args.window}")
    print(f"Word: {args.word}")
    print("Similar words: " + ", ".join(f"{word} ({score:.3f})" for word, score in similar))


if __name__ == "__main__":
    main()
