# Co-Occurrence Word Embeddings

## Overview

This project builds simple word embeddings from word co-occurrence statistics. It represents each word by the contexts that appear near it, transforms the counts with positive pointwise mutual information (PPMI), and uses cosine similarity to find words with related usage patterns.

## Problem statement

A text-processing system needs a lightweight way to estimate semantic similarity without pretrained models or external services. Words used in similar contexts should receive similar vector representations.

## Objectives

- Tokenize a plain-text corpus.
- Build context-count vectors within a configurable window.
- Reduce frequency bias with PPMI weighting.
- Rank similar words with cosine similarity.
- Explain distributional semantics using only the Python standard library.

## Features

- Lowercase alphabetic tokenization.
- Configurable context window.
- PPMI word-context vectors.
- Cosine-similarity nearest-neighbor search.
- Command-line interface and unit tests.

## Technology stack

Python 3.10+ and standard-library `re`, `math`, `collections`, `argparse`, and `unittest`. No external packages, API keys, or paid services are required.

## Project structure

```text
embeddings/                 reusable NLP package
  model.py                  tokenization, PPMI, similarity
  cli.py                    command-line interface
  __init__.py               public exports
data/corpus.txt             small example corpus
tests/test_model.py         five unit tests
requirements.txt            dependency declaration
data/sample_input.txt      smoke-test command
```

## Installation

Use Python 3.10 or newer. The project has no runtime dependencies.

```bash
python -m venv .venv
. .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Execution

```bash
PYTHONPATH=. python -m embeddings.cli --corpus data/corpus.txt --word cats --window 2 --top-n 4
```

## Input format

The corpus is a UTF-8 plain-text file. Words are lowercased and alphabetic tokens are extracted automatically. A context window of `w` includes up to `w` words on each side of the target word.

Example:

```text
cats chase mice. dogs chase balls.
```

## Sample output

```text
Vocabulary size: 18
Window: 2
Word: cats
Similar words: chase (0.465), treats (0.376), like (0.362), balls (0.300)
```

The exact ranking depends on the corpus and implementation parameters.

## Algorithmic intuition

A word-context count is converted to pointwise mutual information:

```text
PMI(word, context) = log(P(word, context) / (P(word) × P(context)))
```

Negative PMI values are discarded to form PPMI. Two words are compared with cosine similarity:

```text
cosine(u, v) = (u · v) / (||u|| × ||v||)
```

Words with similar surrounding contexts have vectors pointing in similar directions. This is a foundational form of distributional semantics and helps explain why modern embedding methods learn useful representations from context.

## Testing

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

## Limitations

- The tiny corpus is not enough for broad semantic coverage.
- Word order is represented only indirectly through a symmetric context window.
- There is no dimensionality reduction, subword modeling, or pretrained knowledge.
- Similarity can be unstable for rare words and sparse vectors.

## Future improvements

- Add directional contexts and distance weighting.
- Compare PPMI with TF-IDF and learned skip-gram embeddings.
- Add sparse matrix compression and dimensionality reduction.
- Support larger corpora with streaming tokenization.
- Evaluate word analogies and semantic similarity benchmarks.
