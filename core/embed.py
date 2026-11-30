"""The two AI models, loaded once and shared by everything.

- Embedder (all-MiniLM-L6-v2): sentence -> 384 numbers ("meaning fingerprint").
- NLI cross-encoder (nli-deberta-v3-base): (evidence, claim) -> contradiction / entailment / neutral.
"""

from functools import lru_cache

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
NLI_LABELS = ["contradiction", "entailment", "neutral"]   # order checked in the model's config.json


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_nli():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(NLI_MODEL)


def encode(texts: list[str]) -> np.ndarray:
    """Fingerprints with length 1, so a dot product = cosine similarity."""
    return get_embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def nli(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """For each (premise, hypothesis): probabilities of contradiction / entailment / neutral."""
    if not pairs:
        return []
    logits = np.asarray(get_nli().predict(pairs), dtype=float)
    logits = logits - logits.max(axis=1, keepdims=True)          # softmax, numerically safe
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return [dict(zip(NLI_LABELS, map(float, row))) for row in probs]
