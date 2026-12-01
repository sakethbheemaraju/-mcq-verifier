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
    import os

    import torch
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(os.cpu_count() or 4)   # measured: all cores ~20% faster than torch's default
    return CrossEncoder(NLI_MODEL)


def encode(texts: list[str]) -> np.ndarray:
    """Fingerprints with length 1, so a dot product = cosine similarity."""
    return get_embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


_NLI_CACHE: dict[tuple[str, str], dict[str, float]] = {}   # same pair -> same answer: never run the model twice


def nli(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """For each (premise, hypothesis): probabilities of contradiction / entailment / neutral.
    Answers are remembered: re-checking a quiz (app reruns, the fixer's re-verify) costs almost nothing.
    The model is fastest when given many pairs at once (see ground_all, which pre-fills this cache in big batches)."""
    if not pairs:
        return []
    todo = list(dict.fromkeys(p for p in pairs if p not in _NLI_CACHE))
    if todo:
        logits = np.asarray(get_nli().predict(todo, batch_size=32), dtype=float)
        logits = logits - logits.max(axis=1, keepdims=True)      # softmax, numerically safe
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        if len(_NLI_CACHE) > 200_000:                            # keep memory bounded
            _NLI_CACHE.clear()
        for p, row in zip(todo, probs):
            _NLI_CACHE[p] = dict(zip(NLI_LABELS, map(float, row)))
    return [_NLI_CACHE[p] for p in pairs]
