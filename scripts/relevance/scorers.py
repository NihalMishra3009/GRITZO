"""Lightweight semantic relevance scorers for OOS guardrail evaluation (Phase 5E).

All similarity scorers follow one orientation convention:
- Raw similarity score: **higher = more in-domain / relevant**.
- Anomaly score via ``oos_score_from_similarity(sim) = 1.0 - sim``:
  **higher = more out-of-scope / less relevant** (aligned with
  ``scripts.uncertainty.signals`` and ``eval_probes_5b2``).

No word lists or domain keywords are hardcoded. Every scorer fits strictly on
training-split representations (``data/splits/train.jsonl``).
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def l2_normalize(vectors: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D array (or a 1D vector) safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("vectors must be non-empty 1D or 2D.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def oos_score_from_similarity(similarity: np.ndarray) -> np.ndarray:
    """Invert a similarity score so higher means more OOS/anomalous."""
    return 1.0 - np.asarray(similarity, dtype=np.float64)


def fit_intent_prototypes(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    *,
    num_classes: int | None = None,
) -> np.ndarray:
    """Compute L2-normalized class centroids strictly from training embeddings."""
    embs = l2_normalize(train_embeddings)
    labels = np.asarray(train_labels, dtype=np.int64)
    if embs.shape[0] != labels.shape[0]:
        raise ValueError("train_embeddings and train_labels length mismatch.")
    n_cls = int(num_classes) if num_classes is not None else int(labels.max()) + 1
    prototypes = np.zeros((n_cls, embs.shape[1]), dtype=np.float32)
    for cls_id in range(n_cls):
        mask = labels == cls_id
        if not np.any(mask):
            raise ValueError(f"Training split has no examples for class {cls_id}.")
        prototypes[cls_id] = l2_normalize(embs[mask].mean(axis=0))
    return prototypes


def prototype_max_similarity(
    query_embeddings: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    """Max cosine similarity between each query and all class prototypes."""
    q = l2_normalize(query_embeddings)
    p = l2_normalize(prototypes)
    if q.shape[1] != p.shape[1]:
        raise ValueError("Embedding dimension mismatch with prototypes.")
    return np.max(q @ p.T, axis=1).astype(np.float64)


def prototype_predicted_similarity(
    query_embeddings: np.ndarray,
    prototypes: np.ndarray,
    predicted_ids: np.ndarray,
) -> np.ndarray:
    """Cosine similarity between each query and its predicted-intent prototype."""
    q = l2_normalize(query_embeddings)
    p = l2_normalize(prototypes)
    preds = np.asarray(predicted_ids, dtype=np.int64)
    if q.shape[0] != preds.shape[0]:
        raise ValueError("query_embeddings and predicted_ids length mismatch.")
    if q.shape[1] != p.shape[1]:
        raise ValueError("Embedding dimension mismatch with prototypes.")
    return np.sum(q * p[preds], axis=1).astype(np.float64)


def fit_domain_centroid(train_embeddings: np.ndarray) -> np.ndarray:
    """Compute a single L2-normalized global domain centroid from training data."""
    embs = l2_normalize(train_embeddings)
    return l2_normalize(embs.mean(axis=0))


def domain_centroid_similarity(
    query_embeddings: np.ndarray,
    centroid: np.ndarray,
) -> np.ndarray:
    """Cosine similarity between each query and the global domain centroid."""
    q = l2_normalize(query_embeddings)
    c = l2_normalize(centroid)
    if c.ndim != 1 or q.shape[1] != c.shape[0]:
        raise ValueError("Domain centroid dimension mismatch.")
    return (q @ c).astype(np.float64)


def knn_mean_similarity(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    *,
    k: int = 5,
    chunk_size: int = 512,
) -> np.ndarray:
    """Mean cosine similarity to the top-k nearest reference embeddings.

    Processes queries in chunks to keep temporary similarity matrices bounded.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    q = l2_normalize(query_embeddings)
    ref = l2_normalize(reference_embeddings)
    if q.shape[1] != ref.shape[1]:
        raise ValueError("Embedding dimension mismatch with reference bank.")
    k_eff = min(int(k), ref.shape[0])
    out = np.empty(q.shape[0], dtype=np.float64)
    for start in range(0, q.shape[0], chunk_size):
        stop = min(start + chunk_size, q.shape[0])
        sims = q[start:stop] @ ref.T
        if k_eff == 1:
            out[start:stop] = np.max(sims, axis=1)
        else:
            top_k = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
            out[start:stop] = np.mean(top_k, axis=1)
    return out


class TfidfRelevanceScorer:
    """Lightweight TF-IDF cosine similarity baseline fitted on training texts."""

    def __init__(
        self,
        *,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        max_features_word: int = 12000,
        max_features_char: int = 20000,
    ) -> None:
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            lowercase=True,
            sublinear_tf=True,
            max_features=max_features_word,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            lowercase=True,
            sublinear_tf=True,
            max_features=max_features_char,
        )
        self._ref_word = None
        self._ref_char = None

    def fit(self, train_texts: list[str]) -> TfidfRelevanceScorer:
        if not train_texts:
            raise ValueError("train_texts must be non-empty.")
        self._ref_word = self.word_vec.fit_transform(train_texts)
        self._ref_char = self.char_vec.fit_transform(train_texts)
        return self

    def score_topk_mean(
        self,
        texts: list[str],
        *,
        k: int = 1,
        word_weight: float = 0.5,
    ) -> np.ndarray:
        """Compute blended word+char TF-IDF top-k mean cosine similarity."""
        if self._ref_word is None or self._ref_char is None:
            raise RuntimeError("TfidfRelevanceScorer must be fitted before scoring.")
        if not texts:
            return np.empty(0, dtype=np.float64)
        q_w = self.word_vec.transform(texts)
        q_c = self.char_vec.transform(texts)
        sims_w = (q_w @ self._ref_word.T).toarray()
        sims_c = (q_c @ self._ref_char.T).toarray()
        sims = word_weight * sims_w + (1.0 - word_weight) * sims_c
        k_eff = min(int(k), sims.shape[1])
        if k_eff == 1:
            return np.max(sims, axis=1).astype(np.float64)
        top_k = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        return np.mean(top_k, axis=1).astype(np.float64)
