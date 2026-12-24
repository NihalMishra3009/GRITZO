"""Unsupervised TF-IDF centroid similarity and ambiguity diagnostics."""

from __future__ import annotations

from typing import Any


def analyze_intent_similarity(
    texts: list[str],
    labels: list[str],
    label_names: list[str],
    *,
    top_k_heatmap: int = 20,
) -> tuple[dict[str, Any], Any, list[str]]:
    """Compute unsupervised TF-IDF centroid cosine similarity (no model training)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    matrix = vec.fit_transform(texts)

    label_to_idx = {name: idx for idx, name in enumerate(label_names)}
    y = np.array([label_to_idx[lbl] for lbl in labels], dtype=int)

    centroids = []
    for cls_idx in range(len(label_names)):
        centroid = np.asarray(matrix[y == cls_idx].mean(axis=0))
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        centroids.append(centroid.ravel())

    centroid_mat = np.vstack(centroids)
    sim_mat = cosine_similarity(centroid_mat)
    n_cls = len(label_names)

    pairs: list[dict[str, Any]] = []
    for i in range(n_cls):
        for j in range(i + 1, n_cls):
            pairs.append(
                {
                    "intent_a": label_names[i],
                    "intent_b": label_names[j],
                    "cosine_similarity": round(float(sim_mat[i, j]), 4),
                }
            )
    pairs.sort(key=lambda item: -item["cosine_similarity"])

    # Pure geometric margin: similarity to own centroid vs closest other centroid.
    doc_sims = matrix @ centroid_mat.T
    if not isinstance(doc_sims, np.ndarray):
        doc_sims = doc_sims.toarray()

    ambiguous: list[dict[str, Any]] = []
    closer_to_other_count = 0
    for text, true_cls, row_sims in zip(texts, y, doc_sims, strict=True):
        own_sim = float(row_sims[true_cls])
        other_sims = row_sims.copy()
        other_sims[true_cls] = -1.0
        best_other_cls = int(other_sims.argmax())
        best_other_sim = float(other_sims[best_other_cls])
        margin = own_sim - best_other_sim
        if margin < 0:
            closer_to_other_count += 1
        ambiguous.append(
            {
                "text": text,
                "label_name": label_names[true_cls],
                "nearest_other_intent": label_names[best_other_cls],
                "own_centroid_sim": round(own_sim, 4),
                "other_centroid_sim": round(best_other_sim, 4),
                "margin": round(margin, 4),
            }
        )
    ambiguous.sort(key=lambda item: item["margin"])

    max_other = []
    for i in range(n_cls):
        row = sim_mat[i].copy()
        row[i] = -1.0
        max_other.append((float(row.max()), i))
    max_other.sort(reverse=True)

    k = min(top_k_heatmap, n_cls)
    top_indices = [idx for _, idx in max_other[:k]]
    sub_mat = sim_mat[np.ix_(top_indices, top_indices)]
    sub_labels = [label_names[idx] for idx in top_indices]

    off_diag = sim_mat[np.triu_indices(n_cls, k=1)]
    summary = {
        "top_25_similar_intent_pairs": pairs[:25],
        "messages_closer_to_other_centroid": closer_to_other_count,
        "messages_closer_to_other_pct": round(100.0 * closer_to_other_count / len(texts), 2),
        "most_ambiguous_examples": ambiguous[:25],
        "pairwise_similarity_summary": {
            "mean_off_diag": round(float(off_diag.mean()), 4) if len(off_diag) else 0.0,
            "max_off_diag": round(float(off_diag.max()), 4) if len(off_diag) else 0.0,
            "pairs_above_0_5": sum(1 for p in pairs if p["cosine_similarity"] >= 0.5),
            "pairs_above_0_6": sum(1 for p in pairs if p["cosine_similarity"] >= 0.6),
            "pairs_above_0_7": sum(1 for p in pairs if p["cosine_similarity"] >= 0.7),
        },
    }
    return summary, sub_mat, sub_labels
