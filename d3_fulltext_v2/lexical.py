"""Cross-fitted full-post character n-grams. Positive scores favor Fake=1."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def _folds(keys, n_train, seed):
    # Decide membership before considering any labels. Balance sample counts,
    # breaking group-size ties by seeded permutation, independent of CSV order.
    counts = Counter(keys[:n_train])
    k = min(5, len(counts))
    order = sorted(counts)
    np.random.default_rng(seed).shuffle(order)
    sizes = np.zeros(k, dtype=np.int64)
    assignment = {}
    for key in sorted(order, key=counts.get, reverse=True):
        fold = int(sizes.argmin())
        assignment[key] = fold
        sizes[fold] += counts[key]
    return k, np.asarray([assignment.get(key, -1) for key in keys], dtype=np.int32)


def _predict(fit_docs, fit_labels, query_docs, seed):
    if np.unique(fit_labels).size < 2:
        return np.zeros(len(query_docs))
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True,
                            min_df=2, max_features=120000, dtype=np.float32)
    try:
        x = tfidf.fit_transform(fit_docs)
    except ValueError as exc:
        if not any(s in str(exc).lower() for s in ("empty vocabulary", "no terms remain")):
            raise
        return np.zeros(len(query_docs))
    model = LogisticRegression(solver="liblinear", random_state=seed, max_iter=300)
    model.fit(x, fit_labels)
    return model.decision_function(tfidf.transform(query_docs))


def lexical_scores(texts, labels_train, group_keys, seed=123):
    """Return one signed score per post, in train then test order.

    group_keys holds a hash of the visible prefix for each row. A training row
    and any test rows sharing its prefix use the one model that excluded the
    entire prefix group. Other test rows average all fold decision scores.
    Keys never enter the classifier. Each model fits its vocabulary, IDF and
    weights only on the remaining training rows. Empty-vocabulary, one-class
    or unsplittable cases contribute neutral zeros.
    """
    docs = np.asarray(texts, dtype=object)
    y = np.asarray(labels_train)
    keys = list(group_keys)
    if docs.ndim != 1 or not all(isinstance(t, str) for t in docs):
        raise ValueError("texts must contain one string per post")
    if len(keys) != len(docs) or not all(isinstance(s, str) and s for s in keys):
        raise ValueError("Expected a nonempty prefix hash per post")
    if y.ndim != 1 or len(y) > len(docs) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected only the binary training labels")
    n = len(y)
    k, folds = _folds(keys, n, seed)
    if k < 2:
        return np.zeros(len(docs), dtype=np.float32)
    out = np.zeros(len(docs), dtype=np.float64)
    for f in range(k):
        fit = folds[:n] != f
        query = (folds == f) | (folds == -1)
        out[query] += _predict(docs[:n][fit], y[fit], docs[query], seed)
    out[folds == -1] /= k
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite full-text score")
    return np.clip(out, -5., 5.).astype(np.float32)
