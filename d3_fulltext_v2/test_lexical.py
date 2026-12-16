"""Standalone synthetic cross-fitting tests."""
import numpy as np

from lexical import lexical_scores, _folds, _predict


def main():
    keys = [f"h{i}" for i in range(32) for _ in range(2)]
    y = np.asarray([0, 1] * 32)
    texts = [f"这是某条微博的第{i//2}份正文" + "中" * 75 + ("造谣转发" if v else "新闻消息")
             for i, v in enumerate(y)]
    features = lexical_scores(texts, y, keys)
    assert features.shape == (64,) and features.dtype == np.float32
    assert np.isfinite(features).all() and abs(features).max() <= 5
    assert np.all((features > 0) == y)
    k, f = _folds(keys, len(y), 123)
    assert k == 5 and (f[::2] == f[1::2]).all()
    other = ["新闻消息", "造谣转发", texts[0], texts[1], "测试集添加样本"]
    extra = ["x", "y", keys[0], keys[1], "z"]
    result = lexical_scores(texts + other, y, keys + extra)
    np.testing.assert_array_equal(result[:len(y)], features)
    np.testing.assert_array_equal(result[-3:-1], features[:2])
    perm = lexical_scores(texts + other[::-1], y, keys + extra[::-1])
    np.testing.assert_array_equal(perm[len(y):][::-1], result[len(y):])
    # Perturb the rest of test while preserving 2 queries.
    smaller = lexical_scores(texts + other[:2], y, keys + extra[:2])
    np.testing.assert_array_equal(smaller, result[:-3])
    expected = []
    for fold in range(k):
        train = f != fold
        expected.append(_predict(np.array(texts)[train], y[train], other[:2], 123))
    np.testing.assert_allclose(result[-5:-3], np.mean(expected, axis=0), atol=1e-7)
    # Flip the whole group's labels. Neither its own nor its test copies' scores may change.
    changed = y.copy()
    changed[:2] = 1 - changed[:2]
    diff = lexical_scores(texts + other, changed, keys + extra)
    np.testing.assert_array_equal(diff[[0,1,-3,-2]], result[[0,1,-3,-2]])
    # Changing a held-out document cannot affect a same-prefix query via IDF.
    text_b = list(texts)
    text_b[1] = "新闻消息" * 25
    changed = lexical_scores(text_b + other, y, keys + extra)
    np.testing.assert_array_equal(changed[[0,-3,-2]], result[[0,-3,-2]])
    # Degenerate folds and no vocabulary.
    assert not lexical_scores([""] * 64, y, keys).any()
    assert not lexical_scores(texts, [1] * 64, keys).any()
    assert not lexical_scores(texts, y, ["A"] * 64).any()
    assert not lexical_scores(["a","b","c","d"], [1, 0, 1, 0], ["x","y","z","w"]).any()
    assert lexical_scores([], [], []).shape == (0,)
    for args in [(["a"], [1,0], ["a"]), (["a"], [2], ["a"]), (["a"], [], [])]:
        try:
            lexical_scores(*args)
        except ValueError:
            continue
        raise RuntimeError(args)
    print("PASS: full-post signal, heldout prefixes and test copies, test invariance, unseen fold average, label and IDF isolation, degenerate cases")


if __name__ == "__main__":
    main()
