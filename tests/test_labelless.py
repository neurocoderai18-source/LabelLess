import numpy as np
import pytest
from sklearn import metrics
from sklearn.semi_supervised import LabelSpreading

from labelless.active_learning import STRATEGIES, query
from labelless.dataset import balanced, data
from labelless.graph import distances, graph, normalise, similarity
from labelless.metrics import report
from labelless.model import encode, extend, probabilities, spread
from labelless.optimisation import loss, validate


def test_geometry():
    x = np.array([[0, 0], [3, 4], [0, 4]])
    d = distances(x)
    np.testing.assert_array_equal(d, [[0, 25, 16], [25, 0, 9], [16, 9, 0]])
    np.testing.assert_array_equal(d, d.T)
    w = similarity(d, np.log(2) / 25)
    assert w[0, 1] == pytest.approx(0.5)
    assert not w.diagonal().any()
    np.testing.assert_allclose(distances(x[:1], x), d[:1])


def test_path_and_isolate():
    w = np.array([[0.0, 2, 0, 0], [2, 0, 2, 0], [0, 2, 0, 0], [0, 0, 0, 0]])
    s, degree = normalise(w.copy())
    np.testing.assert_array_equal(degree, [2, 4, 2, 0])
    np.testing.assert_allclose(s, w / np.sqrt(8))
    f, _ = spread(s, np.array([0, -1, 1, -1]))
    assert not f[3].any()
    with pytest.raises(ValueError):
        probabilities(f)


def test_fixed_point():
    s = graph(distances(np.arange(5)[:, None]), 0.3)
    labels = np.array([1, -1, -1, -1, 2])
    y = encode(labels)
    assert y.sum() == 2 and y[0, 1] == y[4, 2] == 1
    f, h = spread(s, labels, tol=1e-11)
    assert h[-1] < 1e-11 <= h[-2]
    np.testing.assert_allclose(
        f, np.linalg.solve(np.eye(5) - 0.8 * s, 0.2 * y), atol=1e-10
    )
    with pytest.raises(RuntimeError):
        spread(s, labels, limit=1)


@pytest.mark.parametrize("bad", [[1, -2], [10, -1], [-1, -1], [0.1, 1]])
def test_bad_labels(bad):
    with pytest.raises(ValueError):
        encode(np.array(bad))


def test_split_and_selection():
    x, test, y, _ = data(True)
    assert (len(x), len(test)) == (1437, 360)
    assert set(map(tuple, x)).isdisjoint(map(tuple, test))
    labels, groups = balanced(y, 50, 42)
    np.testing.assert_array_equal(groups, balanced(y, 50, 42)[1])
    assert np.unique(groups).size == 50 and (labels < 0).sum() == 1387
    assert (labels[groups] == np.arange(10)[:, None]).all()
    assert (labels[labels >= 0] == y[labels >= 0]).all()


def test_validation_masks(monkeypatch):
    labels = np.repeat(np.arange(10), 5)
    groups = np.arange(50).reshape(10, 5)
    seen = []

    def inspect(s, train, **kwargs):
        assert (train >= 0).sum() == 40
        seen.extend(np.flatnonzero(train < 0))
        return np.ones((50, 10)), [1]

    monkeypatch.setattr("labelless.optimisation.spread", inspect)
    result = validate(np.eye(50), labels, groups)
    assert sorted(seen) == list(range(50))
    assert result["loss"] == pytest.approx(np.log(10))


def test_metrics():
    y = np.array([0, 1, 1, 2, 2, 2])
    p = np.array([0, 1, 0, 1, 0, 0])
    r = report(y, p)
    assert r["accuracy"] == metrics.accuracy_score(y, p)
    np.testing.assert_array_equal(
        r["confusion"], metrics.confusion_matrix(y, p, labels=range(10))
    )
    for avg in [None, "macro", "weighted"]:
        ref = metrics.precision_recall_fscore_support(
            y, p, labels=range(10), average=avg, zero_division=0
        )
        np.testing.assert_allclose(r[avg or "per_class"], np.array(ref[:3]).T)
    q = probabilities(np.arange(1, 61).reshape(6, 10))
    assert loss(q, y) == pytest.approx(metrics.log_loss(y, q, labels=range(10)))


@pytest.mark.parametrize("method", STRATEGIES)
def test_queries(method):
    x = np.arange(16, dtype=float)[:, None]
    known = np.arange(16) < 2
    d = distances(x)
    p = np.tile([0.9, 0.1], (16, 1))
    p[8] = 0.5
    for i in range(4):
        ids = query(method, d, p, known, np.random.default_rng(4), 3)
        assert len(set(ids)) == 3 and not known[ids].any()
        if i == 0 and method != "Random":
            assert ids[0] == (15 if method == "Diversity" else 8)
        known[ids] = True


def test_independent_model():
    x, test, y, _ = data(True)
    x = x[:120]
    labels, _ = balanced(y[:120], 20, 7)
    ref = LabelSpreading(alpha=0.8, gamma=0.006, tol=1e-9, max_iter=1000).fit(x, labels)
    f, _ = spread(graph(distances(x), 0.006), labels, tol=1e-9)
    np.testing.assert_allclose(probabilities(f), ref.label_distributions_, atol=1e-8)
    np.testing.assert_allclose(
        extend(test[:12], x, f, 0.006), ref.predict_proba(test[:12]), atol=1e-8
    )
