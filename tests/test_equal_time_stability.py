"""The stability of an equal-time run's chosen models (benchmarks/equal_time_stability.py)."""
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
import equal_time_stability as stability  # noqa: E402

from ex_fuzzy import rule_protocol  # noqa: E402
from ex_fuzzy.rule_import import as_rule_classifier  # noqa: E402


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    return X, (X[:, 1] + 0.5 * X[:, 2] > 0).astype(int)


def test_same_columns_agree_with_model_set_stability():
    X, y = _data()
    models = [as_rule_classifier(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[s::3], y[s::3]))
              for s in range(3)]
    expected = rule_protocol.model_set_stability(models, X)
    rows = stability.compare_models(models, [X] * 3)
    assert [list(row[:2]) for row in rows] == expected['pairs']
    for column, measure in enumerate(stability.MEASURES, 2):
        assert [row[column] for row in rows] == pytest.approx(expected[measure]['pairs'])


def test_models_on_reordered_columns_are_compared_on_the_same_samples():
    """The same tree on permuted columns is the same model once each is given its own encoding."""
    X, y = _data()
    order = [2, 0, 3, 1]
    tree = DecisionTreeClassifier(max_depth=3, random_state=0)
    first = as_rule_classifier(tree.fit(X, y))
    second = as_rule_classifier(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[:, order], y))
    own = stability.compare_models([first, second], [X, X[:, order]])[0]
    shared = stability.compare_models([first, second], [X, X])[0]
    assert own[2:] == pytest.approx((1.0, 1.0, 1.0))
    assert shared[3] < 0.9


def test_check_encoding_rejects_other_columns():
    X, y = _data()
    model = as_rule_classifier(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y))
    accuracy = float(np.mean(model.predict(X) == y))
    record = dict(task='t', method='m', repeat=0, fold=0, interpretability=dict(
        report_test=dict(predictive=dict(accuracy=accuracy)), report_test_subsampled=False))
    assert stability.check_encoding(record, model, X, y)
    with pytest.raises(stability.EncodingMismatch):
        stability.check_encoding(record, model, X[:, ::-1], y)
    record['interpretability']['report_test_subsampled'] = True
    assert not stability.check_encoding(record, model, X[:, ::-1], y)


def test_pair_means_split_by_repeat():
    def pair(a, b, value):
        return dict(a=a, b=b, prediction=value, spatial=value, spatial_weighted=value)

    means = stability.pair_means([pair([0, 0], [0, 1], 1.0), pair([0, 0], [1, 0], 0.0), pair([0, 1], [1, 0], 0.5)])
    assert means['all']['spatial'] == pytest.approx(0.5)
    assert means['within_repeat']['spatial'] == 1.0
    assert means['across_repeats']['spatial'] == 0.25


def test_reference_rows_are_fixed_and_capped():
    assert np.array_equal(stability.reference_rows(10, 20), np.arange(10))
    rows = stability.reference_rows(1000, 50)
    assert len(np.unique(rows)) == 50 and np.array_equal(rows, stability.reference_rows(1000, 50))
