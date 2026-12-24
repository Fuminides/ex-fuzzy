import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import ex_fuzzy as ef
from ex_fuzzy import rule_import, surrogate


@pytest.fixture(scope='module')
def problem():
    X, y = make_classification(n_samples=400, n_features=6, n_informative=4, random_state=0)
    X[:, 5] = (X[:, 5] > 0).astype(float) + 2 * (X[:, 5] > 1)  # a categorical column with codes 0, 1, 3
    black_box = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)
    return X, y, black_box


def test_munge_stays_near_the_data(problem):
    X = problem[0]
    rows = surrogate.munge(X, 301, categorical=[5], random_state=0)
    assert rows.shape == (301, X.shape[1])
    assert np.all(rows >= X.min(axis=0)) and np.all(rows <= X.max(axis=0))
    assert set(np.unique(rows[:, 5])) <= set(np.unique(X[:, 5]))  # categories are swapped, never invented
    np.testing.assert_array_equal(rows, surrogate.munge(X, 301, categorical=[5], random_state=0))
    assert not np.array_equal(rows, surrogate.munge(X, 301, categorical=[5], random_state=1))


def test_munge_without_swaps_copies_the_rows(problem):
    X = problem[0]
    rows = surrogate.munge(X, 50, swap_probability=0.0, random_state=0)
    assert all(np.any(np.all(np.isclose(X, row), axis=1)) for row in rows)


def test_gaussian_noise_keeps_categories_and_range(problem):
    X = problem[0]
    rows = surrogate.gaussian_noise(X, 200, spread=0.5, categorical=[5], random_state=0)
    assert rows.shape == (200, X.shape[1])
    assert set(np.unique(rows[:, 5])) <= set(np.unique(X[:, 5]))
    assert np.all(rows >= X.min(axis=0)) and np.all(rows <= X.max(axis=0))


def test_surrogate_is_a_rule_model_with_its_record(problem):
    X, _, black_box = problem
    model = ef.fit_rule_surrogate(black_box, X, categorical=[5], random_state=0)
    assert isinstance(model, rule_import.RuleBasedClassifier)
    assert set(model.fidelity_) == {'fit', 'holdout', 'synthetic'}
    assert model.fidelity_['holdout']['agreement'] > 0.7
    record = model.surrogate_record_
    json.dumps(record)  # plain values only
    assert record['n_fit'] == 300 and record['n_holdout'] == 100 and record['n_synthetic'] == 600
    assert record['black_box'].endswith('RandomForestClassifier') and record['learner'].endswith('FERL')
    assert record['data']['n_rows'] == 400 and len(record['data']['sha256']) == 64
    assert record['size']['n_rules'] == model.complexity()['n_rules']
    # The surrogate is a rule model like any other: the protocol reads it.
    assert ef.rule_report(model, X, black_box.predict(X), per_rule=False)['n_samples'] == 400


def test_the_seed_fixes_the_surrogate(problem):
    X, _, black_box = problem
    a = ef.fit_rule_surrogate(black_box, X, random_state=3)
    b = ef.fit_rule_surrogate(black_box, X, random_state=3)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.surrogate_record_['fidelity'] == b.surrogate_record_['fidelity']


def test_any_rule_learner_and_no_augmentation(problem):
    X, _, black_box = problem
    model = ef.fit_rule_surrogate(black_box, X, learner=DecisionTreeClassifier(max_leaf_nodes=8), augment=None,
                                  holdout=0.0, random_state=0)
    assert set(model.fidelity_) == {'fit'}
    assert model.surrogate_record_['n_synthetic'] == 0 and model.surrogate_record_['n_holdout'] == 0
    assert model.complexity()['n_rules'] == 8


def test_sampled_labels_follow_the_probabilities(problem):
    X, _, black_box = problem
    rng = np.random.default_rng(0)
    draws = np.array([surrogate._labels_of(black_box, X[:1], 'sample', rng)[0] for _ in range(2000)])
    p = black_box.predict_proba(X[:1])[0]
    assert abs(np.mean(draws == black_box.classes_[1]) - p[1]) < 0.05
    model = ef.fit_rule_surrogate(black_box, X, labels='sample', random_state=0)
    assert model.surrogate_record_['labels'] == 'sample'


@pytest.mark.parametrize('arguments', [dict(augment='smote'), dict(labels='soft'), dict(holdout=1.0),
                                       dict(categorical=[9])])
def test_bad_arguments(problem, arguments):
    X, _, black_box = problem
    with pytest.raises(ValueError):
        ef.fit_rule_surrogate(black_box, X, **arguments)
