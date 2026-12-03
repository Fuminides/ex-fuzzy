"""
Tests for the class probabilities of rule classifiers: ``softmax(share_weight * share + strength_weight *
beliefs)`` with fitted weights (ex_fuzzy._proba), in the genetic learner, Mine+Search and imported rule bases.
"""
import copy
import pickle

import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from ex_fuzzy import _proba
from ex_fuzzy import classifiers as clf
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import rule_import as ri


@pytest.fixture(scope='module')
def wine():
    X, y = load_wine(return_X_y=True)
    return train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)


@pytest.fixture(scope='module')
def genetic(wine):
    X_train, _, y_train, _ = wine
    return evf.BaseFuzzyRulesClassifier(nRules=10, nAnts=2).fit(X_train, y_train, n_gen=10, pop_size=20,
                                                               random_state=0)


def test_belief_probabilities():
    beliefs = np.array([[0.8, 0.2, 0.0], [0.0, 0.0, 0.0], [0.1, 0.1, 0.3]])
    priors = np.array([0.5, 0.3, 0.2])
    plain = _proba.belief_probabilities(beliefs, priors)
    shares = np.array([[0.8, 0.2, 0.0], [0.2, 0.2, 0.6]])
    np.testing.assert_allclose(plain, [shares[0], priors, shares[1]])
    weighted = _proba.belief_probabilities(beliefs, priors, weights=(2.0, 5.0))
    logits = 2.0 * shares + 5.0 * beliefs[[0, 2]]
    expected = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weighted[[0, 2]], expected)
    np.testing.assert_allclose(weighted[1], priors)
    assert np.all(weighted > 0)
    np.testing.assert_array_equal(np.argmax(weighted[[0, 2]], axis=1), np.argmax(beliefs[[0, 2]], axis=1))
    # Larger weights are surer of the same class; zero weights are uniform where rules fire.
    assert _proba.belief_probabilities(beliefs, priors, (20.0, 50.0))[0, 0] > weighted[0, 0]
    np.testing.assert_allclose(_proba.belief_probabilities(beliefs, priors, (0.0, 0.0))[[0, 2]], 1 / 3)
    np.testing.assert_allclose(_proba.belief_probabilities(beliefs, None, (1.0, 1.0))[1], 1 / 3)


def test_fit_belief_weights_recovers_the_weights_of_the_data():
    rng = np.random.default_rng(0)
    beliefs = rng.random((40_000, 3))
    probabilities = _proba.belief_probabilities(beliefs, None, weights=(2.0, 5.0))
    y = (rng.random((len(beliefs), 1)) > probabilities.cumsum(axis=1)).sum(axis=1)
    np.testing.assert_allclose(_proba.fit_belief_weights(beliefs, y), (2.0, 5.0), rtol=0.1)
    # Samples that fire no rule do not take part.
    padded = np.vstack([beliefs, np.zeros((5_000, 3))])
    labels = np.concatenate([y, np.zeros(5_000, dtype=int)])
    np.testing.assert_allclose(_proba.fit_belief_weights(padded, labels), _proba.fit_belief_weights(beliefs, y))


def test_fit_belief_weights_on_separable_or_empty_data():
    beliefs = np.eye(3)[np.repeat(np.arange(3), 50)]
    y = np.repeat(np.arange(3), 50)
    weights = _proba.fit_belief_weights(beliefs, y)
    top = _proba.belief_probabilities(beliefs, None, weights).max(axis=1)
    # The Laplace correction keeps the probabilities of perfectly separated data below 1.
    assert 0.95 < top.min() and top.max() < 1.0 - 1e-6
    assert _proba.fit_belief_weights(np.zeros((4, 2)), np.array([0, 1, 0, 1])) == (1.0, 0.0)
    with pytest.raises(ValueError):
        _proba.fit_belief_weights(beliefs, y[:-1])
    with pytest.raises(ValueError):
        _proba.fit_belief_weights(beliefs, y + 1)


def test_genetic_probabilities_have_fitted_weights(genetic, wine):
    _, X_test, _, y_test = wine
    weights = genetic.rule_base.proba_weights
    assert len(weights) == 2 and all(np.isfinite(weights)) and min(weights) >= 0 < max(weights)
    beliefs = genetic.predict_membership_class(X_test)
    proba = genetic.predict_proba(X_test)
    covered = beliefs.sum(axis=1) > 0
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba[covered] > 0)
    np.testing.assert_array_equal(np.argmax(proba[covered], axis=1), np.argmax(beliefs[covered], axis=1))
    np.testing.assert_allclose(proba[~covered], np.tile(genetic.rule_base.class_priors, (np.sum(~covered), 1)))
    # The plain division puts 0 on classes without a firing rule; the weights do better.
    plain = _proba.belief_probabilities(beliefs, genetic.rule_base.class_priors)
    assert log_loss(y_test, proba, labels=[0, 1, 2]) < log_loss(y_test, plain, labels=[0, 1, 2])


def test_imported_rule_base_shares_the_probabilities(genetic, wine):
    _, X_test, _, _ = wine
    imported = ri.as_rule_classifier(genetic)
    np.testing.assert_allclose(imported.predict_proba(X_test), genetic.predict_proba(X_test))
    loaded = ri.load_rule_classifier(ri.save_rule_classifier(imported))
    assert loaded.rule_base.proba_weights == genetic.rule_base.proba_weights
    np.testing.assert_allclose(loaded.predict_proba(X_test), genetic.predict_proba(X_test))
    assert copy.deepcopy(genetic.rule_base).proba_weights == genetic.rule_base.proba_weights
    assert genetic.rule_base.copy().proba_weights == genetic.rule_base.proba_weights
    assert pickle.loads(pickle.dumps(genetic)).rule_base.proba_weights == genetic.rule_base.proba_weights


def test_calibrate_proba_changes_confidence_not_predictions(genetic, wine):
    X_train, X_test, y_train, y_test = wine
    model = copy.deepcopy(genetic)
    labels = model.predict(X_test)
    model.calibrate_proba(X_test, y_test)
    np.testing.assert_allclose(model.rule_base.proba_weights,
                               _proba.fit_belief_weights(model.predict_membership_class(X_test), y_test))
    np.testing.assert_array_equal(model.predict(X_test), labels)
    with pytest.raises(ValueError, match='not among the classes'):
        model.calibrate_proba(X_test, y_test + 10)


def test_a_rule_base_without_weights_keeps_the_plain_division(genetic, wine):
    _, X_test, _, _ = wine
    model = copy.deepcopy(genetic)
    model.rule_base.proba_weights = None
    beliefs = model.predict_membership_class(X_test)
    np.testing.assert_allclose(model.predict_proba(X_test),
                               _proba.belief_probabilities(beliefs, model.rule_base.class_priors))


def test_every_pareto_solution_has_its_own_weights(wine):
    X_train, X_test, y_train, _ = wine
    model = evf.BaseFuzzyRulesClassifier(nRules=10, nAnts=3, n_gen=10, pop_size=20, patience=None,
                                         random_state=3, algorithm='nsga2').fit(X_train, y_train)
    for solution in model.pareto_front_:
        assert max(solution['rule_base'].proba_weights) > 0
    model.select_pareto_solution(-1)
    beliefs = model.predict_membership_class(X_test)
    np.testing.assert_allclose(model.predict_proba(X_test), _proba.belief_probabilities(
        beliefs, model.rule_base.class_priors, model.pareto_front_[-1]['rule_base'].proba_weights))


def test_mine_and_search_probabilities(wine):
    X_train, X_test, y_train, y_test = wine
    model = clf.FuzzyRulesClassifier(n_gen=10, pop_size=20, random_state=0).fit(X_train, y_train)
    assert all(np.isfinite(model.proba_weights_)) and max(model.proba_weights_) > 0
    scores = model._scores(X_test)
    proba = model.predict_proba(X_test)
    covered = scores.sum(axis=1) > 0
    assert np.all(proba[covered] > 0)
    np.testing.assert_array_equal(model.classes_[np.argmax(proba[covered], axis=1)], model.predict(X_test)[covered])
    plain = _proba.belief_probabilities(scores, model.class_prior_)
    assert log_loss(y_test, proba, labels=model.classes_) < log_loss(y_test, plain, labels=model.classes_)
    labels = model.predict(X_test)
    model.calibrate_proba(X_test, y_test)
    np.testing.assert_array_equal(model.predict(X_test), labels)
    # A model pickled before the weights existed divides the scores by their sum.
    del model.proba_weights_
    np.testing.assert_allclose(model.predict_proba(X_test), plain)
