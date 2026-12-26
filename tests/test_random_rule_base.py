"""
Tests for ex_fuzzy.rule_protocol.random_rule_base: a rule model of the same shape with random conditions.
"""
import json

import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier

import ex_fuzzy
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


@pytest.fixture(scope='module')
def wine():
    return load_wine(return_X_y=True)


@pytest.fixture(scope='module')
def tree(wine):
    X, y = wine
    return DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[::2], y[::2])


def _conditions(model) -> list:
    """The ``(consequent, sorted (feature, code) pairs)`` of every rule, in rule-base order."""
    out = []
    for consequent, base in enumerate(model.rule_base.get_rulebases()):
        for rule in base.get_rules():
            features, codes = rule.used_antecedents()
            out.append((consequent, tuple(sorted(zip(map(int, features), map(int, codes))))))
    return out


def _lengths_per_class(model) -> list:
    return sorted((consequent, len(conditions)) for consequent, conditions in _conditions(model))


def test_shape_is_kept_and_conditions_are_redrawn(wine, tree):
    X, _ = wine
    model = ri.as_rule_classifier(tree)
    randomised = rp.random_rule_base(model, random_state=0)
    assert isinstance(randomised, ri.RuleBasedClassifier)
    assert randomised.random_attempts_ >= 0
    # Same rules per class and the same lengths; same variables; same labels.
    assert _lengths_per_class(randomised) == _lengths_per_class(model)
    assert (ex_fuzzy.persistence.save_fuzzy_variables(randomised.rule_base.antecedents)
            == ex_fuzzy.persistence.save_fuzzy_variables(model.rule_base.antecedents))
    np.testing.assert_array_equal(randomised.classes_, model.classes_)
    # The conditions are new: distinct within a rule, distinct between rules, and not those of the model.
    drawn = _conditions(randomised)
    for _, conditions in drawn:
        assert len({feature for feature, _ in conditions}) == len(conditions)
    assert len({conditions for _, conditions in drawn}) == len(drawn)
    assert drawn != _conditions(model)
    assert randomised.predict(X).shape == (len(X),)


def test_draws_follow_the_seed(tree):
    first = _conditions(rp.random_rule_base(tree, random_state=3))
    assert first == _conditions(rp.random_rule_base(tree, random_state=3))
    assert first != _conditions(rp.random_rule_base(tree, random_state=4))
    rng = np.random.default_rng(0)
    assert _conditions(rp.random_rule_base(tree, random_state=rng)) != _conditions(rp.random_rule_base(tree, random_state=rng))


def test_terms_that_hold_everywhere_are_never_drawn(wine):
    X, y = wine
    # One-vs-rest members of trees on different features: each member's variables hold the (-inf, inf)
    # placeholder for the features it does not split on.
    model = ri.as_rule_classifier(OneVsRestClassifier(DecisionTreeClassifier(max_depth=2, random_state=0)).fit(X, y))
    for seed in range(5):
        randomised = rp.random_rule_base(model, random_state=seed)
        assert isinstance(randomised, ri.OneVsRestRuleClassifier)
        for member, original in zip(randomised.members, model.members):
            member = ri.as_rule_classifier(member)
            assert _lengths_per_class(member) == _lengths_per_class(ri.as_rule_classifier(original))
            terms = [list(variable) for variable in member.rule_base.antecedents]
            for _, conditions in _conditions(member):
                for feature, code in conditions:
                    degrees = np.asarray(terms[feature][code].membership(rp._EVERYWHERE), dtype=float)
                    assert not np.all(degrees >= 1.0)


def test_additive_model_keeps_its_weights(wine):
    X, y = wine
    boosted = GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X, y)
    model = ri.as_rule_classifier(boosted)
    randomised = rp.random_rule_base(model, random_state=0)
    np.testing.assert_array_equal(randomised.mixture.coef_, model.mixture.coef_)
    np.testing.assert_array_equal(randomised.mixture.intercept_, model.mixture.intercept_)
    assert _lengths_per_class(randomised) == _lengths_per_class(model)
    assert randomised.predict_proba(X).shape == model.predict_proba(X).shape


def test_native_fuzzy_model_keeps_its_variables_and_rule_scores(wine):
    X, y = wine
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    native = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, linguistic_variables=partitions)
    native.fit(X, y, n_gen=3, pop_size=10, random_state=0)
    model = ri.as_rule_classifier(native)
    randomised = rp.random_rule_base(model, random_state=0)
    assert _lengths_per_class(randomised) == _lengths_per_class(model)
    scores = [float(np.mean(rule.score)) for rule in model.rule_base.get_rules()]
    assert [float(np.mean(rule.score)) for rule in randomised.rule_base.get_rules()] == scores
    assert randomised.rule_base.fuzzy_type() == fs.FUZZY_SETS.t1


def test_a_learned_tree_has_more_evidence_than_its_random_rule_bases(wine, tree):
    X, y = wine
    observed = rp.rule_evidence(tree, X[1::2], y[1::2])['share_significant']
    random = [rp.rule_evidence(rp.random_rule_base(tree, random_state=seed), X[1::2], y[1::2])['share_significant']
              for seed in range(10)]
    assert observed > np.mean(random)
    assert observed >= 0.5


def test_saved_random_base_round_trips(tree):
    randomised = rp.random_rule_base(tree, random_state=0)
    text = ri.save_rule_classifier(randomised)
    assert _conditions(ri.load_rule_classifier(text)) == _conditions(randomised)
    assert json.loads(text)['format'] == 'ex_fuzzy.rule_classifier'


def test_bad_arguments(tree):
    with pytest.raises(ValueError, match='max_attempts'):
        rp.random_rule_base(tree, max_attempts=0)
    with pytest.raises(TypeError):
        rp.random_rule_base(object())


def test_exported_at_the_top_level():
    assert ex_fuzzy.random_rule_base is rp.random_rule_base
    assert rl.MasterRuleBase is not None


def test_vocabulary_and_other_variables(wine, tree):
    X, y = wine
    # An exact tree's variables hold the intervals of its leaves, each used by some rule.
    vocabulary = rp.random_rule_vocabulary(tree)
    assert vocabulary['n_conditions_new'] == 0
    assert vocabulary['n_conditions_used'] == vocabulary['n_conditions_available']
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    native = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, linguistic_variables=partitions)
    native.fit(X, y, n_gen=3, pop_size=10, random_state=0)
    vocabulary = rp.random_rule_vocabulary(native)
    assert 0 < vocabulary['n_conditions_new'] < vocabulary['n_conditions_available']
    assert vocabulary['n_conditions_used'] + vocabulary['n_conditions_new'] == vocabulary['n_conditions_available']

    # A rule form that holds only the terms its rules use: the random bases can only reassign those conditions.
    ferl = ri.as_rule_classifier(ex_fuzzy.FERL(random_state=0).fit(X, y))
    assert rp.random_rule_vocabulary(ferl)['n_conditions_new'] == 0
    own = {c for _, conditions in _conditions(ferl) for c in conditions}
    assert {c for _, conditions in _conditions(rp.random_rule_base(ferl, random_state=0)) for c in conditions} <= own

    # Terms drawn from other variables: the rule base holds those, and the rules use them.
    other = rp.random_rule_vocabulary(ferl, partitions)
    assert other['n_conditions_new'] == other['n_conditions_available'] >= 2 * X.shape[1]
    randomised = rp.random_rule_base(ferl, random_state=0, variables=partitions)
    assert (ex_fuzzy.persistence.save_fuzzy_variables(randomised.rule_base.antecedents)
            == ex_fuzzy.persistence.save_fuzzy_variables(partitions))
    assert _lengths_per_class(randomised) == _lengths_per_class(ferl)
    np.testing.assert_array_equal(randomised.mixture.coef_, ferl.mixture.coef_)
    assert randomised.predict(X).shape == (len(X),)
    with pytest.raises(ValueError, match='features'):
        rp.random_rule_base(ferl, variables=partitions[:-1])
    with pytest.raises(ValueError, match='type'):
        rp.random_rule_base(ferl, variables=utils.construct_partitions(X, fs.FUZZY_SETS.t2))
