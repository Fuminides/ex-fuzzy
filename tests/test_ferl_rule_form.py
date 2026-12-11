"""Exact rule forms of FERL and DeepFERL, and the fuzzy sets they need (ramp, support and product sets)."""
import numpy as np
import pytest
from sklearn.datasets import load_wine

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import persistence
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp
from ex_fuzzy.ferl import FERL, LearnedRampSet
from ex_fuzzy.ferl_deep import DeepFERL, _ramp


@pytest.fixture(scope='module')
def wine():
    X, y = load_wine(return_X_y=True)
    names = np.array(['barolo', 'grignolino', 'barbera'])[y]
    order = np.random.default_rng(0).permutation(len(y))
    train, test = order[:120], order[120:]
    # Test samples beyond the training range too: the rule form must not clip what FERL does not clip.
    X_test = np.vstack([X[test], X[test] * 3.0, X[test] - 5.0 * X.std(axis=0)])
    return X[train], names[train], X_test


@pytest.fixture(scope='module')
def band():
    """One feature, the middle class between two others: a path has to test the feature twice."""
    x = np.random.default_rng(1).uniform(0, 10, 400)
    y = np.where(x < 3.5, 0, np.where(x < 6.5, 1, 2))
    return x[:, None], y


def _agrees(model, rule_form, X):
    np.testing.assert_allclose(rule_form.predict_proba(X), model.predict_proba(X), rtol=0, atol=1e-12)
    assert np.array_equal(rule_form.predict(X), model.predict(X))


def test_ramp_and_support_sets_compute_the_ferl_formulas():
    x = np.linspace(-4, 6, 101)
    for direction in ('below', 'above'):
        ramp = fs.rampFS('r', 1.25, 0.8, direction)
        assert np.array_equal(ramp.membership(x), LearnedRampSet(1.25, 0.8, direction).membership(x))
    assert np.array_equal(fs.rampFS('r', 1.25, 0.8).membership(x), _ramp(x, 1.25, 0.8))
    low, high, margin = -1.0, 2.0, 0.7
    gate = (np.clip((x - (low - margin)) / margin, 0.0, 1.0)
            * np.clip(((high + margin) - x) / margin, 0.0, 1.0))
    assert np.array_equal(fs.supportFS('s', low, high, margin).membership(x), gate)
    assert fs.rampFS('r', 0.0, 1.0).membership(-1.0) == 1.0 and fs.rampFS('r', 0.0, 1.0, 'above')(0.0) == 0.5
    with pytest.raises(ValueError):
        fs.rampFS('r', 0.0, 0.0)
    with pytest.raises(ValueError):
        fs.rampFS('r', 0.0, 1.0, 'left')
    with pytest.raises(ValueError):
        fs.supportFS('s', 2.0, 1.0, 0.5)
    with pytest.raises(ValueError):
        fs.supportFS('s', 0.0, 1.0, 0.0)


def test_product_sets_multiply_their_factors_on_raw_values():
    x = np.array([-2.0, 0.25, 0.5, 0.9, 3.0])
    trapezoid = fs.FS('mid', [0.0, 0.2, 0.6, 1.0], [0.0, 1.0])
    ramp = fs.rampFS('below 0.5', 0.5, 0.3)
    product = fs.productFS('mid and below 0.5', [trapezoid, ramp])
    assert np.array_equal(product.membership(x), trapezoid.membership(x) * ramp.membership(x))
    alone = fs.productFS('mid', [trapezoid])
    variable = fs.fuzzyVariable('v', [alone])
    # The variable does not clip to the trapezoid's domain: values outside it keep their own membership.
    assert np.array_equal(np.asarray(variable(x))[0], trapezoid.membership(x))
    nested = fs.productFS('n', [product, fs.supportFS('s', 0.0, 1.0, 0.1)])
    assert len(nested.factors) == 3 and nested.domain is None and nested.shape() == 'product'
    with pytest.raises(ValueError):
        fs.productFS('empty', [])
    with pytest.raises(ValueError):
        fs.productFS('t2', [fs.IVFS('iv', [0, 1, 2, 3], [0.5, 1, 2, 2.5], [0, 4], 0.8)])


def test_new_sets_round_trip_exactly_through_the_text_format():
    factors = [fs.FS('t', [0.1, 0.2, 0.7, 0.9], [0.0, 1.0]), fs.triangularFS('tri', [0.0, 0.5, 0.5, 1.0], [0.0, 1.0]),
               fs.gaussianFS('g', [0.3, 1 / 3], [0.0, 1.0]), fs.intervalFS('i', -np.inf, 0.8),
               fs.rampFS('r', 0.1 + 0.2, 0.05), fs.supportFS('s', 0.0, 1 / 7, 0.01)]
    variable = fs.fuzzyVariable('v', [fs.productFS('all of them', factors), fs.rampFS('above 0.3', 0.3, 0.1, 'above'),
                                      fs.supportFS('within', -1.0, 1.0, 0.25), fs.intervalFS('<= 1', -np.inf, 1.0),
                                      fs.productFS('category 2', [fs.categoricalFS('c', 2.0)])])
    text = persistence.save_fuzzy_variables([variable])
    loaded = persistence.load_fuzzy_variables(text)[0]
    x = np.array([-1.5, 0.0, 0.3, 1 / 7, 0.75, 2.0])
    assert [term.name for term in loaded.linguistic_variables] == [term.name for term in variable.linguistic_variables]
    assert np.array_equal(np.asarray(loaded(x)), np.asarray(variable(x)))
    assert persistence.save_fuzzy_variables([loaded]) == text
    with pytest.raises(ValueError, match='numeric categories'):
        persistence.save_fuzzy_variables([fs.fuzzyVariable('w', [fs.productFS('a', [fs.categoricalFS('a', 'red')])])])
    mixed = fs.fuzzyVariable('m', [fs.rampFS('r', 0.0, 1.0), fs.FS('t', [0, 1, 2, 3], [0, 3])])
    with pytest.raises(ValueError, match='mixes'):
        persistence.save_fuzzy_variables([mixed])


def test_additive_fuzzy_rules_merge_equal_conditions_and_keep_the_bias():
    low = fs.rampFS('low', 0.0, 1.0)
    rules = [({0: low}, [1.0, 0.0]), ({0: fs.rampFS('also low', 0.0, 1.0)}, [0.0, 2.0]),
             ({1: fs.rampFS('high', 0.0, 1.0, 'above')}, [0.0, 1.0]), ({}, [0.5, 0.5])]
    model = ri.additive_fuzzy_rule_classifier(rules, 2, classes=np.array(['a', 'b']), link='softmax')
    assert len(model.rule_base.get_rules()) == 2
    np.testing.assert_allclose(model.mixture.intercept_, [0.5, 0.5])
    X = np.array([[-2.0, 3.0], [2.0, -3.0]])
    firing_low, firing_high = low.membership(X[:, 0]), fs.rampFS('h', 0.0, 1.0, 'above').membership(X[:, 1])
    expected = np.column_stack([0.5 + firing_low, 0.5 + 2.0 * firing_low + firing_high])
    np.testing.assert_allclose(model.decision_scores(X), expected)
    with pytest.raises(ValueError, match='weights of shape'):
        ri.additive_fuzzy_rule_classifier([({0: low}, [1.0, 0.0, 0.0])], 1, classes=[0, 1])
    with pytest.raises(ValueError, match='outside'):
        ri.additive_fuzzy_rule_classifier([({3: low}, [1.0, 0.0])], 2)
    named = ri.additive_fuzzy_rule_classifier([({0: fs.rampFS('cut', 0.0, 1.0)}, [1.0, 0.0]),
                                               ({0: fs.rampFS('cut', 5.0, 1.0)}, [0.0, 1.0])], 1)
    assert [term.name for term in named.rule_base.antecedents[0].linguistic_variables] == ['cut', 'cut #2']


@pytest.mark.parametrize('settings', [
    (dict(partition='quantile', max_rules=20, max_depth=5, min_improvement=0.01), dict(patience=3)),
    (dict(partition='mdlp', max_rules=20, max_depth=4), dict(patience=3)),
    (dict(partition='quantile', split_mode='learned', learned_width='bootstrap', max_rules=60, max_depth=8,
          min_improvement=0.0), dict(patience=8)),
], ids=['compact', 'mdlp', 'learned'])
def test_ferl_rule_form_predicts_as_ferl(wine, settings):
    X, y, X_test = wine
    init, fit = settings
    model = FERL(random_state=0, **init).fit(X, y, **fit)
    rule_form = ri.as_rule_classifier(model)
    assert isinstance(rule_form, ri.RuleBasedClassifier) and rule_form.link == 'normalize'
    _agrees(model, rule_form, X_test)
    # Every node FERL votes with is a rule: at least its leaves.
    leaves = [name for name, node in model.node_dict_access.items() if name != 'root' and not node.get('children')]
    assert len(rule_form.rule_base.get_rules()) >= len(leaves)
    loaded = ri.load_rule_classifier(ri.save_rule_classifier(rule_form))
    assert np.array_equal(loaded.predict_proba(X_test), rule_form.predict_proba(X_test))


def test_ferl_modes_that_are_not_additive_have_no_rule_form(wine):
    X, y, _ = wine
    model = FERL(random_state=0, max_rules=6, max_depth=3, prediction_mode='soft_gate').fit(X, y)
    with pytest.raises(TypeError, match='soft'):
        ri.as_rule_classifier(model)


@pytest.mark.parametrize('settings', [dict(), dict(bounded_support=False), dict(oob_margin=0.0)],
                         ids=['bounded', 'unbounded', 'no-margin'])
def test_deep_ferl_rule_form_predicts_as_deep_ferl(wine, settings):
    X, y, X_test = wine
    model = DeepFERL(random_state=0, **settings).fit(X, y)
    rule_form = model.to_rule_classifier()
    _agrees(model, rule_form, X_test)
    if model.bounded_support:
        # Far from the data no rule fires: both fall back to the uniform distribution.
        assert np.any(rule_form.firing(X_test).sum(axis=1) == 0)
    assert len(rule_form.rule_base.get_rules()) == model.get_tree_stats()['leaves']
    loaded = ri.load_rule_classifier(ri.save_rule_classifier(rule_form))
    assert np.array_equal(loaded.predict_proba(X_test), rule_form.predict_proba(X_test))


def test_repeated_tests_of_a_feature_become_one_product_condition(band):
    X, y = band
    model = DeepFERL(random_state=0, bounded_support=False).fit(X, y)
    rule_form = model.to_rule_classifier(feature_names=['x'])
    _agrees(model, rule_form, np.linspace(-5, 15, 81)[:, None])
    terms = rule_form.rule_base.antecedents[0].linguistic_variables
    assert any(isinstance(term, fs.productFS) and len(term.factors) >= 2 for term in terms)
    size = rule_form.complexity()
    assert size['n_conditions'] == size['n_rules'] and size['n_features_used'] == 1


def test_the_protocol_reads_ferl_rule_forms(wine):
    X, y, _ = wine
    model = FERL(random_state=0, split_mode='learned', max_rules=30, max_depth=6).fit(X, y, patience=4)
    rule_form = model.to_rule_classifier()
    report = rp.rule_report(rule_form, X, y)
    assert report['terms'] == 'fuzzy' and report['size']['n_rules'] == len(rule_form.rule_base.get_rules())
    evidence = rp.rule_evidence(rule_form, X, y, n_permutations=99, random_state=0)
    assert evidence['n_rules'] == report['size']['n_rules']
    assert {row['p_method'] for row in evidence['rules']} <= {'monte_carlo', 'none'}


def test_trees_without_splits_have_a_rule_form(wine):
    X, y, X_test = wine
    noise = np.random.default_rng(0).permutation(y)
    for model in (FERL(random_state=0, max_rules=0).fit(X, noise), DeepFERL(random_state=0, min_leaf_w=1e6).fit(X, noise)):
        rule_form = model.to_rule_classifier()
        assert rule_form.complexity()['n_rules'] == 0
        _agrees(model, rule_form, X_test)
        loaded = ri.load_rule_classifier(ri.save_rule_classifier(rule_form))
        assert np.array_equal(loaded.predict_proba(X_test), rule_form.predict_proba(X_test))
        assert rp.rule_evidence(rule_form, X, noise, n_permutations=19, random_state=0)['n_rules'] == 0


def test_ferl_compact_rule_form_falls_back_where_no_rule_fires(wine):
    X, y, X_test = wine
    model = FERL(random_state=0, partition='quantile', max_rules=20, max_depth=5).fit(X, y)
    rule_form = model.to_rule_classifier()
    silent = rule_form.firing(X_test).sum(axis=1) == 0
    assert silent.any()
    np.testing.assert_allclose(rule_form.predict_proba(X_test[silent]), 1 / 3)
    _agrees(model, rule_form, X_test)
