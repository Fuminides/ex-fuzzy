"""
Tests for ex_fuzzy.rule_adapters (imodels and wittgenstein rule models as native rule bases) and for the
AdaBoost and bagging imports of ex_fuzzy.rule_import.

Every import must give the source's probabilities and labels, also on inputs that sit exactly on, and one
float away from, every threshold of the rules: that is where a ``<`` read as ``<=`` would show.
"""
import json
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

from ex_fuzzy import rule_adapters as ra
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp

imodels = pytest.importorskip('imodels')
wittgenstein = pytest.importorskip('wittgenstein')


def _binary_sets():
    X, y = load_breast_cancer(return_X_y=True)
    yield 'cancer', X[:, :10], y
    X, y = make_classification(300, 8, n_informative=4, random_state=3)
    X[:, 5] = np.round(X[:, 5])  # a discrete column, which wittgenstein tests by equality
    yield 'synthetic', X, y


def _multiclass_sets():
    yield 'iris', *load_iris(return_X_y=True)
    yield 'wine', *load_wine(return_X_y=True)


BINARY = {
    'RuleFit': lambda: imodels.RuleFitClassifier(include_linear=False, random_state=0),
    'SkopeRules': lambda: imodels.SkopeRulesClassifier(random_state=0),
    'BoostedRules': lambda: imodels.BoostedRulesClassifier(),
    'SLIPPER': lambda: imodels.SlipperClassifier(),
    'GreedyRuleList': lambda: imodels.GreedyRuleListClassifier(),
    'OneR': lambda: imodels.OneRClassifier(),
    'FastFrugalTree': lambda: imodels.FastFrugalTreeClassifier(),
    'FIGS': lambda: imodels.FIGSClassifier(max_rules=12),
    'HSTree': lambda: imodels.HSTreeClassifier(),
    'TaoTree': lambda: imodels.TaoTreeClassifier(),
    'GreedyTree': lambda: imodels.GreedyTreeClassifier(max_depth=4),
    'RIPPER': lambda: wittgenstein.RIPPER(random_state=0),
    'IREP': lambda: wittgenstein.IREP(random_state=0),
    'AdaBoost': lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=15, random_state=0),
    'Bagging': lambda: BaggingClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=8, max_features=0.5,
                                         random_state=0),
}
MULTICLASS = ['BoostedRules', 'FIGS', 'HSTree', 'TaoTree', 'GreedyTree', 'AdaBoost', 'Bagging']


def _fit(name, X, y):
    if name == 'FastFrugalTree' and not hasattr(imodels, 'FastFrugalTreeClassifier'):
        pytest.skip('this imodels version has no FastFrugalTreeClassifier')
    model = BINARY[name]()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if name in ('RIPPER', 'IREP'):
            model.fit(X, y, pos_class=1)
        else:
            model.fit(X, y)
    return model


def _boundary_inputs(imported, X, rng):
    """Rows of ``X`` with one feature moved onto a bound of a rule's interval, or one float either side."""
    rows = []
    for feature, variable in enumerate(imported.rule_base.antecedents):
        bounds = {bound for term in variable for bound in (term.low, term.high) if np.isfinite(bound)}
        for bound in sorted(bounds):
            for value in (np.nextafter(bound, -np.inf), bound, np.nextafter(bound, np.inf)):
                row = X[rng.integers(len(X))].copy()
                row[feature] = value
                rows.append(row)
    return np.vstack([X] + ([np.array(rows)] if rows else []))


def _source_probabilities(name, model, X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        proba = np.asarray(model.predict_proba(X), dtype=float)
    if name == 'HSTree' and not np.allclose(proba.sum(axis=1), 1):
        # imodels < 3 returns the shrunk values unnormalized; the import gives imodels 3's probabilities.
        proba = np.clip(proba, 0, 1)
        proba = proba / proba.sum(axis=1, keepdims=True)
    return proba


def _assert_same_model(name, model, X):
    imported = ri.as_rule_classifier(model)
    probes = _boundary_inputs(imported, X, np.random.default_rng(0))
    expected = _source_probabilities(name, model, probes)
    np.testing.assert_allclose(imported.predict_proba(probes), expected, rtol=0, atol=1e-12)
    labels = np.asarray(model.predict(probes)) if name not in ('RIPPER', 'IREP') else np.argmax(expected, axis=1)
    if name in ('RIPPER', 'IREP'):
        labels = np.array([False, True])[labels]
    assert np.array_equal(imported.predict(probes), labels)
    return imported


@pytest.mark.parametrize('name', list(BINARY))
@pytest.mark.parametrize('dataset', list(range(2)))
def test_binary_imports_reproduce_the_source(name, dataset):
    _, X, y = list(_binary_sets())[dataset]
    imported = _assert_same_model(name, _fit(name, X, y), X)
    assert imported.complexity()['n_rules'] > 0


@pytest.mark.parametrize('name', MULTICLASS)
@pytest.mark.parametrize('dataset', list(range(2)))
def test_multiclass_imports_reproduce_the_source(name, dataset):
    _, X, y = list(_multiclass_sets())[dataset]
    _assert_same_model(name, _fit(name, X, y), X)


def test_comparisons_become_intervals_on_float64_inputs():
    x = np.array([np.nextafter(2.0, 0), 2.0, np.nextafter(2.0, 3)])
    for operator, expected in (('<=', x <= 2.0), ('<', x < 2.0), ('>', x > 2.0), ('>=', x >= 2.0),
                               ('==', x == 2.0)):
        low, high = ra.interval_of(operator, 2.0)
        assert np.array_equal((x > low) & (x <= high), expected), operator
    assert ra.conjunction([(0, '>', 1.0), (0, '<=', 3.0), (1, '<', 0.0)]) == {0: (1.0, 3.0),
                                                                              1: (-np.inf, ra._below(0.0))}
    assert ra.conjunction([(0, '>', 3.0), (0, '<=', 1.0)]) is None
    with pytest.raises(ValueError):
        ra.interval_of('!=', 1.0)


def test_rulefit_linear_terms_are_refused_unless_dropped():
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:, :8]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = imodels.RuleFitClassifier(random_state=0).fit(X, y)
    n_linear = int(np.sum(np.asarray(model.coef[:X.shape[1]]) != 0))
    assert n_linear > 0  # the library default keeps linear terms
    with pytest.raises(ValueError, match='linear terms'):
        ri.as_rule_classifier(model)
    imported = ra.import_imodels(model, drop_linear=True)
    assert imported.dropped_linear_terms_ == n_linear
    assert imported.source_ == 'imodels.RuleFitClassifier'


@pytest.mark.parametrize('name', ['RuleFit', 'SkopeRules'])
def test_a_rule_that_always_holds_is_a_constant(name):
    """imodels writes the only leaf of a tree that did not split as ``X_0 == X_0``."""
    from imodels.util.rule import Rule

    X, y = list(_binary_sets())[0][1:]
    model = _fit(name, X, y)
    n_rules = len(ri.as_rule_classifier(model).rule_base.get_rules())
    always = Rule('X_0 == X_0', args=(0.25,) + tuple(model.rules_without_feature_names_[0].args[1:]))
    model.rules_without_feature_names_ = list(model.rules_without_feature_names_) + [always]
    if name == 'RuleFit':
        model.coef = np.append(model.coef, 0.25)
    imported = ri.as_rule_classifier(model)
    assert len(imported.rule_base.get_rules()) == n_rules
    np.testing.assert_allclose(imported.predict_proba(X), _source_probabilities(name, model, X), atol=1e-9)


def test_models_without_a_rule_form_are_refused():
    X, y = load_breast_cancer(return_X_y=True)
    model = imodels.C45TreeClassifier(max_rules=5).fit(X[:, :4], y)
    with pytest.raises(TypeError, match='fit_surrogate'):
        ri.as_rule_classifier(model)
    with pytest.raises(TypeError):
        ra.import_wittgenstein(DecisionTreeClassifier().fit(X, y))


def test_ripper_votes_average_and_uncovered_samples_take_the_priors():
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:, :10]
    model = _fit('RIPPER', X, y)
    imported = ra.import_wittgenstein(model, classes=['benign', 'malignant'])
    assert imported.link == 'normalize'
    assert imported.classes_.tolist() == ['benign', 'malignant']
    uncovered = imported.firing(X).sum(axis=1) == 0
    assert uncovered.any() and (~uncovered).any()
    priors = np.asarray(model.ruleset_.smoothed_uncovered_class_freqs_, dtype=float)
    np.testing.assert_allclose(imported.predict_proba(X[uncovered]), np.tile(priors / priors.sum(),
                                                                             (uncovered.sum(), 1)))
    # wittgenstein's own predict: positive wherever a rule covers the sample.
    covered = np.asarray(model.predict(X), dtype=bool)
    assert np.array_equal(covered, ~uncovered)


def test_imports_are_saved_and_loaded_unchanged():
    X, y = list(_binary_sets())[1][1:]
    for name in ('RIPPER', 'SkopeRules', 'GreedyRuleList', 'FIGS', 'SLIPPER'):
        imported = ri.as_rule_classifier(_fit(name, X, y))
        loaded = ri.load_rule_classifier(ri.save_rule_classifier(imported))
        probes = _boundary_inputs(imported, X, np.random.default_rng(1))
        assert np.array_equal(loaded.predict_proba(probes), imported.predict_proba(probes)), name
        assert np.array_equal(loaded.predict(probes), imported.predict(probes)), name


@pytest.mark.parametrize('name', ['RIPPER', 'RuleFit', 'GreedyRuleList', 'BoostedRules'])
def test_rule_format_changes_nothing_the_model_predicts(name):
    X, y = list(_binary_sets())[0][1:]
    model = _fit(name, X, y)
    dense, sparse = (ri.as_rule_classifier(model, rule_format=rule_format) for rule_format in ('dense', 'sparse'))
    assert dense.rule_base.rule_format == 'dense' and sparse.rule_base.rule_format == 'sparse'
    assert np.array_equal(dense.predict_proba(X), sparse.predict_proba(X))


def test_the_protocol_reports_imported_models():
    X, y = list(_binary_sets())[0][1:]
    for name in ('RIPPER', 'RuleFit', 'GreedyRuleList', 'SLIPPER'):
        source = _fit(name, X, y)
        report = rp.rule_report(source, X, y)
        json.dumps(report)
        assert report['terms'] == 'crisp'
        assert report['size']['n_rules'] == len(report['rules']) > 0
        expected = np.argmax(_source_probabilities(name, source, X), axis=1)
        assert report['predictive']['accuracy'] == pytest.approx(np.mean(expected == y))


# ---------------------------------------------------------------------------------------------- one vs rest

def _one_vs_rest_members(name, X, y):
    members = []
    for label in np.unique(y):
        members.append(ri.as_rule_classifier(_fit(name, X, (y == label).astype(int))))
    return members


@pytest.mark.parametrize('name', ['RuleFit', 'RIPPER', 'SkopeRules', 'GreedyRuleList', 'BoostedRules'])
def test_one_vs_rest_combination_is_exact(name):
    X, y = load_wine(return_X_y=True)
    members = _one_vs_rest_members(name, X, y)
    model = ri.one_vs_rest_classifier(members, ['a', 'b', 'c'])
    assert isinstance(model, ri.OneVsRestRuleClassifier)
    positive = np.column_stack([member.predict_proba(X)[:, 1] for member in members])
    totals = positive.sum(axis=1, keepdims=True)
    expected = np.divide(positive, totals, out=np.full_like(positive, 1 / 3), where=totals > 0)
    np.testing.assert_array_equal(model.predict_proba(X), expected)
    assert np.array_equal(model.predict(X), np.array(['a', 'b', 'c'])[np.argmax(expected, axis=1)])
    # Member k's rules are filed under class k, and the firing is the members' own.
    sizes = [len(member.rule_base.get_rules()) for member in members]
    assert np.bincount(model.member_rule_[:, 0], minlength=3).tolist() == sizes
    firing = model.firing(X)
    for column, (k, index) in enumerate(model.member_rule_):
        np.testing.assert_array_equal(firing[:, column], members[k].firing(X)[:, index])
    report = rp.rule_report(model, X, np.array(['a', 'b', 'c'])[y])
    json.dumps(report)
    assert report['inference'] == 'one_vs_rest' and len(report['rules']) == sum(sizes)
    assert {row['class'] for row in report['rules']} <= {'a', 'b', 'c'}
    loaded = ri.load_rule_classifier(ri.save_rule_classifier(model))
    assert isinstance(loaded, ri.OneVsRestRuleClassifier)
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
    assert 'Class c against the rest' in model.print_rules(return_rules=True)


def test_sklearn_one_vs_rest_of_rule_learners_is_imported():
    from sklearn.multiclass import OneVsRestClassifier
    X, y = load_iris(return_X_y=True)
    for base in (imodels.SkopeRulesClassifier(random_state=0), DecisionTreeClassifier(max_depth=2, random_state=0)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            source = OneVsRestClassifier(base).fit(X, y)
        imported = ri.as_rule_classifier(source)
        np.testing.assert_allclose(imported.predict_proba(X), source.predict_proba(X), atol=1e-12)
        assert np.array_equal(imported.predict(X), source.predict(X))
    binary = OneVsRestClassifier(DecisionTreeClassifier(max_depth=2, random_state=0)).fit(X, (y > 0) * 5)
    imported = ri.as_rule_classifier(binary)
    assert imported.classes_.tolist() == [0, 5] and np.array_equal(imported.predict(X), binary.predict(X))


def test_one_vs_rest_needs_binary_members_of_one_precision():
    X, y = load_wine(return_X_y=True)
    members = _one_vs_rest_members('RIPPER', X, y)
    with pytest.raises(ValueError, match='at least three'):
        ri.OneVsRestRuleClassifier(members[:2])
    with pytest.raises(ValueError, match='binary'):
        ri.OneVsRestRuleClassifier(members[:2] + [ri.import_tree(DecisionTreeClassifier().fit(X, y))])
    tree = ri.import_tree(DecisionTreeClassifier(max_depth=2).fit(X, y == 2))
    with pytest.raises(ValueError, match='precisions'):
        ri.OneVsRestRuleClassifier(members[:2] + [tree])


def test_models_can_give_their_own_rule_form():
    X, y = load_wine(return_X_y=True)
    tree = ri.import_tree(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y))

    class Wrapper:
        def to_rule_classifier(self):
            return tree

    assert ri.as_rule_classifier(Wrapper()) is tree
