"""
Sparse rules (rules.SparseRule, rule_format='sparse'/'auto'): they behave, compare and predict exactly as the
dense rules with the same conditions, and inference visits only the conditions.
"""
import copy
import json
import pickle
import tracemalloc

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from ex_fuzzy import eval_rules
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import pattern_stability as ps
from ex_fuzzy import persistence
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_mixture
from ex_fuzzy import rule_protocol as rp
from ex_fuzzy import rules as rl
from ex_fuzzy import utils

KINDS = [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2, fs.FUZZY_SETS.gt2]


@pytest.fixture(scope='module')
def wine():
    return load_wine(return_X_y=True)


def _probes(X):
    rng = np.random.default_rng(0)
    return np.vstack([X, X + rng.normal(scale=X.std(axis=0) * 0.3, size=X.shape)])


def _random_master(kind, seed=5, tnorm=np.prod):
    X, y = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, kind)
    problem = evf.FitRuleBase(X, y, 8, 3, 3, linguistic_variables=partitions, fuzzy_type=kind)
    gene = np.random.default_rng(seed).integers(problem.xl.astype(int), problem.xu.astype(int) + 1)
    master = problem._construct_ruleBase(gene, kind)
    for base in master.rule_bases:
        base.tnorm = tnorm
    eval_rules.evalRuleBase(master, X, y).add_rule_weights()
    return master, X, y


def _sparse_copy(master):
    sparse = copy.deepcopy(master)
    assert sparse.set_rule_format('sparse') == 'sparse'
    return sparse


# ----------------------------------------------------------------------------------------------------------
# The rule
# ----------------------------------------------------------------------------------------------------------

def test_sparse_rule_reads_as_its_dense_rule():
    rule = rl.SparseRule({7: 0, 2: 1}, consequent=1, n_features=10)
    dense = rl.RuleSimple([-1, -1, 1, -1, -1, -1, -1, 0, -1, -1], consequent=1)
    assert rule.used_antecedents() == ((2, 7), (1, 0))
    assert dense.used_antecedents() == ([2, 7], [1, 0])
    assert rule.antecedents == dense.antecedents and len(rule) == 10 and rule.n_features == 10
    assert [rule[ix] for ix in range(10)] == dense.antecedents and rule[-3] == 0 and rule[1:3] == [-1, 1]
    assert list(rule) == dense.antecedents
    with pytest.raises(IndexError):
        rule[10]
    # Equal to the dense rule, with the same hash: sets, dictionaries and identities mix both formats.
    assert rule == dense and dense == rule and hash(rule) == hash(dense)
    assert rule._identity() == dense._identity() and dense._identity() == rule._identity()
    assert len({rule, dense}) == 1 and {dense: 'x'}[rule] == 'x'
    assert rule != rl.SparseRule({7: 0, 2: 1}, consequent=0, n_features=10)
    assert rule != rl.SparseRule({7: 0, 2: 1}, consequent=1, n_features=11)
    assert rule != rl.RuleSimple(dense.antecedents, consequent=1, modifiers=np.full(10, 2.0))
    assert rl.SparseRule(dense.antecedents, consequent=1) == rule
    assert 'sparse' not in str(dense) and '{2: 1, 7: 0} of 10 features' in str(rule)


def test_sparse_rule_changes_and_conversions():
    rule = rl.SparseRule({2: 1}, n_features=4)
    rule.score, rule.weight = 0.5, 0.25
    rule[0] = 3
    rule[2] = -1
    assert rule.antecedents == [3, -1, -1, -1]
    rule.antecedents = [0, 1, -1, 2]
    assert rule.used_antecedents() == ((0, 1, 3), (0, 1, 2))
    view = rule.antecedents
    view[0] = 5  # a computed list: changing it does not change the rule
    assert rule[0] == 0
    dense = rule.as_dense()
    assert type(dense) is rl.RuleSimple and dense == rule and (dense.score, dense.weight) == (0.5, 0.25)
    back = dense.as_sparse()
    assert type(back) is rl.SparseRule and back == rule and back.weight == 0.25
    assert rule.as_sparse() is rule and dense.as_dense() is dense
    for clone in (copy.deepcopy(rule), pickle.loads(pickle.dumps(rule))):
        assert clone == rule and hash(clone) == hash(rule) and clone.score == 0.5
    with pytest.raises(ValueError):
        rl.SparseRule({4: 0}, n_features=4)
    with pytest.raises(ValueError):
        rl.SparseRule({0: -2}, n_features=4)
    with pytest.raises(ValueError):
        rl.SparseRule({0: 1})
    with pytest.raises(ValueError):
        rl.SparseRule([0, 1], n_features=3)


def test_rule_format_resolution(monkeypatch):
    assert rl.dense_rules_nbytes(10, 100) == 10 * (56 + 800)
    assert rl.resolve_rule_format('dense', 10 ** 9, 10 ** 4) == 'dense'
    assert rl.resolve_rule_format('sparse', 1, 1) == 'sparse'
    limit = rl.DENSE_RULES_MAX_BYTES
    rules_at_limit = limit // (56 + 8 * 2000)
    assert rl.resolve_rule_format('auto', rules_at_limit, 2000) == 'dense'
    assert rl.resolve_rule_format('auto', rules_at_limit + 1, 2000) == 'sparse'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', 0)  # the module constant is read at each call
    assert rl.resolve_rule_format('auto', 1, 1) == 'sparse'
    with pytest.raises(ValueError):
        rl.resolve_rule_format('csr', 1, 1)


# ----------------------------------------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('tnorm', [np.prod, np.min])
def test_sparse_firing_and_predictions_equal_dense_bit_for_bit(kind, tnorm):
    master, X, _ = _random_master(kind, tnorm=tnorm)
    sparse = _sparse_copy(master)
    assert master.rule_format == 'dense' and sparse.rule_format == 'sparse'
    np.testing.assert_array_equal(sparse.compute_firing_strengths(X), master.compute_firing_strengths(X))
    np.testing.assert_array_equal(sparse.compute_association_degrees(X), master.compute_association_degrees(X))
    np.testing.assert_array_equal(sparse.winning_rule_predict(X), master.winning_rule_predict(X))
    for dense_base, sparse_base in zip(master.rule_bases, sparse.rule_bases):
        np.testing.assert_array_equal(sparse_base.compute_rule_antecedent_memberships(X, scaled=True),
                                      dense_base.compute_rule_antecedent_memberships(X, scaled=True))
    assert sparse.print_rules(return_rules=True) == master.print_rules(return_rules=True)
    np.testing.assert_array_equal(sparse.get_rulebase_matrix()[0], master.get_rulebase_matrix()[0])


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_modified_and_custom_tnorm_sparse_rules_take_the_rule_loop(kind):
    master, X, _ = _random_master(kind)
    rng = np.random.default_rng(1)
    for rule in master.get_rules():
        rule.modifiers = rng.choice([0.5, 1.0, 2.0], size=X.shape[1])
    sparse = _sparse_copy(master)
    np.testing.assert_array_equal(sparse.compute_firing_strengths(X), master.compute_firing_strengths(X))

    def product(values, axis):  # a custom t-norm: no vectorised path
        return np.prod(values, axis=axis)

    for base in master.rule_bases + sparse.rule_bases:
        base.tnorm = product
    np.testing.assert_array_equal(sparse.compute_firing_strengths(X), master.compute_firing_strengths(X))


def test_rules_without_conditions_fire_nowhere():
    X, _ = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    rules_list = [rl.RuleSimple([-1, -1, -1, -1]), rl.RuleSimple([0, -1, -1, 1]), rl.RuleSimple([-1, -1, -1, -1], 1)]
    dense = rl.MasterRuleBase([rl.RuleBaseT1(partitions, rules_list)])
    sparse = _sparse_copy(dense)
    firing = sparse.compute_firing_strengths(X)
    np.testing.assert_array_equal(firing, dense.compute_firing_strengths(X))
    assert np.all(firing[:, [0, 2]] == 0) and firing[:, 1].any()


def test_only_the_used_features_are_fuzzified(monkeypatch):
    X, _ = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    master = rl.MasterRuleBase([rl.RuleBaseT1(partitions, [rl.RuleSimple([0, -1, -1, 2])]),
                                rl.RuleBaseT1(partitions, [rl.RuleSimple([-1, -1, -1, 1])])])
    names = []
    original = fs.fuzzyVariable.compute_memberships

    def counted(self, x):
        names.append(self.name)
        return original(self, x)

    expected = master.compute_firing_strengths(X)
    monkeypatch.setattr(fs.fuzzyVariable, 'compute_memberships', counted)
    for candidate in (master, _sparse_copy(master)):
        del names[:]
        np.testing.assert_array_equal(candidate.compute_firing_strengths(X), expected)
        assert sorted(names) == sorted([partitions[0].name, partitions[3].name])
        del names[:]
        candidate.rule_bases[0].compute_rule_antecedent_memberships(X)
        assert sorted(names) == sorted([partitions[0].name, partitions[3].name])


def test_interval_variables_fuzzify_all_terms_at_once_with_the_same_values():
    variable = fs.fuzzyVariable('x', [fs.intervalFS('a', -np.inf, 1.0), fs.intervalFS('b', 1.0, 2.5),
                                      fs.intervalFS('c', 2.5, np.inf), fs.intervalFS('d', -np.inf, np.inf)])
    x = np.array([-np.inf, -1e300, 0.0, 1.0, np.nextafter(1.0, 2.0), 2.5, 3.0, 1e300, np.inf])
    expected = np.array([fuzzy_set.membership(x) for fuzzy_set in variable.linguistic_variables])
    memberships = variable.compute_memberships(x)
    assert memberships.dtype == expected.dtype and memberships.shape == expected.shape
    np.testing.assert_array_equal(memberships, expected)
    assert variable.compute_memberships(2.0).tolist() == [0.0, 1.0, 0.0, 1.0]  # scalars keep the per-set path


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('n_samples', [150, 149])
def test_sample_blocks_do_not_change_firing(kind, n_samples, monkeypatch):
    master, X, _ = _random_master(kind)
    X = X[:n_samples]
    sparse = _sparse_copy(master)
    expected = master.compute_firing_strengths(X)
    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 1)  # two samples per block, three in the last of 149
    monkeypatch.setattr(rl, '_GATHER_BLOCK_BYTES', 1)
    assert [stop - start for start, stop in rl._block_bounds(5, 2)] == [2, 3]
    np.testing.assert_array_equal(master.compute_firing_strengths(X), expected)
    np.testing.assert_array_equal(sparse.compute_firing_strengths(X), expected)


def test_blocked_decision_scores_equal_the_whole_ones(wine, monkeypatch):
    X, y = wine
    probes = _probes(X)
    model = ri.import_ensemble(GradientBoostingClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X, y),
                               rule_format='sparse')
    expected = model.decision_scores(probes)
    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * len(model.rule_base.get_rules()) * 7)  # 7 samples a block
    np.testing.assert_allclose(model.decision_scores(probes), expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(probes), np.asarray(model.classes_)[expected.argmax(axis=1)])


# ----------------------------------------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------------------------------------

def _imports(wine):
    X, y = wine
    names = np.array(['a', 'b', 'c'])[y]
    binary = np.where(y == 0, 'first', 'rest')
    return [
        ('tree', DecisionTreeClassifier(max_depth=5, random_state=0).fit(X, names)),
        ('forest', RandomForestClassifier(n_estimators=12, max_depth=4, random_state=0).fit(X, y)),
        ('extra', ExtraTreesClassifier(n_estimators=8, max_depth=4, random_state=0).fit(X, y)),
        ('boosting', GradientBoostingClassifier(n_estimators=15, max_depth=2, random_state=0).fit(X, y)),
        ('binary boosting', GradientBoostingClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X, binary)),
    ]


def test_dense_and_sparse_imports_predict_the_same(wine):
    X, _ = wine
    probes = _probes(X)
    for name, source in _imports(wine):
        dense = ri.as_rule_classifier(source, rule_format='dense')
        sparse = ri.as_rule_classifier(source, rule_format='sparse')
        assert dense.rule_base.rule_format == 'dense' and sparse.rule_base.rule_format == 'sparse', name
        np.testing.assert_array_equal(sparse.predict(probes), dense.predict(probes))
        np.testing.assert_array_equal(sparse.predict(probes), source.predict(probes))
        assert np.allclose(sparse.predict_proba(probes), dense.predict_proba(probes), rtol=0, atol=1e-15), name
        np.testing.assert_array_equal(sparse.firing(probes), dense.firing(probes))
        assert sparse.complexity() == dense.complexity()
        assert sparse.rule_base.get_rules() == dense.rule_base.get_rules()
        assert rule_mixture.rule_keys(sparse.rule_base) == rule_mixture.rule_keys(dense.rule_base)
        assert sparse.print_rules(return_rules=True) == dense.print_rules(return_rules=True)


def test_surrogate_and_rule_list_builders_take_the_format(wine):
    X, y = wine
    forest = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0).fit(X, y)
    dense = ri.fit_surrogate(forest, X, random_state=0, rule_format='dense')
    sparse = ri.fit_surrogate(forest, X, random_state=0, rule_format='sparse')
    assert (dense.rule_base.rule_format, sparse.rule_base.rule_format) == ('dense', 'sparse')
    assert np.array_equal(sparse.predict_proba(X), dense.predict_proba(X)) and sparse.fidelity_ == dense.fidelity_
    rules_list = [({0: (-np.inf, 13.0)}, 1), ({6: (2.0, np.inf)}, 0), ({}, 2)]
    lists = [ri.rule_base_from_intervals(rules_list, X.shape[1], 3, ordered=True, rule_format=fmt)[0]
             for fmt in ('dense', 'sparse')]
    assert [master.rule_format for master in lists] == ['dense', 'sparse']
    np.testing.assert_array_equal(lists[0].winning_rule_predict(X), lists[1].winning_rule_predict(X))
    partitions = fs.enable_ordinal_conditions(utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    snapped = ri.import_ensemble(forest, X=X, partitions=partitions, rule_format='sparse')
    assert snapped.rule_base.rule_format == 'sparse'
    assert np.array_equal(snapped.predict_proba(X), ri.import_ensemble(forest, X=X, partitions=partitions).predict_proba(X))
    with pytest.raises(ValueError):
        ri.import_tree(DecisionTreeClassifier(max_depth=2).fit(X, y), rule_format='csr')


def test_auto_picks_sparse_above_the_limit_and_dense_below(wine, monkeypatch):
    X, y = wine
    forest = RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0).fit(X, y)
    model = ri.import_ensemble(forest)
    n_rules = len(model.rule_base.get_rules())
    estimate = rl.dense_rules_nbytes(n_rules, X.shape[1])
    assert estimate < rl.DENSE_RULES_MAX_BYTES and model.rule_base.rule_format == 'dense'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', estimate - 1)
    assert ri.import_ensemble(forest).rule_base.rule_format == 'sparse'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', estimate)
    assert ri.import_ensemble(forest).rule_base.rule_format == 'dense'
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    assert ri.import_tree(tree).rule_base.rule_format == 'dense'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', 0)
    assert ri.import_tree(tree).rule_base.rule_format == 'sparse'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', estimate)
    master = copy.deepcopy(model.rule_base)
    assert master.set_rule_format('auto') == 'dense'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', 0)
    assert master.set_rule_format('auto') == 'sparse' and master.rule_format == 'sparse'


# ----------------------------------------------------------------------------------------------------------
# Saving, reports and other consumers
# ----------------------------------------------------------------------------------------------------------

def test_save_and_load_round_trip_a_sparse_model(wine):
    X, y = wine
    probes = _probes(X)
    forest = RandomForestClassifier(n_estimators=8, max_depth=3, random_state=0).fit(X, y)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, np.array(['a', 'b', 'c'])[y])
    for source in (forest, tree):
        sparse = ri.as_rule_classifier(source, rule_format='sparse')
        text = ri.save_rule_classifier(sparse)
        document = json.loads(text)
        assert document['version'] == 2 and document['rule_format'] == 'sparse'
        saved_rule = document['rule_bases'][0][0]
        assert 'antecedents' not in saved_rule
        assert saved_rule['conditions'] == [list(pair) for pair in zip(*sparse.rule_base.get_rules()[0].used_antecedents())]
        loaded = ri.load_rule_classifier(text)
        assert loaded.rule_base.rule_format == 'sparse'
        np.testing.assert_array_equal(loaded.predict(probes), sparse.predict(probes))
        np.testing.assert_array_equal(loaded.predict_proba(probes), sparse.predict_proba(probes))
        assert loaded.complexity() == sparse.complexity()
        assert loaded.rule_base.get_rules() == sparse.rule_base.get_rules()
        as_dense = ri.load_rule_classifier(text, rule_format='dense')
        assert as_dense.rule_base.rule_format == 'dense'
        np.testing.assert_array_equal(as_dense.predict_proba(probes), sparse.predict_proba(probes))
        # A dense model is written as version 2 too, with its format, and loads as sparse on request.
        dense_text = ri.save_rule_classifier(ri.as_rule_classifier(source, rule_format='dense'))
        dense_document = json.loads(dense_text)
        assert dense_document['version'] == 2 and dense_document['rule_format'] == 'dense'
        assert ri.load_rule_classifier(dense_text).rule_base.rule_format == 'dense'
        assert ri.load_rule_classifier(dense_text, rule_format='sparse').rule_base.rule_format == 'sparse'


def test_rule_report_of_a_sparse_model_equals_the_dense_one(wine):
    X, y = wine
    for source in (DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y),
                   GradientBoostingClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X, y)):
        dense = rp.rule_report(ri.as_rule_classifier(source, rule_format='dense'), X, y)
        sparse = rp.rule_report(ri.as_rule_classifier(source, rule_format='sparse'), X, y)
        assert sparse == dense
        assert sparse['size']['n_conditions'] == sum(row['n_conditions'] for row in sparse['rules'])


def test_rule_text_helpers_agree_across_formats():
    master, _, _ = _random_master(fs.FUZZY_SETS.t1)
    rules_list = master.get_rules()
    rules_list[0].modifiers = np.array([2.0, 1.0, 0.5, 1.7])
    sparse = _sparse_copy(master)
    for dense_rule, sparse_rule in zip(rules_list, sparse.get_rules()):
        text = rule_mixture.antecedent_text(dense_rule, master.antecedents)
        assert rl.antecedent_text(dense_rule, master.antecedents) == text
        assert rl.antecedent_text(sparse_rule, master.antecedents) == text
        assert sparse_rule.conditions(master.antecedents) == dense_rule.conditions(master.antecedents)
    assert ps.rule_keys(sparse) == ps.rule_keys(master)
    indptr, features, codes = rl.rule_condition_arrays(sparse.get_rules())
    assert indptr[-1] == len(features) == sum(len(rule.used_antecedents()[0]) for rule in rules_list)
    for arrays in zip(rl.rule_condition_arrays(rules_list), (indptr, features, codes)):
        np.testing.assert_array_equal(*arrays)


def test_text_format_loads_sparse_rules():
    master, X, _ = _random_master(fs.FUZZY_SETS.t1)
    text = master.print_rules(return_rules=True, bootstrap_results=False)
    dense = persistence.load_fuzzy_rules(text, master.antecedents, rule_format='dense')
    sparse = persistence.load_fuzzy_rules(text, master.antecedents, rule_format='sparse')
    assert dense.rule_format == 'dense' and sparse.rule_format == 'sparse'
    assert all(rule.modifiers is None for rule in sparse.get_rules())
    np.testing.assert_array_equal(sparse.compute_firing_strengths(X), dense.compute_firing_strengths(X))
    np.testing.assert_array_equal(sparse.winning_rule_predict(X), dense.winning_rule_predict(X))
    assert persistence.load_fuzzy_rules(text, master.antecedents).rule_format == 'dense'  # 'auto', small
    hedged = text.replace(' WITH', ' (MOD Very) WITH', 1)
    rule = persistence.load_fuzzy_rules(hedged, master.antecedents, rule_format='sparse').get_rules()[0]
    assert sorted(set(np.asarray(rule.modifiers).tolist())) == [1.0, 2.0]


# ----------------------------------------------------------------------------------------------------------
# A wide model
# ----------------------------------------------------------------------------------------------------------

def _traced_peak(function):
    tracemalloc.start()
    try:
        value = function()
        return value, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_wide_forest_imports_and_predicts_in_little_memory(monkeypatch):
    rng = np.random.default_rng(0)
    n_features = 2000
    X = rng.normal(size=(1500, n_features)).astype(np.float32)
    y = (X[:, :40].sum(axis=1) + rng.normal(size=len(X)) > 0).astype(int)
    forest = RandomForestClassifier(n_estimators=12, min_samples_leaf=2, random_state=0).fit(X[:1200], y[:1200])
    test = X[1200:].astype(float)

    model, sparse_peak = _traced_peak(lambda: ri.import_ensemble(forest))
    dense, dense_peak = _traced_peak(lambda: ri.import_ensemble(forest, rule_format='dense'))
    n_rules = model.complexity()['n_rules']
    assert rl.dense_rules_nbytes(n_rules, n_features) > rl.DENSE_RULES_MAX_BYTES
    assert model.rule_base.rule_format == 'sparse' and dense.rule_base.rule_format == 'dense'
    assert sparse_peak < dense_peak / 3

    # Prediction holds the firing matrix and one block of memberships, not samples x features.
    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 2 * 2 ** 20)
    monkeypatch.setattr(rl, '_GATHER_BLOCK_BYTES', 2 ** 20)
    proba, predicted_peak = _traced_peak(lambda: model.predict_proba(test))
    firing_bytes = 8 * len(test) * n_rules
    assert predicted_peak < 3 * firing_bytes + 8 * 2 ** 20
    assert np.allclose(proba, forest.predict_proba(test), atol=1e-12)
    np.testing.assert_array_equal(proba, dense.predict_proba(test))
    predicted = model.predict(test)
    np.testing.assert_array_equal(predicted, dense.predict(test))
    source = forest.predict_proba(test)
    untied = np.abs(source[:, 0] - source[:, 1]) > 1e-9  # a 50/50 vote may be broken either way by rounding
    np.testing.assert_array_equal(predicted[untied], forest.predict(test)[untied])
