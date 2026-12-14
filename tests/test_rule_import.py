"""
Tests for ex_fuzzy.rule_import: exact and snapped imports of crisp rule models as native rule bases,
the probability surrogate, and the evaluation tools on imported rule bases.
"""
import copy

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import ex_fuzzy
from ex_fuzzy import eval_rules
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import pattern_stability as ps
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_mixture
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


@pytest.fixture(scope='module')
def wine():
    return load_wine(return_X_y=True)


def test_interval_set_is_open_below_and_closed_above():
    interval = fs.intervalFS('(1, 2]', 1.0, 2.0)
    assert interval.membership(np.array([0.5, 1.0, 1.5, 2.0, 2.5])).tolist() == [0.0, 0.0, 1.0, 1.0, 0.0]
    assert interval.membership(2.0) == 1.0
    assert interval.membership([1.0, 2.0]) == [0.0, 1.0]
    assert fs.intervalFS('any').membership(np.array([-1e300, 1e300])).tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        fs.intervalFS('empty', 2.0, 2.0)


@pytest.mark.parametrize('depth', [1, 3, None])
def test_exact_tree_import_reproduces_labels_and_probabilities(wine, depth):
    X, y = wine
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=3, random_state=0).fit(X, y)
    model = ri.import_tree(tree)

    # Inputs off the training grid, including values that only differ from a threshold in float64.
    rng = np.random.default_rng(0)
    probes = np.vstack([X, X + rng.normal(scale=X.std(axis=0) * 0.3, size=X.shape)])
    thresholds = tree.tree_.threshold[tree.tree_.feature >= 0]
    features = tree.tree_.feature[tree.tree_.feature >= 0]
    for feature, threshold in zip(features, thresholds):
        row = X[0].copy()
        row[feature] = np.nextafter(threshold, np.inf)
        probes = np.vstack([probes, row])

    assert np.array_equal(model.predict(probes), tree.predict(probes))
    assert np.array_equal(model.predict_proba(probes), tree.predict_proba(probes))
    assert model.complexity()['n_rules'] == tree.get_n_leaves()


def test_exact_import_keeps_labels_names_and_single_leaf():
    X, y = load_iris(return_X_y=True, as_frame=True)
    names = np.array(['setosa', 'versicolor', 'virginica'])[y]
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, names)
    model = ri.as_rule_classifier(tree)
    assert np.array_equal(model.predict(X), tree.predict(X))
    text = model.print_rules(return_rules=True)
    assert 'petal' in text and 'Rules for consequent: setosa' in text

    stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, np.zeros(len(X), dtype=int))
    constant = ri.import_tree(stump)
    assert constant.complexity()['n_rules'] == 0
    assert np.array_equal(constant.predict(X), stump.predict(X))
    assert np.array_equal(constant.predict_proba(X), stump.predict_proba(X))


def test_evaluation_does_not_change_an_exact_import(wine):
    X, y = wine
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X[::2], y[::2])
    model = ri.import_tree(tree)
    before = model.predict(X)
    evaluator = eval_rules.evalRuleBase(model.rule_base, X[1::2], y[1::2])
    evaluator.add_full_evaluation()
    assert all(hasattr(rule, 'score') and hasattr(rule, 'accuracy') for rule in model.rule_base.get_rules())
    assert np.array_equal(model.predict(X), before)


def test_decision_list_first_match_and_default():
    rules_list = [({0: (-np.inf, 1.0)}, 1),
                  ({1: (0.0, np.inf)}, 0),
                  ({0: (-np.inf, 5.0)}, 2),
                  ({}, 1)]
    master, order = ri.rule_base_from_intervals(rules_list, n_features=2, n_classes=3, ordered=True)
    model = ri.RuleBasedClassifier(master)
    X = np.array([[0.0, 1.0], [2.0, 1.0], [2.0, -1.0], [9.0, -1.0]])
    assert model.predict(X).tolist() == [1, 0, 2, 1]
    assert sorted(order.tolist()) == [0, 1, 2]

    with pytest.raises(ValueError):
        ri.rule_base_from_intervals([({}, 0), ({0: (0.0, 1.0)}, 1)], 2, 2, ordered=True)
    with pytest.raises(ValueError):
        ri.rule_base_from_intervals([({0: (1.0, 1.0)}, 0)], 2, 2)
    with pytest.raises(ValueError):
        ri.rule_base_from_intervals([({0: (0.0, 1.0)}, 0), ({}, 1)], 2, 2, class_priors=[0.9, 0.1])


def test_snapped_import_uses_the_shared_vocabulary(wine):
    X, y = wine
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    model = ri.import_tree(tree, X=X, y=y, partitions=partitions)

    assert model.rule_base.antecedents is partitions
    assert 0 < model.fidelity_['n_rules'] <= model.fidelity_['n_rules_source'] == tree.get_n_leaves()
    assert model.fidelity_['agreement'] == pytest.approx(np.mean(model.predict(X) == tree.predict(X)))
    assert model.fidelity_['agreement'] > 0.7
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1.0)

    with pytest.raises(ValueError):
        ri.import_tree(tree, partitions=partitions)

    # Snapped imports of different trees are comparable rule sets; exact ones are not.
    other = DecisionTreeClassifier(max_depth=3, random_state=1).fit(X[::2], y[::2])
    snapped_other = ri.import_tree(other, X=X, y=y, partitions=partitions)
    summary = ps.rule_set_stability_summary([model.rule_base, snapped_other.rule_base])
    assert summary['n_fits'] == 2
    with pytest.raises(ValueError):
        ps.rule_set_stability_summary([ri.import_tree(tree).rule_base, ri.import_tree(other).rule_base])


def test_ordinal_conditions_snap_closer_than_single_terms(wine):
    X, y = wine
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    plain = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    ordinal = fs.enable_ordinal_conditions(utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    agreement_plain = ri.import_tree(tree, X=X, y=y, partitions=plain).fidelity_['agreement']
    agreement_ordinal = ri.import_tree(tree, X=X, y=y, partitions=ordinal).fidelity_['agreement']
    assert agreement_ordinal >= agreement_plain


def test_surrogate_imitates_probabilities(wine):
    X, y = wine
    forest = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)
    surrogate = ri.fit_surrogate(forest, X, max_leaf_nodes=6, random_state=0)

    assert surrogate.complexity()['n_rules'] == 6
    assert np.array_equal(surrogate.classes_, forest.classes_)
    assert surrogate.fidelity_ == ri.surrogate_fidelity(surrogate, forest, X)
    assert surrogate.fidelity_['agreement'] > 0.9
    assert surrogate.fidelity_['mean_total_variation'] < 0.2
    # Each rule carries the mean forest probabilities of its region, not a one-hot vote.
    proba = surrogate.predict_proba(X)
    winners = surrogate.explainable_predict(X)[1]
    target = forest.predict_proba(X)
    for rule in np.unique(winners):
        assert np.allclose(proba[winners == rule][0], target[winners == rule].mean(axis=0))

    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    snapped = ri.fit_surrogate(forest, X, max_leaf_nodes=6, partitions=partitions, random_state=0)
    assert set(snapped.fidelity_) == {'agreement', 'mean_total_variation', 'n_rules', 'n_rules_source'}
    assert snapped.fidelity_['agreement'] > 0.6


def test_surrogate_without_probabilities_warns(wine):
    X, y = wine

    class LabelsOnly:
        def __init__(self, inner):
            self.inner = inner

        def predict(self, X):
            return self.inner.predict(X)

    model = LabelsOnly(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y))
    with pytest.warns(UserWarning):
        surrogate = ri.fit_surrogate(model, X, max_leaf_nodes=4, random_state=0)
    assert surrogate.fidelity_['agreement'] == 1.0
    assert 'mean_total_variation' not in surrogate.fidelity_


def test_as_rule_classifier_wraps_native_models(wine):
    X, y = wine
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    bases = [rl.RuleBaseT1(partitions, [rl.RuleSimple([ix] + [-1] * (X.shape[1] - 1), consequent=ix)])
             for ix in range(3)]
    master = rl.MasterRuleBase(bases, ds_mode=1)
    model = ri.as_rule_classifier(master)
    assert ri.as_rule_classifier(model) is model
    assert np.array_equal(model.predict(X), master.winning_rule_predict(X))
    assert model.complexity() == dict(n_rules=3, n_conditions=3, mean_rule_length=1.0, n_features_used=1)
    assert ex_fuzzy.RuleBasedClassifier is ri.RuleBasedClassifier
    with pytest.raises(TypeError):
        ri.as_rule_classifier(object())


def _probes(X, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([X, X + rng.normal(scale=X.std(axis=0) * 0.3, size=X.shape)])


@pytest.mark.parametrize('forest_class', [RandomForestClassifier, ExtraTreesClassifier])
def test_forest_import_is_an_exact_additive_model(wine, forest_class):
    X, y = wine
    forest = forest_class(n_estimators=15, max_depth=4, random_state=0).fit(X, y)
    model = ri.import_ensemble(forest)
    probes = _probes(X)
    assert np.allclose(model.predict_proba(probes), forest.predict_proba(probes), atol=1e-12)
    assert np.array_equal(model.predict(probes), forest.predict(probes))
    assert model.complexity()['n_rules'] <= sum(tree.get_n_leaves() for tree in forest.estimators_)
    contributions = model.contributions(probes[:5])
    assert np.allclose(contributions.sum(axis=1), model.decision_scores(probes[:5]))
    with pytest.raises(ValueError):
        model.explainable_predict(probes)


@pytest.mark.parametrize('binary', [False, True])
def test_boosting_import_is_an_exact_additive_model(wine, binary):
    X, y = wine
    if binary:
        y = np.where(y == 0, 'first', 'rest')
    boosting = GradientBoostingClassifier(n_estimators=20, max_depth=2, random_state=0).fit(X, y)
    model = ri.as_rule_classifier(boosting)
    probes = _probes(X)
    assert np.allclose(model.predict_proba(probes), boosting.predict_proba(probes), atol=1e-10)
    assert np.array_equal(model.predict(probes), boosting.predict(probes))
    raw = boosting.decision_function(probes)
    scores = model.decision_scores(probes)
    assert np.allclose(scores[:, 1] if binary else scores, raw, atol=1e-10)
    # Stumps repeat thresholds across stages, so equal leaves are merged into one rule.
    stumps = GradientBoostingClassifier(n_estimators=30, max_depth=1, random_state=0).fit(X, y)
    merged = ri.import_ensemble(stumps)
    assert merged.complexity()['n_rules'] < sum(tree.get_n_leaves() for tree in stumps.estimators_.ravel())
    assert np.allclose(merged.predict_proba(probes), stumps.predict_proba(probes), atol=1e-10)
    assert 'weights:' in merged.print_rules(return_rules=True)


def test_additive_rule_classifier_validates_and_folds_constant_rules():
    model = ri.additive_rule_classifier(
        [({0: (-np.inf, 1.0)}, [1.0, 0.0]), ({0: (-np.inf, 1.0)}, [0.5, 0.0]), ({}, [0.0, 0.25])],
        intercept=[0.0, 1.0], n_features=1)
    assert model.complexity()['n_rules'] == 1
    assert model.decision_scores(np.array([[0.0], [2.0]])).tolist() == [[1.5, 1.25], [0.0, 1.25]]
    assert model.predict(np.array([[0.0], [2.0]])).tolist() == [0, 1]
    with pytest.raises(ValueError):
        ri.additive_rule_classifier([({0: (0.0, 1.0)}, [1.0])], intercept=[0.0, 0.0], n_features=1)
    with pytest.raises(ValueError):
        ri.RuleBasedClassifier(model.rule_base, link='logit')


def test_native_mixture_classifier_keeps_its_additive_inference():
    X, y = load_iris(return_X_y=True)
    native = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, inference='mixture')
    native.fit(X, y, n_gen=3, pop_size=10, random_state=0)
    model = ri.as_rule_classifier(native)
    assert model.mixture is native.mixture_
    assert np.array_equal(model.predict(X), native.predict(X))
    assert np.allclose(model.predict_proba(X), native.predict_proba(X))


def _round_trip(model):
    return ri.load_rule_classifier(ri.save_rule_classifier(model))


def test_interval_variables_survive_the_text_format(wine):
    from ex_fuzzy import persistence
    X, y = wine
    model = ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y))
    loaded = persistence.load_fuzzy_variables(persistence.save_fuzzy_variables(model.rule_base.antecedents))
    for before, after in zip(model.rule_base.antecedents, loaded):
        assert before.name == after.name
        assert [(term.name, term.low, term.high) for term in before] == \
               [(term.name, term.low, term.high) for term in after]


def test_saved_models_predict_the_same(wine):
    X, y = wine
    names = np.array(['a', 'b', 'c'])[y]
    probes = _probes(X)
    partitions = fs.enable_ordinal_conditions(utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, names)
    boosting = GradientBoostingClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X, y)
    forest = RandomForestClassifier(n_estimators=8, max_depth=3, random_state=0).fit(X, y)
    decision_list, _ = ri.rule_base_from_intervals(
        [({0: (-np.inf, 13.0)}, 1), ({6: (2.0, np.inf)}, 0), ({}, 2)], X.shape[1], 3, ordered=True)
    models = [ri.import_tree(tree), ri.import_tree(tree, X=X, y=names, partitions=partitions),
              ri.import_ensemble(boosting), ri.import_ensemble(forest),
              ri.import_ensemble(forest, X=X, partitions=partitions), ri.RuleBasedClassifier(decision_list)]
    for model in models:
        loaded = _round_trip(model)
        assert np.array_equal(loaded.predict(probes), model.predict(probes))
        assert np.array_equal(loaded.predict_proba(probes), model.predict_proba(probes))
        assert loaded.complexity() == model.complexity()
    with pytest.raises(ValueError):
        ri.load_rule_classifier('{"format": "something else"}')


def test_snapped_ensemble_refits_its_weights(wine):
    X, y = wine
    partitions = fs.enable_ordinal_conditions(utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    forest = RandomForestClassifier(n_estimators=30, max_depth=3, random_state=0).fit(X, y)
    exact = ri.import_ensemble(forest)
    snapped = ri.import_ensemble(forest, X=X, partitions=partitions)
    assert snapped.rule_base.antecedents is partitions
    assert snapped.mixture is not None and snapped.link == 'softmax'
    assert snapped.fidelity_['n_rules'] == snapped.complexity()['n_rules'] < exact.complexity()['n_rules']
    assert snapped.fidelity_['agreement'] > 0.9
    assert np.allclose(snapped.predict_proba(X).sum(axis=1), 1.0)
    assert np.mean(snapped.predict(X) == y) > 0.9
    # The weights are distilled from the forest's probabilities: closer to them than weights fitted on labels.
    firing = rule_mixture.rule_firing(snapped.rule_base, X)
    source = forest.predict_proba(X)
    on_labels = rule_mixture.RuleMixture().fit(firing, np.searchsorted(forest.classes_, y), len(forest.classes_))
    distance = lambda proba: np.mean(0.5 * np.abs(proba - source).sum(axis=1))
    assert distance(snapped.predict_proba(X)) < distance(on_labels.softmax(firing))
    assert snapped.fidelity_['mean_total_variation'] == pytest.approx(distance(snapped.predict_proba(X)))
    with pytest.raises(ValueError):
        ri.import_ensemble(forest, partitions=partitions)
    # Two snapped ensembles share a vocabulary, so their rule sets are comparable.
    other = RandomForestClassifier(n_estimators=30, max_depth=3, random_state=1).fit(X, y)
    summary = ps.rule_set_stability_summary(
        [snapped.rule_base, ri.import_ensemble(other, X=X, partitions=partitions).rule_base])
    assert summary['n_fits'] == 2


def test_forest_probabilities_stay_probabilities_after_rounding():
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=600, n_features=8, n_informative=5, n_classes=3, random_state=0)
    forest = RandomForestClassifier(n_estimators=100, random_state=0).fit(X, y)
    imported = ri.import_ensemble(forest)
    proba = imported.predict_proba(X)
    assert proba.min() >= 0.0 and proba.max() <= 1.0
    np.testing.assert_allclose(proba, forest.predict_proba(X), atol=1e-12)
    from ex_fuzzy import rule_protocol
    assert np.isfinite(rule_protocol.rule_report(imported, X, y, per_rule=False)['predictive']['log_loss'])


def _protocol_models(X, y):
    """One model of each kind of inference the protocol's entry points serve."""
    from sklearn.multiclass import OneVsRestClassifier
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    tree = DecisionTreeClassifier(max_leaf_nodes=9, random_state=0).fit(X, y)
    ordered, _ = ri.rule_base_from_intervals(
        [({0: (-np.inf, 12.5)}, 0), ({6: (-np.inf, 1.5), 0: (12.5, np.inf)}, 1), ({6: (1.5, np.inf)}, 2)],
        n_features=X.shape[1], n_classes=3, ordered=True, class_priors=[0.2, 0.5, 0.3])
    members = [GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=0)]
    interval_type2 = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, fuzzy_type=fs.FUZZY_SETS.t2)
    interval_type2.fit(X, y, n_gen=3, pop_size=10, random_state=0)
    return dict(
        tree=ri.import_tree(tree),
        decision_list=ri.RuleBasedClassifier(ordered),
        snapped_tree=ri.import_tree(tree, X=X, y=y, partitions=partitions),
        boosting=ri.as_rule_classifier(GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0).fit(X, y)),
        forest=ri.as_rule_classifier(RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0).fit(X, y)),
        ovr_trees=ri.as_rule_classifier(OneVsRestClassifier(DecisionTreeClassifier(max_depth=2, random_state=0)).fit(X, y)),
        ovr_boosting=ri.as_rule_classifier(OneVsRestClassifier(members[0]).fit(X, y)),
        interval_type2=ri.as_rule_classifier(interval_type2),
    )


@pytest.mark.parametrize('blocks', [False, True])
def test_protocol_entry_points_equal_the_public_methods(wine, monkeypatch, blocks):
    X, y = wine
    models = _protocol_models(X, y)
    probes = np.vstack([X, X * 1.1 - 0.3])
    if blocks:
        monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * 40)  # a few samples per block
    for name, model in models.items():
        fired = model._fire(probes)
        assert np.array_equal(fired.matrix, model.firing(probes)), name
        predicted, proba = model._predict_of(fired), model._proba_of(fired)
        assert predicted.dtype == model.predict(probes).dtype and np.array_equal(predicted, model.predict(probes)), name
        assert proba.dtype == model.predict_proba(probes).dtype and np.array_equal(proba, model.predict_proba(probes)), name
        if model.mixture is not None:
            assert np.array_equal(model._scores_of(fired), model.decision_scores(probes)), name
        elif not isinstance(model, ri.OneVsRestRuleClassifier):
            assert np.array_equal(model._winners_of(fired), model.explainable_predict(probes)[1]), name
        # A caller that has the firing matrix hands it in.
        again = model._fire(probes, firing=model.firing(probes))
        assert np.array_equal(model._predict_of(again), predicted) and np.array_equal(model._proba_of(again), proba), name


def test_one_vs_rest_importance_comes_from_each_member_alone(wine):
    X, y = wine
    for name in ('ovr_trees', 'ovr_boosting'):
        model = _protocol_models(X, y)[name]
        per_member = []
        for member in model.members:  # what each member says on its own, through its public methods
            if member.mixture is not None:
                per_member.append(member.firing(X).mean(axis=0) * np.abs(member.mixture.coef_).mean(axis=1))
            else:
                winners = np.asarray(member.explainable_predict(X)[1], dtype=int)
                n_rules = len(member.rule_base.get_rules())
                per_member.append(np.bincount(winners[winners >= 0], minlength=n_rules) / len(winners))
        expected = np.array([per_member[k][index] for k, index in model.member_rule_])
        kind, values = model.rule_importance(X)
        assert kind in ('win_share', 'mean_abs_contribution') and np.array_equal(values, expected)
        assert np.array_equal(model._importance_of(model._fire(X).members)[1], expected)


def test_a_model_without_rules_still_answers_the_protocol(wine):
    X, y = wine
    master, _ = ri.rule_base_from_intervals([({}, 1)], n_features=X.shape[1], n_classes=3, class_priors=[0.1, 0.7, 0.2])
    model = ri.RuleBasedClassifier(master)
    fired = model._fire(X)
    assert fired.matrix.shape == (len(X), 0)
    assert np.array_equal(model._predict_of(fired), model.predict(X))
    assert np.array_equal(model._proba_of(fired), model.predict_proba(X))


def _tie_probes(X, trees):
    """Rows on both sides of the float32 value of every threshold, and infinities."""
    rng = np.random.default_rng(0)
    rows = [X, X + rng.normal(scale=X.std(axis=0) * 0.3, size=X.shape)]
    for tree_ in trees:
        for feature, threshold in zip(tree_.feature[tree_.feature >= 0], tree_.threshold[tree_.feature >= 0]):
            edge = np.float32(threshold)
            for value in (edge, np.nextafter(edge, np.float32(np.inf)), np.nextafter(edge, np.float32(-np.inf)),
                          np.nextafter(threshold, np.inf), np.nextafter(threshold, -np.inf)):
                row = X[rng.integers(0, len(X))].copy()
                row[feature] = value
                rows.append(row[None, :])
    extremes = X[:5].copy()
    extremes[0, :], extremes[1, 0], extremes[2, :], extremes[3, 1] = np.inf, -np.inf, -np.inf, 1e300
    return np.vstack(rows + [extremes])


def _routed_models(X, y):
    from sklearn.ensemble import BaggingClassifier
    binary = (X > np.median(X, axis=0)).astype(float)[:, :4]  # few distinct values: boosting repeats its stumps
    return dict(
        tree=(ri.import_tree(DecisionTreeClassifier(random_state=0).fit(X, y)), X),
        shallow_tree=(ri.import_tree(DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)), X),
        best_first_tree=(ri.import_tree(DecisionTreeClassifier(max_leaf_nodes=7, random_state=0).fit(X, y)), X),
        sparse_tree=(ri.import_tree(DecisionTreeClassifier(max_leaf_nodes=7, random_state=0).fit(X, y),
                                    rule_format='sparse'), X),
        forest=(ri.import_ensemble(RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(X, y)), X),
        bagging=(ri.import_ensemble(BaggingClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=4,
                                                      max_features=0.5, random_state=0).fit(X, y)), X),
        boosting=(ri.import_ensemble(GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X, y)), X),
        repeated_stumps=(ri.import_ensemble(GradientBoostingClassifier(n_estimators=12, max_depth=1, random_state=0)
                                            .fit(binary, y)), binary),
    )


@pytest.mark.filterwarnings('ignore:overflow encountered in cast')
def test_exact_imports_find_their_rules_by_descending_the_trees(wine):
    X, y = wine
    for name, (model, data) in _routed_models(X, y).items():
        router = model._leaf_router
        assert router is not None, name
        probes = _tie_probes(data, [tree_ for tree_, _, _ in router.parts])
        prepared = model.prepare_inputs(probes)
        slow = rule_mixture.rule_firing(model.rule_base, prepared)  # the rules' own kernel
        assert np.array_equal(model.firing(probes), slow), name
        finite = np.isfinite(prepared).all(axis=1)  # a sample at -inf fires nothing as an interval; see next test
        assert np.array_equal(router.matrix(router.hits(prepared[finite])), slow[finite]), name

        routed = (model.predict(probes), model.predict_proba(probes))
        unrouted = copy.copy(model)
        unrouted._leaf_router = None
        assert np.array_equal(routed[0], unrouted.predict(probes)) and np.array_equal(routed[1], unrouted.predict_proba(probes))
        if model.mixture is not None:
            assert np.array_equal(model.decision_scores(probes), unrouted.decision_scores(probes)), name
        else:
            rows = probes[finite]
            slow_winners = unrouted._winners_of(unrouted._fire(rows))
            assert np.array_equal(model._routed_winners(model.prepare_inputs(rows)), slow_winners), name
            assert np.array_equal(model._winners_of(model._fire(rows)), slow_winners), name
    # A copy keeps working through the trees (the router refers to the copy's own rules), as does a surrogate.
    import pickle
    tree_model = _routed_models(X, y)['tree'][0]
    for clone in (copy.deepcopy(tree_model), pickle.loads(pickle.dumps(tree_model))):
        assert clone._leaf_hits(clone.prepare_inputs(X)) is not None
        assert np.array_equal(clone.predict_proba(X), tree_model.predict_proba(X))
    surrogate = ri.fit_surrogate(RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(X, y), X,
                                 max_leaf_nodes=6, random_state=0)
    assert surrogate._leaf_router is not None
    unrouted = copy.copy(surrogate)
    unrouted._leaf_router = None
    assert np.array_equal(surrogate.predict_proba(X), unrouted.predict_proba(X))
    repeated = _routed_models(X, y)['repeated_stumps'][0]
    assert sum(tree_.n_leaves for tree_, _, _ in repeated._leaf_router.parts) > len(repeated.rule_base.get_rules())


@pytest.mark.filterwarnings('ignore:overflow encountered in cast')
def test_the_router_steps_aside_where_the_rules_and_the_tree_disagree(wine):
    X, y = wine
    tree = DecisionTreeClassifier(max_leaf_nodes=7, random_state=0).fit(X, y)
    model = ri.import_tree(tree)
    probes = np.vstack([X[:5], X[:1]])
    probes[5, :] = -np.inf  # the tree sends it all the way left; no interval contains it
    assert model._leaf_hits(model.prepare_inputs(probes)) is None
    assert model.firing(probes)[5].sum() == 0 and np.array_equal(model.predict(probes[:5]), tree.predict(X[:5]))
    assert model.predict(probes)[5] == model.classes_[np.argmax(model._priors())]

    assert model._leaf_hits(model.prepare_inputs(X)) is not None
    # Pruning, replacing or reweighting the rules, or loading the saved text: the rules decide.
    pruned = ri.import_tree(tree)
    pruned.rule_base.rule_bases[0].rules.pop()
    assert pruned._leaf_hits(pruned.prepare_inputs(X)) is None
    assert np.array_equal(pruned.firing(X), rule_mixture.rule_firing(pruned.rule_base, pruned.prepare_inputs(X)))
    swapped = ri.import_tree(tree)
    swapped.rule_base.set_rule_format('sparse')
    assert swapped._leaf_hits(swapped.prepare_inputs(X)) is None
    weighted = ri.import_tree(tree)
    weighted.rule_base.ds_mode = 0
    assert not weighted._routes_winners()
    assert ri.load_rule_classifier(ri.save_rule_classifier(model))._leaf_router is None
    assert ri.import_tree(tree, X=X, y=y, partitions=utils.construct_partitions(X, fs.FUZZY_SETS.t1))._leaf_router is None
