"""
Tests for ex_fuzzy.rule_protocol: the report of one rule model and the stability of refits at the
prediction, spatial and symbolic levels.
"""
import json

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import ex_fuzzy
from ex_fuzzy import eval_rules
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


@pytest.fixture(scope='module')
def wine():
    return load_wine(return_X_y=True)


@pytest.fixture(scope='module')
def partitions(wine):
    return utils.construct_partitions(wine[0], fs.FUZZY_SETS.t1)


def _tree(X, y, **params):
    return DecisionTreeClassifier(max_depth=3, random_state=0, **params).fit(X, y)


def test_report_of_an_exact_tree_agrees_with_sklearn(wine):
    X, y = wine
    tree = _tree(X[::2], y[::2])
    report = rp.rule_report(tree, X, y)
    json.dumps(report)

    proba = tree.predict_proba(X)
    assert report['inference'] == 'winning_rule' and report['terms'] == 'crisp' and report['link'] is None
    assert report['size'] == ri.import_tree(tree).complexity()
    assert report['predictive']['accuracy'] == pytest.approx(accuracy_score(y, tree.predict(X)))
    assert report['predictive']['balanced_accuracy'] == pytest.approx(balanced_accuracy_score(y, tree.predict(X)))
    assert report['predictive']['log_loss'] == pytest.approx(log_loss(y, proba))
    assert report['predictive']['roc_auc'] == pytest.approx(roc_auc_score(y, proba, multi_class='ovr'))
    assert report['predictive']['classes_absent_from_y'] == []

    # A tree partitions the space: every sample fires exactly one rule.
    assert report['coverage'] == dict(coverage=1.0, overlap=1.0, fuzzy_coverage=1.0, fuzzy_overlap=1.0)
    rows = report['rules']
    assert len(rows) == tree.get_n_leaves()
    assert sum(row['win_share'] for row in rows) == pytest.approx(1.0)
    assert sum(row['coverage'] for row in rows) == pytest.approx(1.0)
    # Crisp leaves: what a leaf wins is what it covers, and its confidence is its share of its own class.
    model = ri.import_tree(tree)
    leaves = model.explainable_predict(X)[1]
    for row in rows:
        inside = leaves == row['index']
        assert row['win_share'] == pytest.approx(inside.mean()) == pytest.approx(row['coverage'])
        assert row['confidence'] == pytest.approx(np.mean(y[inside] == row['class']))
        assert row['support'] == pytest.approx(np.mean(inside & (y == row['class'])))
        assert row['rule'].startswith('IF ') and row['n_conditions'] >= 1


def test_report_of_snapped_and_native_models(wine, partitions):
    X, y = wine
    snapped = ri.import_tree(_tree(X, y), X=X, y=y, partitions=partitions)
    report = rp.rule_report(snapped, X, y)
    json.dumps(report)
    assert report['inference'] == 'winning_rule' and report['terms'] == 'fuzzy'
    assert report['predictive']['accuracy'] == pytest.approx(accuracy_score(y, snapped.predict(X)))
    assert report['predictive']['log_loss'] == pytest.approx(log_loss(y, snapped.predict_proba(X)))
    coverage = report['coverage']
    assert 0 < coverage['fuzzy_coverage'] <= coverage['coverage'] <= 1
    assert coverage['overlap'] >= 1 and coverage['fuzzy_overlap'] <= coverage['overlap']

    evaluator = eval_rules.evalRuleBase(snapped.rule_base, X, y)
    assert [row['support'] for row in report['rules']] == pytest.approx(evaluator.compute_pattern_support())
    assert [row['confidence'] for row in report['rules']] == pytest.approx(evaluator.compute_pattern_confidence())
    winners = snapped.explainable_predict(X)[1]
    assert [row['win_share'] for row in report['rules']] == pytest.approx(
        np.bincount(winners[winners >= 0], minlength=len(report['rules'])) / len(X))

    native = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, linguistic_variables=partitions)
    native.fit(X, y, n_gen=3, pop_size=10, random_state=0)
    native_report = rp.rule_report(native, X, y)
    json.dumps(native_report)
    assert native_report['inference'] == 'winning_rule' and native_report['terms'] == 'fuzzy'
    assert native_report['predictive']['accuracy'] == pytest.approx(accuracy_score(y, native.predict(X)))
    assert native_report['size']['n_rules'] == len(native.rule_base.get_rules())

    master_report = rp.rule_report(snapped.rule_base, X, y, per_rule=False)
    assert 'rules' not in master_report and master_report['size'] == report['size']


@pytest.mark.parametrize('binary', [True, False])
def test_report_of_an_additive_model(wine, binary):
    X, y = load_breast_cancer(return_X_y=True) if binary else wine
    X, y = X[::3], y[::3]
    boosting = GradientBoostingClassifier(n_estimators=8, max_depth=2, random_state=0).fit(X, y)
    report = rp.rule_report(boosting, X, y)
    json.dumps(report)

    proba = boosting.predict_proba(X)
    assert report['inference'] == 'additive' and report['link'] == 'softmax' and report['terms'] == 'crisp'
    assert report['predictive']['accuracy'] == pytest.approx(accuracy_score(y, boosting.predict(X)))
    assert report['predictive']['log_loss'] == pytest.approx(log_loss(y, proba))
    expected_auc = roc_auc_score(y, proba[:, 1]) if binary else roc_auc_score(y, proba, multi_class='ovr')
    assert report['predictive']['roc_auc'] == pytest.approx(expected_auc)
    # Every stage covers every sample once, minus the leaves that stages share.
    assert report['coverage']['coverage'] == 1.0
    assert 1 < report['coverage']['overlap'] <= boosting.estimators_.size

    model = ri.as_rule_classifier(boosting)
    contributions = np.abs(model.contributions(X)).mean(axis=(0, 2))
    assert [row['mean_abs_contribution'] for row in report['rules']] == pytest.approx(contributions)
    assert all('win_share' not in row for row in report['rules'])
    weights = model.mixture.coef_
    assert [row['class'] for row in report['rules']] == model.classes_[np.argmax(weights, axis=1)].tolist()


def test_report_of_a_forest_uses_identity_link(wine):
    X, y = wine
    forest = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(X, y)
    report = rp.rule_report(forest, X, y, per_rule=False)
    assert report['inference'] == 'additive' and report['link'] == 'identity'
    assert report['predictive']['log_loss'] == pytest.approx(log_loss(y, forest.predict_proba(X)))
    assert report['coverage']['overlap'] == pytest.approx(5.0, abs=0.5)


def test_report_with_absent_and_unknown_classes(wine):
    X, y = wine
    tree = _tree(X, y)
    two = y != 2
    report = rp.rule_report(tree, X[two], y[two])['predictive']
    proba = tree.predict_proba(X[two])
    assert report['classes_absent_from_y'] == [2]
    assert report['balanced_accuracy'] == pytest.approx(np.mean([
        np.mean(tree.predict(X[two])[y[two] == label] == label) for label in (0, 1)]))
    assert report['log_loss'] == pytest.approx(log_loss(y[two], proba, labels=[0, 1, 2]))
    assert report['roc_auc_classes'] == [0, 1]
    assert report['roc_auc'] == pytest.approx(np.mean([roc_auc_score(y[two] == label, proba[:, label])
                                                       for label in (0, 1)]))

    single = rp.rule_report(tree, X[y == 0], y[y == 0])['predictive']
    assert single['roc_auc'] is None and single['roc_auc_classes'] == []

    relabelled = np.where(y == 2, 7, y)
    unknown = rp.rule_report(tree, X, relabelled)['predictive']
    assert unknown['labels_unknown_to_model'] == [7]
    assert unknown['accuracy'] == pytest.approx(np.mean(tree.predict(X) == relabelled))
    assert unknown['balanced_accuracy'] < rp.rule_report(tree, X, y)['predictive']['balanced_accuracy']
    assert np.isfinite(unknown['log_loss']) and unknown['log_loss'] > 5

    with pytest.raises(ValueError):
        rp.rule_report(tree, X, y[:-1])
    with pytest.raises(TypeError):
        rp.rule_report(object(), X, y)


def _interval_model(rules_list, n_classes=2):
    master, _ = ri.rule_base_from_intervals(rules_list, n_features=1, n_classes=n_classes)
    return ri.RuleBasedClassifier(master)


def test_spatial_similarity_on_hand_made_rules():
    X = np.arange(10, dtype=float)[:, None] + 0.5      # 0.5, 1.5, ..., 9.5
    base = _interval_model([({0: (-np.inf, 5.0)}, 0), ({0: (5.0, np.inf)}, 1)])
    assert rp.spatial_similarity(base, base, X) == 1.0

    # The same regions written with other thresholds, and in another order: still identical in space.
    rewritten = _interval_model([({0: (5.2, np.inf)}, 1), ({0: (-np.inf, 5.2)}, 0)])
    assert rp.spatial_similarity(base, rewritten, X) == 1.0

    # Threshold moved from 5 to 7: Jaccard 5/7 for the first rule and 3/5 for the second.
    shifted = _interval_model([({0: (-np.inf, 7.0)}, 0), ({0: (7.0, np.inf)}, 1)])
    assert rp.spatial_similarity(base, shifted, X) == pytest.approx((5 / 7 + 3 / 5) / 2)
    assert rp.spatial_similarity(shifted, base, X) == pytest.approx((5 / 7 + 3 / 5) / 2)

    # Same regions, swapped classes: nothing matches.
    relabelled = _interval_model([({0: (-np.inf, 5.0)}, 1), ({0: (5.0, np.inf)}, 0)])
    assert rp.spatial_similarity(base, relabelled, X) == 0.0

    # One rule split in two: the best counterpart is matched, the other one is an unmatched extra rule.
    split = _interval_model([({0: (-np.inf, 2.0)}, 0), ({0: (2.0, 5.0)}, 0), ({0: (5.0, np.inf)}, 1)])
    details = rp.match_rules(base, split, X)
    assert details['similarity'] == pytest.approx((3 / 5 + 1.0) / 3)
    assert (details['n_rules_a'], details['n_rules_b'], details['n_matched']) == (2, 3, 2)
    assert details['pairs'] == [[0, 1, pytest.approx(3 / 5)], [1, 2, 1.0]]
    assert details['mean_matched_similarity'] == pytest.approx(0.8)
    json.dumps(details)

    empty = _interval_model([({}, 0)])
    assert rp.spatial_similarity(empty, empty, X) == 1.0
    assert rp.spatial_similarity(empty, base, X) == 0.0
    assert rp.match_rules(empty, base, X)['mean_matched_similarity'] is None
    with pytest.raises(ValueError):
        rp.spatial_similarity(base, base, X[:0])


def test_spatial_similarity_of_fuzzy_rules_matches_the_definition(wine, partitions, monkeypatch):
    X, y = wine
    first = ri.import_tree(_tree(X[::2], y[::2]), X=X, y=y, partitions=partitions)
    second = ri.import_tree(_tree(X[1::2], y[1::2]), X=X, y=y, partitions=partitions)
    assert rp.spatial_similarity(first, first, X) == pytest.approx(1.0)

    from scipy.optimize import linear_sum_assignment
    from ex_fuzzy import rule_mixture
    firing_a, firing_b = (rule_mixture.rule_firing(model.rule_base, X) for model in (first, second))
    classes_a, classes_b = (np.asarray(model.rule_base.get_consequents()) for model in (first, second))
    similarity = np.zeros((firing_a.shape[1], firing_b.shape[1]))
    for i in range(firing_a.shape[1]):
        for j in range(firing_b.shape[1]):
            if classes_a[i] == classes_b[j]:
                similarity[i, j] = (np.minimum(firing_a[:, i], firing_b[:, j]).sum()
                                    / np.maximum(firing_a[:, i], firing_b[:, j]).sum())
    rows, columns = linear_sum_assignment(similarity, maximize=True)
    expected = similarity[rows, columns].sum() / max(similarity.shape)
    assert 0 < expected < 1
    assert rp.spatial_similarity(first, second, X) == pytest.approx(expected)

    # The blocks that bound the memory of the fuzzy comparison do not change the result.
    monkeypatch.setattr(rp, '_CHUNK_ELEMENTS', 1)
    assert rp.spatial_similarity(first, second, X) == pytest.approx(expected)

    # A crisp tree against its own snapped version: comparable in space, though not by name.
    exact = ri.import_tree(_tree(X[::2], y[::2]))
    assert 0 < rp.spatial_similarity(exact, first, X) < 1

    subset = rp.match_rules(first, second, X, max_samples=60, random_state=0)
    assert subset == rp.match_rules(first, second, X, max_samples=60, random_state=0)
    assert 0 <= subset['similarity'] <= 1


def test_spatial_similarity_of_additive_models(wine):
    X, y = wine
    boosting = GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X[::2], y[::2])
    other = GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X[1::2], y[1::2])
    assert rp.spatial_similarity(boosting, boosting, X) == 1.0
    assert 0 < rp.spatial_similarity(boosting, other, X) < 1


def test_stability_of_exact_tree_imports_is_spatial_only(wine):
    X, y = wine

    def fit(X_train, y_train):
        return DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)

    report = rp.stability_report(fit, X, y, n_resamples=4, random_state=0)
    json.dumps(report)
    assert report['n_fits'] == 4 and report['resample'] == 'bootstrap' and report['n_reference'] == len(X)
    assert report['pairs'] == [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    assert report['inference'] == ['winning_rule'] * 4
    for level in ('prediction', 'spatial'):
        summary = report[level]
        assert summary['n_pairs'] == len(summary['pairs']) == 6
        assert summary['mean'] == pytest.approx(np.mean(summary['pairs']))
        assert 0 < summary['min'] <= summary['mean'] <= summary['max'] <= 1
    assert report['spatial']['mean'] < 1
    assert report['symbolic'] is None and 'share linguistic variables' in report['symbolic_reason']

    assert report == rp.stability_report(fit, X, y, n_resamples=4, random_state=0)
    assert report['spatial'] != rp.stability_report(fit, X, y, n_resamples=4, random_state=1)['spatial']


def test_stability_of_snapped_imports_has_the_three_levels(wine, partitions):
    X, y = wine

    def fit(X_train, y_train):
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
        return ri.import_tree(tree, X=X_train, y=y_train, partitions=partitions)

    report = rp.stability_report(fit, X, y, n_resamples=4, resample='subsample', subsample_fraction=0.7,
                                 reference_X=X[::2], pi=0.75, random_state=0)
    json.dumps(report)
    assert report['n_reference'] == len(X[::2]) and report['subsample_fraction'] == 0.7
    assert report['symbolic_reason'] is None
    assert report['symbolic']['n_fits'] == 4 and report['symbolic']['jaccard']['n_pairs'] == 6
    assert report['symbolic']['consensus'] is not None
    assert 0 < report['spatial']['mean'] <= 1
    # Rules that are equal as written cover the same region, so space agrees at least as much as names.
    assert report['spatial']['mean'] >= report['symbolic']['jaccard']['mean'] - 1e-12


def test_stability_of_identical_fits_is_one_and_arguments_are_checked(wine):
    X, y = wine
    tree = _tree(X, y)
    report = rp.model_set_stability([tree, tree, ri.import_tree(tree)], X, max_reference_samples=50,
                                    random_state=0)
    assert report['n_reference'] == 50
    assert report['prediction']['pairs'] == [1.0, 1.0, 1.0] and report['spatial']['pairs'] == [1.0, 1.0, 1.0]
    assert report['n_rules'] == [tree.get_n_leaves()] * 3

    seen = []

    def fit(X_train, y_train):
        seen.append(np.bincount(y_train).tolist())
        return tree

    rp.stability_report(fit, X, y, n_resamples=2, random_state=0)
    assert seen == [np.bincount(y).tolist()] * 2        # stratified bootstrap keeps the class sizes

    with pytest.raises(ValueError):
        rp.model_set_stability([tree], X)
    with pytest.raises(ValueError):
        rp.stability_report(fit, X, y, n_resamples=1)
    with pytest.raises(ValueError):
        rp.stability_report(fit, X, y, resample='jackknife')
    with pytest.raises(ValueError):
        rp.stability_report(fit, X, y, resample='subsample', subsample_fraction=1.5)


def test_names_are_exported():
    assert ex_fuzzy.rule_report is rp.rule_report
    assert ex_fuzzy.stability_report is rp.stability_report
    assert ex_fuzzy.spatial_similarity is rp.spatial_similarity
    assert rl.MasterRuleBase is ex_fuzzy.rules.MasterRuleBase


def test_coverage_weighted_spatial_similarity():
    X = np.arange(10, dtype=float)[:, None] + 0.5
    base = _interval_model([({0: (-np.inf, 5.0)}, 0), ({0: (5.0, np.inf)}, 1)])
    assert rp.spatial_similarity(base, base, X, weighted=True) == 1.0

    # Coverages 5 and 5 against 7 and 3: each pair counts by the samples its two rules cover.
    shifted = _interval_model([({0: (-np.inf, 7.0)}, 0), ({0: (7.0, np.inf)}, 1)])
    expected = (5 / 7 * (5 + 7) + 3 / 5 * (5 + 3)) / 20
    assert rp.spatial_similarity(base, shifted, X, weighted=True) == pytest.approx(expected)
    assert rp.spatial_similarity(shifted, base, X, weighted=True) == pytest.approx(expected)

    # An unmatched rule costs its coverage (2 of 20), not a whole rule (1 of 3).
    split = _interval_model([({0: (-np.inf, 2.0)}, 0), ({0: (2.0, 5.0)}, 0), ({0: (5.0, np.inf)}, 1)])
    details = rp.match_rules(base, split, X)
    assert details['weighted_similarity'] == pytest.approx((3 / 5 * (5 + 3) + 1.0 * (5 + 5)) / 20)
    assert details['weighted_similarity'] > details['similarity']

    empty = _interval_model([({}, 0)])
    assert rp.spatial_similarity(empty, empty, X, weighted=True) == 1.0
    assert rp.spatial_similarity(empty, base, X, weighted=True) == 0.0


def test_stability_reports_both_spatial_scores(wine):
    X, y = wine

    def fit(X_train, y_train):
        return RandomForestClassifier(n_estimators=20, random_state=0).fit(X_train, y_train)

    report = rp.stability_report(fit, X, y, n_resamples=3, random_state=0)
    assert set(report['spatial_weighted']) == set(report['spatial'])
    assert len(report['spatial_weighted']['pairs']) == 3
    # Small leaves vary between fits, large regions less: weighting by coverage raises the score.
    assert report['spatial']['mean'] < report['spatial_weighted']['mean'] <= 1.0
    json.dumps(report)
