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


# ----------------------------------------------------------------------------------------------------------
# Evidence for each rule and the null of shuffled labels
# ----------------------------------------------------------------------------------------------------------

def _all_permutation_counts(firing, y, label):
    """The firing-weighted count of ``label`` under every permutation of ``y`` (tiny data only)."""
    import itertools
    return np.array([(firing * (y[list(order)] == label)).sum() for order in itertools.permutations(range(len(y)))])


def test_evidence_of_crisp_rules_is_the_exact_permutation_test():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(8, 2)), np.array([0, 0, 0, 1, 1, 1, 1, 0])
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    evidence = rp.rule_evidence(tree, X, y)
    json.dumps(evidence)
    model = ri.as_rule_classifier(tree)
    firing, classes = model.firing(X), rp._rule_class_indexes(model)
    assert evidence['n_rules'] == evidence['n_rules_firing'] == firing.shape[1]
    for index, row in enumerate(evidence['rules']):
        counts = _all_permutation_counts(firing[:, index], y, classes[index])
        observed = (firing[:, index] * (y == classes[index])).sum()
        assert row['p_method'] == 'exact'
        assert row['p_value'] == pytest.approx(np.mean(counts >= observed - 1e-12), abs=1e-12)
        assert row['z'] == pytest.approx((observed - counts.mean()) / counts.std() if counts.std() > 0 else 0.0)
        assert row['n_covered'] == row['n_effective'] == row['firing_total'] == firing[:, index].sum()
        assert row['confidence'] == pytest.approx(observed / firing[:, index].sum())
        assert row['lift'] == pytest.approx(row['confidence'] / np.mean(y == classes[index]))


def test_evidence_of_fuzzy_rules_is_a_monte_carlo_permutation_test(wine, partitions):
    X, y = wine
    snapped = ri.import_tree(_tree(X, y), X=X, y=y, partitions=partitions)
    rows = np.r_[0:3, 70:73, 140:142]
    Xs, ys = X[rows], y[rows]
    evidence = rp.rule_evidence(snapped, Xs, ys, n_permutations=20000, random_state=0)
    assert evidence == rp.rule_evidence(snapped, Xs, ys, n_permutations=20000, random_state=0)
    firing, classes = snapped.firing(Xs), rp._rule_class_indexes(snapped)
    checked = 0
    for index, row in enumerate(evidence['rules']):
        if row['p_method'] != 'monte_carlo':
            continue
        counts = _all_permutation_counts(firing[:, index], ys, classes[index])
        observed = (firing[:, index] * (ys == classes[index])).sum()
        assert row['p_value'] == pytest.approx(np.mean(counts >= observed - 1e-9), abs=0.015)
        assert row['z'] == pytest.approx((observed - counts.mean()) / counts.std())
        assert row['p_value'] >= 1 / 20001
        checked += 1
    assert checked > 0


def test_evidence_is_computed_in_blocks_and_checks_its_arguments(wine, partitions, monkeypatch):
    X, y = wine
    snapped = ri.import_tree(_tree(X, y), X=X, y=y, partitions=partitions)
    forest = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(X, y)
    whole = [rp.rule_evidence(model, X, y, random_state=0) for model in (snapped, forest)]
    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * 40)  # a few samples per block
    blocked = [rp.rule_evidence(model, X, y, random_state=0) for model in (snapped, forest)]
    for first, second in zip(whole, blocked):
        assert first['n_significant'] == second['n_significant']
        for a, b in zip(first['rules'], second['rules']):
            assert a.keys() == b.keys()
            for key in a:
                assert a[key] == (pytest.approx(b[key]) if isinstance(a[key], float) else b[key])

    skipped = rp.rule_evidence(snapped, X, y, max_kept_entries=10)
    assert skipped['monte_carlo_skipped'] and {row['p_method'] for row in skipped['rules']} <= {'none', 'exact'}
    with pytest.raises(ValueError):
        rp.rule_evidence(snapped, X, y[:-1])
    with pytest.raises(ValueError):
        rp.rule_evidence(snapped, X, y, alpha=1.5)


def test_evidence_of_an_additive_model_uses_the_class_of_each_rule(wine):
    X, y = wine
    boosting = GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X, y)
    model = ri.as_rule_classifier(boosting)
    evidence = rp.rule_evidence(model, X, y)
    json.dumps(evidence)
    assert [row['class'] for row in evidence['rules']] == model.classes_[rp._rule_class_indexes(model)].tolist()
    assert evidence['max_z'] == pytest.approx(max(row['z'] for row in evidence['rules']))
    assert 0 <= evidence['coverage_significant'] <= 1


def test_calibrated_p_values_follow_the_max_t_formula():
    assert rp.calibrated_p_values([5.0, 2.0, -1.0], [1.0, 3.0, None, 4.0]) == pytest.approx([1 / 5, 3 / 5, 4 / 5])
    assert rp.calibrated_p_values([], [1.0]) == []
    with pytest.raises(ValueError):
        rp.calibrated_p_values([1.0], [])


def test_permuted_labels_keep_the_class_counts():
    import pandas as pd
    y = pd.Series(['a', 'b', 'b', 'c', 'c', 'c'], index=[10, 11, 12, 13, 14, 15], name='target')
    shuffled = rp.permuted_labels(y, 0)
    assert list(shuffled.index) == list(y.index) and shuffled.name == 'target'
    assert sorted(shuffled) == sorted(y)
    assert rp.permuted_labels(y.values, 0).tolist() == shuffled.tolist()


def _small_tree(X, y):
    return DecisionTreeClassifier(max_leaf_nodes=8, min_samples_leaf=5, random_state=0).fit(X, y)


def test_label_null_rejects_rules_found_in_noise_and_keeps_real_ones():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    noise = rng.integers(0, 2, size=300)
    report = rp.label_null_report(_small_tree, X, noise, n_draws=19, random_state=0)
    json.dumps(report)
    assert report['n_draws'] == 19 and len(report['null_max_z']) == 19
    # The naive test, run on the data that chose the rules, finds rules in pure noise; the calibrated one does not.
    assert report['n_naive_significant'] > 0 and report['n_calibrated_significant'] == 0
    assert all(count > 0 for count in report['null_n_naive_significant'])
    assert report == rp.label_null_report(_small_tree, X, noise, n_draws=19, random_state=0)

    signal = (X[:, 0] > 0).astype(int)
    real = rp.label_null_report(_small_tree, X, signal, n_draws=19, random_state=0)
    assert real['n_calibrated_significant'] > 0
    assert real['balanced_accuracy_p_value'] == pytest.approx(1 / 20)
    rows = real['naive']['rules']
    assert [row['calibrated_p_value'] for row in rows] == rp.calibrated_p_values([row['z'] for row in rows],
                                                                                    real['null_max_z'])


def test_null_calibration_checks_its_refits(wine):
    X, y = wine
    with pytest.raises(ValueError):
        rp.null_calibration(_tree(X, y), X, y, [], [])
    with pytest.raises(ValueError):
        rp.null_calibration(_tree(X, y), X, y, [_tree(X, y)], [])
    with pytest.raises(ValueError):
        rp.label_null_report(_small_tree, X, y, n_draws=0)


def test_evidence_names_are_exported():
    assert ex_fuzzy.rule_evidence is rp.rule_evidence
    assert ex_fuzzy.label_null_report is rp.label_null_report


def test_one_vs_rest_rules_against_their_class_are_measured_on_the_other_labels(wine):
    from scipy.stats import hypergeom
    X, y = wine
    members = [ri.as_rule_classifier(GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=0)
                                     .fit(X, (y == label).astype(int))) for label in range(3)]
    model = ri.one_vs_rest_classifier(members, np.arange(3))
    for_class = rp._rule_for_class(model)
    assert for_class.any() and not for_class.all()  # boosting leaves push both ways

    firing, classes = model.firing(X), rp._rule_class_indexes(model)
    speaks_for = np.where(for_class[None, :], y[:, None] == classes[None, :], y[:, None] != classes[None, :])
    totals = firing.sum(axis=0)
    expected_confidence = np.divide((firing * speaks_for).sum(axis=0), totals, out=np.zeros_like(totals),
                                    where=totals > 0)
    report = rp.rule_report(model, X, y)
    assert [row['for_class'] for row in report['rules']] == for_class.tolist()
    assert [row['confidence'] for row in report['rules']] == pytest.approx(expected_confidence)

    evidence = rp.rule_evidence(model, X, y)
    for index, row in enumerate(evidence['rules']):
        assert row['for_class'] == for_class[index]
        if row['p_method'] == 'none':
            continue
        n_target = int(speaks_for[:, index].sum())
        observed = int((firing[:, index] * speaks_for[:, index]).sum())
        assert row['base_rate'] == pytest.approx(n_target / len(y))
        assert row['p_value'] == pytest.approx(hypergeom.sf(observed - 1, len(y), n_target, int(totals[index])))


def _gathered_monte_carlo(kept, classes, for_class, observed, y_index, n_permutations, rng, chunk):
    """The Monte Carlo test as its definition reads: permute an index matrix chunk by chunk, gather the labels,
    and count rule by rule and permutation by permutation (exact for firing that is a multiple of 1/8)."""
    n_samples = len(y_index)
    at_least = np.zeros(len(observed))
    tolerance = 1e-9 * np.maximum(1.0, np.abs(observed))
    done = 0
    while done < n_permutations:
        size = min(chunk, n_permutations - done)
        order = rng.permuted(np.tile(np.arange(n_samples), (size, 1)), axis=1)
        for row in order:
            shuffled = y_index[row]
            for rule in range(len(observed)):
                target = shuffled == classes[rule] if for_class[rule] else shuffled != classes[rule]
                count = float((kept[:, rule] * target).sum())
                at_least[rule] += count >= observed[rule] - tolerance[rule]
        done += size
    return np.log10((1.0 + at_least) / (n_permutations + 1.0))


@pytest.mark.parametrize('chunk_rows', [None, 1, 4])
@pytest.mark.parametrize('n_samples', [9, 40])
def test_monte_carlo_p_values_equal_the_gathered_permutation_count(monkeypatch, n_samples, chunk_rows):
    rng = np.random.default_rng(n_samples)
    n_rules, n_classes = 6, 3
    kept = rng.integers(0, 9, size=(n_samples, n_rules)) / 8.0
    kept[rng.random((n_samples, n_rules)) < 0.5] = 0.0
    y_index = rng.integers(0, n_classes, size=n_samples)
    y_index[rng.random(n_samples) < 0.2] = -1  # a label the model does not know
    classes = np.array([0, 1, 2, 0, 1, 2])
    for_class = np.array([True, True, False, True, False, True])
    speaks_for = np.where(for_class[None, :], y_index[:, None] == classes[None, :], y_index[:, None] != classes[None, :])
    observed = (kept * speaks_for).sum(axis=0)
    chunk = chunk_rows or 25
    if chunk_rows:
        monkeypatch.setattr(rp, '_CHUNK_ELEMENTS', 8 * n_samples * chunk_rows)
    for seed in range(3):
        stream = np.random.default_rng(seed)
        got = rp._monte_carlo_log10_p(kept, classes, for_class, observed, y_index, 25, stream)
        reference = np.random.default_rng(seed)
        want = _gathered_monte_carlo(kept, classes, for_class, observed, y_index, 25, reference, chunk)
        assert np.array_equal(got, want)
        assert stream.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize('dtype', [np.int64, np.int32, np.int8])
def test_shuffling_labels_draws_what_shuffling_an_index_matrix_draws(dtype):
    # The Monte Carlo test relies on NumPy: Generator.permuted draws one bounded integer per element whatever the
    # items are, so the labels can be shuffled themselves, and the chunk split does not change the stream.
    rng = np.random.default_rng(0)
    for n_samples in (1, 2, 17, 300):
        labels = rng.integers(-1, 5, size=n_samples).astype(dtype)
        for seed in range(3):
            by_index, by_label = np.random.default_rng(seed), np.random.default_rng(seed)
            expected = [labels[by_index.permuted(np.tile(np.arange(n_samples), (size, 1)), axis=1)]
                        for size in (5, 1, 17)]
            got = [by_label.permuted(np.tile(labels, (size, 1)), axis=1) for size in (5, 1, 17)]
            assert all(np.array_equal(a, b) for a, b in zip(expected, got))
            assert by_index.bit_generator.state == by_label.bit_generator.state
            whole = np.random.default_rng(seed).permuted(np.tile(labels, (23, 1)), axis=1)
            assert np.array_equal(np.concatenate(got), whole)


def test_evidence_counts_the_samples_covered_by_significant_rules_in_every_pass_layout(wine, partitions):
    X, y = wine
    # Class 0 and a third of class 2: some rules fire nowhere, so fewer fuzzy columns are kept than there are rules.
    rows = (y == 0) | ((y == 2) & (np.arange(len(y)) % 3 == 0))
    X, y = X[rows], y[rows]
    snapped = ri.import_tree(_tree(*wine), X=wine[0], y=wine[1], partitions=partitions)
    firing = snapped.firing(X)
    n_rules, n_fuzzy = firing.shape[1], int((firing > 0).any(axis=0).sum())
    assert 0 < n_fuzzy < n_rules

    default = rp.rule_evidence(snapped, X, y, n_permutations=99, random_state=0)
    significant = [index for index, row in enumerate(default['rules'])
                   if row['q_value'] is not None and row['q_value'] <= default['alpha']]
    assert significant and default['monte_carlo_skipped'] is None
    assert default['coverage_significant'] == (firing[:, significant] > 0).any(axis=1).mean()

    n_samples = len(y)
    # Two passes (the fuzzy columns fit, the whole matrix does not), the fired matrix kept; and, with a limit too
    # small for it, a last pass that fires the model again.
    for entries in (n_samples * n_fuzzy, n_samples * n_rules - 1):
        assert rp.rule_evidence(snapped, X, y, n_permutations=99, random_state=0, max_kept_entries=entries) == default

    tree = ri.as_rule_classifier(DecisionTreeClassifier(max_leaf_nodes=12, random_state=0).fit(*wine))
    exact = rp.rule_evidence(tree, *wine)
    covered = [index for index, row in enumerate(exact['rules']) if row['q_value'] <= exact['alpha']]
    assert covered and exact['coverage_significant'] == (tree.firing(wine[0])[:, covered] > 0).any(axis=1).mean()
    for entries in (1, 12 * len(wine[1]) // 8 - 1, 12 * len(wine[1])):
        assert rp.rule_evidence(tree, *wine, max_kept_entries=entries) == exact


def test_holm_adjusts_step_down_and_is_never_below_benjamini_hochberg():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # Sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 is 0.02, 0.03, 0.06, 0.04; the running maximum keeps the order.
    assert np.allclose(rp._holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(rp._holm(np.array([0.5, 0.9])), [1.0, 1.0]) and len(rp._holm(np.array([]))) == 0
    rng = np.random.default_rng(0)
    for _ in range(20):
        values = rng.uniform(size=rng.integers(1, 30)) ** 3
        assert np.all(rp._holm(values) >= rp._benjamini_hochberg(values) - 1e-12)


def test_evidence_reports_holm_as_a_sensitivity_analysis(wine, partitions):
    tree = ri.as_rule_classifier(DecisionTreeClassifier(max_leaf_nodes=12, random_state=0).fit(*wine))
    snapped = ri.import_tree(_tree(*wine), X=wine[0], y=wine[1], partitions=partitions)
    for model, kwargs in ((tree, {}), (snapped, dict(n_permutations=99, random_state=0))):
        e = rp.rule_evidence(model, *wine, **kwargs)
        holm = [index for index, row in enumerate(e['rules'])
                if row['holm_value'] is not None and row['holm_value'] <= e['alpha']]
        bh = {index for index, row in enumerate(e['rules']) if row['q_value'] is not None and row['q_value'] <= e['alpha']}
        assert set(holm) <= bh and e['n_significant_holm'] == len(holm) <= e['n_significant']
        assert e['share_significant_holm'] == len(holm) / e['n_rules']
        firing = model.firing(wine[0])
        expected = float((firing[:, holm] > 0).any(axis=1).mean()) if holm else 0.0
        assert e['coverage_significant_holm'] == pytest.approx(expected)
        tested = [row for row in e['rules'] if row['q_value'] is not None]
        assert all(row['holm_value'] >= row['q_value'] - 1e-12 for row in tested)


def _count_firings(monkeypatch):
    calls = []
    original = rl.MasterRuleBase.compute_firing_strengths

    def counted(self, *args, **kwargs):
        calls.append(len(args))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(rl.MasterRuleBase, 'compute_firing_strengths', counted)
    return calls


@pytest.mark.parametrize('kind', ['tree', 'boosting', 'snapped', 'one_vs_rest', 'interval_type2'])
def test_report_fires_the_rules_once_and_its_rows_are_those_of_eval_rules(wine, partitions, monkeypatch, kind):
    import ex_fuzzy
    X, y = wine
    if kind == 'tree':
        model = ri.import_tree(_tree(X, y))
    elif kind == 'boosting':
        model = ri.as_rule_classifier(GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0).fit(X, y))
    elif kind == 'snapped':
        model = ri.import_tree(_tree(X, y), X=X, y=y, partitions=partitions)
    elif kind == 'one_vs_rest':
        from sklearn.multiclass import OneVsRestClassifier
        model = ri.as_rule_classifier(OneVsRestClassifier(_tree(X, y)).fit(X, y))
    else:
        native = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, fuzzy_type=fs.FUZZY_SETS.t2)
        model = ri.as_rule_classifier(native.fit(X, y, n_gen=3, pop_size=10, random_state=0))

    # Rules evaluated as rules (an exact import of trees finds its rules by descending the trees: see below).
    for routed in [model] + list(getattr(model, 'members', [])):
        monkeypatch.setattr(routed, '_leaf_router', None)
    calls = _count_firings(monkeypatch)
    report = rp.rule_report(model, X, y)
    members = len(model.members) if kind == 'one_vs_rest' else 0
    # Each member of a one-vs-rest model, and the model's own rule base, except a one-vs-rest model's: the union of crisp
    # members takes its columns from the members' firing.
    assert len(calls) == members + (kind != 'one_vs_rest')
    del calls[:]
    given = rp.rule_report(model, X, y, firing=model.firing(X))
    # The firing the test computes for the argument, the members' (a one-vs-rest model fires them itself), and an
    # interval Type-2 model fires itself again: its winners need the unaveraged strengths.
    assert given == report and len(calls) == 1 + members + (kind == 'interval_type2')
    monkeypatch.undo()

    # Against the evaluation tools on their own firing, rule by rule.
    class_indexes = rp._rule_class_indexes(model)
    if rp._rule_for_class(model).all() and np.array_equal(class_indexes, model.rule_base.get_consequents()):
        evaluator = eval_rules.evalRuleBase(model.rule_base, model.prepare_inputs(X), rp._labels_index(model, y))
        assert [row['support'] for row in report['rules']] == evaluator.compute_pattern_support().tolist()
        assert [row['confidence'] for row in report['rules']] == evaluator.compute_pattern_confidence().tolist()
    assert report['predictive']['accuracy'] == float(np.mean(model.predict(X) == y))
    assert [row['coverage'] for row in report['rules']] == model.firing(X).mean(axis=0).tolist()
    if kind in ('tree', 'snapped', 'interval_type2'):
        winners = model.explainable_predict(X)[1]
        shares = np.bincount(winners[winners >= 0], minlength=len(report['rules'])) / len(X)
        assert [row['win_share'] for row in report['rules']] == shares.tolist()


def test_evidence_fires_the_rules_once_and_takes_a_firing_matrix(wine, partitions, monkeypatch):
    X, y = wine
    for model in (ri.import_tree(_tree(X, y)), ri.import_tree(_tree(X, y), X=X, y=y, partitions=partitions)):
        monkeypatch.setattr(model, '_leaf_router', None)  # rules evaluated as rules
        calls = _count_firings(monkeypatch)
        evidence = rp.rule_evidence(model, X, y, n_permutations=49, random_state=0)
        assert len(calls) == 1 and evidence['n_significant'] > 0
        del calls[:]
        given = rp.rule_evidence(model, X, y, n_permutations=49, random_state=0, firing=model.firing(X))
        assert given == evidence and len(calls) == 1  # the one call is the test's own `model.firing(X)`
        monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * len(model.rule_base.get_rules()) * 30)  # blocks of 30 samples
        blocked = rp.rule_evidence(model, X, y, n_permutations=49, random_state=0)
        assert rp.rule_evidence(model, X, y, n_permutations=49, random_state=0, firing=model.firing(X)) == blocked
        monkeypatch.undo()
    with pytest.raises(ValueError):
        rp.rule_evidence(model, X, y, firing=model.firing(X)[:-1])
    with pytest.raises(ValueError):
        rp.rule_report(model, X, y, firing=model.firing(X)[:, :-1])


def test_a_firing_handed_in_with_another_layout_gives_the_same_report_and_evidence(wine, partitions):
    """A column-major firing matrix, one cut out of a larger array and a list are read as the model's own matrix."""
    X, y = wine
    models = (ri.import_tree(_tree(X, y), X=X, y=y, partitions=partitions),
              ri.as_rule_classifier(GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0).fit(X, y)))
    for model in models:
        firing = model.firing(X)
        report = rp.rule_report(model, X, y)
        evidence = rp.rule_evidence(model, X, y, n_permutations=49, random_state=0)
        larger = np.zeros((len(X) + 3, firing.shape[1] + 2))
        larger[2:-1, 1:-1] = firing
        for given in (np.asfortranarray(firing), larger[2:-1, 1:-1], firing.tolist()):
            assert rp.rule_report(model, X, y, firing=given) == report
            assert rp.rule_evidence(model, X, y, n_permutations=49, random_state=0, firing=given) == evidence
        for given in (np.asfortranarray(firing), larger[2:-1, 1:-1]):
            checked = rp._checked_firing(model, given, len(X))
            assert checked.flags.c_contiguous and np.array_equal(checked, firing)
        assert rp._checked_firing(model, firing, len(X)) is firing  # the model's own matrix is not copied


def test_the_blocks_of_a_firing_handed_in_lie_in_memory_of_their_own(wine, monkeypatch):
    """A block cut from the whole matrix starts at another alignment than a block that was just fired, and some BLAS
    round differently for it: the products get a copy, as they got a fresh block before the firing was shared."""
    X, y = wine
    model = ri.as_rule_classifier(GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0).fit(X, y))
    firing = model.firing(X)
    scores = model.decision_scores(X)
    (start, stop, whole), = rp._firing_blocks(model, X, firing)
    assert (start, stop) == (0, len(X)) and whole is firing  # one block: the matrix itself, no copy
    assert model._scores_from(firing).tolist() == scores.tolist()

    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * len(model.rule_base.get_rules()) * 30)  # blocks of 30 samples
    blocks = list(rp._firing_blocks(model, X, firing))
    assert len(blocks) == -(-len(X) // 30)
    for start, stop, block in blocks:
        assert block.base is None and block.flags.c_contiguous and np.array_equal(block, firing[start:stop])
    multiplied = []
    product = model.mixture.scores
    monkeypatch.setattr(model.mixture, 'scores', lambda block: multiplied.append(block) or product(block))
    assert model._scores_from(firing).tolist() == scores.tolist()
    assert len(multiplied) == len(blocks) and all(block.base is None for block in multiplied)
