"""Deterministic edge coverage for FERL's public and legacy helper paths."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from ex_fuzzy import ferl as ferl_module
from ex_fuzzy.ferl import FERL, LearnedRampSet


X_SMALL = np.array([[0.0], [0.2], [0.8], [1.0]])
Y_SMALL = np.array([0, 0, 1, 1])


@pytest.fixture()
def small_tree():
    """A stable root with two non-overlapping leaves."""
    return FERL(
        n_partitions=2,
        max_rules=4,
        min_improvement=-1.0,
        target_metric="purity",
        random_state=0,
    ).fit(X_SMALL, Y_SMALL, patience=2)


def test_scalar_split_metrics_and_learned_ramps_cover_edge_cases():
    assert np.isinf(ferl_module._weighted_gini_index(np.array([]), np.array([])))
    assert np.isinf(ferl_module._weighted_gini_index(np.zeros(2), np.array([0, 1])))
    assert ferl_module._gini_index(np.array([])) == 0.0
    assert ferl_module._gini_index(np.array([0, 1])) == 0.5
    assert ferl_module._complete_classification_index(
        np.array([]), np.array([]), np.array([])
    ) == 0.0
    # Macro F1 goes from 1/3 (class 0 never predicted) to 1: a relative gain of 2.
    assert ferl_module._complete_classification_index(
        np.array([0, 1]), np.array([1, 1]), np.array([0, 1])
    ) == pytest.approx(2.0)
    assert ferl_module.compute_purity(np.array([False, False]), np.array([0, 1])) == 0.0
    assert ferl_module.compute_purity(np.array([True, True]), np.array([0, 1])) == 0.5
    assert np.isinf(ferl_module.compute_fuzzy_purity(
        np.ones(2), np.array([0, 1]), minimum_coverage_threshold=1.1
    ))
    assert ferl_module.compute_fuzzy_cci(
        np.array([0, 1]), np.ones(2), np.array([0, 0]), np.array([0, 1]), 1.1
    ) == -1.0

    below = LearnedRampSet(0.5, 0.0, "below", name="low")
    above = LearnedRampSet(0.5, 0.1, "above")
    np.testing.assert_allclose(below(np.array([0.0, 1.0])), [1.0, 0.0])
    np.testing.assert_allclose(
        above.membership(np.array([0.4, 0.6])), [0.0, 1.0], atol=1e-15
    )

    no_gain = ferl_module._learned_best_cut(
        np.array([0.0, 1.0]), np.ones((2, 1)), np.ones(2), 0.0, 2.0
    )
    assert no_gain == (0.0, None)
    invalid_weights = ferl_module._learned_best_cut(
        np.array([0.0, 1.0]), np.eye(2), np.array([2.0, 0.0]), 0.5, 2.0
    )
    assert invalid_weights == (0.0, None)


@pytest.mark.parametrize(
    "X, y, message",
    [
        (np.array([0.0, 1.0]), np.array([0, 1]), "two-dimensional"),
        (np.ones((2, 1)), np.array([0]), "same number"),
        (np.empty((0, 1)), np.array([]), "at least one"),
        (np.array([[0.0], [np.inf]]), np.array([0, 1]), "NaN or infinite"),
        (np.ones((2, 1)), np.array([0, 0]), "two target classes"),
    ],
)
def test_fit_validates_training_arrays(X, y, message):
    with pytest.raises(ValueError, match=message):
        FERL().fit(X, y)


def test_fit_flattens_targets_checks_partitions_and_refreshes_feature_names():
    model = FERL(max_rules=1).fit(X_SMALL, Y_SMALL[:, None])
    assert model.classes_.tolist() == [0, 1]

    one_partition = copy.deepcopy(model.fuzzy_partitions_)
    with pytest.raises(ValueError, match="one fuzzy variable per feature"):
        FERL(fuzzy_partitions=one_partition).fit(np.c_[X_SMALL, X_SMALL], Y_SMALL)

    frame = pd.DataFrame(X_SMALL, columns=["amount"])
    named = FERL(max_rules=1).fit(frame, Y_SMALL)
    assert named.feature_names_in_.tolist() == ["amount"]
    named.fit(X_SMALL, Y_SMALL)
    assert not hasattr(named, "feature_names_in_")


def test_prediction_input_validation_and_simple_helpers(small_tree):
    model = small_tree
    np.testing.assert_array_equal(model._as_array(np.array([0.2])), [[0.2]])
    with pytest.raises(ValueError, match="one- or two-dimensional"):
        model.predict(np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="1 features"):
        model.predict(np.zeros((2, 2)))

    assert model._majority_class(np.array([])) == 0
    assert model._majority_class(np.array([9, 1]), np.array([1.0, 0.0])) == 0
    np.testing.assert_allclose(model._class_probabilities(np.array([])), [0.5, 0.5])
    np.testing.assert_allclose(
        model._class_probabilities(np.array([0, 1]), np.zeros(2)), [0.5, 0.5]
    )
    assert model._get_best_possible_coverage(np.empty((0, 1)), np.array([])) == 0.0


def test_legacy_leaf_prediction_and_path_apis(small_tree, monkeypatch):
    model = small_tree
    X = np.array([[0.1], [0.9]])
    observed = np.array([[True], [False]])

    probabilities = model._predict_proba_direct_leaves(X, observed)
    assert probabilities.shape == (2, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    memberships, predictions = model.predict_all_leaves(X, observed)
    matrix, predictions_array, names = model.predict_all_leaves_matrix(X, observed)
    assert names == list(memberships)
    np.testing.assert_allclose(matrix, np.column_stack(list(memberships.values())))
    np.testing.assert_array_equal(predictions_array, list(predictions.values()))

    pred, strength, paths = model._predict_direct_leaves(X)
    assert pred.shape == strength.shape == paths.shape == (2,)
    model._cached_leaves = []
    pred, strength, paths = model._predict_direct_leaves(X)
    np.testing.assert_array_equal(pred, model._root["prediction"])
    np.testing.assert_array_equal(paths, "root")
    model._invalidate_leaf_cache()

    leaf = next(iter(model._get_all_leaf_nodes().values()))
    assert model._get_path_to_leaf(model._root) == []
    assert model._get_node_path(model._root) == []
    assert model._get_node_path({"name": "root_F0_bad_F0_L1"}) == [(0, 1)]
    assert model._get_path_to_leaf({"name": "root_bad_F0_L1"})[-1] == {
        "type": "split", "feature": 0, "fuzzy_set": 1
    }
    alone = model._calculate_membership_to_leaf(X, leaf, observed)
    shared = {}
    np.testing.assert_array_equal(model._calculate_membership_to_leaf(X, leaf, observed, shared), alone)
    assert shared
    np.testing.assert_array_equal(model._calculate_membership_to_leaf(X, leaf, observed, shared), alone)
    # An error in a fuzzy set is not hidden.
    path = model._get_path_to_leaf(leaf)
    fuzzy_set = model.fuzzy_partitions_[path[0]["feature"]][path[0]["fuzzy_set"]]
    monkeypatch.setattr(fuzzy_set, "membership", lambda values: (_ for _ in ()).throw(RuntimeError("broken set")))
    with pytest.raises(RuntimeError, match="broken set"):
        model._calculate_membership_to_leaf(X, leaf, observed)


def test_recursive_probability_fallbacks_and_prediction_modes(small_tree):
    model = small_tree
    X = np.array([[0.1], [0.9]])
    observed = np.ones_like(X, dtype=bool)

    result = model._predict_proba(X, model._root)
    assert result.shape == (2, 2)
    root_only = copy.deepcopy(model._root)
    root_only.pop("children")
    root_only.pop("class_probabilities")
    np.testing.assert_allclose(model._predict_proba(X, root_only), 0.5)

    child = next(iter(model._root["children"].values()))
    saved_child_probs = child.pop("class_probabilities")
    saved_root_probs = model._root.pop("class_probabilities")
    try:
        result = model._predict_proba(X, model._root)
        assert np.isfinite(result).all()
    finally:
        child["class_probabilities"] = saved_child_probs
        model._root["class_probabilities"] = saved_root_probs

    for mode in ("winner", "soft", "soft_gate", "hard_gate"):
        model.prediction_mode = mode
        assert model.predict(X).shape == (2,)
        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    assert model.predict_with_path(X)[0].shape == (2,)
    assert model.firing_strength(X).shape == (2,)


def test_node_activation_and_evidence_empty_rule_paths(small_tree):
    model = small_tree
    X = np.array([[0.5]])
    observed = np.array([[False]])
    child = next(iter(model._root["children"].values()))
    child["class_probabilities"] = None
    model._invalidate_leaf_cache()
    M, consequents, names = model.node_activation_matrix(
        X, observed_mask=observed, membership_floor=0.2
    )
    assert M.shape[1] == len(consequents) == len(names)
    assert np.all(M >= 0.2)
    np.testing.assert_allclose(consequents.sum(axis=1), 1.0)

    root_only = FERL(max_rules=1, random_state=0).fit(X_SMALL, Y_SMALL)
    betp, belief, plausibility, ignorance = root_only.predict_ds(X)
    np.testing.assert_allclose(betp, 0.5)
    np.testing.assert_allclose(belief, 0.0)
    np.testing.assert_allclose(plausibility, 1.0)
    np.testing.assert_allclose(ignorance, 1.0)
    assert root_only.predict_dirichlet(X).shape == (1, 2)
    assert root_only.predict_credal(X)[0].shape == (1, 2)
    assert root_only.predict_set(X).all()


def test_tree_introspection_printing_and_lookup(small_tree, capsys):
    model = small_tree
    children = list(model._root["children"].values())
    children[0]["aux_purity_cache"] = {}
    children[0]["quality_improvement"] = 0.125

    model.print_tree()
    output = capsys.readouterr().out
    assert "FERL tree" in output and "split_criterion=0.125" in output
    assert model.get_tree_stats() == {
        "total_nodes": 3, "leaves": 2, "internal": 1, "depth": 1
    }
    assert model._find_node_by_name(children[0]["name"]) is children[0]
    assert model._node_has_children("missing") is False
    assert model._get_node_children_names("missing") == []
    assert model._get_node_children_names(children[0]["name"]) == []


def test_dummy_nodes_real_splits_and_multiway_expansion(small_tree):
    model = small_tree
    root = model._root
    prediction = model._split_node_dummy(root, 0, 0, X_SMALL, Y_SMALL)
    dummy_name = "root_F0_L0_dummy"
    assert prediction in model.classes_ and dummy_name in root["children"]
    with pytest.raises(ValueError, match="already exists"):
        model._split_node_dummy(root, 0, 0, X_SMALL, Y_SMALL)
    model.node_dict_access[dummy_name] = root["children"][dummy_name]
    model._delete_node_dummy(root, 0, 0)
    assert dummy_name not in root["children"] and dummy_name not in model.node_dict_access
    model._delete_node_dummy({}, 0, 0)

    root["aux_purity_cache"] = {"feature": -1}
    model._expand_multiway(root, X_SMALL, Y_SMALL)
    root["aux_purity_cache"] = {"feature": 0}
    model._expand_multiway(root, X_SMALL, Y_SMALL)  # existing names are skipped

    fresh = FERL(n_partitions=2, max_rules=1).fit(X_SMALL, Y_SMALL)
    fresh._root["aux_purity_cache"] = {
        "split_criterion": 0.5,
        "feature": 0,
        "fuzzy_set": 0,
        "coverage": 0.5,
        "child_decision": 0,
    }
    fresh._split_node(fresh._root, X_SMALL, Y_SMALL)
    fresh._root["child_splits"][0][0] = True
    with pytest.raises(ValueError, match="already exists"):
        fresh._split_node(fresh._root, X_SMALL, Y_SMALL)


def test_split_checks_sampling_depth_and_recursive_selection(small_tree, monkeypatch):
    model = small_tree
    root = model._root
    depth_node = copy.deepcopy(root)
    depth_node["depth"] = model.max_depth
    assert model._node_purity_checks(depth_node, X_SMALL, Y_SMALL) == -np.inf
    assert model._node_cci_checks(depth_node, X_SMALL, Y_SMALL)[0] == -np.inf

    blocked = copy.deepcopy(root)
    blocked.pop("children", None)
    blocked["father_path"] = [np.zeros(2, dtype=bool)]
    blocked["child_splits"] = [np.ones(2, dtype=bool)]
    assert model._node_purity_checks(blocked, X_SMALL, Y_SMALL) == -np.inf
    assert blocked["aux_purity_cache"]["feature"] == -1

    model.sample_for_splits = True
    model.sample_size = 2
    model._rng = np.random.default_rng(0)
    sample_node = copy.deepcopy(root)
    sample_node["child_splits"] = [np.ones(2, dtype=bool)]
    assert np.isfinite(model._node_purity_checks(sample_node, X_SMALL, Y_SMALL))

    scores = {"root": 0.0, **{name: 1.0 for name in root["children"]}}
    monkeypatch.setattr(model, "_node_purity_checks", lambda node, X, y: scores[node["name"]])
    assert model._get_best_node_split(root, X_SMALL, Y_SMALL)[1] != "root"

    values = {"root": (0.0, 1.0)}
    values.update({name: (0.0, 0.0) for name in root["children"]})
    monkeypatch.setattr(
        model, "_node_cci_checks", lambda node, X, y, ctx=None: values[node["name"]]
    )
    ctx = {"sentinel": True}
    assert model._get_best_node_split_cci(root, X_SMALL, Y_SMALL, ctx)[1] != "root"


def test_cci_context_and_candidate_coverage_edges(small_tree):
    model = small_tree
    model.prediction_mode = "winner"
    model.consistent_cci = False
    model.coverage_weight = 0.5
    context = model._build_cci_context(X_SMALL, Y_SMALL)
    assert context["base_votes"] is None
    assert context["uncovered_mask"].shape == Y_SMALL.shape

    candidate = copy.deepcopy(model._root)
    candidate.pop("children", None)
    candidate["father_path"] = [np.ones(2, dtype=bool)]
    candidate["child_splits"] = [np.ones(2, dtype=bool)]
    model.coverage_threshold = 2.0
    cci, purity = model._node_cci_checks(candidate, X_SMALL, Y_SMALL, context)
    assert cci == -np.inf and purity == np.inf
    assert candidate["aux_purity_cache"]["feature"] == -1


def _root_only_learned(**kwargs):
    model = FERL(
        n_partitions=2, max_rules=1, split_mode="learned", random_state=0,
        **kwargs,
    ).fit(X_SMALL, Y_SMALL)
    return model, model._build_cci_context(X_SMALL, Y_SMALL)


def test_learned_candidate_sampling_coverage_and_cached_results():
    model, context = _root_only_learned(learned_width=0.2, coverage_weight=0.5)
    context["sample_indices"] = np.arange(len(Y_SMALL))
    context["uncovered_mask"] = np.ones(len(Y_SMALL), dtype=bool)
    score, purity = model._learned_cci_candidates(model._root, context)
    assert np.isfinite(score) and np.isfinite(purity)
    assert model._learned_cci_candidates(model._root, context) == (score, purity)

    model._root.pop("_learned_aux")
    model.coverage_threshold = 2.0
    score, purity = model._learned_cci_candidates(model._root, context)
    assert score == -np.inf and purity == np.inf

    model._root["_learned_exhausted"] = True
    assert model._learned_cci_candidates(model._root, context) == (-np.inf, np.inf)


def test_bootstrap_learned_candidate_rejects_too_few_cut_replicates():
    # fit refuses learned_n_boot < 2 with bootstrap widths, so the scan is reached with the option changed after the fit
    model, context = _root_only_learned(learned_width="bootstrap")
    model.learned_n_boot = 1
    score, purity = model._learned_cci_candidates(model._root, context)
    assert score == -np.inf and purity == np.inf


def test_remaining_path_coverage_and_dummy_branches(small_tree):
    model = small_tree
    root = model._root
    np.testing.assert_array_equal(
        model._get_node_samples_mask(root, X_SMALL), np.ones(4, dtype=bool)
    )
    # Invalid legacy path components are ignored independently.
    invalid_path = {"name": "legacy", "_cached_path": [(2, 0), (0, 9)]}
    np.testing.assert_array_equal(
        model._get_node_samples_mask(invalid_path, X_SMALL), np.ones(4, dtype=bool)
    )
    assert model._get_node_path({"name": "root"}) == []

    model._get_node_samples_mask = lambda node, X: np.zeros(len(X), dtype=bool)
    assert model._get_best_possible_coverage(X_SMALL, Y_SMALL) == 0.0

    weighted = small_tree
    weighted._get_node_samples_mask = FERL._get_node_samples_mask.__get__(weighted)
    assert weighted._get_best_possible_coverage(
        X_SMALL, Y_SMALL, sample_weight=np.zeros(len(Y_SMALL))
    ) == 0.0

    fresh = FERL(n_partitions=2, max_rules=1).fit(X_SMALL, Y_SMALL)
    prediction = fresh._split_node_dummy(fresh._root, 0, 0, X_SMALL, Y_SMALL)
    assert prediction in fresh.classes_
    dummy = "root_F0_L0_dummy"
    del fresh._root["children"][dummy]
    fresh.node_dict_access[dummy] = {"name": dummy}
    fresh._delete_node_dummy(fresh._root, 0, 0)
    assert dummy not in fresh.node_dict_access
    fresh._root["children"][dummy] = {"name": dummy}
    fresh._delete_node_dummy(fresh._root, 0, 0)


def test_prediction_defaults_zero_membership_and_internal_fallbacks(small_tree):
    model = small_tree
    outside = np.array([[10.0]])
    observed = np.ones_like(outside, dtype=bool)

    model._invalidate_leaf_cache()
    assert model._predict_direct_leaves(outside)[0].shape == (1,)
    np.testing.assert_allclose(model._predict_proba_direct_leaves(outside), 0.5)
    assert model.predict_all_leaves(outside)[0]

    with_root_prior = model._predict_proba(outside, model._root)
    np.testing.assert_allclose(with_root_prior, [model._root["class_probabilities"]])
    prior = model._root.pop("class_probabilities")
    try:
        np.testing.assert_allclose(model._predict_proba(outside, model._root), 0.5)
    finally:
        model._root["class_probabilities"] = prior

    model._cached_all_nodes = []
    pred, memberships, paths = model._predict_all_nodes(outside, observed)
    np.testing.assert_array_equal(pred, model._root["prediction"])
    np.testing.assert_array_equal(memberships, 1.0)
    np.testing.assert_array_equal(paths, "root")
    model._invalidate_leaf_cache()

    child = next(iter(model._root["children"].values()))
    child["class_probabilities"] = None
    model.prediction_mode = "soft_gate"
    np.testing.assert_allclose(model.predict_proba(outside), 0.5)

    assert model.predict(outside, observed_mask=observed).shape == (1,)
    assert model.predict_with_path(outside, observed_mask=observed)[0].shape == (1,)
    assert model.firing_strength(outside, observed_mask=observed).shape == (1,)
    assert model.predict_credal(outside, leaves_only=True)[0].shape == (1, 2)

    # A deliberately stale cache exercises the defensive child-lookup guards.
    model._cached_all_nodes = [{
        "prediction": model._root["prediction"],
        "name": "root",
        "path_features": [],
        "path_fuzzy_sets": [],
        "path_length": 0,
    }]
    model._predict_all_nodes(outside, observed)
    model._predict_proba_all_nodes(outside, observed)
    model._invalidate_leaf_cache()

    leaf = next(iter(model._get_all_leaf_nodes().values()))
    original_path = model._get_path_to_leaf
    model._get_path_to_leaf = lambda node: [{"type": "metadata"}]
    try:
        np.testing.assert_array_equal(
            model._calculate_membership_to_leaf(outside, leaf, observed), [1.0]
        )
    finally:
        model._get_path_to_leaf = original_path


def test_print_tree_without_optional_child_quality(small_tree, capsys):
    model = small_tree
    children = list(model._root["children"].values())
    children[0].pop("aux_purity_cache", None)
    children[1]["aux_purity_cache"] = {}
    children[1].pop("quality_improvement", None)
    model.print_tree()
    assert "split_criterion" not in capsys.readouterr().out


def test_multiway_duplicate_and_new_sibling_paths():
    model = FERL(n_partitions=2, max_rules=1).fit(X_SMALL, Y_SMALL)
    root = model._root
    root["aux_purity_cache"] = {"feature": 0}
    root["children"] = {}
    duplicate_name = "root_F0_L0"
    model.node_dict_access[duplicate_name] = {"name": duplicate_name}
    model._expand_multiway(root, X_SMALL, Y_SMALL)
    assert duplicate_name not in root["children"]
    assert "root_F0_L1" in root["children"]


def test_learned_split_accepts_an_existing_children_dictionary():
    model, _ = _root_only_learned(learned_width=0.2)
    root = model._root
    root["children"] = {}
    model._split_node_learned(root, X_SMALL, Y_SMALL, {
        "feature": 0,
        "learned_center": 0.5,
        "learned_h": 0.1,
        "split_criterion": 0.25,
    })
    assert len(root["children"]) == 2


def test_pruning_one_child_recursive_removal_and_default_alpha(small_tree, monkeypatch):
    model = small_tree
    child = next(iter(model._root["children"].values()))
    one_child = copy.deepcopy(model._root)
    one_child["children"] = {child["name"]: copy.deepcopy(child)}
    assert model._calculate_complexity_measure(one_child, X_SMALL, Y_SMALL) == np.inf

    deep = {
        "name": "parent",
        "children": {"nested": {"name": "nested", "children": {"gone": {"name": "gone"}}}},
    }
    model.node_dict_access.update({name: {"name": name} for name in ("parent", "nested", "gone")})
    model._remove_from_node_dict(deep)
    assert not {"parent", "nested", "gone"} & set(model.node_dict_access)
    model._remove_from_node_dict({"name": "already-absent"})
    model._prune_subtree({"name": "leaf"}, X_SMALL, Y_SMALL)

    model.ccp_alpha = -np.inf
    assert model.cost_complexity_pruning(X_SMALL, Y_SMALL) == [0.0]

    nested_parent = next(iter(model._root["children"].values()))
    nested_parent["children"] = {"nested-leaf": {"name": "nested-leaf"}}
    monkeypatch.setattr(model, "_calculate_complexity_measure", lambda *args: 0.0)
    weakest, alpha = model._find_weakest_link(X_SMALL, Y_SMALL)
    assert weakest is model._root and alpha == 0.0

    sequence = iter([(nested_parent, 0.0), (None, np.inf)])
    monkeypatch.setattr(model, "_find_weakest_link", lambda X, y: next(sequence))
    monkeypatch.setattr(model, "_prune_subtree", lambda *args: None)
    assert model.cost_complexity_pruning(X_SMALL, Y_SMALL, alpha=1.0) == [0.0, 0.0]


def test_pruning_helpers_and_tree_restore(small_tree):
    model = small_tree
    root = model._root
    child = next(iter(root["children"].values()))
    empty_child = copy.deepcopy(child)
    empty_child["existing_membership"] = np.zeros(len(Y_SMALL))
    assert model._calculate_node_impurity(empty_child, X_SMALL, Y_SMALL) == 0.0
    assert model._calculate_subtree_impurity(child, X_SMALL, Y_SMALL) >= 0.0
    assert model._calculate_subtree_impurity(root, X_SMALL, Y_SMALL) >= 0.0
    assert model._count_leaves(root) == 2
    assert model._calculate_complexity_measure(child, X_SMALL, Y_SMALL) == np.inf

    weakest, alpha = model._find_weakest_link(X_SMALL, Y_SMALL)
    assert weakest is root and np.isfinite(alpha)
    backup = model._deep_copy_tree()
    old_names = set(model.node_dict_access)
    model._prune_subtree(root, X_SMALL, Y_SMALL)
    assert "children" not in root and set(model.node_dict_access) == {"root"}
    model._restore_tree(backup)
    assert set(model.node_dict_access) == old_names
    assert model.cost_complexity_pruning(X_SMALL, Y_SMALL, alpha=np.inf)


def test_fit_with_pruning_uses_training_or_explicit_validation_data():
    train_model = FERL(
        n_partitions=2, max_rules=3, min_improvement=-1.0,
        target_metric="purity", random_state=0,
    )
    alpha, score = train_model.fit_with_pruning(X_SMALL, Y_SMALL)
    assert np.isfinite(alpha) and 0.0 <= score <= 1.0

    validation_model = FERL(
        n_partitions=2, max_rules=3, min_improvement=-1.0,
        target_metric="purity", random_state=0,
    )
    alpha, score = validation_model.fit_with_pruning(
        X_SMALL, Y_SMALL, X_val=X_SMALL[::-1], y_val=Y_SMALL[::-1]
    )
    assert np.isfinite(alpha) and 0.0 <= score <= 1.0


def test_cci_rewards_isolating_a_rare_class_that_accuracy_would_ignore():
    # 10 of 100 samples are class 1. Predicting it on 8 of them and on 12 of class 0 lowers accuracy (0.90 -> 0.86)
    # but raises macro F1 (0.47 -> 0.73), so the split counts as an improvement.
    y = np.r_[np.ones(10, dtype=int), np.zeros(90, dtype=int)]
    before = np.zeros(100, dtype=int)
    after = np.r_[np.ones(8, dtype=int), np.zeros(2, dtype=int), np.ones(12, dtype=int), np.zeros(78, dtype=int)]
    assert np.mean(after == y) < np.mean(before == y)
    gain = ferl_module._complete_classification_index(y, before, after)
    assert gain == pytest.approx((0.7255 - 0.4737) / 0.4737, abs=1e-3)
    # The labels may be anything sortable; passing them as classes gives the same value.
    names = np.array(['no', 'yes'])
    assert ferl_module._complete_classification_index(names[y], names[before], names[after], names) == gain


def test_cci_from_class_codes_recounts_only_changes_and_matches_to_the_bit():
    rng = np.random.default_rng(3)
    for n_classes in (2, 3, 5):
        y = rng.integers(n_classes, size=400)
        before = rng.integers(n_classes, size=400)
        actual = np.bincount(y, minlength=n_classes)
        counts = ferl_module._f1_counts(y, before, n_classes)
        classes = np.arange(n_classes)
        for share in (0.0, 0.02, 0.3, 1.0):
            after = before.copy()
            moved = rng.random(400) < share
            after[moved] = rng.integers(n_classes, size=moved.sum())
            assert ferl_module._cci_from_codes(y, before, after, actual, counts) == \
                ferl_module._complete_classification_index(y, before, after, classes)
    # A previous prediction with macro F1 0 (no class right) gives the new macro F1 itself.
    y, before, after = np.array([0, 1]), np.array([1, 0]), np.array([0, 0])
    gain = ferl_module._cci_from_codes(y, before, after, np.bincount(y), ferl_module._f1_counts(y, before, 2))
    assert gain == ferl_module._complete_classification_index(y, before, after) == pytest.approx(1 / 3)


def _gini_data(n=600, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 4))
    y = np.where(X[:, 0] + 0.3 * rng.random(n) > 0.9, 2, (X[:, 1] > 0.6).astype(int))
    return X, np.array(["low", "mid", "high"])[y]


def test_batched_gini_scan_picks_what_scoring_each_candidate_would():
    X, y = _gini_data()
    model = FERL(n_partitions=4, max_rules=6, target_metric="purity", coverage_threshold=0.05, random_state=0)
    model.fit(X, y, patience=6)
    memberships = model._get_cached_memberships(X)
    for node in [model._root, *model.node_dict_access.values()]:
        if node["depth"] >= model.max_depth:
            continue
        improvement = model._node_purity_checks(node, X, y)
        father = ferl_module.compute_fuzzy_purity(node["existing_membership"], y, model.coverage_threshold)
        best, choice = -np.inf, (-1, -1)
        for feature, sets in enumerate(memberships.values()):
            for index in range(len(sets)):
                if node["father_path"][feature][index] and node["child_splits"][feature][index]:
                    truth = sets[index] * node["existing_membership"]
                    gain = father - ferl_module.compute_fuzzy_purity(truth, y, model.coverage_threshold)
                    if gain > best:
                        best, choice = gain, (feature, index)
        assert improvement == best
        cache = node["aux_purity_cache"]
        assert (cache["feature"], cache["fuzzy_set"]) == choice
        if choice[0] != -1:
            truth = memberships[choice[0]][choice[1]] * node["existing_membership"]
            assert cache["child_decision"] == model._majority_class(y, truth)
            assert cache["coverage"] == ferl_module._calculate_coverage(truth, len(y))


def test_gini_tree_from_cached_scans_equals_rescanning_every_node(monkeypatch):
    X, y = _gini_data(seed=9)
    kwargs = dict(n_partitions=3, max_rules=25, max_depth=6, min_improvement=0.0, target_metric="purity",
                  random_state=0)
    cached = FERL(**kwargs).fit(X, y, patience=25)
    scan = FERL._get_best_node_split

    def rescan(self, node, X, y):
        node.pop("_purity_scan", None)
        return scan(self, node, X, y)

    monkeypatch.setattr(FERL, "_get_best_node_split", rescan)
    rescanned = FERL(**kwargs).fit(X, y, patience=25)
    assert cached.tree_rules == rescanned.tree_rules > 3
    assert list(cached.node_dict_access) == list(rescanned.node_dict_access)
    np.testing.assert_array_equal(cached.predict_proba(X), rescanned.predict_proba(X))
    assert all("_purity_scan" not in node for node in [cached._root, *cached.node_dict_access.values()])


def test_coverage_bound_is_computed_only_for_a_positive_threshold(monkeypatch):
    calls = []

    def bound(self, X, y, sample_weight=None):
        calls.append(1)
        return 0.0

    monkeypatch.setattr(FERL, "_get_best_possible_coverage", bound)
    X, y = _gini_data()
    FERL(n_partitions=3, max_rules=10, target_metric="purity", random_state=0).fit(X, y)
    assert calls == []  # with threshold 0, no coverage can stop the loop
    FERL(n_partitions=3, max_rules=10, target_metric="purity", coverage_threshold=0.01, random_state=0).fit(X, y)
    assert len(calls) == 1  # a bound below the threshold stops the loop after the first split


def test_growing_a_tree_never_predicts_the_training_set(monkeypatch):
    """The split search reads no whole-tree prediction of X."""
    X, y = _gini_data(n=300, seed=4)
    calls = []
    for name in ("_predict_all_nodes", "predict_with_path"):
        original = getattr(FERL, name)

        def spy(self, *args, _original=original, _name=name, **kwargs):
            calls.append(_name)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(FERL, name, spy)
    gini = FERL(n_partitions=3, max_rules=30, min_improvement=0.02, target_metric="purity", random_state=0)
    gini.fit(X, y, patience=2)
    assert calls == []
    # A fit that stops by patience leaves no node list behind: the one made during its last scan holds the root's
    # placeholder prediction, which the gated and winner prediction modes would read.
    assert gini.tree_rules < 30
    assert not hasattr(gini, "_cached_all_nodes")
    gini.predict(X)
    assert [node["prediction"] for node in gini._cached_all_nodes if node["path_length"] == 0] == [gini._root["prediction"]]
    FERL(n_partitions=3, max_rules=4, target_metric="purity", random_state=0).fit(X, y)
    FERL(n_partitions=3, max_rules=4, random_state=0).fit(X, y)
    assert "_predict_all_nodes" not in calls


@pytest.mark.parametrize("metric", ["purity", "cci"])
@pytest.mark.parametrize("mode", ["soft", "soft_gate", "hard_gate", "winner"])
def test_a_fitted_tree_predicts_what_a_rebuilt_node_list_predicts(metric, mode):
    """The node list a fit used for its last scan holds the root's placeholder prediction (-1): neither a fit that
    stops early nor one that reaches ``max_rules`` may leave it behind, in any prediction mode."""
    X, y = _gini_data(n=300, seed=4)
    for stops_early, kwargs, patience in ((True, dict(max_rules=30, min_improvement=0.02), 2),
                                          (False, dict(max_rules=6, min_improvement=-1.0), 6)):
        model = FERL(n_partitions=3, target_metric=metric, prediction_mode=mode, random_state=0, **kwargs)
        model.fit(X, y, patience=patience)
        assert (model.tree_rules < kwargs["max_rules"]) == stops_early
        assert not hasattr(model, "_cached_all_nodes")
        without_list = pickle.dumps(model)
        predicted, proba = model.predict(X), model.predict_proba(X)
        assert np.isin(predicted, model.classes_).all()
        assert [node["prediction"] for node in model._cached_all_nodes if node["path_length"] == 0] == \
            [model._root["prediction"]]
        model._invalidate_leaf_cache()
        np.testing.assert_array_equal(model.predict(X), predicted)
        np.testing.assert_array_equal(model.predict_proba(X), proba)
        # and a pickle round trip, from the model with or without its node list
        model.predict(X)
        for blob in (without_list, pickle.dumps(model)):
            back = pickle.loads(blob)
            np.testing.assert_array_equal(back.predict(X), predicted)
            np.testing.assert_array_equal(back.predict_proba(X), proba)


def test_pruning_and_restoring_keep_the_node_list_in_step_with_the_tree():
    X, y = _gini_data(n=300, seed=4)
    model = FERL(n_partitions=3, max_rules=8, min_improvement=-1.0, target_metric="purity",
                 prediction_mode="hard_gate", random_state=0).fit(X, y, patience=8)
    model.predict(X)                                              # the list of the full tree exists
    backup = model._deep_copy_tree()
    model.cost_complexity_pruning(X, y, alpha=np.inf)
    assert len(model.node_dict_access) < len(backup["node_dict"])
    for _ in ("pruned", "restored"):
        proba = model.predict_proba(X)
        assert {node["name"] for node in model._cached_all_nodes} == set(model.node_dict_access)
        model._invalidate_leaf_cache()
        np.testing.assert_array_equal(model.predict_proba(X), proba)
        model._restore_tree(backup)


@pytest.mark.parametrize("mode", ["hard_gate", "winner"])
def test_a_pickle_with_a_stale_node_list_predicts_from_the_tree(mode):
    """Models pickled before the list was kept in step with the tree carry one whose root predicts -1."""
    X, y = _gini_data(n=300, seed=4)
    kwargs = dict(n_partitions=3, max_rules=30, min_improvement=0.02, target_metric="purity", prediction_mode=mode,
                  random_state=0)
    model = FERL(**kwargs).fit(X, y, patience=2)
    expected = model.predict(X)
    model.predict(X)
    for node in model._cached_all_nodes:
        if node["path_length"] == 0:
            node["prediction"] = -1
    back = pickle.loads(pickle.dumps(model))
    assert not hasattr(back, "_cached_all_nodes")
    np.testing.assert_array_equal(back.predict(X), expected)
    assert np.isin(back.predict(X), back.classes_).all()


def _ramp_partitions(n_features, dead_first=False):
    """Hand-built partitions (lists of ramp sets); with ``dead_first`` feature 0's first set never meets the data."""
    sets = []
    for feature in range(n_features):
        variable = [LearnedRampSet(0.3, 0.3, "below"), LearnedRampSet(0.5, 0.4, "above"),
                    LearnedRampSet(0.8, 0.2, "below")]
        if dead_first and feature == 0:
            variable[0] = LearnedRampSet(-100.0, 1.0, "below")
        sets.append(variable)
    return sets


def _slow_scan(model, node, ctx, X, y):
    """What scoring every candidate of a node, one at a time and on all rows, would pick: (cci, purity, feature,
    fuzzy set, coverage, child decision, every candidate's cci)."""
    memberships = model._get_cached_memberships(X)
    base_votes = ctx["base_votes"]
    before = model.classes_[np.argmax(base_votes, axis=1)]
    best = (-np.inf if model.tree_rules <= 3 else 0.0, np.inf, -1, -1, 0.0, None)
    ccis = {}
    for feature in range(len(model.fuzzy_partitions_)):
        for index in range(len(model.fuzzy_partitions_[feature])):
            if not (node["father_path"][feature][index] and node["child_splits"][feature][index]):
                continue
            full = memberships[feature][index] * node["existing_membership"]
            coverage = np.sum(full) / len(y)
            if coverage < model.coverage_threshold:
                continue
            probabilities = model._class_probabilities(y, full)
            after = model.classes_[np.argmax(base_votes + full[:, None] * probabilities[None, :], axis=1)]
            cci = ferl_module.compute_fuzzy_cci(y, full, before, after, model.coverage_threshold, model.classes_)
            purity = ferl_module.compute_fuzzy_purity(full, y, model.coverage_threshold)
            ccis[(feature, index)] = cci
            if cci > best[0] or (cci == best[0] and purity < best[1]):
                best = (cci, purity, feature, index, coverage, model._majority_class(y, full))
    return best, ccis


def _check_scan_against_slow(model, node, X, y):
    ctx = model._build_cci_context(X, y)
    cci, purity = model._node_cci_checks(node, X, y, ctx)
    (s_cci, s_purity, s_feature, s_index, s_coverage, s_decision), _ = _slow_scan(model, node, ctx, X, y)
    aux = node["aux_purity_cache"]
    assert (cci, purity) == (s_cci, s_purity)
    if s_feature == -1:
        assert aux["feature"] == -1
        return aux
    assert (aux["feature"], aux["fuzzy_set"]) == (s_feature, s_index)
    assert aux["coverage"] == s_coverage and aux["child_decision"] == s_decision
    return aux


def test_a_candidate_without_membership_takes_its_known_results():
    """A fuzzy set that never meets the node scores 0.0 with infinite purity and the first class, as scoring it would;
    it is chosen when it comes first and nothing scores above it (``best_cci`` is still -inf)."""
    rng = np.random.default_rng(1)
    X = rng.random((120, 3))
    y = (X[:, 1] > 0.5).astype(int) + 1
    for coverage_threshold in (0.0, 0.05):
        model = FERL(fuzzy_partitions=_ramp_partitions(3, dead_first=True), max_rules=2, random_state=0,
                     coverage_threshold=coverage_threshold).fit(X, y)
        assert not model._get_cached_memberships(X)[0][0].any()      # the dead set comes first in the scan
        fresh = [np.ones(3, dtype=bool) for _ in range(3)]
        alone = [np.zeros(3, dtype=bool) for _ in range(3)]
        alone[0][0] = True
        for tree_rules in (1, 5):                                    # best_cci starts at -inf, then at 0.0
            model.tree_rules = tree_rules
            ctx = model._build_cci_context(X, y)
            for child_splits in (fresh, alone):
                node = {**model._root, "child_splits": child_splits}
                _, ccis = _slow_scan(model, node, ctx, X, y)
                assert ((0, 0) in ccis) == (coverage_threshold == 0.0)      # a positive threshold skips it
                aux = _check_scan_against_slow(model, node, X, y)
                if child_splits is alone and coverage_threshold == 0.0:
                    assert ccis[(0, 0)] == 0.0
                    if tree_rules == 1:
                        # chosen while best_cci was -inf, with the known results
                        assert (aux["feature"], aux["fuzzy_set"]) == (0, 0)
                        assert aux["purity"] == np.inf and aux["child_decision"] == model.classes_[0]


def _cci_data(n=260, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 5))
    X[:, 3] = (X[:, 3] > 0.5).astype(float)                  # a binary and a one-hot pair give empty memberships
    X[:, 4] = 1.0 - X[:, 3]
    y = np.digitize(X[:, 0] + 0.6 * X[:, 3] + 0.25 * rng.normal(size=n), [0.5, 1.0, 1.4])
    return X, y


def test_kept_candidate_statics_give_every_scan_of_a_fit_what_scoring_each_candidate_gives(monkeypatch):
    X, y = _cci_data()
    scans = {"checked": 0, "kept": 0}
    original = FERL._node_cci_checks

    def checked(self, node, X_, y_, ctx=None):
        result = original(self, node, X_, y_, ctx)
        if node["depth"] < self.max_depth:
            scans["kept"] += sum(len(entries) for entries in self._cci_static.values())
            (cci, purity, feature, index, coverage, decision), _ = _slow_scan(self, node, ctx, X, y)
            aux = node["aux_purity_cache"]
            assert result == (cci, purity)
            assert (aux["feature"], aux["fuzzy_set"]) == ((feature, index) if feature != -1 else (-1, -1))
            if feature != -1:
                assert aux["coverage"] == coverage and aux["child_decision"] == decision
            scans["checked"] += 1
        return result

    monkeypatch.setattr(FERL, "_node_cci_checks", checked)
    kept = FERL(n_partitions=3, max_rules=12, max_depth=4, min_improvement=0.0, random_state=0).fit(X, y, patience=12)
    assert scans["checked"] > 30 and scans["kept"] > 0
    assert not hasattr(kept, "_cci_static") and b"_cci_static" not in pickle.dumps(kept)

    # The same fit with every scan starting from nothing: same tree, same probabilities.
    def forgetting(self, node, X_, y_, ctx=None):
        self._cci_static = {}
        return original(self, node, X_, y_, ctx)

    monkeypatch.setattr(FERL, "_node_cci_checks", forgetting)
    fresh = FERL(n_partitions=3, max_rules=12, max_depth=4, min_improvement=0.0, random_state=0).fit(X, y, patience=12)
    assert kept.tree_rules == fresh.tree_rules > 4
    assert list(kept.node_dict_access) == list(fresh.node_dict_access)
    np.testing.assert_array_equal(kept.predict_proba(X), fresh.predict_proba(X))


def test_sampled_splits_keep_no_candidate_statics(monkeypatch):
    X, y = _cci_data()
    sizes = []
    original = FERL._node_cci_checks

    def spy(self, node, X_, y_, ctx=None):
        result = original(self, node, X_, y_, ctx)
        sizes.append(sum(len(entries) for entries in self._cci_static.values()))
        return result

    monkeypatch.setattr(FERL, "_node_cci_checks", spy)
    FERL(n_partitions=3, max_rules=8, sample_for_splits=True, sample_size=100, random_state=0).fit(X, y)
    assert sizes and set(sizes) == {0}
    FERL(n_partitions=3, max_rules=8, random_state=0).fit(X, y)
    assert sizes[-1] > 0


def test_scores_on_the_support_rows_equal_scoring_every_row():
    """Deep nodes whose membership is exactly 0 on most rows, in several configurations of the scan."""
    rng = np.random.default_rng(5)
    X = rng.random((300, 4))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 1] + 0.2 * rng.normal(size=300), [0.6, 1.0])
    for kwargs in (dict(), dict(coverage_threshold=0.03), dict(max_depth=3, n_partitions=5), dict(coverage_weight=0.5)):
        model = FERL(**{**dict(max_rules=14, random_state=0, n_partitions=4, min_improvement=0.0), **kwargs}).fit(X, y, patience=8)
        sparse = [node for node in model.node_dict_access.values()
                  if 2 <= node["depth"] < model.max_depth and (node["existing_membership"] == 0).mean() > 0.3]
        assert sparse
        for node in sparse[:4]:
            node.pop("aux_purity_cache", None)
            if kwargs.get("coverage_weight"):
                continue                                  # the slow scan has no coverage reward
            _check_scan_against_slow(model, node, X, y)


def test_a_scan_computes_its_baseline_macro_f1_once(monkeypatch):
    X, y = _cci_data(n=200)
    model = FERL(n_partitions=3, max_rules=6, random_state=0).fit(X, y)
    ctx = model._build_cci_context(X, y)
    baseline = ctx["base_counts"]
    seen = []
    original = ferl_module._macro_f1

    def spy(true_positive, predicted, actual):
        seen.append(true_positive is baseline[0])
        return original(true_positive, predicted, actual)

    monkeypatch.setattr(ferl_module, "_macro_f1", spy)
    for node in model.node_dict_access.values():
        model._node_cci_checks(node, X, y, ctx)
    assert sum(seen) == 1 and len(seen) > 10                 # candidates were scored: only one used the baseline
    # given or recomputed, the baseline gives the same CCI
    rng = np.random.default_rng(0)
    codes, after = rng.integers(3, size=90), rng.integers(3, size=90)
    truth = rng.integers(3, size=90)
    counts, actual = ferl_module._f1_counts(truth, codes, 3), np.bincount(truth, minlength=3)
    before = float(original(counts[0], counts[1], actual))
    assert ferl_module._cci_from_codes(truth, codes, after, actual, counts, before) == \
        ferl_module._cci_from_codes(truth, codes, after, actual, counts)


def test_support_rows_include_memberships_that_are_positive_but_tiny():
    """A membership of 1e-12 still moves a row whose votes are all 0 (nothing fires there yet): the support test is
    strictly > 0, not a tolerance."""
    X, y = _cci_data(n=240, seed=7)
    model = FERL(n_partitions=3, max_rules=3, random_state=0).fit(X, y)
    rng = np.random.default_rng(0)
    existing = np.where(rng.random(len(y)) < 0.5, 0.0, np.where(rng.random(len(y)) < 0.5, 1e-12, 1.0))
    node = {**model._root, "existing_membership": existing}
    original = model._build_cci_context

    def nothing_fires(X_, y_):
        ctx = original(X_, y_)
        ctx["base_votes"] = np.zeros_like(ctx["base_votes"])
        ctx["base_codes"] = np.argmax(ctx["base_votes"], axis=1)
        ctx["base_counts"] = ferl_module._f1_counts(ctx["y_codes"], ctx["base_codes"], len(model.classes_))
        return ctx

    model._build_cci_context = nothing_fires
    _check_scan_against_slow(model, node, X, y)


def _slow_gini_choice(model, node, X, y):
    """(best improvement, feature, fuzzy set) scoring every allowed candidate on its own, first strict maximum."""
    memberships = model._get_cached_memberships(X)
    father = ferl_module.compute_fuzzy_purity(node["existing_membership"], y, model.coverage_threshold)
    best = (-np.inf, -1, -1)
    for feature, sets in enumerate(memberships.values()):
        for index in range(len(sets)):
            if node["father_path"][feature][index] and node["child_splits"][feature][index]:
                truth = sets[index] * node["existing_membership"]
                gain = father - ferl_module.compute_fuzzy_purity(truth, y, model.coverage_threshold)
                if gain > best[0]:
                    best = (gain, feature, index)
    return best


@pytest.mark.parametrize("extra", [dict(), dict(multiway_splits=True), dict(coverage_threshold=0.05)])
def test_gini_scan_of_a_split_node_reuses_what_it_kept(monkeypatch, extra):
    X, y = _gini_data(n=400, seed=11)
    kwargs = dict(n_partitions=4, max_rules=30, max_depth=5, min_improvement=0.0, target_metric="purity",
                  random_state=0, **extra)
    seen = {"scans": 0, "rescans": 0}
    original = FERL._node_purity_checks
    scanned = set()

    def checked(self, node, X_, y_):
        improvement = original(self, node, X_, y_)
        if node["depth"] < self.max_depth:
            seen["scans"] += 1
            seen["rescans"] += node["name"] in scanned
            scanned.add(node["name"])
            best, feature, index = _slow_gini_choice(self, node, X, y)
            assert improvement == best
            aux = node["aux_purity_cache"]
            assert (aux["feature"], aux["fuzzy_set"]) == (feature, index)
            if feature != -1:
                truth = self._get_cached_memberships(X)[feature][index] * node["existing_membership"]
                assert aux["coverage"] == ferl_module._calculate_coverage(truth, len(y))
                assert aux["child_decision"] == self._majority_class(y, truth)
        return improvement

    monkeypatch.setattr(FERL, "_node_purity_checks", checked)
    kept = FERL(**kwargs).fit(X, y, patience=30)
    assert seen["rescans"] > 2                              # parents were scanned again after their splits
    assert not hasattr(kept, "_gini_scans") and b"_gini_scans" not in pickle.dumps(kept)

    def forgetting(self, node, X_, y_):
        self._gini_scans = {}
        return original(self, node, X_, y_)

    monkeypatch.setattr(FERL, "_node_purity_checks", forgetting)
    fresh = FERL(**kwargs).fit(X, y, patience=30)
    assert kept.tree_rules == fresh.tree_rules > 5
    assert list(kept.node_dict_access) == list(fresh.node_dict_access)
    np.testing.assert_array_equal(kept.predict_proba(X), fresh.predict_proba(X))


def test_sampled_gini_scans_are_not_kept_and_every_scan_draws(monkeypatch):
    X, y = _gini_data(n=400, seed=12)
    sizes, draws, scans = [], [], []
    original = FERL._node_purity_checks

    def spy(self, node, X_, y_):
        before = self._rng.bit_generator.state
        result = original(self, node, X_, y_)
        scans.append(node["depth"] < self.max_depth)
        draws.append(self._rng.bit_generator.state != before)
        sizes.append(len(self._gini_scans))
        return result

    monkeypatch.setattr(FERL, "_node_purity_checks", spy)
    FERL(n_partitions=3, max_rules=10, target_metric="purity", sample_for_splits=True, sample_size=150,
         random_state=0).fit(X, y)
    assert draws == scans and any(scans) and set(sizes) == {0}


def test_one_cdf_and_a_search_draw_what_choice_with_p_draws():
    """The bootstrap's draw: Generator.choice(n, n, p=p) is cdf.searchsorted(random(n), side='right'), the same rows and
    the same generator state, so the cdf is built once per node."""
    master = np.random.default_rng(1)
    for n in (1, 2, 4, 7, 50, 1000, 20000):
        for kind in range(4):
            weights = master.random(n) ** (1 + kind) + (1e-6 if kind < 3 else 0.0)
            if kind == 3:
                weights[master.random(n) < 0.5] = 0.0                 # zero-probability rows are never drawn
                weights[0] += 1.0
            p = weights / weights.sum()
            seed = int(master.integers(1 << 30))
            a, b = np.random.default_rng(seed), np.random.default_rng(seed)
            cdf = p.cumsum()
            cdf /= cdf[-1]
            drawn = cdf.searchsorted(b.random(n), side="right")
            np.testing.assert_array_equal(a.choice(n, n, p=p), drawn)
            assert a.bit_generator.state == b.bit_generator.state
            assert (p[drawn] > 0).all()


def test_bootstrap_cut_from_cell_counts_equals_sorting_the_resample():
    rng = np.random.default_rng(2)
    checked = none = 0
    for n in (4, 5, 9, 60, 700):
        for n_classes in (2, 3, 8):
            for kind in ("continuous", "binary", "few", "ties", "nearly-constant", "signed-zero"):
                for repeat in range(3):
                    x = {"continuous": lambda: rng.normal(size=n),
                         "binary": lambda: (rng.random(n) < rng.choice([0.02, 0.3, 0.5])).astype(float),
                         "few": lambda: rng.integers(0, 6, n) * 0.1,
                         "ties": lambda: np.round(rng.normal(size=n), 1),
                         "nearly-constant": lambda: np.where(np.arange(n) < max(1, n // 50), 1.0, 0.0),
                         "signed-zero": lambda: np.where(rng.random(n) < 0.5, -0.0, np.where(rng.random(n) < 0.5, 0.0, 1.0)),
                         }[kind]()
                    codes = rng.integers(0, n_classes, n)
                    if repeat == 0:                                  # an informative feature
                        codes = np.minimum(n_classes - 1, (x > np.median(x)).astype(int) + rng.integers(0, 2, n) * (n_classes > 2))
                    one_hot = np.eye(n_classes)[codes]
                    weights = rng.random(n) + 1e-6
                    p = weights / weights.sum()
                    order = np.argsort(x, kind="mergesort")
                    values, cell = ferl_module._distinct_value_cells(x, order, codes, n_classes)
                    for _ in range(5):
                        idx = rng.choice(n, n, p=p)
                        _, expected = ferl_module._learned_best_cut(x[idx], one_hot[idx], np.ones(n), 1.0, float(n))
                        got = ferl_module._bootstrap_cut(values, cell, idx, n_classes, n)
                        checked += 1
                        none += expected is None
                        assert (got is None) == (expected is None) and (expected is None or got == expected)
    assert checked > 1000 and none > 20                        # both outcomes occur


def test_learned_ramp_widths_equal_the_choice_and_sort_form_and_leave_the_generator_where_it_was(monkeypatch):
    rng = np.random.default_rng(4)
    X = np.round(rng.random((150, 4)), 2)
    X[:, 3] = (X[:, 3] > 0.5)
    y = np.digitize(X[:, 0] + 0.4 * X[:, 3] + 0.2 * rng.normal(size=150), [0.5, 1.0])
    model = FERL(split_mode="learned", n_partitions=3, max_rules=1, learned_n_boot=9, random_state=0).fit(X, y)
    existing = np.where(rng.random(150) < 0.3, 0.0, rng.random(150) + 0.05)
    node = {**model._root, "existing_membership": existing}
    ctx = model._build_cci_context(X, y)

    recorded = []

    class Recording(LearnedRampSet):
        def __init__(self, center, h, direction, name=""):
            super().__init__(center, h, direction, name)
            recorded.append((center, h, direction))

    monkeypatch.setattr(ferl_module, "LearnedRampSet", Recording)
    model._rng = np.random.default_rng(3)
    model._learned_cci_candidates(node, ctx)

    # the same search written with choice and a sort per replicate
    reference_rng = np.random.default_rng(3)
    region = existing > 1e-6
    n_eff = int(region.sum())
    ym = np.eye(3)[np.searchsorted(model.classes_, y)][region]
    wm, Xm = existing[region], X[region]
    Wm = wm.sum()
    parent = 1.0 - (((ym * wm[:, None]).sum(0) / Wm) ** 2).sum()
    expected = []
    for feature in range(4):
        x = Xm[:, feature]
        if ferl_module._learned_best_cut(x, ym, wm, parent, Wm)[1] is None:
            continue
        cuts = []
        for _ in range(9):
            idx = reference_rng.choice(n_eff, n_eff, p=wm / Wm)
            cut = ferl_module._learned_best_cut(x[idx], ym[idx], np.ones(n_eff), 1.0, float(n_eff))[1]
            if cut is not None:
                cuts.append(cut)
        if len(cuts) >= 2:
            h = max(float(np.std(cuts)), 1e-3 * (float(x.max() - x.min()) + 1e-9))
            expected += [(float(np.mean(cuts)), h, "below"), (float(np.mean(cuts)), h, "above")]
    assert recorded == expected and len(expected) >= 4
    assert model._rng.bit_generator.state == reference_rng.bit_generator.state


def _random_weights(rng, rows, n):
    """Membership-like rows: dense, sparse (many exact zeros), a row of zeros and one of a single non-zero value."""
    weights = rng.random((rows, n)) * (rng.random((rows, n)) < rng.random((rows, 1)))
    weights[0] = 0.0
    if rows > 1:
        weights[1] = 0.0
        weights[1, rng.integers(n)] = rng.random()
    return weights


def test_batched_row_and_class_sums_equal_summing_each_vector_alone():
    """The batched scans rely on NumPy summing every row of a C-contiguous array like the row alone (one pairwise
    tree), also above 8,192 values, where NumPy up to 2.2 buffers rows; the module checks it once at import."""
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 8, 9, 100, 4097, 8192, 8193, 20001):
        for rows in (1, 2, 5, 33):
            block = _random_weights(rng, rows, n)
            expected = np.array([row.sum() for row in block])
            np.testing.assert_array_equal(ferl_module._row_sums(block), expected)
            for n_classes in (2, 3, 8, 9):
                codes = rng.integers(n_classes, size=n)
                groups = ferl_module._class_groups(codes)
                sums = ferl_module._class_sums(block, groups)
                assert sums.shape == (rows, len(np.unique(codes))) and sums.flags.c_contiguous
                for r in range(rows):
                    reference = [block[r][codes == c].sum() for c in np.unique(codes)]
                    np.testing.assert_array_equal(sums[r], reference)
    assert ferl_module._ROWS_SUM_LIKE_1D == ferl_module._rows_sum_like_1d()


@pytest.mark.parametrize("labels", ["int", "string"])
@pytest.mark.parametrize("threshold", [0.0, 0.05, 0.6])
def test_class_distribution_and_purity_from_class_sums_equal_the_per_candidate_functions(labels, threshold):
    rng = np.random.default_rng(1)
    for n, n_classes in ((9, 2), (60, 3), (500, 8), (9000, 4), (20001, 3)):
        names = np.array([f"class-{k}" for k in range(n_classes)]) if labels == "string" else np.arange(n_classes) * 3
        y = names[rng.integers(n_classes, size=n)]
        model = FERL(n_partitions=2)
        model.classes_ = np.unique(np.append(y, names))       # a class that is not in y (a sample may miss one)
        codes = model._label_codes(y)
        groups = ferl_module._class_groups(codes)
        block = _random_weights(rng, 6, n)
        sums = ferl_module._class_sums(block, groups)
        distributions = ferl_module._class_probabilities_from_sums(sums, groups[1], len(model.classes_))
        for r, weights in enumerate(block):
            np.testing.assert_array_equal(distributions[r], model._class_probabilities(y, weights))
            assert ferl_module._purity_from_sums(sums[r], np.sum(weights), n, threshold) == \
                ferl_module.compute_fuzzy_purity(weights, y, threshold)


def test_new_candidate_statics_equal_scoring_each_candidate_alone():
    X, y = _cci_data(n=240, seed=3)
    y = np.array(["a", "b", "c", "d"])[y]
    for kwargs in (dict(), dict(coverage_threshold=0.2), dict(consistent_cci=False), dict(sample_for_splits=True, sample_size=90)):
        model = FERL(n_partitions=3, max_rules=5, random_state=0, **kwargs).fit(X, y)
        ctx = model._build_cci_context(X, y)
        table = ctx["cached_memberships"]
        assert table.table.flags.c_contiguous
        assert all(table[f].base is table.table for f in table) and table.table.shape[0] == sum(map(len, model.fuzzy_partitions_))
        for node in list(model.node_dict_access.values())[:3]:
            existing = node["existing_membership"] if ctx["sample_indices"] is None else \
                node["existing_membership"][ctx["sample_indices"]]
            flat = np.arange(len(table.table))
            keys = list(zip(table.feature.tolist(), table.term.tolist()))
            statics = {}
            model._new_candidate_statics(ctx, existing, flat, keys, statics)
            assert list(statics) == keys
            for (feature, term), candidate in statics.items():
                full = table[feature][term] * existing
                assert candidate.total == np.sum(full) and candidate.coverage == np.sum(full) / len(full)
                if ctx["consistent"] and candidate.total != 0 and candidate.coverage >= model.coverage_threshold:
                    np.testing.assert_array_equal(candidate.probabilities, model._class_probabilities(ctx["y_sample"], full))
                    assert ferl_module._purity_from_sums(candidate.class_sums, candidate.total, len(full), model.coverage_threshold) == \
                        ferl_module.compute_fuzzy_purity(full, ctx["y_sample"], model.coverage_threshold)
                else:
                    assert candidate.probabilities is None


@pytest.mark.parametrize("block", [1, 700, 10 ** 7])
@pytest.mark.parametrize("extra", [dict(), dict(coverage_threshold=0.08), dict(coverage_threshold=0.9)])
def test_gini_scan_blocks_score_every_candidate_as_compute_fuzzy_purity_does(monkeypatch, block, extra):
    """Blocks of one candidate, a few, and all of them: every kept improvement and coverage equals the per-candidate
    functions to the bit (a NaN where father and candidate are both infinite), and so does the selection."""
    X, y = _gini_data(n=300, seed=7)
    kwargs = dict(n_partitions=4, max_rules=8, max_depth=4, min_improvement=-1.0, target_metric="purity",
                  random_state=0, **extra)
    model = FERL(**kwargs).fit(X, y, patience=8)
    monkeypatch.setattr(ferl_module, "_SCAN_BLOCK", block)
    memberships = model._get_cached_memberships(X)
    model._gini_scans = {}
    zero = {**model._root, "existing_membership": np.zeros(len(y)), "name": "zero"}
    scanned = 0
    for node in [zero, model._root, *model.node_dict_access.values()]:
        if node["depth"] >= model.max_depth:
            continue
        improvement = model._node_purity_checks(node, X, y)
        _, kept_improvement, kept_coverage = model._gini_scans[node["name"]]
        father = ferl_module.compute_fuzzy_purity(node["existing_membership"], y, model.coverage_threshold)
        best, choice = -np.inf, (-1, -1)
        for feature, sets in enumerate(memberships.values()):
            for index in range(len(sets)):
                if node["father_path"][feature][index] and node["child_splits"][feature][index]:
                    truth = sets[index] * node["existing_membership"]
                    gain = father - ferl_module.compute_fuzzy_purity(truth, y, model.coverage_threshold)
                    row = memberships.offsets[feature] + index
                    assert (kept_improvement[row] == gain) or (np.isnan(gain) and np.isnan(kept_improvement[row]))
                    assert kept_coverage[row] == ferl_module._calculate_coverage(truth, len(y))
                    if gain > best:
                        best, choice = gain, (feature, index)
        assert improvement == best
        aux = node["aux_purity_cache"]
        assert (aux["feature"], aux["fuzzy_set"]) == choice
        scanned += 1
    assert scanned > 2
    assert model._node_purity_checks(zero, X, y) == -np.inf and zero["aux_purity_cache"]["feature"] == -1


@pytest.mark.parametrize("extra", [dict(), dict(coverage_weight=0.5), dict(multiway_splits=True), dict(split_mode="learned"),
                                   dict(sample_for_splits=True, sample_size=120), dict(n_partitions=2, max_depth=2)])
def test_soft_vote_baseline_from_stored_memberships_equals_the_prediction_votes(monkeypatch, extra):
    """With ``consistent_cci`` and soft prediction the scan's baseline is accumulated from the memberships the nodes
    store; it equals ``_predict_proba_all_nodes`` of the (sampled) rows to the bit, and no whole-tree prediction runs."""
    X, y = _cci_data(n=260, seed=4)
    calls, checked = [], []
    original_proba, original_predict, original_context = (
        FERL._predict_proba_all_nodes, FERL.predict, FERL._build_cci_context)

    def spy(name, original):
        def wrapper(self, *args, **kwargs):
            calls.append(name)
            return original(self, *args, **kwargs)
        return wrapper

    def checking(self, X_, y_):
        before = len(calls)
        ctx = original_context(self, X_, y_)
        if not self.consistent_cci:
            return ctx
        assert len(calls) == before
        rows = X_ if ctx["sample_indices"] is None else X_[ctx["sample_indices"]]
        votes, total = original_proba(self, rows, np.ones_like(rows, dtype=bool), return_votes=True)
        np.testing.assert_array_equal(ctx["base_votes"], votes)
        if ctx["uncovered_mask"] is not None:
            np.testing.assert_array_equal(ctx["uncovered_mask"], total <= 1e-8)
        checked.append(self.tree_rules)
        return ctx

    monkeypatch.setattr(FERL, "_predict_proba_all_nodes", spy("proba", original_proba))
    monkeypatch.setattr(FERL, "predict", spy("predict", original_predict))
    monkeypatch.setattr(FERL, "_build_cci_context", checking)
    FERL(**{**dict(n_partitions=3, max_rules=10, min_improvement=0.0, random_state=0), **extra}).fit(X, y, patience=10)
    assert len(checked) > 3 and calls == []
    # the legacy scoring still predicts the tree
    FERL(n_partitions=3, max_rules=4, random_state=0, consistent_cci=False).fit(X, y)
    assert "predict" in calls


def _sets_on(model, rows):
    """Every fuzzy set of every feature evaluated on ``rows``, written independently of the library's table."""
    return [np.array([fuzzy_set.membership(rows[:, f]) for fuzzy_set in variable])
            for f, variable in enumerate(model.fuzzy_partitions_)]


@pytest.mark.parametrize("metric", ["cci", "purity"])
def test_sampled_scans_use_the_memberships_of_the_sample_and_draw_once_per_scan(monkeypatch, metric):
    """The memberships of a sample are those of its rows (a membership is elementwise), and the
    draws are the same ``choice`` as before: one per iteration for CCI, one per node scan for Gini."""
    X, y = _cci_data(n=300, seed=6)
    draws = []
    kwargs = dict(n_partitions=3, max_rules=8, min_improvement=0.0, random_state=0, sample_for_splits=True,
                  sample_size=90, target_metric=metric)
    original_context, original_scan = FERL._build_cci_context, FERL._node_purity_checks

    def context(self, X_, y_):
        state = copy.deepcopy(self._rng)
        ctx = original_context(self, X_, y_)
        expected = state.choice(len(X_), 90, replace=False)
        np.testing.assert_array_equal(ctx["sample_indices"], expected)
        assert self._rng.bit_generator.state == state.bit_generator.state
        for feature, on_sample in enumerate(_sets_on(self, X_[expected])):
            assert ctx["cached_memberships"][feature].flags.c_contiguous
            np.testing.assert_array_equal(ctx["cached_memberships"][feature], on_sample)
        draws.append(1)
        return ctx

    def scan(self, node, X_, y_):
        state = copy.deepcopy(self._rng)
        result = original_scan(self, node, X_, y_)
        if node["depth"] < self.max_depth:
            sample = state.choice(len(X_), 90, replace=False)
            assert self._rng.bit_generator.state == state.bit_generator.state
            on_sample = _sets_on(self, X_[sample])
            existing, labels = node["existing_membership"][sample], y_[sample]
            father = ferl_module.compute_fuzzy_purity(existing, labels, self.coverage_threshold)
            best = -np.inf
            for feature, sets in enumerate(on_sample):
                for index in range(len(sets)):
                    if node["father_path"][feature][index] and node["child_splits"][feature][index]:
                        gain = father - ferl_module.compute_fuzzy_purity(sets[index] * existing, labels, self.coverage_threshold)
                        best = max(best, gain)
            assert result == best
            draws.append(1)
        return result

    monkeypatch.setattr(FERL, "_build_cci_context", context)
    monkeypatch.setattr(FERL, "_node_purity_checks", scan)
    FERL(**kwargs).fit(X, y, patience=8)
    assert len(draws) > 3


def test_a_fit_above_fifty_thousand_rows_samples_its_splits():
    rng = np.random.default_rng(0)
    X = rng.random((50010, 3))
    y = (X[:, 0] + 0.3 * rng.random(50010) > 0.6).astype(int)
    seen = []
    original = FERL._build_cci_context

    def context(self, X_, y_):
        ctx = original(self, X_, y_)
        seen.append(len(ctx["sample_indices"]))
        return ctx

    FERL._build_cci_context = context
    try:
        model = FERL(n_partitions=3, max_rules=4, min_improvement=-1.0, sample_size=2000, random_state=0).fit(X, y, patience=4)
    finally:
        FERL._build_cci_context = original
    assert len(seen) > 1 and set(seen) == {2000} and model.tree_rules == 4



# ---------------------------------------------------------------------------------------------------------------
# fit_with_pruning returns the tree of the alpha it reports

_PRUNE_SETTINGS = [("fixed", "purity"), ("fixed", "cci"), ("learned", "cci")]
_PREDICTION_MODES = ["soft", "soft_gate", "hard_gate", "winner"]
_PRUNE_MODES = {"fixed": _PREDICTION_MODES, "learned": _PREDICTION_MODES}


def _prune_cases():
    return [
        pytest.param(split_mode, metric, mode, validated, id=f"{split_mode}-{metric}-{mode}-{'val' if validated else 'train'}")
        for split_mode, metric in _PRUNE_SETTINGS
        for mode in _PRUNE_MODES[split_mode]
        for validated in (False, True)
    ]


def _prune_kwargs(split_mode, metric, mode, max_rules=12):
    return dict(split_mode=split_mode, target_metric=metric, prediction_mode=mode, max_rules=max_rules,
                n_partitions=3, min_improvement=-1.0, random_state=0)


def _nodes_of_tree(root):
    """name -> node of every node reached from ``root`` (each name once)."""
    found = {}

    def walk(node):
        assert node["name"] not in found
        found[node["name"]] = node
        for child in node.get("children", {}).values():
            walk(child)

    walk(root)
    return found


def _nodes_of(model):
    return _nodes_of_tree(model._root)


def _assert_consistent_tree(model, X):
    """``tree_rules``, the tree, ``node_dict_access`` and what prediction reads all describe one tree."""
    found = _nodes_of(model)
    assert model.tree_rules == sum(1 for node in found.values() if not node.get("children"))
    assert set(model.node_dict_access) == set(found)
    for name, node in found.items():
        assert model.node_dict_access[name] is node
    for node in model.node_dict_access.values():
        for child_name, child in node.get("children", {}).items():
            assert model.node_dict_access[child_name] is child
    # Prediction reads the dictionary and the node list: with the dictionary rebuilt from the tree alone it is the same.
    rebuilt = copy.deepcopy(model)
    rebuilt.node_dict_access = _nodes_of(rebuilt)
    rebuilt._invalidate_leaf_cache()
    np.testing.assert_array_equal(model.predict(X), rebuilt.predict(X))
    np.testing.assert_array_equal(model.predict_proba(X), rebuilt.predict_proba(X))
    assert {entry["name"] for entry in model._cached_all_nodes} == set(found)


def _tree_state(model):
    """Everything a node says, by name, and the model's rule count."""
    return model.tree_rules, {
        name: (node["prediction"], node["class_probabilities"].tolist(), node["existing_membership"].tolist(),
               sorted(node.get("children", {})))
        for name, node in _nodes_of(model).items()
    }


def _pruning_data(seed=3):
    X, y = _gini_data(260, seed)
    X_val, y_val = _gini_data(150, seed + 50)
    return X, y, X_val, y_val


def _reference_pruning(model, X, y, X_val, y_val):
    """
    ``fit_with_pruning``'s selection with whole-model copies: the alphas of one full pruning of a copy of the fitted
    model, each tried on another copy, the first best validation macro F1 kept.
    """
    sequence = copy.deepcopy(model).cost_complexity_pruning(X, y, np.inf)
    best = None
    for alpha in sequence:
        candidate = copy.deepcopy(model)
        candidate.cost_complexity_pruning(X, y, alpha)
        score = f1_score(y_val, candidate.predict(X_val), average="macro")
        if best is None or score > best[1]:
            best = (alpha, score, candidate)
    return sequence, best


@pytest.mark.parametrize("split_mode, metric, mode, validated", _prune_cases())
def test_fit_with_pruning_leaves_one_consistent_tree_at_the_reported_alpha(split_mode, metric, mode, validated):
    X, y, X_val, y_val = _pruning_data()
    model = FERL(**_prune_kwargs(split_mode, metric, mode))
    alpha, score = model.fit_with_pruning(X, y, X_val, y_val) if validated else model.fit_with_pruning(X, y)
    X_score, y_score = (X_val, y_val) if validated else (X, y)

    _assert_consistent_tree(model, X_score)
    assert score == f1_score(y_score, model.predict(X_score), average="macro")
    assert model.tree_rules >= 1
    if mode == "soft":
        from ex_fuzzy.rule_import import import_ferl
        np.testing.assert_allclose(import_ferl(model).predict_proba(X_score), model.predict_proba(X_score), atol=1e-9)
    # The same model, pruned at the reported alpha from its unpruned fit.
    unpruned = FERL(**_prune_kwargs(split_mode, metric, mode)).fit(X, y)
    unpruned.cost_complexity_pruning(X, y, alpha)
    assert _tree_state(model) == _tree_state(unpruned)


@pytest.mark.parametrize("split_mode, metric, mode, validated", _prune_cases())
def test_fit_with_pruning_equals_pruning_copies_of_the_whole_model(split_mode, metric, mode, validated):
    X, y, X_val, y_val = _pruning_data(seed=4)
    kwargs = _prune_kwargs(split_mode, metric, mode)
    sequence, (best_alpha, best_score, best) = _reference_pruning(
        FERL(**kwargs).fit(X, y), X, y, X_val if validated else X, y_val if validated else y
    )
    model = FERL(**kwargs)
    alpha, score = model.fit_with_pruning(X, y, X_val, y_val) if validated else model.fit_with_pruning(X, y)

    assert alpha == best_alpha and score == best_score
    assert model.tree_rules == best.tree_rules
    assert _tree_state(model) == _tree_state(best)
    X_score = X_val if validated else X
    np.testing.assert_array_equal(model.predict(X_score), best.predict(X_score))
    np.testing.assert_array_equal(model.predict_proba(X_score), best.predict_proba(X_score))


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_fit_with_pruning_tries_the_alphas_of_one_full_pruning(split_mode, metric, monkeypatch):
    X, y, X_val, y_val = _pruning_data()
    kwargs = _prune_kwargs(split_mode, metric, "soft")
    sequence = copy.deepcopy(FERL(**kwargs).fit(X, y)).cost_complexity_pruning(X, y, np.inf)
    assert len(sequence) > 3

    alphas = []
    original = FERL.cost_complexity_pruning

    def spy(self, X_, y_, alpha=None):
        alphas.append(alpha)
        return original(self, X_, y_, alpha)

    monkeypatch.setattr(FERL, "cost_complexity_pruning", spy)
    alpha, _ = FERL(**kwargs).fit_with_pruning(X, y, X_val, y_val)
    # The full pruning, one pruning at each alpha of its sequence, and the last one at the best.
    assert alphas == [np.inf, *sequence, alpha]


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_a_model_that_needs_no_pruning_is_the_unpruned_fit(split_mode, metric):
    rng = np.random.default_rng(1)
    X = rng.random((200, 2))
    y = (X[:, 0] > 0.5).astype(int)
    kwargs = dict(split_mode=split_mode, target_metric=metric, max_rules=3, n_partitions=2,
                  min_improvement=-1.0, random_state=0)
    plain = FERL(**kwargs).fit(X, y)
    sequence = copy.deepcopy(plain).cost_complexity_pruning(X, y, np.inf)
    assert min(sequence) >= 0.0 and plain.tree_rules == 3

    model = FERL(**kwargs)
    alpha, score = model.fit_with_pruning(X, y)
    assert alpha == 0.0
    assert score == f1_score(y, plain.predict(X), average="macro")
    assert _tree_state(model) == _tree_state(plain)
    _assert_consistent_tree(model, X)
    np.testing.assert_array_equal(model.predict_proba(X), plain.predict_proba(X))


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_cost_complexity_pruning_called_directly_keeps_the_model_consistent(split_mode, metric):
    X, y, _, _ = _pruning_data()
    kwargs = _prune_kwargs(split_mode, metric, "soft")
    model = FERL(**kwargs).fit(X, y)
    full_rules = model.tree_rules
    assert full_rules > 4
    model.cost_complexity_pruning(X, y, np.inf)
    assert model.tree_rules == 1
    assert set(model.node_dict_access) == {"root"}
    _assert_consistent_tree(model, X)

    # Part of the way: the weakest links go while their measure is below alpha.
    sequence = copy.deepcopy(FERL(**kwargs).fit(X, y)).cost_complexity_pruning(X, y, np.inf)
    partial = FERL(**kwargs).fit(X, y)
    partial.cost_complexity_pruning(X, y, sequence[len(sequence) // 2])
    assert 1 < partial.tree_rules < full_rules
    _assert_consistent_tree(partial, X)


def test_the_tree_copy_shares_its_nodes_with_the_dictionary_and_a_restore_leaves_the_backup_alone():
    X, y, _, _ = _pruning_data()
    model = FERL(**_prune_kwargs("fixed", "purity", "soft")).fit(X, y)
    before = _tree_state(model)
    backup = model._deep_copy_tree()
    assert backup["root"] is not model._root
    assert _nodes_of_tree(backup["root"]).keys() == backup["node_dict"].keys()
    for name, node in _nodes_of_tree(backup["root"]).items():
        assert backup["node_dict"][name] is node

    for _ in range(2):
        model._restore_tree(backup)
        _assert_consistent_tree(model, X)
        assert _tree_state(model) == before
        model.cost_complexity_pruning(X, y, np.inf)
        assert model.tree_rules == 1
        assert backup["tree_rules"] == before[0] and len(backup["node_dict"]) == len(before[1])
        assert _nodes_of_tree(backup["root"]).keys() == backup["node_dict"].keys()


# ---------------------------------------------------------------------------------------------------------------
# learned splits with the other prediction modes, and the options they refuse

def _learned_sets(model):
    return [(type(s).__name__, s.center, s.h, s.direction) if isinstance(s, LearnedRampSet) else type(s).__name__
            for variable in model.fuzzy_partitions_ for s in variable]


@pytest.mark.parametrize("mode", ["soft_gate", "hard_gate", "winner"])
def test_learned_splits_fit_and_predict_in_every_prediction_mode(mode):
    X, y = _gini_data(200, 2)
    model = FERL(split_mode="learned", prediction_mode=mode, max_rules=6, random_state=0).fit(X, y)
    assert model.tree_rules > 1
    for predict_mode in _PREDICTION_MODES:
        model.prediction_mode = predict_mode
        assert np.isin(model.predict(X), model.classes_).all()
        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)


@pytest.mark.parametrize("options", [
    {"prediction_mode": "soft_gate"}, {"prediction_mode": "hard_gate"}, {"prediction_mode": "winner"},
    {"consistent_cci": False}, {"prediction_mode": "winner", "consistent_cci": False},
], ids=lambda options: "-".join(f"{key}={value}" for key, value in options.items()))
def test_a_learned_tree_is_the_same_whatever_the_prediction_mode(options):
    """The learned scan scores the soft vote: the mode only decides how the finished tree is read."""
    X, y = _gini_data(200, 2)
    kwargs = dict(split_mode="learned", max_rules=8, random_state=0)
    soft = FERL(**kwargs).fit(X, y)
    other = FERL(**kwargs, **options).fit(X, y)
    assert other.tree_rules > 1
    assert _tree_state(other) == _tree_state(soft)
    assert _learned_sets(other) == _learned_sets(soft)
    assert other._rng.bit_generator.state == soft._rng.bit_generator.state
    for mode in _PREDICTION_MODES:
        soft.prediction_mode = other.prediction_mode = mode
        np.testing.assert_array_equal(other.predict(X), soft.predict(X))
        np.testing.assert_array_equal(other.predict_proba(X), soft.predict_proba(X))


def test_learned_splits_refuse_multiway_expansion_and_unusable_bootstrap_widths():
    X, y = _gini_data(120, 2)
    with pytest.raises(ValueError, match="split_mode='learned' supports only multiway_splits=False"):
        FERL(split_mode="learned", multiway_splits=True).fit(X, y)
    # as it did for the purity criterion
    with pytest.raises(ValueError, match="split_mode='learned' supports only target_metric='cci'"):
        FERL(split_mode="learned", target_metric="purity").fit(X, y)
    # the fixed partition's multiway expansion is not affected
    assert FERL(multiway_splits=True, max_rules=6, random_state=0).fit(X, y).tree_rules > 1

    for n_boot in (0, 1):
        with pytest.raises(ValueError, match="learned_n_boot >= 2"):
            FERL(split_mode="learned", learned_n_boot=n_boot).fit(X, y)
        # a numeric width does not bootstrap
        assert FERL(split_mode="learned", learned_width=0.5, learned_n_boot=n_boot, max_rules=4,
                    random_state=0).fit(X, y).tree_rules > 1
    assert FERL(split_mode="learned", learned_n_boot=2, max_rules=4, random_state=0).fit(X, y).tree_rules > 1


_LEARNED_OPTIONS = [
    {"coverage_threshold": 0.05, "coverage_weight": 0.5},
    {"sample_for_splits": True, "sample_size": 80},
    {"consistent_cci": False},
    {"partition": "mdlp"},
    {"learned_width": 0.5},
    {"learned_width": 1.5, "learned_n_boot": 0},
    {"learned_n_boot": 2},
    {"reliability_k": 3.0},
    {"n_partitions": 2, "max_depth": 2},
    {"min_improvement": -1.0, "ccp_alpha": 0.3},
    {"backend": "cython"},
]


@pytest.mark.parametrize("mode", ["soft", "winner"])
@pytest.mark.parametrize("options", _LEARNED_OPTIONS, ids=lambda options: "-".join(map(str, options)))
def test_learned_splits_with_every_other_option_fit_and_predict(options, mode):
    if options.get("backend") == "cython":
        pytest.importorskip("ex_fuzzy._ferl_kernels")
    X, y = _gini_data(200, 2)
    y = np.unique(y, return_inverse=True)[1]       # integer labels: the leaf matrix is checked with others below
    model = FERL(split_mode="learned", prediction_mode=mode, max_rules=6, random_state=0, **options).fit(X, y)
    assert model.tree_rules > 1
    assert np.isin(model.predict(X), model.classes_).all()
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    if mode == "soft":
        betp, belief, plausibility, ignorance = model.predict_ds(X)
        np.testing.assert_allclose(betp.sum(axis=1), 1.0)
        model.predict_credal(X)
        model.predict_set(X)
    model.predict_all_leaves_matrix(X)
    model.node_activation_matrix(X)
    model.fit_with_pruning(X, y, X, y)


def test_the_leaf_matrix_keeps_the_type_of_the_labels():
    X, y = _gini_data(150, 2)
    for labels in (y, np.unique(y, return_inverse=True)[1] + 10):
        model = FERL(max_rules=5, random_state=0).fit(X, labels)
        matrix, predictions, names = model.predict_all_leaves_matrix(X)
        expected = model.predict_all_leaves(X)[1]
        assert predictions.dtype == np.asarray(labels).dtype
        np.testing.assert_array_equal(predictions, [expected[name] for name in names])
        assert matrix.shape == (len(X), len(names))


# ---------------------------------------------------------------------------------------------------------------
# membership tables are those of the array they are asked for

def _leaf_memberships_by_hand(model, X):
    """The membership of the rows of ``X`` to each leaf: the product along the leaf's path of its fuzzy sets."""
    result = {}
    for name, leaf in model._get_all_leaf_nodes().items():
        membership = np.ones(len(X))
        for feature, fuzzy_set in leaf.get("_cached_path", []):
            membership = membership * model.fuzzy_partitions_[feature][fuzzy_set].membership(X[:, feature])
        result[name] = membership
    return result


def _assert_leaf_memberships(model, X, memberships):
    expected = _leaf_memberships_by_hand(model, X)
    assert memberships.keys() == expected.keys()
    for name, values in memberships.items():
        np.testing.assert_array_equal(values, expected[name])


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_leaf_memberships_are_those_of_the_array_given_not_of_an_earlier_one(split_mode, metric):
    X, y, _, _ = _pruning_data()
    model = FERL(**_prune_kwargs(split_mode, metric, "soft", max_rules=8)).fit(X, y)
    assert model.tree_rules > 3
    untouched = copy.deepcopy(model)
    rng = np.random.default_rng(0)
    first, second = rng.random((50, 4)), rng.random((50, 4))

    memberships, _ = model.predict_all_leaves(first)
    _assert_leaf_memberships(model, first, memberships)
    later, _ = model.predict_all_leaves(second)
    _assert_leaf_memberships(model, second, later)
    fresh, _ = untouched.predict_all_leaves(second)
    for name in fresh:
        np.testing.assert_array_equal(later[name], fresh[name])
    # the training array too, which the fit itself used
    again, _ = model.predict_all_leaves(X)
    _assert_leaf_memberships(model, X, again)
    matrix, _, names = model.predict_all_leaves_matrix(second)
    np.testing.assert_array_equal(matrix, np.column_stack([fresh[name] for name in names]))


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_leaf_memberships_follow_an_array_changed_in_place(split_mode, metric):
    X, y, _, _ = _pruning_data()
    model = FERL(**_prune_kwargs(split_mode, metric, "soft", max_rules=8)).fit(X, y)
    new_data = np.random.default_rng(1).random((50, 4))
    data = new_data.copy()
    before, _ = model.predict_all_leaves(data)
    before = {name: values.copy() for name, values in before.items()}
    data *= 0.5
    after, _ = model.predict_all_leaves(data)
    _assert_leaf_memberships(model, data, after)
    assert any(not np.array_equal(before[name], after[name]) for name in after)
    # and the original again
    data[:] = new_data
    again, _ = model.predict_all_leaves(data)
    for name in again:
        np.testing.assert_array_equal(again[name], before[name])


def test_the_membership_table_of_other_data_is_not_kept_nor_does_it_keep_the_data():
    import gc
    import weakref

    X, y, _, _ = _pruning_data()
    model = FERL(**_prune_kwargs("fixed", "cci", "soft")).fit(X, y)
    other = np.random.default_rng(2).random(X.shape)
    table = model._get_cached_memberships(other)
    np.testing.assert_array_equal(table[1][0], model.fuzzy_partitions_[1][0].membership(other[:, 1]))
    # a table of the training array is not served for another array of its shape, nor kept
    assert model._get_cached_memberships(X) is not table
    assert len(model._membership_cache) == 0 and model._membership_source is None

    watched = np.random.default_rng(3).random(X.shape)
    model.predict_all_leaves(watched)
    model._get_cached_memberships(watched)
    reference = weakref.ref(watched)
    del watched, table
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_a_fit_after_membership_lookups_is_a_fit_without_them(split_mode, metric):
    X, y, _, _ = _pruning_data()
    X_other, y_other = _gini_data(len(X), 8)
    assert X_other.shape == X.shape
    kwargs = _prune_kwargs(split_mode, metric, "soft", max_rules=8)
    expected = FERL(**kwargs).fit(X_other, y_other)

    model = FERL(**kwargs).fit(X, y)
    model.predict_all_leaves(X)
    model.predict_all_leaves(np.random.default_rng(0).random(X.shape))
    model._get_cached_memberships(X)
    model.fit(X_other, y_other)
    assert _tree_state(model) == _tree_state(expected)
    assert _learned_sets(model) == _learned_sets(expected)
    np.testing.assert_array_equal(model.predict_proba(X_other), expected.predict_proba(X_other))
    assert len(model._membership_cache) == 0 and model._membership_source is None


def test_a_failed_fit_leaves_no_membership_table_behind(monkeypatch):
    X, y, _, _ = _pruning_data()
    X_other, y_other = _gini_data(len(X), 8)
    kwargs = _prune_kwargs("fixed", "cci", "soft", max_rules=8)
    expected = FERL(**kwargs).fit(X_other, y_other)

    model = FERL(**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(FERL, "_split_node", lambda *args: (_ for _ in ()).throw(RuntimeError("stop")))
        with pytest.raises(RuntimeError, match="stop"):
            model.fit(X, y)
    assert len(model._membership_cache) == 0 and model._membership_source is None
    model.fit(X_other, y_other)
    assert _tree_state(model) == _tree_state(expected)


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_a_fit_computes_the_membership_table_once(split_mode, metric, monkeypatch):
    X, y, _, _ = _pruning_data()
    built = []
    original = ferl_module._membership_table
    monkeypatch.setattr(ferl_module, "_membership_table", lambda *args: built.append(1) or original(*args))
    model = FERL(**_prune_kwargs(split_mode, metric, "soft", max_rules=8)).fit(X, y)
    assert model.tree_rules > 3
    assert len(built) == 1


@pytest.mark.parametrize("split_mode, metric", _PRUNE_SETTINGS)
def test_a_fit_does_not_start_from_a_membership_table_the_model_carries(split_mode, metric):
    # A model saved by a version that kept the table of the last array it was asked about still carries it.
    X, y, _, _ = _pruning_data()
    X_other, y_other = _gini_data(len(X), 8)
    kwargs = _prune_kwargs(split_mode, metric, "soft", max_rules=8)
    expected = FERL(**kwargs).fit(X_other, y_other)

    model = FERL(**kwargs).fit(X, y)
    model._membership_cache = ferl_module._membership_table(model.fuzzy_partitions_, X)
    model.fit(X_other, y_other)
    assert _tree_state(model) == _tree_state(expected)
    assert _learned_sets(model) == _learned_sets(expected)
    np.testing.assert_array_equal(model.predict_proba(X_other), expected.predict_proba(X_other))
    assert len(model._membership_cache) == 0 and model._membership_source is None


def test_during_a_fit_the_membership_table_is_served_for_the_training_array_alone():
    X, y, _, _ = _pruning_data()
    model = FERL(**_prune_kwargs("fixed", "cci", "soft")).fit(X, y)
    other = np.random.default_rng(2).random(X.shape)
    model._membership_source = X                                          # as inside fit
    try:
        kept = model._get_cached_memberships(X)
        assert model._get_cached_memberships(X) is kept                   # the training array: one table, served again
        fresh = model._get_cached_memberships(other)                      # another array of its shape: a table of its own
        assert fresh is not kept
        np.testing.assert_array_equal(fresh[1][0], model.fuzzy_partitions_[1][0].membership(other[:, 1]))
        assert model._get_cached_memberships(X.copy()) is not kept        # an equal copy is still another array
        assert model._get_cached_memberships(X) is kept
    finally:
        model._membership_cache = {}
        model._membership_source = None


# --------------------------------------------------------------------------------------------------------- prediction
# One walk of the tree per prediction (FERL-15): a path's product is its parent's product times one membership, the
# memberships of a (feature, fuzzy set) are computed once per call, and without an observed mask nothing is filled in.

_MODES = ("soft", "soft_gate", "hard_gate", "winner")


def _prediction_models():
    X, y = _cci_data(n=300, seed=7)
    models = []
    for kwargs in (dict(split_mode="fixed", target_metric="purity", max_rules=14, min_improvement=0.0),
                   dict(split_mode="fixed", target_metric="cci", max_rules=12, multiway_splits=True),
                   dict(split_mode="learned", max_rules=10)):
        models.append(FERL(n_partitions=3, max_depth=5, random_state=0, **kwargs).fit(X, y, patience=14))
    return models


def _held_out(n=140, seed=3):
    """Ties, values outside the training range and a mask with unobserved features."""
    rng = np.random.default_rng(seed)
    rows = np.round(rng.random((n, 5)) * 1.6 - 0.3, 1)
    mask = rng.random(rows.shape) < 0.75
    return rows, mask


def _same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _every_prediction(model, rows, mask):
    """What the prediction methods return for ``rows``, in every mode, with no mask, a mask and an all-true mask."""
    out = {}
    for mode in _MODES:
        model.prediction_mode = mode
        for tag, observed in (("none", None), ("mask", mask), ("true", np.ones_like(rows, dtype=bool))):
            out[mode, tag, "predict"] = model.predict(rows, observed)
            out[mode, tag, "proba"] = model.predict_proba(rows, observed)
            for part, value in zip(("class", "strength", "path"), model.predict_with_path(rows, observed)):
                out[mode, tag, "with_path", part] = value
            out[mode, tag, "firing"] = model.firing_strength(rows, observed)
    model.prediction_mode = "soft"
    for tag, observed in (("none", None), ("mask", mask), ("true", np.ones_like(rows, dtype=bool))):
        for floor in (0.0, 0.05):
            matrix, consequents, names = model.node_activation_matrix(rows, observed, membership_floor=floor)
            out["activation", tag, floor] = matrix
            out["consequents", tag, floor] = consequents
        memberships, predictions = model.predict_all_leaves(rows, observed)
        for name, membership in memberships.items():
            out["leaf", tag, name] = membership
        matrix, _, _ = model.predict_all_leaves_matrix(rows, observed)
        out["leaf matrix", tag] = matrix
        for rule in ("dempster", "incremental"):
            for part, value in zip("pbpi", model.predict_ds(rows, observed, rule=rule, reliability_k=3.0)):
                out["ds", tag, rule, part] = value
        out["credal", tag] = model.predict_credal(rows, observed)[0]
    return out


def _path_loop(self, features, terms):
    """What each path's membership was before the walk: a vector of ones times the membership of every step, in order."""
    out = np.ones(self._X.shape[0])
    for feature, term in zip(features, terms):
        step = self._partitions[feature][term].membership(self._X[:, feature])
        if self._observed is not None:
            step = np.where(self._observed[:, feature], step,
                            1.0 / len(self._partitions[feature]) if self._unobserved is None else self._unobserved)
        if self._floor > 0.0:
            step = np.maximum(step, self._floor)
        out *= step
    return out


def test_walking_the_tree_once_predicts_what_multiplying_every_path_step_predicts(monkeypatch):
    rows, mask = _held_out()
    for model in _prediction_models():
        walked = _every_prediction(model, rows, mask)
        monkeypatch.setattr(ferl_module._PathProducts, "product", _path_loop)
        looped = _every_prediction(model, rows, mask)
        monkeypatch.undo()
        assert walked.keys() == looped.keys()
        for key in walked:
            assert _same_bits(walked[key], looped[key]), key
        for mode in _MODES:                                               # an all-true mask is no mask
            for part in ("predict", "proba"):
                assert _same_bits(walked[mode, "true", part], walked[mode, "none", part])


class _CountSets:
    """Counts the membership evaluations of every fuzzy-set class of a model while it is active."""

    def __init__(self, monkeypatch, model):
        self.calls = []
        for cls in {type(fuzzy_set) for variable in model.fuzzy_partitions_ for fuzzy_set in variable}:
            original = cls.membership

            def counted(fuzzy_set, x, _original=original):
                self.calls.append(1)
                return _original(fuzzy_set, x)

            monkeypatch.setattr(cls, "membership", counted)


def test_a_prediction_evaluates_each_fuzzy_set_of_the_tree_once(monkeypatch):
    rows, mask = _held_out()
    for model in _prediction_models():
        steps = {(f, s) for node in model._extract_all_nodes() for f, s in zip(node["path_features"], node["path_fuzzy_sets"])}
        assert sum(node["path_length"] for node in model._extract_all_nodes()) > len(steps)   # paths share steps
        counter = _CountSets(monkeypatch, model)
        calls = [lambda: model.predict_proba(rows), lambda: model.predict_proba(rows, mask), lambda: model.predict(rows),
                 lambda: model.firing_strength(rows), lambda: model.node_activation_matrix(rows, mask),
                 lambda: model.node_activation_matrix(rows, membership_floor=0.1), lambda: model.predict_all_leaves(rows),
                 lambda: model.predict_all_leaves_matrix(rows, mask), lambda: model.predict_ds(rows, rule="mixture"),
                 lambda: model.predict_with_path(rows, mask)]
        for mode in _MODES:
            model.prediction_mode = mode
            for call in calls:
                counter.calls.clear()
                call()
                assert len(counter.calls) == len(steps), (mode, len(counter.calls), len(steps))
        monkeypatch.undo()


class _Raw:
    """A fuzzy set that returns a prepared vector."""

    def __init__(self, values):
        self.values = values

    def membership(self, x):
        return self.values


def test_path_products_use_the_memberships_themselves_without_a_mask_and_fill_in_the_unobserved_with_one():
    rng = np.random.default_rng(0)
    X = rng.random((50, 3))
    sets = [[_Raw(rng.random(50)) for _ in range(count)] for count in (2, 3, 4)]
    for f, variable in enumerate(sets):
        for s, fuzzy_set in enumerate(variable):
            fuzzy_set.values = rng.random(50) * (rng.random(50) < 0.7)
    mask = rng.random(X.shape) < 0.6

    plain = ferl_module._PathProducts(sets, X)
    assert plain.step(2, 3) is sets[2][3].values                              # no np.where, no copy
    assert plain.step(2, 3) is plain.step(2, 3)
    shared = {}
    ferl_module._PathProducts(sets, X, raw=shared).step(1, 2)
    assert shared[1, 2] is sets[1][2].values                                  # the caller's dictionary is filled

    for observed, unobserved, floor in ((mask, None, 0.0), (mask, 1.0, 0.0), (mask, None, 0.2), (None, None, 0.2)):
        products = ferl_module._PathProducts(sets, X, observed, unobserved=unobserved, floor=floor)
        paths = [[], [(0, 1)], [(0, 1), (1, 2)], [(0, 1), (1, 2), (2, 3)], [(1, 2), (0, 1)], [(2, 0), (2, 1)],
                 [(0, 1), (1, 2), (2, 3), (2, 3)], [(0, 0), (1, 1)]]
        for path in paths + paths[::-1]:                                      # parents seen before and after their children
            loop = _path_loop(products, [f for f, _ in path], [s for _, s in path])
            assert _same_bits(products.product([f for f, _ in path], [s for _, s in path]), loop), path
    # a path whose parent was never asked for is built from the steps
    fresh = ferl_module._PathProducts(sets, X, mask)
    assert _same_bits(fresh.product([2, 0, 1], [1, 1, 0]), _path_loop(fresh, [2, 0, 1], [1, 1, 0]))
    assert fresh.product([2, 0], [1, 1]) is fresh.product([2, 0], [1, 1])


def test_nothing_computed_from_the_callers_rows_outlives_a_prediction():
    import gc
    import weakref
    rows, mask = _held_out()
    for model in _prediction_models():
        before = {name: id(value) for name, value in vars(model).items()}
        probe = rows.copy()
        reference = weakref.ref(probe)
        model.predict(probe), model.predict_proba(probe, mask), model.predict_with_path(probe, mask)
        model.firing_strength(probe), model.node_activation_matrix(probe, mask), model.predict_all_leaves(probe, mask)
        model.predict_all_leaves_matrix(probe), model.predict_ds(probe, mask, rule="incremental")
        model.predict_credal(probe), model.predict_set(probe), model.predict_dirichlet(probe, mask)
        for mode in _MODES[1:]:
            model.prediction_mode = mode
            model.predict_proba(probe, mask), model.predict(probe)
        model.prediction_mode = "soft"
        del probe
        gc.collect()
        assert reference() is None
        after = {name: id(value) for name, value in vars(model).items()}
        assert {name for name in after if name not in before} <= {"_cached_all_nodes", "_last_incremental_diag"}
        assert all(before[name] == after[name] for name in before)


def test_prediction_walks_a_node_list_that_misses_the_parents_of_its_nodes(monkeypatch):
    """The node list drives the walk: a hand-built or stale list still gives each node its own path's product."""
    rows, mask = _held_out()
    model = _prediction_models()[0]
    deep = [node for node in model._extract_all_nodes() if node["path_length"] >= 2]
    assert deep
    model._cached_all_nodes = deep[::-1] + deep[:1]                           # no parents, reversed, one repeated
    walked = _every_prediction(model, rows, mask)
    monkeypatch.setattr(ferl_module._PathProducts, "product", _path_loop)
    looped = _every_prediction(model, rows, mask)
    for key in walked:
        assert _same_bits(walked[key], looped[key]), key


@pytest.mark.parametrize("split_mode", ["fixed", "learned"])
def test_a_root_only_tree_predicts_through_the_walk_as_through_the_path_loop(monkeypatch, split_mode):
    X, y = _cci_data(n=120, seed=1)
    model = FERL(max_rules=1, split_mode=split_mode, random_state=0).fit(X, y)
    rows, mask = _held_out(30)
    assert model.tree_rules == 1 and list(model.node_dict_access) == ["root"]
    matrix, consequents, names = model.node_activation_matrix(rows, mask)
    assert matrix.shape == (30, 0) and consequents.shape == (0, len(model.classes_)) and names == []
    memberships, predictions = model.predict_all_leaves(rows, mask)
    assert list(memberships) == ["root"] and np.array_equal(memberships["root"], np.ones(30))
    walked = _every_prediction(model, rows, mask)
    monkeypatch.setattr(ferl_module._PathProducts, "product", _path_loop)
    looped = _every_prediction(model, rows, mask)
    for key in walked:
        assert _same_bits(walked[key], looped[key]), key
    for mode in _MODES:
        model.prediction_mode = mode
        np.testing.assert_allclose(model.predict_proba(rows, mask).sum(axis=1), 1.0)


# --------------------------------------------------------------------------------------------------------- native kernels
# The compiled kernel is resolved once per fit, and the arrays it is handed are contiguous float64 by construction (FERL-24).

class _RecordingKernels:
    """The compiled module seen through: what each call was handed, and then the module's own answer."""

    def __init__(self, kernels):
        self.kernels, self.calls = kernels, []

    def added_vote_argmax(self, votes, membership, probabilities):
        self.calls.append([(a.dtype, a.ndim, a.flags.c_contiguous) for a in (votes, membership, probabilities)])
        return self.kernels.added_vote_argmax(votes, membership, probabilities)


_NATIVE_FITS = [dict(), dict(sample_for_splits=True, sample_size=100), dict(coverage_weight=0.4), dict(consistent_cci=False),
                dict(split_mode="learned"), dict(split_mode="learned", sample_for_splits=True, sample_size=100),
                dict(multiway_splits=True)]


@pytest.mark.parametrize("extra", _NATIVE_FITS)
def test_the_kernel_module_is_resolved_once_per_fit_and_gets_contiguous_float64_arrays(monkeypatch, extra):
    kernels = pytest.importorskip("ex_fuzzy._ferl_kernels")
    X, y = _cci_data(n=300, seed=5)
    recorder, loads = _RecordingKernels(kernels), []
    monkeypatch.setattr(FERL, "_load_native_kernels", staticmethod(lambda: (loads.append(1), recorder)[1]))
    native = FERL(n_partitions=3, max_rules=8, min_improvement=0.0, random_state=1, backend="cython", **extra).fit(X, y, patience=8)
    monkeypatch.undo()
    assert len(loads) == 1                                                    # not once per candidate
    if extra.get("consistent_cci", True):                                      # the legacy scoring has no vote kernel
        assert len(recorder.calls) > 20
    for call in recorder.calls:
        assert [(dtype, c) for dtype, _, c in call] == [(np.dtype(float), True)] * 3
        assert [ndim for _, ndim, _ in call] == [2, 1, 1]
    python = FERL(n_partitions=3, max_rules=8, min_improvement=0.0, random_state=1, **extra).fit(X, y, patience=8)
    assert _tree_state(native) == _tree_state(python) and _learned_sets(native) == _learned_sets(python)
    np.testing.assert_array_equal(native.predict_proba(X), python.predict_proba(X))


def test_the_kernel_module_is_held_for_the_fit_only_so_that_a_native_model_pickles_and_changes_backend():
    pytest.importorskip("ex_fuzzy._ferl_kernels")
    X, y = _cci_data(n=200, seed=6)
    model = FERL(n_partitions=3, max_rules=8, min_improvement=0.0, random_state=0, backend="cython").fit(X, y, patience=8)
    assert not any("kernel" in name or "native" in name for name in vars(model))
    proba = model.predict_proba(X)
    back = pickle.loads(pickle.dumps(model))
    assert back.backend == "cython"
    np.testing.assert_array_equal(back.predict_proba(X), proba)
    model.backend = "python"                                                  # prediction does not depend on it
    np.testing.assert_array_equal(model.predict_proba(X), proba)
    refit = FERL(n_partitions=3, max_rules=8, min_improvement=0.0, random_state=0).fit(X, y, patience=8)
    assert _tree_state(refit) == _tree_state(model)
    # outside a fit the module is resolved at the call, with the same answer as NumPy
    model.backend = "cython"
    votes, membership = np.random.default_rng(3).random((50, 3)), np.random.default_rng(4).random(50)
    probabilities = np.array([0.2, 0.5, 0.3])
    np.testing.assert_array_equal(model._candidate_vote_codes(votes, membership, probabilities),
                                  np.argmax(votes + membership[:, None] * probabilities[None, :], axis=1))


def test_a_native_fit_that_fails_leaves_no_kernel_module_on_the_model(monkeypatch):
    pytest.importorskip("ex_fuzzy._ferl_kernels")
    X, y = _cci_data(n=200, seed=6)

    def failing(self, node, X_, y_):
        assert hasattr(self, "_native_kernels")                               # held during the fit
        raise RuntimeError("stop")

    monkeypatch.setattr(FERL, "_split_node", failing)
    model = FERL(n_partitions=3, max_rules=8, min_improvement=0.0, random_state=0, backend="cython")
    with pytest.raises(RuntimeError, match="stop"):
        model.fit(X, y, patience=8)
    assert not hasattr(model, "_native_kernels")
    pickle.dumps(model)


# ---------------------------------------------------------------------------------------------------------------
# The coverage bound of the growing loop reads the stored memberships and ends at the threshold

def _reference_coverage(model, X):
    """The best coverage of a new node, slowly and on its own: each leaf's path memberships multiplied in the path's
    order, the rows above 1e-10, and every fuzzy set of every feature evaluated on those rows."""
    best = 0.0
    for node in model.node_dict_access.values():
        if node.get("children"):
            continue
        membership = np.ones(len(X))
        for feature, term in node["_cached_path"]:
            membership = membership * model.fuzzy_partitions_[feature][term].membership(X[:, feature])
        rows = membership > 1e-10
        if not rows.any():
            continue
        for feature, variable in enumerate(model.fuzzy_partitions_):
            for term in range(len(variable)):
                best = max(best, float(np.sum(variable[term].membership(X[rows, feature])) / rows.sum()))
    return best


def _watch_the_coverage_bound(monkeypatch):
    """Wrap the bound: per call of the growing loop its value and threshold, the slow reference, the generic computation
    (a call with sample weights) and what the same state gives at other thresholds, which the fit never asks (the
    threshold is read from the model: it is changed for one call)."""
    calls = []
    original = FERL._get_best_possible_coverage

    def spy(self, X, y, sample_weight=None):
        value = original(self, X, y, sample_weight)
        if sample_weight is None:
            threshold = self.coverage_threshold
            reference = _reference_coverage(self, X)
            # The first coverage the search meets, and a threshold just above it: a bound that stopped at a coverage
            # short of the threshold would return that coverage, below the threshold and below the maximum.
            first = self._best_coverage_while_growing(X, -np.inf)
            probes = {}
            try:
                for probe in (0.05, 0.5, 0.9, reference, float(np.nextafter(reference, 2.0)), first * (1 + 2.0 ** -11),
                              np.inf):
                    self.coverage_threshold = probe
                    probes[probe] = original(self, X, y)
            finally:
                self.coverage_threshold = threshold
            calls.append(dict(value=value, threshold=threshold, reference=reference, probes=probes,
                              generic=original(self, X, y, np.ones(len(X)))))
        return value

    monkeypatch.setattr(FERL, "_get_best_possible_coverage", spy)
    return calls


def _assert_the_bound_decides_like_the_maximum(calls):
    assert len(calls) >= 1
    for call in calls:
        reference = call["reference"]
        assert call["generic"] == reference                      # the generic computation is what it was
        for threshold, value in [(call["threshold"], call["value"]), *call["probes"].items()]:
            assert (value >= threshold) == (reference >= threshold)   # the loop decides as with the maximum
            assert value <= reference
            if reference < threshold:                            # when the loop would stop the value is the maximum
                assert value == reference
        assert call["probes"][np.inf] == reference               # searched to the end, the stored memberships agree
        assert call["probes"][float(np.nextafter(reference, 2.0))] == reference


@pytest.mark.parametrize("split_mode, metric, extra", [
    ("fixed", "purity", {}), ("fixed", "cci", {}), ("learned", "cci", {}), ("fixed", "purity", dict(multiway_splits=True)),
    ("fixed", "cci", dict(n_partitions=2)),
])
@pytest.mark.parametrize("threshold", [0.02, 0.25])
def test_the_coverage_bound_while_growing_decides_like_the_full_maximum(monkeypatch, split_mode, metric, extra, threshold):
    X, y = _gini_data(n=300, seed=4)
    calls = _watch_the_coverage_bound(monkeypatch)
    kwargs = dict(split_mode=split_mode, target_metric=metric, n_partitions=3, max_rules=14, min_improvement=-1.0,
                  coverage_threshold=threshold, random_state=0)
    FERL(**{**kwargs, **extra}).fit(X, y, patience=14)
    _assert_the_bound_decides_like_the_maximum(calls)
    if threshold == 0.02 and split_mode == "fixed" and metric == "purity" and not extra:
        assert len(calls) > 5 and any(call["value"] < call["reference"] for call in calls)    # the search ended early
        assert any(value < call["reference"] for call in calls for value in call["probes"].values())


def test_the_coverage_bound_while_growing_ignores_memberships_below_the_support_limit(monkeypatch):
    from ex_fuzzy import fuzzy_sets as fs
    rng = np.random.default_rng(3)
    X = np.r_[rng.random((120, 2)), rng.uniform(3.0, 5.0, size=(30, 2))]        # far rows: memberships 1e-40 and less
    y = np.r_[(X[:120, 0] > 0.5).astype(int), rng.integers(0, 2, size=30)]
    partitions = [fs.fuzzyVariable(name=f"x{f}", fuzzy_sets=[fs.gaussianFS("low", [0.0, 0.3], [0.0, 5.0]),
                                                              fs.gaussianFS("high", [1.0, 0.3], [0.0, 5.0])])
                  for f in range(2)]
    assert 0.0 < partitions[0][0].membership(np.array([4.0]))[0] < 1e-10
    for metric in ("purity", "cci"):
        calls = _watch_the_coverage_bound(monkeypatch)
        FERL(fuzzy_partitions=partitions, target_metric=metric, max_rules=8, min_improvement=-1.0, coverage_threshold=0.02,
             random_state=0).fit(X, y, patience=8)
        assert len(calls) > 2
        _assert_the_bound_decides_like_the_maximum(calls)
        monkeypatch.undo()


def test_the_coverage_bound_while_growing_does_not_rebuild_the_leaf_rows_from_the_paths(monkeypatch):
    X, y = _gini_data(n=300, seed=4)

    def forbidden(self, node, X_):
        raise AssertionError("the growing loop must use the stored memberships")

    monkeypatch.setattr(FERL, "_get_node_samples_mask", forbidden)
    for split_mode in ("fixed", "learned"):
        model = FERL(split_mode=split_mode, n_partitions=3, max_rules=10, min_improvement=-1.0, coverage_threshold=0.05,
                     random_state=0).fit(X, y, patience=10)
        assert model.tree_rules > 3


# ---------------------------------------------------------------------------------------------------------------
# Pruning keeps what a node contributes and updates only the ancestors of a pruned link

def _slow_weight_and_impurity(node, y):
    membership = node["existing_membership"]
    weight = np.sum(membership)
    return weight, (0.0 if weight == 0 else ferl_module.compute_fuzzy_purity(membership, y, 0.0))


def _slow_subtree_impurity(node, y):
    """The weighted impurity of the leaves below ``node``, summed child after child from 0.0."""
    if not node.get("children"):
        weight, impurity = _slow_weight_and_impurity(node, y)
        return weight * impurity
    total = 0.0
    for child in node["children"].values():
        total += _slow_subtree_impurity(child, y)
    return total


def _slow_leaves(node):
    return 1 if not node.get("children") else sum(_slow_leaves(child) for child in node["children"].values())


def _slow_alpha(node, y):
    if not node.get("children"):
        return np.inf
    weight, impurity = _slow_weight_and_impurity(node, y)
    removed = _slow_leaves(node) - 1
    if removed <= 0:
        return np.inf
    return (impurity * weight - _slow_subtree_impurity(node, y)) / removed


def _slow_pruning(model, X, y, alpha):
    """``cost_complexity_pruning`` with every quantity recomputed from the tree at every step: the alphas it returns and
    the names of the links it prunes, in order."""
    sequence, pruned = [0.0], []
    while True:
        best, best_alpha = None, np.inf
        stack = [model._root]
        while stack:                                              # preorder, children in order
            node = stack.pop()
            if node.get("children"):
                node_alpha = _slow_alpha(node, y)
                if node_alpha < best_alpha:
                    best, best_alpha = node, node_alpha
                stack.extend(reversed(list(node["children"].values())))
        if best is None or best_alpha >= alpha:
            break
        pruned.append(best["name"])
        model._prune_subtree(best, X, y)
        sequence.append(best_alpha)
        if not model._root.get("children"):
            break
    return sequence, pruned


def _pruning_fit(split_mode, metric, max_rules=22, seed=3, **extra):
    X, y = _gini_data(n=320, seed=seed)
    model = FERL(split_mode=split_mode, target_metric=metric, n_partitions=3, max_rules=max_rules, min_improvement=-1.0,
                 random_state=0, **extra).fit(X, y, patience=max_rules)
    return model, X, y


def _pruned_links(model, X, y, alpha):
    links, original = [], FERL._prune_subtree

    def spy(self, node, X_, y_):
        links.append(node["name"])
        return original(self, node, X_, y_)

    FERL._prune_subtree = spy
    try:
        sequence = model.cost_complexity_pruning(X, y, alpha)
    finally:
        FERL._prune_subtree = original
    return sequence, links


@pytest.mark.parametrize("split_mode, metric, extra", [
    ("fixed", "purity", {}), ("fixed", "cci", {}), ("learned", "cci", {}), ("fixed", "purity", dict(seed=9, max_rules=40)),
])
def test_pruning_gives_what_recomputing_every_quantity_at_every_step_gives(split_mode, metric, extra):
    model, X, y = _pruning_fit(split_mode, metric, **extra)
    full_sequence, _ = _slow_pruning(copy.deepcopy(model), X, y, np.inf)
    assert len(full_sequence) > 3
    middle = sorted(full_sequence)[len(full_sequence) // 2]
    for alpha in (np.inf, 0.0, middle, full_sequence[2], -np.inf, -0.1, 1e9):
        reference = copy.deepcopy(model)
        expected_sequence, expected_links = _slow_pruning(reference, X, y, alpha)
        pruned = copy.deepcopy(model)
        sequence, links = _pruned_links(pruned, X, y, alpha)
        assert sequence == expected_sequence                       # the floats themselves, not close to them
        assert [type(a) for a in sequence] == [type(a) for a in expected_sequence]
        assert links == expected_links
        assert _tree_state(pruned) == _tree_state(reference)
    # the same model pruned again, from where the last call left it
    chained = copy.deepcopy(model)
    again = copy.deepcopy(model)
    for alpha in sorted([-0.1, 0.0, middle, np.inf]):
        assert chained.cost_complexity_pruning(X, y, alpha) == _slow_pruning(again, X, y, alpha)[0]
        assert _tree_state(chained) == _tree_state(again)


def test_pruning_sums_a_subtree_child_after_child():
    # A node with many children: the order of the additions is part of the result.
    model, X, y = _pruning_fit("fixed", "purity", max_rules=30, multiway_splits=True)
    wide = [node for node in model.node_dict_access.values() if len(node.get("children", {})) >= 3]
    assert wide
    for node in model.node_dict_access.values():
        if node.get("children"):
            assert model._calculate_subtree_impurity(node, X, y) == _slow_subtree_impurity(node, y)
            assert model._calculate_complexity_measure(node, X, y) == _slow_alpha(node, y)
    sequence, _ = _pruned_links(copy.deepcopy(model), X, y, np.inf)
    assert sequence == _slow_pruning(copy.deepcopy(model), X, y, np.inf)[0]


def test_pruning_evaluates_the_impurity_of_each_node_once(monkeypatch):
    model, X, y = _pruning_fit("fixed", "cci", max_rules=24)
    nodes = len(model.node_dict_access)
    calls = []
    real = ferl_module.compute_fuzzy_purity
    monkeypatch.setattr(ferl_module, "compute_fuzzy_purity", lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs))
    sequence = model.cost_complexity_pruning(X, y, np.inf)
    assert len(sequence) > 3
    assert model.tree_rules == 1
    assert 0 < len(calls) <= nodes                                 # not once per ancestor and per step


def test_a_pruning_run_leaves_nothing_on_the_model(monkeypatch):
    model, X, y = _pruning_fit("fixed", "purity", max_rules=14)
    before = sorted(vars(model))
    copy.deepcopy(model).cost_complexity_pruning(X, y, np.inf)
    model.cost_complexity_pruning(X, y, 0.0)
    assert sorted(vars(model)) == before
    failing = copy.deepcopy(model)

    def explode(self, node, X_, y_):
        raise RuntimeError("stop")

    monkeypatch.setattr(FERL, "_prune_subtree", explode)
    with pytest.raises(RuntimeError, match="stop"):
        failing.cost_complexity_pruning(X, y, np.inf)
    assert sorted(vars(failing)) == before
    # the helpers called on their own (no pruning run) keep nothing either
    node = next(node for node in model.node_dict_access.values() if node.get("children"))
    model._calculate_complexity_measure(node, X, y)
    assert sorted(vars(model)) == before


@pytest.mark.parametrize("split_mode, metric, mode", [("fixed", "purity", "soft"), ("fixed", "cci", "hard_gate"),
                                                      ("learned", "cci", "soft_gate"), ("fixed", "purity", "winner")])
def test_fit_with_pruning_chooses_what_the_slow_definitions_choose(split_mode, metric, mode):
    X, y = _gini_data(n=300, seed=8)
    X_val, y_val = _gini_data(n=160, seed=58)
    kwargs = dict(split_mode=split_mode, target_metric=metric, prediction_mode=mode, n_partitions=3, max_rules=16,
                  min_improvement=-1.0, random_state=0)
    fitted = FERL(**kwargs).fit(X, y)
    sequence, _ = _slow_pruning(copy.deepcopy(fitted), X, y, np.inf)
    best = None
    for alpha in sequence:
        candidate = copy.deepcopy(fitted)
        _slow_pruning(candidate, X, y, alpha)
        score = f1_score(y_val, candidate.predict(X_val), average="macro")
        if best is None or score > best[1]:
            best = (alpha, score, candidate)
    model = FERL(**kwargs)
    alpha, score = model.fit_with_pruning(X, y, X_val, y_val)
    assert (alpha, score) == best[:2] and type(alpha) is type(best[0])
    assert model.tree_rules == best[2].tree_rules
    assert _tree_state(model) == _tree_state(best[2])
    np.testing.assert_array_equal(model.predict_proba(X_val), best[2].predict_proba(X_val))
