"""
Tests of the exact fast routes of ex_fuzzy.rule_import. Each pins a route against a slow computation written
here from the definition (so it keeps its meaning when the route is rewritten), and, where a route leans on the
behaviour of NumPy or the standard library, against that.
"""
import numpy as np
import pytest

from ex_fuzzy import rule_import as ri


# ------------------------------------------------------------------------------------------------------------
# IMP-10: math.isinf, the tree walk without a dict per node, the boosting probe through the tree itself
# ------------------------------------------------------------------------------------------------------------

def test_is_inf_agrees_with_numpy_on_every_kind_of_number():
    values = [0.0, -0.0, 1.0, -1.5, 5e-324, -5e-324, 1.7976931348623157e308, -1.7976931348623157e308, np.inf, -np.inf,
              np.nan, 0, 7, -3, True, np.float64(np.inf), np.float64(-np.inf), np.float64(2.0), np.float32(np.inf),
              np.float32(-np.inf), np.float32(1.0), np.int64(4), np.float16(np.inf), np.array(np.inf), np.array(1.0)]
    for value in values:
        assert bool(ri._is_inf(value)) is bool(np.isinf(value)), repr(value)
    for value in ('a', None):  # what NumPy cannot test it cannot test either
        with pytest.raises(Exception) as np_error:
            np.isinf(value)
        with pytest.raises(type(np_error.value)):
            ri._is_inf(value)


def _walk(tree_):
    """The leaves of a scikit-learn tree as the importer first wrote it: a new dict of bounds at every node."""
    values = np.asarray(tree_.value, dtype=float)
    values = values[:, 0, :] if values.shape[1] == 1 else values[:, :, 0]
    conditions, leaf_values = [], []

    def visit(node, bounds):
        left, right = tree_.children_left[node], tree_.children_right[node]
        if left == right:
            conditions.append(bounds)
            leaf_values.append(values[node])
            return
        feature, threshold = int(tree_.feature[node]), float(tree_.threshold[node])
        low, high = bounds.get(feature, (-np.inf, np.inf))
        visit(left, {**bounds, feature: (low, min(high, threshold))})
        visit(right, {**bounds, feature: (max(low, threshold), high)})

    visit(0, {})
    return conditions, np.array(leaf_values), values[0]


def _trees():
    from sklearn.datasets import load_iris, load_wine
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    X, y = load_wine(return_X_y=True)
    rng = np.random.default_rng(0)
    Xi, yi = load_iris(return_X_y=True)
    target = np.column_stack([X[:, 0] + X[:, 3], np.sin(X[:, 6]), rng.normal(size=len(X))])
    return {
        'classifier': DecisionTreeClassifier(random_state=0).fit(X, y).tree_,
        'pruned': DecisionTreeClassifier(max_leaf_nodes=9, random_state=1).fit(X, y).tree_,
        'stump': DecisionTreeClassifier(max_depth=1).fit(Xi, yi).tree_,
        'single leaf': DecisionTreeClassifier().fit(Xi, np.zeros(len(Xi), dtype=int)).tree_,
        # Few distinct values: one feature is tested again and again down a path.
        'repeated features': DecisionTreeClassifier(random_state=0).fit(np.round(X[:, :3]), y).tree_,
        'regressor': DecisionTreeRegressor(max_leaf_nodes=12, random_state=0).fit(X, X[:, 1]).tree_,
        'multi-output regressor': DecisionTreeRegressor(max_leaf_nodes=12, random_state=0).fit(X, target).tree_,
    }


@pytest.mark.parametrize('name', ['classifier', 'pruned', 'stump', 'single leaf', 'repeated features', 'regressor',
                                  'multi-output regressor'])
def test_tree_leaves_equal_the_walk_with_a_dict_per_node(name):
    tree_ = _trees()[name]
    conditions, values, root = ri._tree_leaves(tree_)
    want_conditions, want_values, want_root = _walk(tree_)
    assert len(conditions) == len(want_conditions) == tree_.n_leaves
    for got, want in zip(conditions, want_conditions):
        assert list(got.items()) == list(want.items())  # the same bounds, in the same order of features
    assert np.array_equal(values, want_values) and np.array_equal(root, want_root)
    assert len({id(bounds) for bounds in conditions}) == len(conditions)  # a dict of its own for every leaf


def test_tree_leaves_do_not_share_bounds_between_leaves():
    conditions, _, _ = ri._tree_leaves(_trees()['classifier'])
    before = [dict(bounds) for bounds in conditions]
    for bounds in conditions[:3]:
        bounds[99] = (0.0, 1.0)
    assert [dict(bounds) for bounds in conditions[3:]] == before[3:]


@pytest.mark.parametrize('multi_output', [False, True])
def test_regressor_values_equal_the_trees_own_predict(multi_output):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.tree import DecisionTreeRegressor
    X = np.random.default_rng(0).normal(size=(200, 5))
    probe = ri._probe_inputs(5)
    if multi_output:
        trees = [DecisionTreeRegressor(max_depth=3).fit(X, np.column_stack([X[:, 0], X[:, 1] ** 2]))]
    else:
        model = GradientBoostingClassifier(n_estimators=6, max_leaf_nodes=5, random_state=0).fit(X, X[:, 0] > 0)
        trees = list(model.estimators_.ravel())
    for tree in trees:
        got = ri._regressor_values(tree.tree_, probe.astype(np.float32))
        assert np.array_equal(got, tree.predict(probe)) and got.shape == tree.predict(probe).shape


def test_boosting_bias_is_the_initial_prediction_read_through_predict():
    from sklearn.ensemble import GradientBoostingClassifier
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.4 * rng.normal(size=300) > 0).astype(int)
    for kwargs in (dict(), dict(init='zero'), dict(subsample=0.6, learning_rate=0.3)):
        model = GradientBoostingClassifier(n_estimators=7, max_leaf_nodes=5, random_state=0, **kwargs).fit(X, y)
        probe = ri._probe_inputs(6)
        staged = sum(model.learning_rate * tree.predict(probe) for tree in model.estimators_[:, 0])
        want = np.asarray(model.decision_function(probe), dtype=float) - staged  # the definition of the bias
        assert np.array_equal(ri.import_ensemble(model).mixture.intercept_, [0.0, want[0]])
