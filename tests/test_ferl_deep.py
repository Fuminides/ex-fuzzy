"""Tests for DeepFERL, the deep learned-split member of the FERL family."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris

from ex_fuzzy.ferl_deep import DeepFERL

GOLDEN = json.loads((Path(__file__).parent / "data" / "deep_ferl_golden.json").read_text())
TIGHT = dict(rtol=1e-10, atol=1e-12)
RULES = ("dempster", "cautious", "hybrid", "incremental", "incremental_local", "mixture")


def _flatten(node):
    """Preorder list of node records, in the golden fixture's layout."""
    records = []

    def walk(current):
        record = {"leaf": bool(current["leaf"]), "dist": np.asarray(current["dist"]).tolist(),
                  "support": float(current["support"])}
        if not current["leaf"]:
            record.update(f=int(current["f"]), center=float(current["center"]),
                          h=float(current["h"]), lo=float(current["lo"]), hi=float(current["hi"]))
        records.append(record)
        if not current["leaf"]:
            walk(current["L"])
            walk(current["R"])

    walk(node)
    return records


def _load_reference_tree():
    """LearnedFuzzyTree from a fuzzy_greedy_tree checkout, if one is available."""
    root = Path(os.environ.get(
        "FGRT_REPO", Path(__file__).resolve().parents[2] / "fuzzy_greedy_tree"))
    path = root / "fgrt" / "core" / "learned_tree.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_reference_learned_tree", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LearnedFuzzyTree


ReferenceTree = _load_reference_tree()


#: The reference measures CCI in accuracy and DeepFERL in macro F1, so only the Gini cases still match it.
GINI_CASES = [case for case in GOLDEN["cases"] if case["params"].get("criterion", "gini") == "gini"]


@pytest.mark.parametrize("case", GINI_CASES, ids=[f"{c['dataset']}-{c['config']}" for c in GINI_CASES])
def test_matches_fuzzy_greedy_tree_golden_outputs(case):
    X_train, X_test = np.array(case["X_train"]), np.array(case["X_test"])
    model = DeepFERL(**case["params"]).fit(X_train, np.array(case["y_train"]))

    assert model.n_rules() == case["n_rules"]
    tree = _flatten(model.root_)
    assert len(tree) == len(case["tree"])
    for ours, theirs in zip(tree, case["tree"]):
        assert ours.keys() == theirs.keys()
        assert ours["leaf"] == theirs["leaf"]
        assert ours.get("f") == theirs.get("f")
        for key in ("dist", "support", "center", "h", "lo", "hi"):
            if key in theirs:
                np.testing.assert_allclose(ours[key], theirs[key], **TIGHT)

    np.testing.assert_array_equal(model.predict(X_test), case["predict"])
    np.testing.assert_allclose(model.predict_proba(X_test), case["predict_proba"], **TIGHT)
    np.testing.assert_array_equal(model.predict_set(X_test).astype(int), case["predict_set"])
    for key, expected in case["predict_ds"].items():
        rule, leaves = key.split("|")
        result = model.predict_ds(X_test, rule=rule, leaves_only=leaves == "leaves_only=True")
        for name, value in zip(("betp", "bel", "pl", "ignorance"), result):
            np.testing.assert_allclose(value, expected[name], **TIGHT, err_msg=f"{key} {name}")


@pytest.mark.skipif(ReferenceTree is None,
                    reason="fuzzy_greedy_tree checkout not found; set FGRT_REPO to compare live")
@pytest.mark.parametrize("params", [
    dict(random_state=5),
    dict(random_state=2, width=0.3, bounded_support=False, n_boot=4),
])
def test_is_bit_identical_to_the_reference_implementation(params):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(160, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 > 0.3).astype(int) + (X[:, 2] > 1.0)
    X_test = np.vstack([rng.normal(size=(30, 5)), rng.normal(size=(4, 5)) * 20.0])

    ours = DeepFERL(**params).fit(X, y)
    theirs = ReferenceTree(**params).fit(X, y)

    assert ours.n_rules() == theirs.n_rules()
    np.testing.assert_array_equal(ours.predict_proba(X_test), theirs.predict_proba(X_test))
    np.testing.assert_array_equal(ours.predict_set(X_test), theirs.predict_set(X_test))
    for rule in RULES:
        for leaves_only in (False, True):
            for mine, reference in zip(ours.predict_ds(X_test, rule=rule, leaves_only=leaves_only),
                                       theirs.predict_ds(X_test, rule=rule, leaves_only=leaves_only)):
                np.testing.assert_array_equal(mine, reference)


@pytest.fixture(scope="module")
def iris_frame():
    dataset = load_iris()
    return pd.DataFrame(dataset.data, columns=dataset.feature_names), dataset.target


@pytest.fixture(scope="module")
def fitted(iris_frame):
    X, y = iris_frame
    model = DeepFERL(random_state=0)
    assert model.fit(X, y) is model
    return model


def test_is_a_scikit_learn_classifier(fitted, iris_frame):
    X, y = iris_frame
    probabilities = fitted.predict_proba(X)

    assert probabilities.shape == (len(X), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert fitted.score(X, y) > 0.9
    assert fitted.n_features_in_ == 4
    assert np.array_equal(fitted.feature_names_in_, X.columns.to_numpy())
    assert clone(fitted).get_params() == fitted.get_params()
    stats = fitted.get_tree_stats()
    assert stats["leaves"] == fitted.n_rules()
    assert stats["max_depth"] <= fitted.max_depth
    assert stats["internal_nodes"] == stats["leaves"] - 1
    with pytest.raises(ValueError, match="features"):
        fitted.predict(X.to_numpy()[:, :3])


def test_fit_is_reproducible_for_a_seed(iris_frame):
    X, y = iris_frame
    first = DeepFERL(random_state=7, n_boot=5).fit(X, y).predict_proba(X)
    second = DeepFERL(random_state=7, n_boot=5).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(first, second)


def test_evidence_is_well_formed(fitted, iris_frame):
    X, _ = iris_frame
    sample = X.iloc[:15]
    for rule in ("dempster", "cautious", "hybrid", "incremental", "incremental_local"):
        betp, belief, plausibility, ignorance = fitted.predict_credal(sample, rule=rule)
        assert np.allclose(betp.sum(axis=1), 1.0)
        assert np.all(belief >= -1e-12)
        assert np.all(belief <= plausibility + 1e-12)
        assert np.allclose(plausibility - belief, ignorance[:, None])
        assert np.all((ignorance >= 0.0) & (ignorance <= 1.0))
    sets = fitted.predict_set(sample)
    assert sets.dtype == np.bool_ and sets.shape == (15, 3) and sets.any(axis=1).all()
    assert np.all(fitted.predict_dirichlet(sample) >= 1.0)


def test_bounded_support_flags_far_out_of_distribution_inputs(iris_frame):
    X, y = iris_frame
    inside = X.to_numpy()[:5]
    far = inside * 50.0
    bounded = DeepFERL(random_state=0).fit(X, y)
    unbounded = DeepFERL(random_state=0, bounded_support=False).fit(X, y)

    np.testing.assert_allclose(bounded.firing_strength(inside), 1.0)
    assert np.all(bounded.firing_strength(far) < 1e-6)
    assert np.all(bounded.predict_credal(far)[3] > 0.99)
    assert np.mean(unbounded.predict_credal(far)[3]) < np.mean(bounded.predict_credal(far)[3])
    np.testing.assert_allclose(bounded.predict_proba(far), 1.0 / 3)


def test_missing_features_split_evenly(fitted, iris_frame):
    X, _ = iris_frame
    values = X.to_numpy()[:8]

    nothing_observed = np.zeros_like(values, dtype=bool)
    blind = fitted.predict_proba(values, observed_mask=nothing_observed)
    assert np.allclose(blind.sum(axis=1), 1.0)
    assert np.allclose(blind, blind[0])            # no information, same answer for all

    used, stack = set(), [fitted.root_]
    while stack:
        node = stack.pop()
        if not node["leaf"]:
            used.add(node["f"])
            stack.extend((node["L"], node["R"]))
    for feature in set(range(values.shape[1])) - used:
        mask = np.ones_like(values, dtype=bool)
        mask[:, feature] = False
        np.testing.assert_array_equal(fitted.predict_proba(values, observed_mask=mask),
                                      fitted.predict_proba(values))

    with_gaps = values.copy()
    with_gaps[:, 2] = np.nan
    mask = np.ones_like(values, dtype=bool)
    mask[:, 2] = False
    assert np.all(np.isfinite(fitted.predict_proba(with_gaps, observed_mask=mask)))
    with pytest.raises(ValueError, match="observed_mask"):
        fitted.predict_proba(values, observed_mask=mask[:, :3])


@pytest.mark.parametrize("kwargs, message", [
    ({"criterion": "entropy"}, "criterion"),
    ({"width": "wide"}, "width"),
    ({"width": -1.0}, "width"),
    ({"n_boot": 1}, "n_boot"),
    ({"max_depth": -1}, "max_depth"),
    ({"min_leaf_w": 0.0}, "min_leaf_w"),
    ({"oob_margin": -0.1}, "oob_margin"),
])
def test_rejects_invalid_parameters(kwargs, message):
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match=message):
        DeepFERL(**kwargs).fit(X, y)


def test_rejects_unknown_evidence_rules(fitted, iris_frame):
    X, _ = iris_frame
    with pytest.raises(ValueError, match="rule"):
        fitted.predict_ds(X.iloc[:2], rule="yager")


def test_print_tree_names_features(fitted, capsys):
    fitted.print_tree()
    printed = capsys.readouterr().out
    assert printed.startswith("root:")
    assert any(name in printed for name in fitted.feature_names_in_)


def test_best_cut_without_usable_or_useful_splits():
    from ex_fuzzy import ferl_deep
    x = np.array([0.0, 1.0, 2.0])

    # Every cut leaves one side without weight.
    unusable = ferl_deep._best_cut(x, np.eye(2)[[0, 1, 0]], np.array([1.0, 0.0, 0.0]), 0.5, 1.0)
    assert unusable == (0.0, None)
    # A pure node cannot gain from a cut.
    assert ferl_deep._best_cut(x, np.eye(2)[[0, 0, 0]], np.ones(3), 0.0, 3.0) == (0.0, None)


def test_invalid_training_data_is_rejected():
    X, y = load_iris(return_X_y=True)
    model = DeepFERL(max_depth=1, n_boot=2)

    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit(X[:, 0], y)
    with pytest.raises(ValueError, match="same number"):
        model.fit(X[:10], y)
    with pytest.raises(ValueError, match="at least one"):
        model.fit(X[:0], y[:0])
    with pytest.raises(ValueError, match="NaN"):
        model.fit(np.where(X == X[0, 0], np.nan, X), y)


def test_feature_names_follow_the_last_fit_and_labels_can_be_a_column():
    X, y = load_iris(return_X_y=True)
    assert not hasattr(DeepFERL(max_depth=1, n_boot=2).fit(pd.DataFrame(X), y), "feature_names_in_")

    model = DeepFERL(max_depth=1, n_boot=2, random_state=0)
    model.fit(pd.DataFrame(X, columns=list("abcd")), y.reshape(-1, 1))
    assert model.feature_names_in_.tolist() == list("abcd")
    model.fit(pd.DataFrame(X), y)
    assert not hasattr(model, "feature_names_in_")


def test_small_or_unsplittable_nodes_become_leaves():
    # Three samples are too few to split.
    assert DeepFERL(min_leaf_w=0.5, n_boot=2).fit(np.array([[0.0], [1.0], [2.0]]), [0, 1, 0]).n_rules() == 1
    # A constant feature offers no cut.
    assert DeepFERL(n_boot=2).fit(np.zeros((10, 1)), [0, 1] * 5).n_rules() == 1
    # With seed 0 a bootstrap resample misses the only positive sample, so the split is too unstable to keep.
    unstable = DeepFERL(n_boot=2, min_leaf_w=0.5, random_state=0)
    assert unstable.fit(np.array([[0.0], [0.0], [0.0], [1.0]]), [0, 0, 0, 1]).n_rules() == 1


def test_a_root_leaf_tree(capsys):
    X, y = load_iris(return_X_y=True)
    stump = DeepFERL(max_depth=0).fit(X, y)

    M, cons, names, support = stump.node_activation_matrix(X)
    assert M.shape == (150, 0) and cons.shape == (0, 3) and names == [] and support.shape == (0,)
    np.testing.assert_array_equal(stump.firing_strength(X), np.ones(150))
    betp, _, _, ignorance = stump.predict_ds(X[:2])
    assert betp.shape == (2, 3) and ignorance.shape == (2,)

    stump.print_tree()
    assert capsys.readouterr().out.startswith("root: ")


def test_single_samples_masks_routing_and_reliability(capsys):
    X, y = load_iris(return_X_y=True)
    model = DeepFERL(max_depth=3, n_boot=5, random_state=0).fit(X, y)

    assert model.predict(X[0]).shape == (1,)
    assert model.predict_proba(X[0], observed_mask=np.array([True, False, True, True])).shape == (1, 3)
    with pytest.raises(ValueError, match="one- or two-dimensional"):
        model.predict(X[None, :, :])

    _, _, names, _ = model.node_activation_matrix(X)
    depths = DeepFERL.node_depths(names)
    assert depths.min() == 1 and depths.max() <= 3

    assert model.predict_ds(X, top_p=0.9)[0].shape == (150, 3)
    discounted = model.predict_ds(X, reliability_vec=np.full(len(names), 0.5))[3]
    assert np.all(discounted >= model.predict_ds(X)[3] - 1e-12)

    model.print_tree(feature_names=list("abcd"))
    tree = capsys.readouterr().out
    assert tree.startswith("root: ")
    assert any(f"{name} below" in tree for name in "abcd")


def test_cci_cuts_where_the_nodes_macro_f1_gains_most():
    from sklearn.metrics import f1_score
    from ex_fuzzy.ferl_deep import _best_cut

    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = (rng.random(200) < 0.1 + 0.3 * (x > 0.8)).astype(int)     # a rare class, more frequent at high x
    y_oh = np.eye(2)[y]
    shares = y_oh.mean(0)
    gain, threshold = _best_cut(x, y_oh, np.ones(200), 1.0 - (shares ** 2).sum(), 200.0, "cci")

    def macro_f1_gain(cut):
        left = x <= cut
        prediction = np.where(left, np.bincount(y[left], minlength=2).argmax(),
                              np.bincount(y[~left], minlength=2).argmax())
        return (f1_score(y, prediction, average="macro", labels=[0, 1], zero_division=0)
                - f1_score(y, np.zeros(200, dtype=int), average="macro", labels=[0, 1], zero_division=0))

    values = np.sort(np.unique(x))
    cuts = 0.5 * (values[:-1] + values[1:])
    best = max(cuts, key=macro_f1_gain)
    assert threshold == best
    assert gain == pytest.approx(macro_f1_gain(best), abs=1e-5)       # plus the tiny Gini tie-break
    assert macro_f1_gain(best) > 0


# --------------------------------------------------------------------------------------------------------
# The speed-ups of the fit (class sums passed down, orders sorted once, batched bootstrap and feature search)
# change no bit of the model. The reference below is the plain recursion they replace: every node copies its
# region, runs one ``_best_cut`` per feature, and draws each bootstrap replicate with ``Generator.choice``.

def _reference_fit(X, y, max_depth=12, min_leaf_w=2.0, n_boot=25, width="bootstrap", criterion="gini",
                   random_state=None):
    """``(root, n_leaves, generator)`` of the unoptimised tree growth."""
    from ex_fuzzy import ferl_deep

    X = np.asarray(X, dtype=float)
    classes, y_index = np.unique(np.asarray(y), return_inverse=True)
    y_oh = np.eye(len(classes))[y_index]
    rng = np.random.default_rng(random_state)
    leaves = [0]

    def leaf(w):
        leaves[0] += 1
        cnt = (y_oh * w[:, None]).sum(0) + 1.0
        return {"leaf": True, "dist": cnt / cnt.sum(), "support": float(w.sum())}

    def build(w, depth):
        W = w.sum()
        if depth >= max_depth or W < 2 * min_leaf_w:
            return leaf(w)
        p = (y_oh * w[:, None]).sum(0) / W
        if 1.0 - (p ** 2).sum() < 1e-9:
            return leaf(w)
        region = w > 1e-6
        n_eff = int(region.sum())
        if n_eff < 4:
            return leaf(w)
        Xr, yr, wr = X[region], y_oh[region], w[region]
        Wr = wr.sum()
        pr = 1.0 - (((yr * wr[:, None]).sum(0) / Wr) ** 2).sum()
        bf, bg, bthr = -1, 0.0, None
        for f in range(X.shape[1]):
            g, thr = ferl_deep._best_cut(Xr[:, f], yr, wr, pr, Wr, criterion)
            if thr is not None and g > bg:
                bf, bg, bthr = f, g, thr
        if bf < 0:
            return leaf(w)
        xr = Xr[:, bf]
        if width == "bootstrap":
            pw = wr / Wr
            thetas = []
            for _ in range(n_boot):
                idx = rng.choice(n_eff, n_eff, p=pw)
                _g, tb = ferl_deep._best_cut(xr[idx], yr[idx], np.ones(n_eff), 1.0, float(n_eff), criterion)
                if tb is not None:
                    thetas.append(tb)
            if len(thetas) < 2:
                return leaf(w)
            center, h = float(np.mean(thetas)), float(np.std(thetas))
        else:
            mean = (wr * xr).sum() / Wr
            std = float(np.sqrt((wr * (xr - mean) ** 2).sum() / Wr))
            center, h = bthr, float(width) * std
        h = max(h, 1e-3 * (float(xr.max() - xr.min()) + ferl_deep.EPS))
        ml = ferl_deep._ramp(X[:, bf], center, h)
        wl, wR = w * ml, w * (1.0 - ml)
        if wl.sum() < min_leaf_w or wR.sum() < min_leaf_w:
            return leaf(w)
        cnt = (y_oh * w[:, None]).sum(0) + 1.0
        return {"leaf": False, "f": bf, "center": center, "h": h, "lo": float(xr.min()), "hi": float(xr.max()),
                "dist": cnt / cnt.sum(), "support": float(W),
                "L": build(wl, depth + 1), "R": build(wR, depth + 1)}

    return build(np.ones(len(X)), 0), leaves[0], rng


def _same_tree(a, b):
    if a["leaf"] != b["leaf"] or not np.array_equal(a["dist"], b["dist"]) or a["support"] != b["support"]:
        return False
    if a["leaf"]:
        return True
    return (all(a[key] == b[key] for key in ("f", "center", "h", "lo", "hi"))
            and _same_tree(a["L"], b["L"]) and _same_tree(a["R"], b["R"]))


class _KeepsGenerator(DeepFERL):
    """DeepFERL that keeps the bootstrap generator, which ``fit`` releases, to inspect its final state."""

    def _build(self, w, depth, *args, **kwargs):
        if depth == 0:
            self.kept_generator = self._rng
        return super()._build(w, depth, *args, **kwargs)


def _fit_data(kind, n, d, classes, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    if kind == "tied":
        X = np.clip(np.round(X * 1.5 + 3), 0, 5)
    if kind == "mixed":
        X[:, 0] = (X[:, 0] > 0.2).astype(float)
        X[:, 1] = 3.0
        X[:, 2] = np.where(X[:, 2] > 0, 1.0, np.where(rng.random(n) < 0.5, -0.0, 0.0))
    score = X[:, 0] + 0.8 * X[:, 3] * X[:, 2] + 0.6 * X[:, 3] + 0.7 * rng.normal(size=n)
    return X, np.digitize(score, np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1]))


@pytest.mark.parametrize("kind, n, classes", [("cont", 260, 2), ("tied", 300, 3), ("mixed", 220, 3),
                                              ("cont", 120, 8), ("tied", 9, 2)])
@pytest.mark.parametrize("params", [
    dict(),
    dict(criterion="cci", n_boot=10, max_depth=6),
    dict(n_boot=50, min_leaf_w=6.0),
    dict(width=0.4, criterion="cci"),
], ids=["default", "cci-10", "boot50-leaf6", "float-width-cci"])
def test_fit_equals_the_plain_recursion(kind, n, classes, params):
    X, y = _fit_data(kind, n, 4, classes, seed=n)
    for seed in (0, 3):
        model = _KeepsGenerator(random_state=seed, **params).fit(X, y)
        root, leaves, rng = _reference_fit(X, y, random_state=seed, **params)
        assert model.n_leaves_ == leaves
        assert _same_tree(model.root_, root)
        assert model.kept_generator.bit_generator.state == rng.bit_generator.state


def test_feature_orders_are_stable_sorts_of_each_column():
    from ex_fuzzy import ferl_deep

    rng = np.random.default_rng(1)
    XT = np.round(rng.normal(size=(4, 500)) * 2.0)
    XT[1] = 3.0                                                   # a constant column: the identity order
    XT[2] = np.where(rng.random(500) < 0.5, -0.0, 0.0)            # signed zeros compare equal
    orders = ferl_deep._feature_orders(XT)
    for f in range(4):
        assert np.array_equal(orders[f], np.argsort(XT[f], kind="mergesort"))
    assert np.array_equal(orders[1], np.arange(500))


def test_cut_on_filtered_presorted_orders_equals_sorting_the_region():
    """A stable sort of a subset is the sorted whole restricted to it: ties keep their row order."""
    from ex_fuzzy import ferl_deep

    rng = np.random.default_rng(4)
    X = np.round(rng.normal(size=(200, 3)) * 2.0)                 # heavy ties
    y_oh = np.eye(3)[rng.integers(0, 3, size=200)]
    w = rng.random(200)
    orders = np.argsort(X.T, axis=1, kind="mergesort")
    for _ in range(3):                                            # nested regions, as in the recursion
        region = (w > 0.2) & (rng.random(200) < 0.8)
        orders = orders[region[orders]].reshape(3, -1)
        w = np.where(region, w, 0.0)
        rows = np.flatnonzero(region)
        wr, yr = w[rows], y_oh[rows]
        Wr = wr.sum()
        parent = 1.0 - (((yr * wr[:, None]).sum(0) / Wr) ** 2).sum()
        for criterion in ("gini", "cci"):
            for f in range(3):
                g = orders[f]
                assert np.array_equal(g, rows[np.argsort(X[rows, f], kind="mergesort")])
                assert ferl_deep._cut_sorted(X[g, f], y_oh[g], w[g], parent, Wr, criterion) == \
                    ferl_deep._best_cut(X[rows, f], yr, wr, parent, Wr, criterion)


def test_large_nodes_with_heavily_tied_columns_match_the_plain_recursion():
    X, y = _fit_data("tied", 1500, 4, 3, seed=8)
    model = DeepFERL(random_state=1, max_depth=5, n_boot=10).fit(X, y)
    root, leaves, _ = _reference_fit(X, y, random_state=1, max_depth=5, n_boot=10)
    assert model.n_leaves_ == leaves and _same_tree(model.root_, root)


@pytest.mark.parametrize("n_boot", [10, 25, 50])
@pytest.mark.parametrize("budget", [1 << 21, 100, 1])
def test_batched_resamples_equal_generator_choice_and_leave_the_generator_in_the_same_state(n_boot, budget):
    """The shortcut relies on how NumPy's ``Generator.choice(..., p=...)`` works: compare it with NumPy itself."""
    from ex_fuzzy import ferl_deep

    for n_eff in (4, 5, 17, 100, 997, 3001):
        for seed in range(3):
            weights = np.random.default_rng(seed + 50).random(n_eff) ** 3 + 1e-6      # very unequal weights
            pw = weights / weights.sum()
            by_choice, batched = np.random.default_rng(seed), np.random.default_rng(seed)
            expected = np.stack([by_choice.choice(n_eff, n_eff, p=pw) for _ in range(n_boot)])
            got = np.concatenate(list(ferl_deep._resamples(batched, pw, n_boot, budget=budget)))
            assert np.array_equal(got, expected)
            assert batched.bit_generator.state == by_choice.bit_generator.state
            assert batched.random() == by_choice.random()


@pytest.mark.parametrize("criterion", ["gini", "cci"])
@pytest.mark.parametrize("n_classes", [2, 3, 8])
@pytest.mark.parametrize("budget", [1 << 22, 3000, 1])
def test_bootstrap_histogram_gives_the_thresholds_of_resampling_one_replicate_at_a_time(criterion, n_classes, budget):
    from ex_fuzzy import ferl_deep

    for n_eff, distinct, seed in [(4, 3, 0), (9, 2, 1), (40, 40, 2), (120, 7, 3), (300, 300, 4), (60, 1, 5)]:
        rng = np.random.default_rng(seed)
        x = np.round(rng.random(n_eff) * distinct) if distinct > 1 else np.full(n_eff, 2.5)
        if distinct == 300:
            x = rng.normal(size=n_eff)
        codes = rng.integers(0, n_classes, size=n_eff)
        y_oh = np.eye(n_classes)[codes]
        weights = rng.random(n_eff) + 0.05
        pw = weights / weights.sum()
        n_boot = 25
        by_hand, batched = np.random.default_rng(seed), np.random.default_rng(seed)

        expected = []
        for _ in range(n_boot):
            idx = by_hand.choice(n_eff, n_eff, p=pw)
            _gain, threshold = ferl_deep._best_cut(x[idx], y_oh[idx], np.ones(n_eff), 1.0, float(n_eff), criterion)
            if threshold is not None:
                expected.append(threshold)
        order = np.argsort(x, kind="mergesort")
        got = ferl_deep._bootstrap_thresholds(x[order], codes[order], order, pw, batched, n_boot, n_classes,
                                              criterion, budget=budget)

        assert got == expected                                       # same floats, same replicate order
        assert batched.bit_generator.state == by_hand.bit_generator.state


@pytest.mark.parametrize("criterion", ["gini", "cci"])
@pytest.mark.parametrize("n_classes", [2, 3, 8])
@pytest.mark.parametrize("budget", [1 << 20, 200, 1])
def test_batched_feature_search_equals_the_loop_over_features(criterion, n_classes, budget):
    from ex_fuzzy import ferl_deep

    for n, d, seed in [(5, 3, 0), (40, 6, 1), (150, 9, 2), (400, 4, 3)]:
        rng = np.random.default_rng(seed)
        X = np.round(rng.normal(size=(n, d)) * 2.0)               # ties
        X[:, 1] = X[:, 0]                                         # equal gains: the first feature must win
        X[:, 2] = 7.0                                             # no candidate cut
        if d > 5:
            X[:, 5] = rng.normal(size=n)
            X[:, 8 % d] = X[:, 0]
        codes = rng.integers(0, n_classes, size=n)
        y_oh = np.eye(n_classes)[codes]
        w = np.where(rng.random(n) < 0.7, rng.random(n), 0.0)     # a fuzzy node: some rows outside the region
        w[:4] = 1.0
        region = w > 1e-6
        rows = np.flatnonzero(region)
        wr, yr = w[rows], y_oh[rows]
        Wr = wr.sum()
        parent = 1.0 - (((yr * wr[:, None]).sum(0) / Wr) ** 2).sum()

        bf, bg, bthr = -1, 0.0, None                              # the loop it replaces
        for f in range(d):
            gain, thr = ferl_deep._best_cut(X[rows, f], yr, wr, parent, Wr, criterion)
            if thr is not None and gain > bg:
                bf, bg, bthr = f, gain, thr

        XT = np.ascontiguousarray(X.T)
        orders = ferl_deep._feature_orders(XT)
        orders = orders[region[orders]].reshape(d, len(rows))
        assert ferl_deep._search(XT, y_oh, w, orders, parent, Wr, criterion, budget=budget) == (bf, bg, bthr)


def _dense_accumulate(model, node, X, m, out, observed):
    """The prediction recursion that sends every row through every node."""
    if node["leaf"]:
        out += m[:, None] * node["dist"]
        return
    left, right = model._split(node, X, observed)
    _dense_accumulate(model, node["L"], X, m * left, out, observed)
    _dense_accumulate(model, node["R"], X, m * right, out, observed)


def _dense_collect(model, node, X, m, name, acc, observed):
    if name != "r":
        acc.append((name, m))
    if not node["leaf"]:
        left, right = model._split(node, X, observed)
        _dense_collect(model, node["L"], X, m * left, name + "_0", acc, observed)
        _dense_collect(model, node["R"], X, m * right, name + "_1", acc, observed)


@pytest.mark.parametrize("bounded_support", [True, False])
def test_prediction_through_active_rows_equals_sending_every_row_through_every_node(bounded_support):
    X, y = _fit_data("tied", 400, 4, 3, seed=2)
    model = DeepFERL(random_state=0, max_depth=8, bounded_support=bounded_support).fit(X, y)
    rng = np.random.default_rng(6)
    rows = np.vstack([X[:150], rng.normal(size=(60, 4)) * 4.0, 25.0 * rng.normal(size=(10, 4))])
    observed = rng.random(rows.shape) < 0.8
    holes = rows.copy()
    holes[~observed] = np.nan
    one_nan = rows.copy()
    one_nan[::7, 1] = np.nan                                      # NaN without a mask: it propagates, as it always did

    for data, mask in [(rows, None), (rows, observed), (holes, observed), (one_nan, None)]:
        C = len(model.classes_)
        out = np.zeros((len(data), C))
        _dense_accumulate(model, model.root_, data, np.ones(len(data)), out, mask)
        s = out.sum(1)
        out[s <= 1e-9] = 1.0 / C
        expected = out / out.sum(1, keepdims=True)
        assert np.array_equal(model.predict_proba(data, mask), expected, equal_nan=True)

        acc = []
        _dense_collect(model, model.root_, data, np.ones(len(data)), "r", acc, mask)
        M, _cons, names, _support = model.node_activation_matrix(data, mask)
        assert names == [name for name, _ in acc]
        assert np.array_equal(M, np.stack([m for _, m in acc], axis=1), equal_nan=True)
    assert np.isnan(model.predict_proba(one_nan)).any()
