"""FERL's fixed CCI scan keeps each candidate's counts between iterations and corrects them where the votes changed."""

import pickle

import numpy as np
import pytest

from ex_fuzzy import ferl as ferl_module
from ex_fuzzy.ferl import FERL

CHECKED = pytest.mark.usefixtures("check_mode")


@pytest.fixture()
def check_mode(monkeypatch):
    """Debug mode: every scan also rescores each candidate from scratch and asserts equality."""
    monkeypatch.setattr(ferl_module, "_CHECK_INCREMENTAL", True)


def make_data(n=140, d=5, n_classes=3, seed=0, kind="cont"):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    if kind == "binary":
        X = (X > 0).astype(float)
    if kind == "tied":
        X = np.clip(np.round(X * 1.5 + 3), 0, 5)
    score = X[:, 0] + 0.8 * X[:, 1] * X[:, 2] - 0.6 * X[:, 3] + 0.6 * rng.normal(size=n)
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1]))
    return X, y


def fit(X, y, **params):
    settings = dict(max_rules=30, max_depth=8, n_partitions=3, min_improvement=-1.0, random_state=0,
                    split_mode="fixed", target_metric="cci")
    settings.update(params)
    return FERL(**settings).fit(X, y, patience=60)


def signature(model, X):
    nodes = [(name, node["prediction"], node["class_probabilities"].tobytes(), node.get("quality_improvement"))
             for name, node in model.node_dict_access.items()]
    return nodes, model.tree_rules, model.predict_proba(X).tobytes(), model._rng.bit_generator.state


def without_incremental(monkeypatch):
    """Every scan rescored in full: the context carries no incremental part."""
    original = FERL._build_cci_context

    def build(self, X, y):
        context = original(self, X, y)
        context.pop("incremental", None)
        return context

    monkeypatch.setattr(FERL, "_build_cci_context", build)


PARAMS = [
    dict(),
    dict(max_depth=3),
    dict(max_depth=2, max_rules=12),
    dict(n_partitions=2),
    dict(n_partitions=5, max_rules=40),
    dict(coverage_weight=0.4),
    dict(coverage_threshold=0.05),
    dict(multiway_splits=True),
    dict(consistent_cci=False),
    dict(prediction_mode="winner", consistent_cci=False),
    dict(sample_for_splits=True, sample_size=50),
]


def test_vote_count_changes_equal_the_counts_of_the_changed_samples():
    rng = np.random.default_rng(1)
    for n_classes in (2, 3, 8):
        for n_samples in (1, 7, 60):
            codes = rng.integers(0, n_classes, size=(5, n_samples))
            y = rng.integers(0, n_classes, size=n_samples)
            base = rng.integers(0, n_classes, size=n_samples)
            true_positive, predicted = ferl_module._vote_count_changes(codes, y, base, n_classes)
            for row, candidate in enumerate(codes):
                changed = np.flatnonzero(candidate != base)
                expected_predicted = np.zeros(n_classes, dtype=int)
                expected_true_positive = np.zeros(n_classes, dtype=int)
                for i in changed:
                    expected_predicted[candidate[i]] += 1
                    expected_predicted[base[i]] -= 1
                    expected_true_positive[candidate[i]] += int(y[i] == candidate[i])
                    expected_true_positive[base[i]] -= int(y[i] == base[i])
                assert np.array_equal(predicted[row], expected_predicted)
                assert np.array_equal(true_positive[row], expected_true_positive)


def test_cci_of_counts_equals_cci_from_codes():
    rng = np.random.default_rng(2)
    for n_classes in (2, 3, 6):
        y = rng.integers(0, n_classes, size=90)
        base = rng.integers(0, n_classes, size=90)
        codes = np.where(rng.random((7, 90)) < 0.2, rng.integers(0, n_classes, size=(7, 90)), base)
        actual = np.bincount(y, minlength=n_classes)
        base_counts = ferl_module._f1_counts(y, base, n_classes)
        before = float(ferl_module._macro_f1(base_counts[0], base_counts[1], actual))
        true_positive, predicted = ferl_module._vote_count_changes(codes, y, base, n_classes)
        after = ferl_module._macro_f1(base_counts[0] + true_positive, base_counts[1] + predicted, actual)
        scores = after.tolist() if before == 0.0 else ((after - before) / before).tolist()
        for score, candidate in zip(scores, codes):
            expected = ferl_module._cci_from_codes(y, base, candidate, actual, base_counts, before)
            assert score == expected and type(score) is type(expected)


@pytest.mark.parametrize("params", PARAMS, ids=[str(p) for p in PARAMS])
def test_incremental_fit_equals_a_fit_that_rescans_everything(monkeypatch, params):
    X, y = make_data(seed=3, n_classes=4)
    incremental = fit(X, y, **params)
    with monkeypatch.context() as patch:
        without_incremental(patch)
        full = fit(X, y, **params)
    assert signature(incremental, X) == signature(full, X)
    assert incremental.tree_rules > 6


@CHECKED
@pytest.mark.parametrize("params", PARAMS, ids=[str(p) for p in PARAMS])
def test_every_scan_agrees_with_a_full_rescore(monkeypatch, params):
    checks = []
    original = FERL._check_incremental_scores

    def spy(self, ctx, existing_membership, table, index, state, scores):
        checks.append(len(index))
        return original(self, ctx, existing_membership, table, index, state, scores)

    monkeypatch.setattr(FERL, "_check_incremental_scores", spy)
    X, y = make_data(seed=4, n_classes=3, kind=("binary", "tied", "cont")[PARAMS.index(params) % 3])
    fit(X, y, **params)
    sampled = params.get("sample_for_splits") or params.get("consistent_cci") is False
    assert (not checks) if sampled else (sum(checks) > 100)


@CHECKED
def test_counts_are_corrected_on_changed_samples_not_rescanned(monkeypatch):
    """After a node's first scan its candidates are corrected on the changed samples of its support, not counted again."""
    processed, scored = [], []
    original_count, original_check = FERL._block_count_changes, FERL._check_incremental_scores

    def count(self, table, candidates, rows, *args):
        processed.append(len(candidates) * (table.shape[1] if rows is None else len(rows)))
        return original_count(self, table, candidates, rows, *args)

    def check(self, ctx, existing_membership, table, index, state, scores):
        scored.append(len(index) * table.shape[1])
        return original_check(self, ctx, existing_membership, table, index, state, scores)

    monkeypatch.setattr(FERL, "_block_count_changes", count)
    monkeypatch.setattr(FERL, "_check_incremental_scores", check)
    X, y = make_data(n=400, seed=5)
    fit(X, y, max_rules=25)
    assert sum(scored) > 0 and sum(processed) < 0.5 * sum(scored)


def test_votes_change_only_where_the_new_nodes_have_support(monkeypatch):
    seen = []
    original = FERL._check_changed_rows

    def spy(self, incremental, changed):
        seen.append(None if changed is None else len(changed))
        return original(self, incremental, changed)

    monkeypatch.setattr(FERL, "_check_changed_rows", spy)
    monkeypatch.setattr(ferl_module, "_CHECK_INCREMENTAL", True)
    X, y = make_data(seed=6)
    for params in (dict(), dict(multiway_splits=True), dict(max_depth=3)):
        fit(X, y, **params)
    assert len(seen) > 20 and seen[0] is None and any(count for count in seen[1:])


@CHECKED
def test_winning_candidate_cci_equals_the_cci_of_its_own_predictions(monkeypatch):
    """The score a scan reports for its best split is the one :func:`_complete_classification_index` gives."""
    compared = []
    original = FERL._node_cci_checks

    def checked(self, node, X, y, ctx=None):
        result = original(self, node, X, y, ctx)
        cache = node["aux_purity_cache"]
        if ctx is None or cache["feature"] == -1 or "incremental" not in ctx:
            return result
        candidate = self._cci_static[node["name"]][(cache["feature"], cache["fuzzy_set"])]
        if candidate.probabilities is None:
            return result
        table = ctx["cached_memberships"]
        position = np.flatnonzero((table.feature == cache["feature"]) & (table.term == cache["fuzzy_set"]))[0]
        membership = table.table[position] * node["existing_membership"]
        votes = ctx["base_votes"] + membership[:, None] * candidate.probabilities[None, :]
        expected = ferl_module._complete_classification_index(
            self.classes_[ctx["y_codes"]], self.classes_[ctx["base_codes"]], self.classes_[np.argmax(votes, axis=1)],
            self.classes_)
        assert cache["cci"] == expected
        compared.append(1)
        return result

    monkeypatch.setattr(FERL, "_node_cci_checks", checked)
    X, y = make_data(n=160, seed=7, n_classes=4)
    fit(X, y, max_rules=20)
    assert len(compared) > 30


def test_the_kept_counts_go_with_the_fit():
    X, y = make_data(seed=8)
    model = fit(X, y, max_rules=10)
    assert not hasattr(model, "_cci_incr") and not hasattr(model, "_cci_static")
    assert b"_cci_incr" not in pickle.dumps(model)


def test_counts_go_with_the_kept_statics(monkeypatch):
    """A scan that finds no kept statics for its node starts from nothing and still gives the same fit."""
    X, y = make_data(seed=9)
    kept = fit(X, y, max_rules=20)
    original = FERL._node_cci_checks

    def forgetting(self, node, X_, y_, ctx=None):
        self._cci_static = {}
        return original(self, node, X_, y_, ctx)

    monkeypatch.setattr(FERL, "_node_cci_checks", forgetting)
    fresh = fit(X, y, max_rules=20)
    assert signature(kept, X) == signature(fresh, X)


NO_SPLIT = {'cci': 0.0, 'feature': -1, 'fuzzy_set': -1, 'coverage': 0.0, 'split_criterion': 0.0, 'child_decision': None,
            'purity': 0.0}


@CHECKED
def test_a_node_left_out_of_a_scan_has_its_counts_made_again_when_it_comes_back(monkeypatch):
    """Counts kept from a scan before the last one are counted again, not corrected: a growth loop that leaves a node
    out of a scan (here about a quarter of the nodes at each iteration, in turn, by hand) is checked against a full rescore
    when the node comes back."""
    original = FERL._node_cci_checks
    left_out, back = set(), []

    def skipping(self, node, X_, y_, ctx=None):
        scan = ctx.get('incremental') if ctx else None
        if scan is not None and node is not self._root and (scan['iteration'] + sum(map(ord, node['name']))) % 4 == 0:
            if node['name'] in scan['nodes']:
                left_out.add(node['name'])
            node['aux_purity_cache'] = dict(NO_SPLIT)
            return float('-inf'), float('inf')
        if scan is not None and node['name'] in left_out:
            back.append(node['name'])
        return original(self, node, X_, y_, ctx)

    monkeypatch.setattr(FERL, "_node_cci_checks", skipping)
    X, y = make_data(n=300, seed=10, n_classes=3)
    model = fit(X, y, max_rules=30)
    assert model.tree_rules > 10 and len(back) > 20, (model.tree_rules, len(back))


@CHECKED
def test_a_node_scanned_twice_in_one_iteration_gives_the_same_scan(monkeypatch):
    """A second scan of a node with the same votes takes its kept counts as they are: the fit is unchanged."""
    X, y = make_data(n=300, seed=11, n_classes=4)
    once = fit(X, y, max_rules=25)
    original, repeated = FERL._node_cci_checks, []

    def twice(self, node, X_, y_, ctx=None):
        first = original(self, node, X_, y_, ctx)
        chosen = {key: node['aux_purity_cache'][key] for key in ('cci', 'feature', 'fuzzy_set', 'purity')}
        second = original(self, node, X_, y_, ctx)
        assert second == first
        assert {key: node['aux_purity_cache'][key] for key in chosen} == chosen
        repeated.append(node['name'])
        return second

    monkeypatch.setattr(FERL, "_node_cci_checks", twice)
    assert signature(fit(X, y, max_rules=25), X) == signature(once, X)
    assert len(repeated) > 50
