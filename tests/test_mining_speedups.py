"""The rule mining, the evidence combination and the DeepFERL read-out give what their slow definitions give.

Every test compares the library with a plain computation written here, so the test keeps its meaning when the
library's own route changes.
"""
import copy

import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rule_mining as rm
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


def _data(n=160, d=5, classes=3, seed=0, kind='continuous'):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    columns = []
    for j in range(d):
        s = signal * (0.8 if j % 2 == 0 else 0.1) + rng.normal(size=n)
        if kind == 'tied':
            s = np.round(np.clip(s, -2, 2) * 2)
        columns.append(s)
    X = np.column_stack(columns)
    score = signal + 0.3 * rng.normal(size=n)
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1]))
    return X, y


# ----------------------------------------------------------------------------------------- MINE-10
def _slow_confidence_lift(X, y_index, bases, variables):
    """(confidence, lift) of every rule of every rule base, one rule at a time (the definition)."""
    memberships = []
    for zx, variable in enumerate(variables):
        m = np.asarray(variable(X[:, zx]))
        memberships.append(np.mean(m, axis=tuple(range(2, m.ndim))) if m.ndim > 2 else m)
    out = []
    for ix, base in enumerate(bases):
        in_class = y_index == ix
        values = []
        for rule in base.rules:
            stack = np.stack([memberships[zx][a] for zx, a in enumerate(rule.antecedents) if a != -1], axis=1)
            confidence = np.mean(np.min(stack[in_class], axis=1)) / np.mean(np.min(stack, axis=1))
            values.append((confidence, confidence / np.mean(in_class)))
        out.append(values)
    return out


def _slow_prune(X, y_index, bases, variables, confidence_threshold, lift_threshold):
    kept = []
    for base, values in zip(bases, _slow_confidence_lift(X, y_index, bases, variables)):
        kept.append([rule.antecedents for rule, (confidence, lift) in zip(base.rules, values)
                     if not (confidence < confidence_threshold or lift < lift_threshold)])
    return kept


def _unpruned(X, y_index, variables, support, depth):
    return [rm.mine_rulebase_support(X[y_index == c], variables, support, depth) for c in range(y_index.max() + 1)]


def _kept(master):
    return [[rule.antecedents for rule in base.rules] for base in master.rule_bases]


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
@pytest.mark.parametrize('data', ['continuous', 'tied'])
def test_pruning_matches_the_rule_by_rule_definition_at_exact_thresholds(kind, data):
    X, y = _data(kind=data, seed=1)
    variables = utils.construct_partitions(X, kind)
    y_index = np.unique(y, return_inverse=True)[1]
    bases = _unpruned(X, y_index, variables, 0.02, 3)
    values = [v for per_base in _slow_confidence_lift(X, y_index, bases, variables) for v in per_base]
    rng = np.random.default_rng(0)
    thresholds = [(0.05, 1.05), (0.0, 0.0), (1.01, 5.0)]
    for confidence, lift in (values[i] for i in rng.choice(len(values), 5, replace=False)):
        # a threshold on a rule's exact value and on its two neighbours: one bit of difference moves the rule
        thresholds += [(confidence, 0.0), (np.nextafter(confidence, 0), 0.0), (np.nextafter(confidence, 2), 0.0),
                       (0.0, lift), (0.0, np.nextafter(lift, 0)), (0.0, np.nextafter(lift, 1e9))]
    for confidence_threshold, lift_threshold in thresholds:
        expected = _slow_prune(X, y_index, bases, variables, confidence_threshold, lift_threshold)
        pruned = rl.MasterRuleBase([copy.copy(base) for base in bases])
        rm.prune_rules_confidence_lift(X, y_index, pruned, variables, float(confidence_threshold), float(lift_threshold))
        assert _kept(pruned) == expected
        mined = rm.multiclass_mine_rulebase(X, y, variables, 0.02, 3, float(confidence_threshold), float(lift_threshold))
        assert _kept(mined) == expected


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_pruning_of_a_class_with_two_rows_and_float32_data(kind):
    X, y = _data(seed=2, classes=3)
    y = np.where(y == 2, 1, y)
    y[[3, 11]] = 2                                          # a class of two rows
    for dtype in (np.float64, np.float32):
        data = X.astype(dtype)
        variables = utils.construct_partitions(data, kind)
        y_index = np.unique(y, return_inverse=True)[1]
        bases = _unpruned(data, y_index, variables, 0.0, 3)
        expected = _slow_prune(data, y_index, bases, variables, 0.1, 1.05)
        assert _kept(rm.multiclass_mine_rulebase(data, y, variables, 0.0, 3, 0.1, 1.05)) == expected


@pytest.mark.parametrize('length', [1, 2, 7, 8, 9, 100, 4097, 8191, 8192, 8193, 8194, 16384, 16385, 20000, 33331])
def test_row_means_are_the_means_of_the_rows(length):
    rng = np.random.default_rng(length)
    rows = rng.random((5, length))
    rows[rng.random(rows.shape) < 0.3] = 0.0
    assert np.array_equal(rm._row_means(rows), np.array([np.mean(row) for row in rows]))


def test_row_means_of_a_numpy_that_buffers_long_rows_are_taken_row_by_row(monkeypatch):
    monkeypatch.setattr(rm, '_ROWS_AS_VECTORS', False)
    rows = np.random.default_rng(3).random((4, 3 * rm._ROW_BUFFER + 5))
    assert np.array_equal(rm._row_means(rows), np.array([np.mean(row) for row in rows]))


def test_rule_search_supports_are_the_supports_of_the_itemsets():
    X, _ = _data(seed=4, kind='tied')
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    itemsets, supports = rm._rule_search(X, variables, 0.03, 3)
    assert itemsets == rm.rule_search(X, variables, 0.03, 3)
    memberships = [variable(X[:, ix]) for ix, variable in enumerate(variables)]
    expected = [np.mean(np.min(np.stack([np.asarray(memberships[v][t]) for v, t in itemset]), axis=0))
                for itemset in itemsets]
    assert len(supports) == len(itemsets) > 0
    assert np.array_equal(np.array(supports), np.array(expected))


def test_pruning_with_the_support_of_the_mining_needs_a_class_support_for_every_rule():
    X, y = _data(seed=5)
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    y_index = np.unique(y, return_inverse=True)[1]
    bases = _unpruned(X, y_index, variables, 0.02, 2)
    expected = _slow_prune(X, y_index, bases, variables, 0.2, 1.05)
    # wrong supports must change the result: the mined ones are used, so a mistake in them shows
    wrong = [np.zeros(len(base)) for base in bases]
    master = rl.MasterRuleBase([copy.copy(base) for base in bases])
    rm._prune_rules(X, y_index, master, variables, 0.2, 1.05, wrong)
    assert _kept(master) != expected
    # none handed over: computed from the memberships
    master = rl.MasterRuleBase([copy.copy(base) for base in bases])
    rm._prune_rules(X, y_index, master, variables, 0.2, 1.05, None)
    assert _kept(master) == expected


# ----------------------------------------------------------------------------------------- MINE-11
def _slow_search(X, variables, support, depth):
    """Every itemset of every length, its support the mean of the minimum over the stack of its items."""
    from itertools import combinations, product
    memberships = [variable(X[:, ix]) for ix, variable in enumerate(variables)]
    items = [[(ix, label) for label in range(len(variable))] for ix, variable in enumerate(variables)]
    found = []
    for length in range(1, depth + 1):
        for features in combinations(range(len(variables)), length):
            for itemset in product(*[items[f] for f in features]):
                stack = np.stack([np.asarray(memberships[v][t]) for v, t in itemset])
                value = np.mean(np.min(stack, axis=0))
                if value > support:
                    found.append((itemset, value))
    return found


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
@pytest.mark.parametrize('budget', [0, 2000, None])
def test_incremental_minima_give_the_supports_of_the_stack_of_each_itemset(kind, budget, monkeypatch):
    if budget is not None:                                  # parents beyond the budget are rebuilt from their items
        monkeypatch.setattr(rm, '_MINIMA_ELEMENTS', budget)
    X, _ = _data(n=90, d=5, seed=6, kind='tied')
    variables = utils.construct_partitions(X, kind)
    itemsets, supports = rm._rule_search(X, variables, 0.01, 4)
    expected = _slow_search(X, variables, 0.01, 4)
    assert itemsets == [itemset for itemset, _ in expected]
    assert np.array_equal(np.array(supports), np.array([value for _, value in expected]))
    assert len(itemsets) > 200


def test_memberships_shared_by_the_classes_give_the_rules_each_class_mines_alone():
    X, y = _data(n=180, seed=7)
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    master = rm.multiclass_mine_rulebase(X, y, variables, 0.02, 3, 0.0, 0.0)
    for c, base in enumerate(master.rule_bases):
        alone = rm.mine_rulebase_support(X[y == c], variables, 0.02, 3)
        assert [rule.antecedents for rule in base.rules] == [rule.antecedents for rule in alone.rules]


def test_rules_of_the_itemsets_hold_their_labels_at_their_features():
    rules = rm.generate_rules_from_itemsets([((0, 2),), ((1, 0), (3, 1))], 4)
    assert [rule.antecedents for rule in rules] == [[2, -1, -1, -1], [-1, 0, -1, 1]]


# ----------------------------------------------------------------------------------------- MINE-15
def _pool_fields_equal(a, b):
    for key in ('features', 'terms'):
        if a[key] != b[key]:
            return False
    keys = ('consequent', 'weight', 'confidence', 'support', 'quality', 'firing')
    return all(np.array_equal(a[key], b[key]) for key in keys)


def _random_memberships(labels, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.random((t, n)) * (rng.random((t, n)) > 0.35) for t in labels]


@pytest.mark.parametrize('labels,depth', [((4, 3, 5, 3, 4, 3), 4), ((3, 4, 3, 4, 3, 3, 4), 5)])
def test_pruned_search_firing_is_the_product_of_its_memberships_left_to_right(labels, depth):
    from ex_fuzzy import _fuzzy_association as association
    memberships = _random_memberships(labels, 60, 8)
    y_index = np.arange(60) % 3
    pool = association.mine_candidates(memberships, y_index, 3, max_conditions=depth, min_support=0.0,
                                       min_confidence=0.0, prune=True)
    assert max(len(features) for features in pool['features']) == depth
    for row, (features, terms) in enumerate(zip(pool['features'], pool['terms'])):
        firing = memberships[features[0]][terms[0]]
        for feature, term in zip(features[1:], terms[1:]):
            firing = firing * memberships[feature][term]
        assert np.array_equal(pool['firing'][row], firing)


@pytest.mark.parametrize('labels,depth', [((4, 3, 5, 3, 4, 3), 4), ((3, 4, 3, 4, 3, 3, 4), 5), ((30, 40, 3, 4, 3, 2), 4)])
def test_pruned_search_gives_one_pool_however_it_looks_siblings_up(labels, depth, monkeypatch):
    from ex_fuzzy import _fuzzy_association as association
    memberships = _random_memberships(labels, 70, 9)
    y_index = np.arange(70) % 3
    kwargs = dict(max_conditions=depth, min_support=0.01, min_confidence=0.0, per_class_cap=400, prune=True)
    looked_up = association.mine_candidates(memberships, y_index, 3, **kwargs)
    assert len(looked_up['consequent']) > 100
    monkeypatch.setattr(association, '_KEY_TABLE_SIZE', 0)          # sibling keys searched, not looked up
    assert _pool_fields_equal(looked_up, association.mine_candidates(memberships, y_index, 3, **kwargs))


def test_pruned_search_keeps_the_candidates_of_the_exhaustive_search():
    from ex_fuzzy import _fuzzy_association as association
    memberships = _random_memberships((3, 4, 3, 4, 3, 4), 80, 10)
    y_index = np.arange(80) % 2
    kwargs = dict(max_conditions=4, min_support=0.02, min_confidence=0.0)
    pruned = association.mine_candidates(memberships, y_index, 2, prune=True, **kwargs)
    exhaustive = association.mine_candidates(memberships, y_index, 2, prune=False, **kwargs)
    assert pruned['features'] == exhaustive['features'] and pruned['terms'] == exhaustive['terms']
    assert np.array_equal(pruned['firing'], exhaustive['firing'])
