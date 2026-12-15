"""The rule mining, the evidence combination and the DeepFERL read-out give what their slow definitions give.

Every test compares the library with a plain computation written here, so the test keeps its meaning when the
library's own route changes.
"""
import copy

import numpy as np
import pytest

from ex_fuzzy import _evidence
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


class _Float32Variable:
    """A fuzzy variable whose memberships are float32, as a user's own variable may give them."""

    def __init__(self, variable):
        self.variable = variable

    def __call__(self, x):
        return np.asarray(self.variable(x), dtype=np.float32)

    def __len__(self):
        return len(self.variable)

    def __getattr__(self, name):
        return getattr(self.variable, name)


def test_pruning_of_float32_memberships_matches_the_rule_by_rule_definition_at_exact_thresholds():
    # The supports are means in single precision: the same means taken in double precision move rules at thresholds
    # set on the exact confidences and lifts.
    X, y = _data(kind='continuous', seed=1)
    variables = [_Float32Variable(v) for v in utils.construct_partitions(X, fs.FUZZY_SETS.t1)]
    y_index = np.unique(y, return_inverse=True)[1]
    bases = _unpruned(X, y_index, variables, 0.02, 3)
    values = [v for per_base in _slow_confidence_lift(X, y_index, bases, variables) for v in per_base]
    assert np.asarray(variables[0](X[:, 0])).dtype == np.float32
    thresholds = []
    for confidence, lift in (values[i] for i in np.random.default_rng(0).choice(len(values), 8, replace=False)):
        thresholds += [(confidence, 0.0), (np.nextafter(confidence, 0), 0.0), (np.nextafter(confidence, 2), 0.0),
                       (0.0, lift), (0.0, np.nextafter(lift, 0)), (0.0, np.nextafter(lift, 1e9))]
    for confidence_threshold, lift_threshold in thresholds:
        expected = _slow_prune(X, y_index, bases, variables, confidence_threshold, lift_threshold)
        pruned = rl.MasterRuleBase([copy.copy(base) for base in bases])
        rm.prune_rules_confidence_lift(X, y_index, pruned, variables, float(confidence_threshold), float(lift_threshold))
        assert _kept(pruned) == expected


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


# ------------------------------------------------------------------- MINE-12, MINE-13, MINE-14
# The evidence combination as it was written before its tree structure came from dictionaries and its products
# from blocks: the node names scanned pairwise, one (samples, nodes, classes) array for every rule.
def _reference_combine_evidence(M: np.ndarray, cons: np.ndarray, names: list[str], n_classes: int,
                     rule: str = "dempster", firing: np.ndarray = None,
                     incremental_reliability: np.ndarray = None, support: np.ndarray = None,
                     beta: float = 10.0):
    _evidence.check_rule(rule)
    N, K = M.shape
    C = n_classes
    if K == 0:                                                 # no rules -> total ignorance
        return np.full((N, C), 1.0 / C), np.zeros((N, C)), np.ones((N, C)), np.ones(N), None

    firing = M if firing is None else firing
    one_minus = 1.0 - M                                        # (N, K)
    term = M[:, :, None] * cons[None, :, :] + one_minus[:, :, None]  # (N, K, C)
    diagnostics = None

    def _cautious_mass(cols):
        """Cautious-combined (m_c, m_theta) over a subset of node columns."""
        w_nc = one_minus[:, cols, None] / np.clip(term[:, cols, :], 1e-12, None)
        w_c = np.clip(w_nc.min(axis=1), 1e-12, 1.0)            # (N, C)
        inv = 1.0 / w_c
        S = (1.0 - C) + inv.sum(axis=1)                        # (N,), >= 1
        return (inv - 1.0) / S[:, None], 1.0 / S

    if rule in ("incremental", "incremental_local"):
        # Incremental (residual) evidence: along each root->leaf chain keep the
        # root's full belief and replace every descendant by its residual over the
        # immediate parent, so shared ancestor evidence is counted once while the
        # refinement's independent increment is preserved. A child that contradicts
        # its parent on some class keeps its own full mass instead, so the rule
        # interpolates between specificity and Dempster. 'incremental_local'
        # discounts a residual node by its conditional firing mu_k / mu_parent so
        # the parent's firing is not re-counted in the increment.
        local = rule == "incremental_local"
        if incremental_reliability is None:
            node_support = np.ones(K) if support is None else np.asarray(support, float)
            incremental_reliability = node_support / (node_support + beta)
        r_inc = np.asarray(incremental_reliability, float)
        t = np.clip(1.0 - r_inc, 1e-9, 1.0)                    # (K,) Theta mass
        a = r_inc[:, None] * cons                              # (K, C) singleton mass
        g = a + t[:, None]                                     # (K, C) base commonality

        # Immediate active parent of each node: the longest name that is a prefix.
        parent = np.full(K, -1, dtype=int)
        for kk, nk in enumerate(names):
            best_length = -1
            for j, nj in enumerate(names):
                if j != kk and nk.startswith(nj + "_") and len(nj) > best_length:
                    parent[kk], best_length = j, len(nj)

        a_eff = a.copy()                                       # effective singleton mass
        t_eff = t.copy()                                       # effective Theta mass
        is_residual = np.zeros(K, dtype=bool)
        n_nonroot = int((parent >= 0).sum())
        n_invalid = 0
        for kk in range(K):
            p = parent[kk]
            if p < 0:                                          # root component: full mass
                continue
            q_res = g[kk] / np.clip(g[p], 1e-12, None)         # (C,)
            q_res_theta = float(np.clip(t[kk] / t[p], 0.0, 1.0))
            a_res = q_res - q_res_theta
            if np.all(a_res >= -1e-9):                          # additive refinement
                a_eff[kk] = np.clip(a_res, 0.0, None)
                t_eff[kk] = q_res_theta
                is_residual[kk] = True
            else:                                              # exception -> keep full mass
                n_invalid += 1
        diagnostics = {
            'n_nonroot': n_nonroot, 'n_invalid': n_invalid,
            'residual_invalid_rate': (n_invalid / n_nonroot) if n_nonroot else 0.0,
        }
        mu = firing.copy()                                     # (N, K)
        if local and is_residual.any():
            parents = parent[is_residual]
            mu[:, is_residual] = firing[:, is_residual] / np.clip(firing[:, parents], 1e-12, None)
            mu = np.clip(mu, 0.0, 1.0)
        f_theta = 1.0 - mu * (1.0 - t_eff[None, :])            # (N, K) discounted Theta
        f_c = mu[:, :, None] * a_eff[None, :, :] + f_theta[:, :, None]  # (N, K, C) commonality
        Qc = np.prod(f_c, axis=1)
        Qt = np.prod(f_theta, axis=1)
        m_c_un = np.clip(Qc - Qt[:, None], 0.0, None)
        total = np.where(m_c_un.sum(1) + Qt <= 0, 1.0, m_c_un.sum(1) + Qt)
        m_c, m_theta = m_c_un / total[:, None], Qt / total
    elif rule == "mixture":
        # Convex (additive) combination; valid when the combined nodes form a
        # partition of unity, e.g. the leaves of a tree. It never multiplies one
        # node's evidence against another's, so shared ancestors are not
        # double-counted.
        node_support = np.ones(K) if support is None else np.asarray(support, float)
        rho = node_support / (node_support + beta)
        m_c = M @ (rho[:, None] * cons)                        # (N, C)
        m_theta = np.clip(1.0 - m_c.sum(1), 0.0, 1.0)          # unassigned -> Theta
    elif rule == "cautious":
        m_c, m_theta = _cautious_mass(np.arange(K))
    elif rule == "hybrid":
        # Structure-aware: cautious within each root->leaf chain (dependent, nested
        # rules), then Dempster across chains (independent branches).
        leaves = [i for i, n in enumerate(names)
                  if not any(o != n and o.startswith(n + "_") for o in names)]
        Qc, Qt = np.ones((N, C)), np.ones(N)
        for leaf in leaves:
            leaf_name = names[leaf]
            chain = [j for j, n in enumerate(names) if leaf_name == n or leaf_name.startswith(n + "_")]
            mc, mt = _cautious_mass(chain)
            Qc *= (mc + mt[:, None])
            Qt *= mt
        m_c_un = np.clip(Qc - Qt[:, None], 0.0, None)
        total = np.where(m_c_un.sum(1) + Qt <= 0, 1.0, m_c_un.sum(1) + Qt)
        m_c, m_theta = m_c_un / total[:, None], Qt / total
    else:                                                      # dempster
        Qc = np.prod(term, axis=1)                             # (N, C)
        Qtheta = np.prod(one_minus, axis=1)                    # (N,)
        m_c_un = np.clip(Qc - Qtheta[:, None], 0.0, None)
        total = m_c_un.sum(axis=1) + Qtheta
        total = np.where(total <= 0, 1.0, total)
        m_c = m_c_un / total[:, None]
        m_theta = Qtheta / total

    belief = m_c
    plausibility = m_c + m_theta[:, None]
    betp = m_c + m_theta[:, None] / C
    return betp, belief, plausibility, m_theta, diagnostics


def _random_tree_names(rng, count, depth_limit=12):
    names, stack = [], [('r', 0)]
    while stack and len(names) < count:
        parent, depth = stack.pop()
        for suffix in ('_1', '_0'):
            if len(names) < count:
                names.append(parent + suffix)
                if depth + 1 < depth_limit and rng.random() < 0.8:
                    stack.append((parent + suffix, depth + 1))
    return names


def _evidence_inputs(rng, K, n, C, density):
    M = rng.random((n, K)) * (rng.random((n, K)) < density)
    M[rng.random((n, K)) < 0.1] = 1.0
    cons = rng.random((K, C)) ** 2
    cons[rng.random((K, C)) < 0.2] = 0.0
    cons /= np.maximum(cons.sum(1, keepdims=True), 1e-9)
    return M, cons, rng.random(K) * 40


def _assert_same_evidence(expected, got):
    for a, b in zip(expected[:4], got[:4]):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert expected[4] == got[4]


NAME_SETS = {
    'tree': lambda rng: _random_tree_names(rng, 60),
    'small tree': lambda rng: _random_tree_names(rng, 7),
    'shuffled': lambda rng: list(rng.permutation(_random_tree_names(rng, 30))),
    'repeated': lambda rng: (lambda base: base[:10] + base[3:12] + base[:5])(_random_tree_names(rng, 30)),
    'not a tree': lambda rng: ['a', 'ab', 'a_b', 'a_b_c', 'ab_c', 'a_bc', 'a_', '_a', '_', 'a__b'],
    'one node': lambda rng: ['r_0'],
}


@pytest.mark.parametrize('dense,block', [(1 << 20, 1 << 16), (0, 1), (0, 50)])
@pytest.mark.parametrize('rule', _evidence.RULES)
@pytest.mark.parametrize('label', list(NAME_SETS))
def test_every_combination_rule_gives_what_the_pairwise_scans_and_whole_arrays_gave(rule, label, dense, block,
                                                                                    monkeypatch):
    # products formed whole, or node by node; the smallest ratios in blocks of one node, of a few, of many
    monkeypatch.setattr(_evidence, '_DENSE_ELEMENTS', dense)
    monkeypatch.setattr(_evidence, '_BLOCK_ELEMENTS', block)
    rng = np.random.default_rng(11)
    names = NAME_SETS[label](rng)
    for n, C, density in ((9, 2, 0.3), (31, 3, 0.05), (5, 4, 0.6), (1, 2, 0.5)):
        M, cons, support = _evidence_inputs(rng, len(names), n, C, density)
        kwargs = dict(rule=rule, support=support, firing=np.clip(M * 0.9 + 0.02, 0, 1), beta=3.0)
        expected = _reference_combine_evidence(M, cons, names, C, **kwargs)
        _assert_same_evidence(expected, _evidence.combine_evidence(M, cons, names, C, **kwargs))


def test_structure_of_the_names_is_what_pairwise_prefix_tests_say():
    rng = np.random.default_rng(12)
    for label in NAME_SETS:
        names = NAME_SETS[label](rng)
        leaves = [i for i, n in enumerate(names) if not any(o != n and o.startswith(n + "_") for o in names)]
        parent = np.full(len(names), -1, dtype=int)
        for kk, nk in enumerate(names):
            best = -1
            for j, nj in enumerate(names):
                if j != kk and nk.startswith(nj + "_") and len(nj) > best:
                    parent[kk], best = j, len(nj)
        assert _evidence._leaf_indexes(names) == leaves
        assert np.array_equal(_evidence._parents(names), parent)


@pytest.mark.parametrize('rule', _evidence.RULES)
def test_nodes_a_row_does_not_fire_are_skipped_only_where_their_factor_is_exactly_one(rule, monkeypatch):
    monkeypatch.setattr(_evidence, '_DENSE_ELEMENTS', 0)
    rng = np.random.default_rng(14)
    names = _random_tree_names(rng, 25)
    M, cons, support = _evidence_inputs(rng, len(names), 20, 3, 0.3)
    assert len(names) > 14
    cons[3, 1], cons[7, 0], cons[11, 2] = np.inf, np.nan, -np.inf
    M[2, 5], M[9, 3], M[4, 4] = np.nan, np.inf, -0.0
    M[:, 12], M[:, 13] = 0.0, -0.0
    with np.errstate(all='ignore'):
        expected = _reference_combine_evidence(M, cons, names, 3, rule=rule, support=support)
        got = _evidence.combine_evidence(M, cons, names, 3, rule=rule, support=support)
    for a, b in zip(expected[:4], got[:4]):
        assert np.array_equal(a, b, equal_nan=True)


# ------------------------------------------------------------------------- DEEP-08, DEEP-09, DEEP-11
def _deep_model(criterion, seed, n=500, classes=3, **params):
    from ex_fuzzy.ferl_deep import DeepFERL
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    score = X[:, 0] + 0.8 * X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=n)
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1]))
    return DeepFERL(criterion=criterion, random_state=seed, **params).fit(X, y), X


@pytest.mark.parametrize('criterion', ['gini', 'cci'])
def test_leaf_mask_is_the_pairwise_scan_and_the_trees_own_leaves(criterion):
    from ex_fuzzy.ferl_deep import DeepFERL
    model, X = _deep_model(criterion, 3)
    names = model.node_activation_matrix(X[:5])[2]
    scan = np.array([not any(o != n and o.startswith(n + "_") for o in names) for n in names], dtype=bool)
    assert len(names) > 40 and np.array_equal(DeepFERL.leaf_mask(names), scan)
    assert int(scan.sum()) == model.n_leaves_
    for label in NAME_SETS:
        some = NAME_SETS[label](np.random.default_rng(15))
        expected = np.array([not any(o != n and o.startswith(n + "_") for o in some) for n in some], dtype=bool)
        assert np.array_equal(DeepFERL.leaf_mask(some), expected)
    assert DeepFERL.leaf_mask([]).dtype == bool and len(DeepFERL.leaf_mask([])) == 0


@pytest.mark.parametrize('rule', _evidence.RULES)
@pytest.mark.parametrize('criterion', ['gini', 'cci'])
def test_leaves_alone_are_collected_as_the_leaf_columns_of_all_the_nodes_and_combine_the_same(criterion, rule):
    model, X = _deep_model(criterion, 4, max_depth=10)
    rows = X[:120]
    M, cons, names, support = model.node_activation_matrix(rows)
    keep = np.flatnonzero([not any(o != n and o.startswith(n + "_") for o in names) for n in names])
    leaf_M, leaf_cons, leaf_names, leaf_support = model._node_activation(rows, None, True)
    assert np.array_equal(leaf_M, M[:, keep]) and leaf_M.flags.f_contiguous == M[:, keep].flags.f_contiguous
    assert np.array_equal(leaf_cons, cons[keep]) and np.array_equal(leaf_support, support[keep])
    assert leaf_names == [names[i] for i in keep]
    expected = _evidence.combine_evidence(M[:, keep], cons[keep], [names[i] for i in keep], 3, rule=rule,
                                          support=support[keep])
    got = model.predict_ds(rows, leaves_only=True, rule=rule)
    for a, b in zip(expected[:4], got):
        assert np.array_equal(a, b)
    assert np.array_equal(model.firing_strength(rows), M[:, keep].sum(1))


def test_a_tree_that_is_one_leaf_has_no_node_columns():
    from ex_fuzzy.ferl_deep import DeepFERL
    model = DeepFERL(max_depth=0, random_state=0).fit(np.random.default_rng(0).normal(size=(30, 3)), np.arange(30) % 2)
    for leaves_only in (False, True):
        M, cons, names, support = model._node_activation(np.zeros((4, 3)), None, leaves_only)
        assert M.shape == (4, 0) and cons.shape == (0, 2) and names == [] and support.shape == (0,)


def test_the_gini_criterion_loads_neither_the_fitness_module_nor_what_it_loads():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    program = (
        "import sys, numpy as np\n"
        "from ex_fuzzy.ferl_deep import DeepFERL\n"
        "X = np.random.default_rng(0).normal(size=(80, 3)); y = (X[:, 0] > 0).astype(int)\n"
        "DeepFERL(random_state=0).fit(X, y).predict_credal(X)\n"
        "assert 'ex_fuzzy._fitness' not in sys.modules and 'ex_fuzzy.rules' not in sys.modules\n"
        "DeepFERL(criterion='cci', random_state=0).fit(X, y)\n"
        "assert 'ex_fuzzy._fitness' in sys.modules\n")
    subprocess.run([sys.executable, '-c', program], cwd=root, env={**__import__('os').environ, 'PYTHONPATH': str(root)},
                   check=True, capture_output=True, text=True)


# ------------------------------------------------------------------------------------------------------- DEEP-05
def _model_with_labels(y_idx, n_classes):
    from ex_fuzzy.ferl_deep import DeepFERL
    model = DeepFERL()
    model._y_idx = np.asarray(y_idx)
    model._y_oh = np.eye(n_classes)[model._y_idx]
    model._zeros = np.zeros(len(y_idx))
    return model


@pytest.mark.parametrize('n_classes', [2, 3, 8, 12])
@pytest.mark.parametrize('n', [37, 8191, 8193, 40001])
def test_class_sums_of_the_carried_rows_are_those_of_the_full_length_weights(n, n_classes):
    rng = np.random.default_rng(n + n_classes)
    model = _model_with_labels(rng.integers(0, n_classes, n), n_classes)
    for density in (1.0, 0.4, 0.02):
        rows = np.flatnonzero(rng.random(n) < density)
        weights = rng.random(len(rows)) ** rng.integers(1, 6)          # widely different magnitudes
        full = np.zeros(n)
        full[rows] = weights
        assert np.array_equal(model._class_sums(rows, weights), (model._y_oh * full[:, None]).sum(0))


@pytest.mark.parametrize('n', [3, 129, 8191, 8193, 100003])
def test_total_of_the_carried_rows_is_the_pairwise_sum_of_the_full_length_weights(n):
    rng = np.random.default_rng(n)
    model = _model_with_labels(np.zeros(n, dtype=int), 2)
    differs = 0
    for density in (1.0, 0.5, 0.05, 0.003):
        rows = np.flatnonzero(rng.random(n) < density)
        weights = rng.random(len(rows)) * 10.0 ** rng.integers(-6, 3, len(rows))
        full = np.zeros(n)
        full[rows] = weights
        got = model._total(rows, weights)
        assert got == full.sum() and not model._zeros.any()           # and the scratch is clear for the next node
        differs += got != weights.sum()
    assert n < 100000 or differs                                      # the carried rows alone add in another order


def _full_length_tree(model, X, y):
    """The tree ``fit`` grows, with the node weights as full-length vectors, as before the rows were carried."""
    from ex_fuzzy import ferl_deep as fd
    model.classes_, y_index = np.unique(y, return_inverse=True)
    y_oh, XT = np.eye(len(model.classes_))[y_index], np.ascontiguousarray(X.T)
    rng = np.random.default_rng(model.random_state)

    def leaf(w, W, cls=None):
        cls = (y_oh * w[:, None]).sum(0) if cls is None else cls
        cnt = cls + 1.0
        return {"leaf": True, "dist": cnt / cnt.sum(), "support": float(W)}

    def build(w, depth, orders, W=None):
        W = w.sum() if W is None else W
        if depth >= model.max_depth or W < 2 * model.min_leaf_w:
            return leaf(w, W)
        cls = (y_oh * w[:, None]).sum(0)
        p = cls / W
        parent = 1.0 - (p ** 2).sum()
        if parent < 1e-9:
            return leaf(w, W, cls)
        region = w > 1e-6
        n_eff = int(region.sum())
        if n_eff < 4:
            return leaf(w, W, cls)
        yr, wr = y_oh[region], w[region]
        Wr = wr.sum()
        pr = 1.0 - (((yr * wr[:, None]).sum(0) / Wr) ** 2).sum()
        orders = orders[region[orders]].reshape(len(orders), n_eff)
        bf, _gain, bthr = fd._search(XT, y_oh, w, orders, pr, Wr, model.criterion)
        if bf < 0:
            return leaf(w, W, cls)
        g = orders[bf]
        xs = XT[bf][g]
        if model.width == "bootstrap":
            thetas = fd._bootstrap_thresholds(xs, y_index[g], np.searchsorted(np.flatnonzero(region), g), wr / Wr, rng,
                                              model.n_boot, y_oh.shape[1], model.criterion)
            if len(thetas) < 2:
                return leaf(w, W, cls)
            center, h = float(np.mean(thetas)), float(np.std(thetas))
        else:
            xr = XT[bf][region]
            mean = (wr * xr).sum() / Wr
            std = float(np.sqrt((wr * (xr - mean) ** 2).sum() / Wr))
            center, h = bthr, float(model.width) * std
        h = max(h, 1e-3 * (float(xs[-1] - xs[0]) + fd.EPS))
        ml = fd._ramp(XT[bf], center, h)
        wl, wR = w * ml, w * (1.0 - ml)
        Wl, WR = wl.sum(), wR.sum()
        if Wl < model.min_leaf_w or WR < model.min_leaf_w:
            return leaf(w, W, cls)
        cnt = cls + 1.0
        return {"leaf": False, "f": bf, "center": center, "h": h, "lo": float(xs[0]), "hi": float(xs[-1]),
                "dist": cnt / cnt.sum(), "support": float(W),
                "L": build(wl, depth + 1, orders, Wl), "R": build(wR, depth + 1, orders, WR)}

    return build(np.ones(len(X)), 0, fd._feature_orders(XT)), rng


def _same_nodes(a, b):
    if a["leaf"] != b["leaf"] or a["support"] != b["support"] or not np.array_equal(a["dist"], b["dist"]):
        return False
    if a["leaf"]:
        return True
    return (all(a[key] == b[key] for key in ("f", "center", "h", "lo", "hi"))
            and _same_nodes(a["L"], b["L"]) and _same_nodes(a["R"], b["R"]))


@pytest.mark.parametrize('criterion', ['gini', 'cci'])
@pytest.mark.parametrize('params', [dict(n_boot=6, max_depth=6, min_leaf_w=2.0), dict(width=0.3, max_depth=9, min_leaf_w=1.0)])
@pytest.mark.parametrize('n, classes', [(9500, 2), (700, 3)])
def test_carrying_the_rows_with_weight_grows_the_tree_of_full_length_weights(n, classes, params, criterion):
    from ex_fuzzy.ferl_deep import DeepFERL
    rng = np.random.default_rng(n)
    X = rng.normal(size=(n, 4))
    X[:, 1] = np.round(X[:, 1])                                        # ties
    score = X[:, 0] + 0.7 * X[:, 2] * X[:, 3] + 0.6 * rng.normal(size=n)
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1]))
    model = DeepFERL(criterion=criterion, random_state=3, **params)
    expected, reference_rng = _full_length_tree(model, X, y)
    kept = {}

    class Keeps(DeepFERL):
        def _build(self, w, depth, *args, **kwargs):
            if depth == 0:
                kept['rng'] = self._rng
            return super()._build(w, depth, *args, **kwargs)

    fitted = Keeps(criterion=criterion, random_state=3, **params).fit(X, y)
    assert _same_nodes(expected, fitted.root_) and fitted.n_leaves_ > 8
    assert kept['rng'].bit_generator.state == reference_rng.bit_generator.state


def test_rows_of_tiny_weight_still_count_in_the_children(monkeypatch):
    # A steep ramp leaves many rows with weights far below 1e-12 but not zero: every sum of a node still holds them.
    from ex_fuzzy import ferl_deep as fd
    from ex_fuzzy.ferl_deep import DeepFERL
    ramp, tiny = fd._ramp, []

    def steep(x, center, h):
        m = ramp(x, center, h) ** 25
        tiny.append(bool(np.any((m > 0) & (m < 1e-12))))
        return m

    monkeypatch.setattr(fd, '_ramp', steep)
    rng = np.random.default_rng(11)
    X = rng.normal(size=(3000, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=3000) > 0).astype(int)
    params = dict(width=0.5, max_depth=6, min_leaf_w=1.0, random_state=0)
    expected, _ = _full_length_tree(DeepFERL(**params), X, y)
    fitted = DeepFERL(**params).fit(X, y)
    assert any(tiny)
    assert _same_nodes(expected, fitted.root_) and fitted.n_leaves_ > 4


def test_a_fit_leaves_no_training_scratch_behind():
    from ex_fuzzy.ferl_deep import DeepFERL
    model = DeepFERL(max_depth=4, random_state=0).fit(np.random.default_rng(0).normal(size=(60, 3)), np.arange(60) % 2)
    assert model._zeros is None and model._weights is None and model._mark is None
