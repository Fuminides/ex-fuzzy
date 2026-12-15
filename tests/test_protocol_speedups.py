"""
Tests of the exact fast routes of ex_fuzzy.rule_protocol. Each pins a route against a slow computation written here
from the definition (so it keeps its meaning when the route is rewritten), and, where a route leans on NumPy's own
behaviour, against NumPy.
"""
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier

from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp
from ex_fuzzy import rules as rl


@pytest.fixture(scope='module')
def wine():
    return load_wine(return_X_y=True)


# ------------------------------------------------------------------------------------------------------------
# PROT-08: labels to class indexes
# ------------------------------------------------------------------------------------------------------------

def _dict_indexes(classes, y):
    """The lookup as it was written: a dict of the classes (the last of a repeated class wins), label by label."""
    lookup = {label: index for index, label in enumerate(np.asarray(classes).tolist())}
    return np.array([lookup.get(label, -1) for label in np.asarray(y).tolist()], dtype=int)


def _array(values, dtype=None):
    out = np.empty(len(values), dtype=object) if dtype is object else np.array(values, dtype=dtype)
    if dtype is object:
        out[:] = values
    return out


BIG = 2 ** 53
LABEL_CASES = {
    'integers': (np.array([0, 1, 2]), np.array([2, 0, 1, 1, 7, -1, 0])),
    'unsorted classes': (np.array([2, 0, 1]), np.array([0, 1, 2, 2, 9, 0])),
    'repeated class': (np.array([1, 1, 2, 0]), np.array([1, 2, 0, 3])),
    'floats': (np.array([0.5, 2.0, -1.0]), np.array([2.0, 0.5, 0.25, -1.0, 3.0])),
    'floats with nan': (np.array([1.0, np.nan, 0.0]), np.array([np.nan, 1.0, 0.0, 2.0])),
    'signed zeros': (np.array([0.0, 1.0]), np.array([-0.0, 1.0])),
    'strings': (np.array(['low', 'mid', 'high']), np.array(['mid', 'zz', 'high', 'low', 'lowest', ''])),
    'strings, unsorted': (np.array(['b', 'a', 'ab']), np.array(['a', 'ab', 'abc', 'b', 'c'])),
    'booleans': (np.array([False, True]), np.array([True, False, True])),
    'booleans against integers': (np.array([0, 1]), np.array([True, False, True])),
    'integers against booleans': (np.array([False, True]), np.array([1, 0, 2])),
    'integers against floats': (np.array([0, 1, 2]), np.array([1.0, 2.5, 0.0, np.nan])),
    'floats against integers': (np.array([0.0, 1.5]), np.array([0, 1, 2])),
    'small integers against float32': (np.array([1, 2], dtype=np.int32), np.array([1.0, 3.0], dtype=np.float32)),
    'int32 against int64': (np.array([3, 1], dtype=np.int32), np.array([1, 3, 4], dtype=np.int64)),
    'int64 above 2**53 against floats': (np.array([BIG + 1, 3]), np.array([float(BIG), 3.0])),
    'int64 against uint64': (np.array([BIG + 1, 3]), np.array([BIG + 1, BIG, 3], dtype=np.uint64)),
    'uint64 against int64': (np.array([2 ** 63 + 5, 3], dtype=np.uint64), np.array([-1, 3, 2 ** 62])),
    'strings against integers': (np.array(['1', '2']), np.array([1, 2])),
    'integers against strings': (np.array([1, 2]), np.array(['1', '2'])),
    'mixed objects': (_array(['a', 1, 2.5], object), _array([1, 'a', 2.5, None, 'b', 2], object)),
    'objects against strings': (_array(['a', 'b'], object), np.array(['b', 'c'])),
    'strings against objects': (np.array(['a', 'b']), _array(['b', 'c', 3], object)),
    'bytes': (np.array([b'a', b'b']), np.array([b'b', b'c'])),
    'no labels': (np.array([0, 1, 2]), np.array([], dtype=int)),
    'no labels, strings': (np.array(['a', 'b']), np.array([], dtype=float)),
    'one class': (np.array([5]), np.array([5, 4, 6])),
    'no classes': (np.array([], dtype=int), np.array([1, 2])),
}


@pytest.mark.parametrize('case', sorted(LABEL_CASES))
def test_labels_become_the_indexes_of_a_dict_lookup(case):
    classes, y = LABEL_CASES[case]
    got = rp._class_index_of(classes, y)
    assert got.dtype == int and got.shape == y.shape
    assert np.array_equal(got, _dict_indexes(classes, y))


def test_labels_are_found_by_binary_search_where_numpy_compares_them_like_python():
    fast = [('integers', 'integers'), ('floats', 'floats'), ('strings', 'strings'), ('booleans', 'booleans'),
            ('small integers against float32', 'small integers against float32'),
            ('int32 against int64', 'int32 against int64')]
    for name, _ in fast:
        classes, y = LABEL_CASES[name]
        assert rp._equal_like_python(classes.dtype, y.dtype), name
    for name in ('int64 against uint64', 'int64 above 2**53 against floats', 'strings against integers',
                 'integers against strings', 'integers against floats', 'mixed objects', 'objects against strings', 'bytes'):
        classes, y = LABEL_CASES[name]
        assert not rp._equal_like_python(classes.dtype, y.dtype), name


def test_the_binary_search_runs_where_it_is_exact_and_the_dict_elsewhere(monkeypatch):
    searched = []
    original = np.searchsorted
    monkeypatch.setattr(np, 'searchsorted', lambda *args, **kwargs: searched.append(1) or original(*args, **kwargs))
    for name in ('integers', 'strings', 'floats with nan', 'booleans against integers'):
        del searched[:]
        classes, y = LABEL_CASES[name]
        rp._class_index_of(classes, y)
        assert searched, name
    for name in ('repeated class', 'mixed objects', 'int64 against uint64', 'no classes'):
        del searched[:]
        classes, y = LABEL_CASES[name]
        rp._class_index_of(classes, y)
        assert not searched, name


def test_the_labels_of_a_model_are_indexed_in_its_class_order(wine):
    X, y = wine
    names = np.array(['low', 'mid', 'high'])
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, names[y])
    model = ri.import_tree(tree)
    labels = names[y].astype('<U12')
    labels[::5] = 'never seen'
    assert np.array_equal(rp._labels_index(model, labels), _dict_indexes(model.classes_, labels))
    assert (rp._labels_index(model, labels)[::5] == -1).all()
    report = rp.rule_report(model, X, labels)
    assert report['predictive']['labels_unknown_to_model'] == ['never seen']
    # A series, as the benchmark passes labels.
    import pandas as pd
    assert np.array_equal(rp._labels_index(model, pd.Series(labels)), rp._labels_index(model, labels))


# ------------------------------------------------------------------------------------------------------------
# PROT-06: support and confidence of the rules without evalRuleBase's loop
# ------------------------------------------------------------------------------------------------------------

def _eval_rule_base_arithmetic(firing, y_index, consequents):
    """What ``eval_rules.evalRuleBase`` does for each rule of a Type-1 firing matrix: the strided column of the rule
    and a comparison of all the labels with its consequent, one rule at a time."""
    support, confidence = np.zeros(firing.shape[1]), np.zeros(firing.shape[1])
    for index in range(firing.shape[1]):
        match = np.array(np.equal(y_index, consequents[index]), dtype=int)
        column = firing[:, index]
        support[index] = np.mean(column.reshape(-1, ) * match.reshape(-1, ))
        denominator = np.sum(column)
        confidence[index] = 0 if denominator == 0 else np.sum(column[np.equal(y_index, consequents[index])]) / denominator
    return support, confidence


@pytest.mark.parametrize('n_samples', [1, 7, 9, 130, 1000, 20000])
@pytest.mark.parametrize('n_rules', [1, 3, 11])
def test_fuzzy_support_and_confidence_are_the_sums_of_evalrulebase(n_samples, n_rules):
    # Pairwise sums of a column and of a contiguous copy of it agree at every length (NumPy itself is the judge).
    rng = np.random.default_rng(n_samples * 31 + n_rules)
    firing = rng.random((n_samples, n_rules)) ** 3
    firing[rng.random((n_samples, n_rules)) < 0.5] = 0.0
    firing[:, -1] = 0.0 if n_rules > 1 else firing[:, -1]  # a rule that never fires
    y_index = rng.integers(-1, 3, size=n_samples)
    consequents = rng.integers(0, 4, size=n_rules)  # class 3 has no samples
    want = _eval_rule_base_arithmetic(firing, y_index, consequents)
    got = rp._fuzzy_support_confidence(firing, y_index, consequents)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


@pytest.mark.parametrize('n_samples', [1, 9, 400])
def test_crisp_support_and_confidence_are_counts_for_and_against_a_class(n_samples):
    rng = np.random.default_rng(n_samples)
    n_rules = 7
    firing = (rng.random((n_samples, n_rules)) < 0.3).astype(float)
    y_index = rng.integers(-1, 3, size=n_samples)
    class_indexes = rng.integers(0, 3, size=n_rules)
    for_class = rng.random(n_rules) < 0.6
    support, confidence = rp._crisp_support_confidence(firing, y_index, class_indexes, for_class, 3)
    for index in range(n_rules):
        match = y_index == class_indexes[index]
        target = match if for_class[index] else ~match
        matched = float(firing[:, index][target].sum())
        total = float(firing[:, index].sum())
        assert support[index] == matched / n_samples
        assert confidence[index] == (matched / total if total > 0 else 0.0)


@pytest.mark.parametrize('kind', ['tree', 'snapped', 'boosting', 'one_vs_rest', 'interval_type2'])
def test_report_rows_are_those_of_evalrulebase_by_the_route_of_their_firing(wine, monkeypatch, kind):
    import ex_fuzzy
    from ex_fuzzy import eval_rules, fuzzy_sets as fs, utils
    from sklearn.ensemble import GradientBoostingClassifier
    X, y = wine
    if kind == 'tree':
        model = ri.import_tree(DecisionTreeClassifier(max_leaf_nodes=12, random_state=0).fit(X, y))
    elif kind == 'snapped':
        model = ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y), X=X, y=y,
                               partitions=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    elif kind == 'boosting':
        model = ri.as_rule_classifier(GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0).fit(X, y))
    elif kind == 'one_vs_rest':
        from sklearn.multiclass import OneVsRestClassifier
        model = ri.as_rule_classifier(OneVsRestClassifier(DecisionTreeClassifier(max_depth=2, random_state=0)).fit(X, y))
    else:
        native = ex_fuzzy.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, fuzzy_type=fs.FUZZY_SETS.t2)
        model = ri.as_rule_classifier(native.fit(X, y, n_gen=3, pop_size=10, random_state=0))
    y_index = rp._labels_index(model, y)
    evaluated = []
    original = eval_rules.evalRuleBase
    monkeypatch.setattr(eval_rules, 'evalRuleBase', lambda *a, **k: evaluated.append(1) or original(*a, **k))
    rows = rp.rule_report(model, X, y)['rules']
    # Only an interval Type-2 model is still evaluated by evalRuleBase.
    assert bool(evaluated) == (kind == 'interval_type2')
    if rp._rule_for_class(model).all() and np.array_equal(rp._rule_class_indexes(model), model.rule_base.get_consequents()):
        evaluator = original(model.rule_base, model.prepare_inputs(X), y_index)
        assert [row['support'] for row in rows] == evaluator.compute_pattern_support().tolist()
        assert [row['confidence'] for row in rows] == evaluator.compute_pattern_confidence().tolist()
    elif kind in ('boosting', 'one_vs_rest'):
        firing = model.firing(X)
        classes, for_class = rp._rule_class_indexes(model), rp._rule_for_class(model)
        match = y_index[:, None] == classes[None, :]
        target = np.where(for_class[None, :], match, ~match).astype(float)
        matched = (firing * target).sum(axis=0)
        assert [row['support'] for row in rows] == (matched / len(X)).tolist()


# ------------------------------------------------------------------------------------------------------------
# PROT-07: the sums of the enrichment test, and the firing columns kept for the Monte Carlo test
# ------------------------------------------------------------------------------------------------------------

def _firing_model(n_rules=5):
    """A rule model with ``n_rules`` rules (the firing is handed in, so only their number matters)."""
    X, y = load_wine(return_X_y=True)
    tree = DecisionTreeClassifier(max_leaf_nodes=n_rules, random_state=0).fit(X, y)
    model = ri.import_tree(tree)
    assert len(model.rule_base.get_rules()) == n_rules
    return model, X, y


def _slow_sums(model, firing, y_index):
    """The sums as their definitions read, over the whole matrix (the entries are multiples of 1/8: exact)."""
    n_rules = firing.shape[1]
    classes = rp._rule_class_indexes(model)
    for_class = rp._rule_for_class(model)
    target = np.where(for_class[None, :], y_index[:, None] == classes[None, :], y_index[:, None] != classes[None, :])
    return dict(total=firing.sum(axis=0), squares=(firing ** 2).sum(axis=0), covered=(firing > 0).sum(axis=0),
                observed=(firing * target).sum(axis=0),
                crisp=np.array([np.all((firing[:, r] == 0) | (firing[:, r] == 1)) for r in range(n_rules)]))


@pytest.mark.parametrize('shape', ['crisp', 'fuzzy first block', 'fuzzy last block', 'one fuzzy column', 'fuzzy'])
@pytest.mark.parametrize('block_rows', [None, 7, 30])
@pytest.mark.parametrize('keep_fired', [True, False])
def test_enrichment_sums_keep_the_columns_whatever_the_blocks_and_where_the_fuzzy_ones_start(
        monkeypatch, shape, block_rows, keep_fired):
    model, X, y = _firing_model()
    n_samples, n_rules = len(X), 5
    rng = np.random.default_rng(0)
    firing = (rng.random((n_samples, n_rules)) < 0.4).astype(float)
    fuzzy = rng.integers(1, 8, size=(n_samples, n_rules)) / 8.0
    if shape == 'fuzzy first block':
        firing[:3, :] = fuzzy[:3, :]
    elif shape == 'fuzzy last block':
        firing[-3:, 2] = fuzzy[-3:, 2]
    elif shape == 'one fuzzy column':
        firing[:, 1] = fuzzy[:, 1] * (rng.random(n_samples) < 0.5)
    elif shape == 'fuzzy':
        firing = fuzzy * (rng.random((n_samples, n_rules)) < 0.6)
    if block_rows:
        monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * n_rules * block_rows)
    y_index = rp._labels_index(model, y)
    want = _slow_sums(model, firing, y_index)
    keep_fuzzy = keep_fired
    sums = rp._enrichment_sums(model, X, y_index, keep_fuzzy=keep_fuzzy, keep_fired=keep_fired, firing=firing)
    for name, value in want.items():
        assert np.array_equal(sums[name], value), name
    if shape == 'crisp':
        assert sums['crisp'].all() and sums['kept'] is None
    elif keep_fuzzy:
        assert np.array_equal(sums['kept'], firing)
    if keep_fired:
        assert np.array_equal(sums['fired'], firing > 0)
    else:
        assert sums['fired'] is None
    # The columns of chosen rules, as the second pass keeps them.
    chosen = np.array([False, True, False, True, True])
    kept = rp._enrichment_sums(model, X, y_index, keep=chosen, firing=firing)['kept']
    # In the memory layout the Monte Carlo test has always been given: the concatenation of the blocks' columns.
    layout = np.concatenate([block[:, chosen] for _, _, block in rp._firing_blocks(model, X, firing)])
    assert np.array_equal(kept, firing[:, chosen]) and kept.strides == layout.strides


def test_a_crisp_block_followed_by_a_fuzzy_one_keeps_the_firing_of_the_first(monkeypatch):
    # The first block is 0/1 in every column, so nothing is kept for it: the matrix is rebuilt from its ``firing > 0``.
    model, X, y = _firing_model()
    firing = np.zeros((len(X), 5))
    firing[:10, :] = (np.arange(10)[:, None] % (np.arange(5)[None, :] + 2) == 0)
    firing[10:, 3] = 0.25
    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * 5 * 10)
    sums = rp._enrichment_sums(model, X, rp._labels_index(model, y), keep_fuzzy=True, firing=firing)
    assert np.array_equal(sums['kept'], firing) and sums['crisp'].tolist() == [True, True, True, False, True]


def test_evidence_with_blocks_and_a_firing_handed_in_is_the_same_in_every_pass_layout(wine, monkeypatch):
    from ex_fuzzy import fuzzy_sets as fs, utils
    X, y = wine
    snapped = ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y), X=X, y=y,
                             partitions=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    exact = ri.import_tree(DecisionTreeClassifier(max_leaf_nodes=9, random_state=0).fit(X, y))
    for model in (snapped, exact):
        n_rules = len(model.rule_base.get_rules())
        for rows in (None, 31):
            if rows:
                monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * n_rules * rows)
            firing = model.firing(X)
            first = rp.rule_evidence(model, X, y, n_permutations=29, random_state=0)
            for entries in (None, len(X) * n_rules, len(X) * n_rules // 3, len(X)):
                args = {} if entries is None else dict(max_kept_entries=entries)
                alone = rp.rule_evidence(model, X, y, n_permutations=29, random_state=0, **args)
                given = rp.rule_evidence(model, X, y, n_permutations=29, random_state=0, firing=firing, **args)
                assert alone == given
                if entries is None:
                    assert alone == first
        monkeypatch.undo()


# ------------------------------------------------------------------------------------------------------------
# PROT-10: the refits of the null calibration share their firing and the prepared inputs
# ------------------------------------------------------------------------------------------------------------

def _refits(X, y, kinds, seed=0):
    from ex_fuzzy import fuzzy_sets as fs, utils
    from sklearn.ensemble import GradientBoostingClassifier
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    labels = [rp.permuted_labels(y, seed + b) for b in range(len(kinds))]
    models = []
    for kind, shuffled in zip(kinds, labels):
        if kind == 'tree':
            models.append(DecisionTreeClassifier(max_leaf_nodes=8, random_state=0).fit(X, shuffled))
        elif kind == 'snapped':
            models.append(ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, shuffled), X=X,
                                         y=shuffled, partitions=partitions))
        else:
            models.append(GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=0).fit(X, shuffled))
    return models, labels


def _null_calibration_by_definition(model, X, y, null_models, null_labels, alpha, n_permutations, random_state):
    """The calibration as it was written: each refit's evidence and its prediction, each firing the rules on its own."""
    from sklearn.metrics import balanced_accuracy_score
    model = ri.as_rule_classifier(model)
    rng = np.random.default_rng(random_state)
    naive = rp.rule_evidence(model, X, y, alpha=alpha, n_permutations=n_permutations, random_state=rng)
    null_max, null_found, null_accuracy = [], [], []
    for null_model, labels in zip(null_models, null_labels):
        null_model = ri.as_rule_classifier(null_model)
        evidence = rp.rule_evidence(null_model, X, labels, alpha=alpha, n_permutations=n_permutations, random_state=rng)
        null_max.append(evidence['max_z'])
        null_found.append(evidence['n_significant'])
        null_accuracy.append(float(balanced_accuracy_score(labels, null_model.predict(X))))
    return naive, null_max, null_found, null_accuracy, rng.bit_generator.state


@pytest.mark.parametrize('blocks', [False, True])
@pytest.mark.parametrize('kinds', [('tree', 'tree', 'tree'), ('snapped', 'snapped'), ('tree', 'snapped', 'boosting', 'tree')])
def test_null_calibration_gives_what_each_refit_gives_alone(wine, monkeypatch, kinds, blocks):
    X, y = wine
    model = ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y))
    null_models, null_labels = _refits(X, y, kinds)
    if blocks:  # blocks of 25 samples: the refits fire block by block, as before
        monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 8 * 4 * 25)
    naive, null_max, null_found, null_accuracy, state = _null_calibration_by_definition(
        model, X, y, null_models, null_labels, 0.05, 29, np.random.default_rng(3))
    stream = np.random.default_rng(3)
    got = rp.null_calibration(model, X, y, null_models, null_labels, n_permutations=29, random_state=stream)
    assert stream.bit_generator.state == state
    assert got['null_max_z'] == null_max and got['null_n_naive_significant'] == null_found
    assert got['null_balanced_accuracy'] == null_accuracy
    assert {key: value for key, value in got['naive'].items() if key != 'rules'} == \
        {key: value for key, value in naive.items() if key != 'rules'}
    assert [{k: v for k, v in row.items() if k != 'calibrated_p_value'} for row in got['naive']['rules']] == naive['rules']


def test_the_refits_fire_once_and_read_their_inputs_once_for_each_dtype(wine, monkeypatch):
    X, y = wine
    model = ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y))
    null_models, null_labels = _refits(X, y, ('tree', 'tree', 'snapped', 'snapped', 'boosting'))
    null_models = [ri.as_rule_classifier(m) for m in null_models]
    for member in null_models + [model]:
        monkeypatch.setattr(member, '_leaf_router', None)  # rules evaluated as rules
    firings, prepared = [], []
    fire, inputs = rl.MasterRuleBase.compute_firing_strengths, ri.RuleBasedClassifier._inputs
    monkeypatch.setattr(rl.MasterRuleBase, 'compute_firing_strengths',
                        lambda self, *a, **k: firings.append(1) or fire(self, *a, **k))
    monkeypatch.setattr(ri.RuleBasedClassifier, '_inputs', lambda self, X: prepared.append(1) or inputs(self, X))
    rp.null_calibration(model, X, y, null_models, null_labels, n_permutations=19, random_state=0)
    # The model: its evidence, then its prediction. Each refit: one firing. Inputs: the model's evidence block, one
    # array for the float32 refits (trees and boosting) and one for the others, and the model's prediction.
    assert len(firings) == 2 + len(null_models)
    assert len(prepared) == 1 + 2 + 1


def test_null_calibration_rejects_what_the_evidence_rejects_before_it_fires_a_refit(wine):
    X, y = wine
    model = ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y))
    null_models, null_labels = _refits(X, y, ('tree', 'tree'))
    with pytest.raises(ValueError, match='X has 178 samples and y 177'):
        rp.null_calibration(model, X, y, null_models, [null_labels[0], null_labels[1][:-1]])
    with pytest.raises(ValueError, match='alpha'):
        rp.null_calibration(model, X, y, null_models, null_labels, alpha=2.0)


# ------------------------------------------------------------------------------------------------------------
# PROT-11: the stability comparison
# ------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope='module')
def task():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 6))
    score = X[:, 0] + 0.7 * X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=300)
    return X, np.digitize(score, [-0.4, 0.5])

def _stability_models(kind, X, y, count=3):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    models = []
    for b in range(count):
        rows = np.sort(np.random.default_rng(b).choice(len(X), len(X)))
        if kind == 'tree':
            fitted = DecisionTreeClassifier(max_leaf_nodes=12, random_state=b).fit(X[rows], y[rows])
        elif kind == 'forest':
            fitted = RandomForestClassifier(n_estimators=5, max_leaf_nodes=6, random_state=b).fit(X[rows], y[rows])
        elif kind == 'stumps':  # trees with the same single test: their rules are shared between trees
            fitted = RandomForestClassifier(n_estimators=6, max_depth=1, max_features=1, random_state=b).fit(
                X[rows][:, :2], y[rows])
        else:
            fitted = GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=b).fit(X[rows], y[rows])
        models.append(ri.as_rule_classifier(fitted))
    return models


def _shared_by_definition(model_a, model_b, X):
    firing_a, firing_b = model_a.firing(X), model_b.firing(X)
    return np.array([[float(np.sum((firing_a[:, i] > 0) & (firing_b[:, j] > 0))) for j in range(firing_b.shape[1])]
                     for i in range(firing_a.shape[1])])


@pytest.mark.parametrize('kind', ['tree', 'forest'])
def test_samples_shared_by_two_fits_are_counted_by_pairs_of_trees(task, kind):
    X, y = task
    first, second, _ = _stability_models(kind, X, y)
    regions_a, regions_b = rp._regions(first, X), rp._regions(second, X)
    assert regions_a.trees is not None and regions_b.trees is not None
    assert len(regions_a.trees) == len(first._leaf_router.parts)
    shared = regions_a.shared_with(regions_b)
    assert np.array_equal(shared, _shared_by_definition(first, second, X))
    assert np.array_equal(regions_a.totals, first.firing(X).sum(axis=0))
    assert np.array_equal(regions_a.firing, first.firing(X).astype(np.float32))  # the matrix, if one is asked for


def test_rules_that_two_trees_share_are_not_counted_by_pairs_of_trees(wine):
    X, y = wine
    first, second, _ = _stability_models('stumps', X, y)
    shared_rules = np.concatenate([np.unique(rules[rules >= 0]) for _, _, rules in first._leaf_router.parts])
    assert len(np.unique(shared_rules)) < len(shared_rules)  # the setup: rules that belong to two trees
    assert rp._regions(first, X[:, :2]).trees is None
    assert np.array_equal(rp._regions(first, X[:, :2]).firing, first.firing(X[:, :2]).astype(np.float32))


@pytest.mark.parametrize('kind', ['tree', 'forest', 'stumps', 'boosting'])
def test_stability_is_the_same_by_pairs_of_trees_by_matrix_products_and_with_the_rules_evaluated(
        wine, task, monkeypatch, kind):
    X, y = wine if kind == 'stumps' else task
    if kind == 'stumps':
        X = X[:, :2]
    models = _stability_models(kind, X, y)
    reports = {}
    for route, cost in (('counted', 0), ('product', 10 ** 9)):
        monkeypatch.setattr(rp, '_TREE_PAIR_COST', cost)
        monkeypatch.setattr(rp, '_TREE_PAIR_FIXED', 0)
        reports[route] = rp.model_set_stability(models, X)
    for model in models:
        monkeypatch.setattr(model, '_leaf_router', None)  # rules evaluated as rules
    reports['evaluated'] = rp.model_set_stability(models, X)
    assert reports['counted'] == reports['product'] == reports['evaluated']
    assert reports['counted']['spatial']['mean'] < 1  # the fits differ
    # The predictions are the models' own.
    expected = [float(np.mean(models[i].predict(X) == models[j].predict(X))) for i, j in reports['counted']['pairs']]
    assert reports['counted']['prediction']['pairs'] == expected


@pytest.mark.parametrize('kind', ['tree', 'forest'])  # imports routed through their trees
def test_the_predictions_of_a_routed_fit_are_its_own_against_a_fit_whose_rules_are_evaluated(task, kind):
    # Between routed fits only, predictions relabelled the same way would agree as much: a fit whose rules are
    # evaluated (the same model loaded back) must agree with the routed one on every sample.
    X, y = task
    model = _stability_models(kind, X, y, count=1)[0]
    regions, predicted = rp._fit_regions(model, X, True)
    assert regions.trees is not None  # the routed path
    np.testing.assert_array_equal(predicted, model.predict(X))
    evaluated = ri.load_rule_classifier(ri.save_rule_classifier(model))
    assert evaluated._leaf_router is None
    assert rp.model_set_stability([model, evaluated], X)['prediction']['pairs'] == [1.0]


def test_the_pairs_of_trees_are_counted_where_that_is_cheaper_and_only_for_imports_of_trees(task, monkeypatch):
    X, y = task
    first, second, third = _stability_models('tree', X, y)
    counted = []
    original = rp._Regions.shared_with
    monkeypatch.setattr(rp._Regions, 'shared_with', lambda self, other: counted.append(1) or original(self, other))
    monkeypatch.setattr(rp, '_TREE_PAIR_COST', 0)
    monkeypatch.setattr(rp, '_TREE_PAIR_FIXED', 0)
    rp.model_set_stability([first, second, third], X)
    assert len(counted) == 3  # three pairs of fits
    del counted[:]
    monkeypatch.setattr(rp, '_TREE_PAIR_COST', 10 ** 9)
    rp.model_set_stability([first, second, third], X)
    assert not counted
    monkeypatch.setattr(rp, '_TREE_PAIR_COST', 0)
    monkeypatch.setattr(rp, '_TREE_PAIR_FIXED', 0)
    fuzzy = ri.as_rule_classifier(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y))
    monkeypatch.setattr(fuzzy, '_leaf_router', None)
    rp.model_set_stability([first, fuzzy], X)
    assert not counted  # a model whose rules are evaluated has no trees to count by


def test_each_fit_fires_once_and_slices_the_columns_of_a_class_once(wine, monkeypatch):
    X, y = wine
    models = _stability_models('boosting', X, y, count=4)
    for model in models:
        monkeypatch.setattr(model, '_leaf_router', None)  # rules evaluated as rules
    calls = []
    original = rl.MasterRuleBase.compute_firing_strengths
    monkeypatch.setattr(rl.MasterRuleBase, 'compute_firing_strengths',
                        lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    regions = [rp._fit_regions(model, X, True)[0] for model in models]
    assert len(calls) == len(models)  # the predictions and the regions of a fit share its firing
    for i in range(4):
        for j in range(i + 1, 4):
            rp._match(regions[i], regions[j])
    for region in regions:
        for label in set(region.labels):
            assert region.columns(label)[0] is region.columns(label)[0]
        assert len(region._columns) <= len(set(region.labels))


def _match_as_it_was_written(firing_a, labels_a, firing_b, labels_b):
    """The similarity of every pair of rules of one class, forming its columns per pair as the comparison did."""
    out = {}
    for label in set(labels_a) & set(labels_b):
        of_a = np.flatnonzero([other == label for other in labels_a])
        of_b = np.flatnonzero([other == label for other in labels_b])
        A, B = firing_a[:, of_a], firing_b[:, of_b]
        totals_a, totals_b = A.sum(axis=0, dtype=float), B.sum(axis=0, dtype=float)
        intersection = np.empty((len(of_a), len(of_b)))
        for i in range(len(of_a)):
            for j in range(len(of_b)):
                intersection[i, j] = np.minimum(A[:, i], B[:, j]).sum()
        union = totals_a[:, None] + totals_b[None, :] - intersection
        out[label] = np.clip(np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0), 0, 1)
    return out


def test_the_fuzzy_similarity_of_the_columns_of_a_class_is_that_of_their_definition(wine, monkeypatch):
    # Fuzzy columns are summed pairwise or in sequence by the layout they are copied in: the comparison keeps the copy it
    # always made (one fancy-indexed copy of the class's columns), so the similarities are those of each pair.
    from ex_fuzzy import fuzzy_sets as fs, utils
    X, y = wine
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    models = [ri.import_tree(DecisionTreeClassifier(max_depth=3, random_state=s).fit(X[s::2], y[s::2]), X=X, y=y,
                             partitions=partitions) for s in (0, 1)]
    regions = [rp._regions(model, X) for model in models]
    assert regions[0].firing.dtype == np.float64
    similarity = {}
    original = rp._jaccard
    monkeypatch.setattr(rp, '_jaccard', lambda i, ta, tb: similarity.setdefault(len(similarity), original(i, ta, tb)))
    rp._match(*regions)
    want = _match_as_it_was_written(regions[0].firing, regions[0].labels, regions[1].firing, regions[1].labels)
    assert len(similarity) == len(want)
    for got in similarity.values():
        assert any(got.shape == value.shape and np.allclose(got, value, rtol=0, atol=1e-12) for value in want.values())
    monkeypatch.setattr(rp, '_CHUNK_ELEMENTS', 1)
    assert rp._match(*[rp._regions(model, X) for model in models]) == rp._match(*regions)
