"""
Tests of the exact fast routes of ex_fuzzy.rule_import. Each pins a route against a slow computation written
here from the definition (so it keeps its meaning when the route is rewritten), and, where a route leans on the
behaviour of NumPy or the standard library, against that.
"""
import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs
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


# ------------------------------------------------------------------------------------------------------------
# IMP-09: the memberships of a snapped import's variables, once per feature
# ------------------------------------------------------------------------------------------------------------

def _slow_snap(variable, x, low, high):
    """The code of the closest condition as it was written: the variable's memberships recomputed for the interval."""
    inside = ((x > low) & (x <= high)).astype(float)
    memberships = np.asarray(variable.compute_memberships(x), dtype=float)
    overlap = np.minimum(memberships, inside).sum(axis=1)
    union = np.maximum(memberships, inside).sum(axis=1)
    similarity = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    best = int(np.argmax(similarity))
    return best if similarity[best] > 0 else None


def _snap_data():
    from sklearn.datasets import load_wine
    from ex_fuzzy import fuzzy_sets as fs
    from ex_fuzzy import utils
    X, y = load_wine(return_X_y=True)
    return X[:, :5], y, fs.enable_ordinal_conditions(utils.construct_partitions(X[:, :5], n_partitions=5))


def test_snapper_codes_equal_the_definition():
    X, _, partitions = _snap_data()
    rng = np.random.default_rng(0)
    snapper = ri._Snapper(partitions, X)
    codes = set()
    for feature in range(X.shape[1]):
        column = X[:, feature]
        low, high = column.min(), column.max()
        intervals = [(-np.inf, low - 1.0), (high + 1.0, np.inf), (-np.inf, np.inf), (low, high), (-np.inf, high),
                     (low, np.inf), (low - 1e300, 5e-324), (-0.0, 0.0 + 1e-300)]
        for _ in range(60):
            a, b = np.sort(rng.uniform(low - 0.1 * (high - low), high + 0.1 * (high - low), size=2))
            intervals.append((float(a), float(b)))
        for interval in intervals * 2:  # the second pass answers from the cache
            got = snapper.code(feature, interval)
            assert got == _slow_snap(partitions[feature], column, *interval)
            codes.add(got)
    assert None in codes and len(codes) > 4  # intervals no condition resembles, and several different conditions


def test_snapper_computes_the_memberships_of_a_feature_once():
    X, _, partitions = _snap_data()
    calls = []
    for feature, variable in enumerate(partitions):
        original = variable.compute_memberships
        variable.compute_memberships = lambda x, original=original, feature=feature: (calls.append(feature),
                                                                                     original(x))[1]
    snapper = ri._Snapper(partitions, X)
    for low in np.linspace(-1.0, 1.0, 9):
        for feature in (0, 3, 3, 0):
            snapper.code(feature, (float(low), float(low) + 0.5))
    assert sorted(calls) == [0, 3]  # one call per feature used, whatever the number of intervals


def test_snapper_rejects_variables_that_are_not_type_one():
    X, _, partitions = _snap_data()

    class Interval:  # memberships with another number of axes
        def compute_memberships(self, x):
            return np.zeros((2, 3, len(x)))
    with pytest.raises(ValueError, match='Type-1'):
        ri._Snapper([Interval()] * X.shape[1], X).code(0, (0.0, 1.0))


def test_a_snapped_tree_import_has_the_rules_of_the_definition():
    from sklearn.tree import DecisionTreeClassifier
    X, y, partitions = _snap_data()
    tree = DecisionTreeClassifier(max_leaf_nodes=14, random_state=0).fit(X, y)
    conditions, _, _ = ri._tree_leaves(tree.tree_)
    expected = set()
    for rule_conditions in conditions:
        codes = [-1] * X.shape[1]
        for feature, interval in rule_conditions.items():
            codes[feature] = _slow_snap(partitions[feature], X[:, feature], *interval)
        if rule_conditions and all(code is not None for code in codes):
            expected.add(tuple(codes))
    model = ri.import_tree(tree, X=X, partitions=partitions)
    got = {tuple(rule.antecedents) for rule in model.rule_base.get_rules()}
    assert got == expected and len(expected) > 3


# ------------------------------------------------------------------------------------------------------------
# IMP-07 (a): the terms of a fuzzy import are keyed by a tuple, merged exactly when their saved text is equal
# ------------------------------------------------------------------------------------------------------------

def _text_key(fuzzy_set):
    """The key as it was: the saved text of the set without its name."""
    from ex_fuzzy import persistence
    return persistence._exact_set_line(fuzzy_set).split(';', 1)[1]


def _pool():
    from ex_fuzzy import fuzzy_sets as fs
    nan, inf = float('nan'), float('inf')
    ramps = [fs.rampFS(name, center, h, direction)
             for name in ('r', 'a;b', 'c;b', ';', 'x;')
             for center, h in ((0.0, 1.0), (-0.0, 1.0), (1.0, 0.5), (1.0, 0.5000000000000001), (1e-310, 2.0))
             for direction in ('below', 'above')]
    support = [fs.supportFS('s', low, high, margin) for low in (0.0, -0.0, 1.0) for high in (2.0, 2.5)
               for margin in (0.5, 0.25)]
    interval = [fs.intervalFS('i', low, high) for low in (-0.0, 0.0, -inf, 0.5) for high in (1.0, inf, 2.0)]
    category = [fs.categoricalFS('c', value) for value in (0, 0.0, -0.0, 3, 3.0, np.float32(3.0), True, nan, -nan)]
    plain = [fs.FS('t', [0.0, 1.0, 2.0, 3.0], domain) for domain in ([0.0, 5.0], [0.0, 6.0], None, [])]
    plain += [fs.gaussianFS('g', params, [-3.0, 3.0]) for params in ([0.0, 1.0], [-0.0, 1.0], [nan, 1.0], [0.1, 1.0])]
    plain += [fs.triangularFS('tr', [0.0, 0.5, 1.0], [-2.0, 2.0]), fs.triangularFS('tr', [-0.0, 0.5, 1.0], [-2.0, 2.0])]
    products = [fs.productFS(name, factors) for name in ('p', 'q;r')
                for factors in ([ramps[0]], [ramps[0], ramps[2]], [ramps[2], ramps[0]], [ramps[1], ramps[2]],
                                [ramps[0], support[0]], [support[0], interval[0]], [fs.productFS('n', [ramps[0], ramps[2]])],
                                [ramps[0], ramps[2], support[1]], [category[1]], [category[2]], [plain[0], ramps[0]])]
    return ramps + support + interval + category + plain + products


def test_term_keys_are_equal_exactly_when_the_saved_texts_are():
    pool = _pool()
    texts, keys = [_text_key(item) for item in pool], [ri._term_key(item) for item in pool]
    equal_texts = 0
    for i in range(len(pool)):
        for j in range(len(pool)):
            same_text, same_key = texts[i] == texts[j], keys[i] == keys[j]
            assert same_text == same_key, (i, j, texts[i], texts[j], keys[i], keys[j])
            if same_key:
                assert hash(keys[i]) == hash(keys[j])
            equal_texts += same_text and i != j
    assert equal_texts > 20 and len(set(texts)) > 60  # many distinct terms and many equal ones


def test_term_keys_tell_a_negative_zero_from_a_zero_and_join_every_nan():
    from ex_fuzzy import fuzzy_sets as fs
    nan = float('nan')
    assert ri._term_key(fs.intervalFS('a', 0.0, 1.0)) != ri._term_key(fs.intervalFS('a', -0.0, 1.0))
    assert ri._term_key(fs.intervalFS('a', 0.0, 1.0)) == ri._term_key(fs.intervalFS('b', 0.0, 1.0))
    assert ri._term_key(fs.categoricalFS('a', nan)) == ri._term_key(fs.categoricalFS('b', -nan))
    assert ri._term_key(fs.categoricalFS('a', 1)) == ri._term_key(fs.categoricalFS('a', 1.0))


def test_term_keys_raise_what_the_saved_text_raises():
    from ex_fuzzy import fuzzy_sets as fs

    class Odd(fs.FS):
        pass

    for odd in (fs.categoricalFS('c', 'red'), Odd('o', [0.0, 1.0, 2.0, 3.0], [0.0, 4.0]),
                fs.productFS('p', [fs.rampFS('r', 0.0, 1.0), fs.categoricalFS('c', 'red')]),
                fs.productFS('p', [Odd('o', [0.0, 1.0, 2.0, 3.0])])):
        with pytest.raises(ValueError) as wanted:
            _text_key(odd)
        with pytest.raises(ValueError) as got:
            ri._term_key(odd)
        assert str(got.value) == str(wanted.value)


def _fuzzy_rules(*sets):
    return [({0: fuzzy_set}, np.array([1.0, 0.0] if index % 2 == 0 else [0.2, 0.8])) for index, fuzzy_set in enumerate(sets)]


def test_rules_that_differ_only_in_the_sign_of_a_zero_keep_their_own_terms():
    from ex_fuzzy import fuzzy_sets as fs
    rules = _fuzzy_rules(fs.rampFS('a', 0.0, 1.0), fs.rampFS('b', -0.0, 1.0), fs.rampFS('c', 0.0, 1.0),
                         fs.rampFS('d', -0.0, 1.0), fs.rampFS('e', 0.5, 1.0))
    model = ri.additive_fuzzy_rule_classifier(rules, 2)
    assert len(model.rule_base.antecedents[0]) == 3  # 0.0, -0.0 and 0.5; 'c' and 'd' joined 'a' and 'b'
    assert model.complexity()['n_rules'] == 3


def test_a_fuzzy_import_equals_the_one_keyed_by_the_saved_text(monkeypatch):
    from ex_fuzzy import fuzzy_sets as fs
    from ex_fuzzy.ferl_deep import DeepFERL
    rng = np.random.default_rng(0)
    X = rng.normal(size=(250, 4))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int) + (X[:, 3] > 0.5)
    model = DeepFERL(random_state=0, max_depth=5, min_leaf_w=2.0, n_boot=4, criterion='gini').fit(X, y)
    # (the import renames the sets it is given when two terms of a variable share a name: a fresh pool for each build)
    for build in (lambda: ri.import_deep_ferl(model),
                  lambda: ri.additive_fuzzy_rule_classifier(_fuzzy_rules(*_pool()[:40]), 3)):
        got = ri.save_rule_classifier(build())
        monkeypatch.setattr(ri, '_term_key', _text_key)
        want = ri.save_rule_classifier(build())
        monkeypatch.undo()
        assert got == want
    assert len(ri.import_deep_ferl(model).rule_base.get_rules()) > 8


# ------------------------------------------------------------------------------------------------------------
# IMP-05: 'auto' stores the rules of a wide import sparse
# ------------------------------------------------------------------------------------------------------------

def _wide_rules(d, n_rules=30, seed=0):
    rng = np.random.default_rng(seed)
    rules = []
    for index in range(n_rules):
        features = rng.choice(d, size=3, replace=False)
        low = rng.normal(size=3)
        rules.append(({int(f): (float(a), float(a + 1.5)) for f, a in zip(features, low)}, index % 3))
    return rules


def _definition_of_the_firing(rules, X):
    """A rule fires 1 where every one of its conditions ``low < x <= high`` holds, 0 elsewhere."""
    firing = np.zeros((len(X), len(rules)))
    for column, (conditions, _) in enumerate(rules):
        firing[:, column] = [all(low < row[feature] <= high for feature, (low, high) in conditions.items())
                             for row in X]
    return firing


def test_the_auto_rule_format_of_an_import_depends_on_the_number_of_features():
    assert ri.AUTO_SPARSE_FEATURES == 500
    for n_features, want in ((20, 'dense'), (170, 'dense'), (499, 'dense'), (500, 'sparse'), (1700, 'sparse')):
        assert ri.resolve_import_rule_format('auto', 30, n_features) == want
        assert ri.resolve_import_rule_format('dense', 30, n_features) == 'dense'
        assert ri.resolve_import_rule_format('sparse', 30, n_features) == 'sparse'
    with pytest.raises(ValueError, match='Unknown rule_format'):
        ri.resolve_import_rule_format('compact', 30, 20)


def test_the_memory_rule_of_auto_still_applies_to_a_narrow_import(monkeypatch):
    from ex_fuzzy import rules as rl
    assert ri.resolve_import_rule_format('auto', 30, 20) == 'dense'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', 1000)
    assert ri.resolve_import_rule_format('auto', 30, 20) == 'sparse'
    assert ri.resolve_import_rule_format('dense', 30, 20) == 'dense'


@pytest.mark.parametrize('d, want', [(499, 'dense'), (500, 'sparse'), (700, 'sparse')])
def test_a_wide_import_is_sparse_and_fires_as_the_definition_says(d, want):
    rules = _wide_rules(d)
    X = np.random.default_rng(1).normal(size=(80, d))
    X[::2] = np.where(np.random.default_rng(2).random(X[::2].shape) < 0.7, 1.0, X[::2])  # some rules fire often
    firing = _definition_of_the_firing(rules, X)
    assert firing.any() and not firing.all()
    for fmt, expected in (('auto', want), ('dense', 'dense'), ('sparse', 'sparse')):
        master, order = ri.rule_base_from_intervals(rules, d, 3, rule_format=fmt)  # the rules are grouped by class
        model = ri.RuleBasedClassifier(master)
        assert master.rule_format == expected
        assert np.array_equal(model.firing(X), firing[:, order])
        assert model.complexity()['n_conditions'] == 3 * len(rules)


def test_additive_imports_of_wide_models_are_sparse_too():
    d = 600
    weighted = [(conditions, np.eye(3)[consequent]) for conditions, consequent in _wide_rules(d)]
    model = ri.additive_rule_classifier(weighted, np.zeros(3), d)
    assert model.rule_base.rule_format == 'sparse'
    assert ri.additive_rule_classifier(weighted, np.zeros(3), d, rule_format='dense').rule_base.rule_format == 'dense'
    narrow = [(conditions, np.eye(3)[consequent]) for conditions, consequent in _wide_rules(499)]
    assert ri.additive_rule_classifier(narrow, np.zeros(3), 499).rule_base.rule_format == 'dense'


def test_a_wide_import_is_saved_with_its_format_and_loads_back_as_it_was_written():
    import json
    for d, saved_format in ((499, 'dense'), (500, 'sparse')):
        rules = _wide_rules(d)
        master, _ = ri.rule_base_from_intervals(rules, d, 3)
        model = ri.RuleBasedClassifier(master)
        text = ri.save_rule_classifier(model)
        assert json.loads(text)['version'] == 2 and json.loads(text)['rule_format'] == saved_format
        loaded = ri.load_rule_classifier(text)
        assert loaded.rule_base.rule_format == saved_format
        X = np.random.default_rng(3).normal(size=(40, d))
        assert np.array_equal(loaded.firing(X), model.firing(X))
        assert ri.load_rule_classifier(text, rule_format='dense').rule_base.rule_format == 'dense'
        assert ri.save_rule_classifier(loaded) == text


def test_a_wide_file_of_version_1_loads_dense():
    """A version 1 document has no rule_format: its rules were dense, and they load dense whatever the width."""
    import json
    d = 600
    master, _ = ri.rule_base_from_intervals(_wide_rules(d), d, 3, rule_format='dense')
    model = ri.RuleBasedClassifier(master)
    document = json.loads(ri.save_rule_classifier(model))
    document.pop('rule_format', None)
    for base in document['rule_bases']:
        for rule in base:
            if 'conditions' in rule:
                codes = [-1] * d
                for feature, code in rule.pop('conditions'):
                    codes[feature] = code
                rule['antecedents'] = codes
    document['version'] = 1
    text = json.dumps(document)
    loaded = ri.load_rule_classifier(text)
    assert loaded.rule_base.rule_format == 'dense'
    X = np.random.default_rng(4).normal(size=(40, d))
    assert np.array_equal(loaded.firing(X), model.firing(X))
    assert ri.load_rule_classifier(text, rule_format='auto').rule_base.rule_format == 'sparse'


# ------------------------------------------------------------------------------------------------------------
# IMP-06: every model is saved as version 2 with its rule format, and a one-vs-rest model is not text inside text
# ------------------------------------------------------------------------------------------------------------

def _models():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 5))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 1] * X[:, 2], [-0.5, 0.5])
    labels = np.array(['low', 'mid', 'high'])[y]
    return X, y, labels, dict(
        tree=DecisionTreeClassifier(max_leaf_nodes=9, random_state=0).fit(X, labels),
        gbm=GradientBoostingClassifier(n_estimators=5, max_leaf_nodes=4, random_state=0).fit(X, y),
        ovr=OneVsRestClassifier(DecisionTreeClassifier(max_leaf_nodes=6, random_state=0)).fit(X, labels))


def _dense_codes_of(rule):
    """The conditions of a rule read from the code of every feature (not from ``used_antecedents``)."""
    return [[feature, int(code)] for feature, code in enumerate(rule.antecedents) if code >= 0]


def _answers(model, X):
    return (model.firing(X), model.predict(X), model.predict_proba(X), model.rule_base.rule_format)


def _equal_answers(a, b):
    return all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(a, b))


@pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
def test_a_saved_model_holds_the_conditions_of_its_rules_and_its_format(rule_format):
    import json
    X, _, _, sources = _models()
    for name in ('tree', 'gbm'):
        model = ri.as_rule_classifier(sources[name], rule_format=rule_format)
        assert model.rule_base.rule_format == rule_format
        document = json.loads(ri.save_rule_classifier(model))
        assert document['version'] == 2 and document['rule_format'] == rule_format
        saved = [rule for base in document['rule_bases'] for rule in base]
        rules = [rule for base in model.rule_base.get_rulebases() for rule in base.get_rules()]
        assert len(saved) == len(rules) > 3
        for written, rule in zip(saved, rules):
            assert 'antecedents' not in written
            assert written['conditions'] == _dense_codes_of(rule)
        loaded = ri.load_rule_classifier(ri.save_rule_classifier(model))
        assert _equal_answers(_answers(loaded, X), _answers(model, X))
        assert loaded.rule_base.rule_format == rule_format
        assert loaded.rule_base.get_rules() == model.rule_base.get_rules()
        assert loaded.complexity() == model.complexity()


@pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
def test_files_written_before_load_to_the_same_model_in_every_format(rule_format):
    """A version 1 file (a code per feature, no format) and a version 2 one without ``rule_format``, written out here as
    the library did, load as dense (the default), and as asked."""
    import json
    X, _, _, sources = _models()
    model = ri.as_rule_classifier(sources['gbm'], rule_format=rule_format)
    document = json.loads(ri.save_rule_classifier(model))
    n_features = X.shape[1]

    def as_version_1(saved):
        rule_bases = []
        for base in saved['rule_bases']:
            rule_bases.append([{**{key: value for key, value in rule.items() if key != 'conditions'},
                                'antecedents': [dict(map(tuple, rule['conditions'])).get(feature, -1)
                                                for feature in range(n_features)]} for rule in base])
        old = {key: value for key, value in saved.items() if key not in ('rule_format', 'rule_bases')}
        old['version'], old['rule_bases'] = 1, rule_bases
        return old
    version_1 = as_version_1(document)
    version_2_sparse = {key: value for key, value in document.items() if key != 'rule_format'}
    version_2_sparse['rule_format'] = 'sparse'
    for saved, default_format in ((version_1, 'dense'), (version_2_sparse, 'sparse')):
        text = json.dumps(saved)
        assert ri.load_rule_classifier(text).rule_base.rule_format == default_format
        for asked in ('dense', 'sparse'):
            loaded = ri.load_rule_classifier(text, rule_format=asked)
            assert loaded.rule_base.rule_format == asked
            assert _equal_answers(_answers(loaded, X)[:3] + (asked,), _answers(model, X)[:3] + (asked,))
    assert ri.load_rule_classifier(json.dumps(version_1)).rule_base.get_rules() == model.rule_base.get_rules()


def test_a_one_vs_rest_model_is_written_and_read_as_dicts(monkeypatch):
    """One ``json.dumps`` writes the whole model and one ``json.loads`` reads it: the members are not text inside it."""
    import json
    X, _, _, sources = _models()
    model = ri.as_rule_classifier(sources['ovr'], rule_format='sparse')
    assert len(model.members) == 3
    calls = {'dumps': 0, 'loads': 0}
    dumps, loads = json.dumps, json.loads

    def counting_dumps(*args, **kwargs):
        calls['dumps'] += 1
        return dumps(*args, **kwargs)

    def counting_loads(*args, **kwargs):
        calls['loads'] += 1
        return loads(*args, **kwargs)
    monkeypatch.setattr(json, 'dumps', counting_dumps)
    monkeypatch.setattr(json, 'loads', counting_loads)
    text = ri.save_rule_classifier(model)
    assert calls == {'dumps': 1, 'loads': 0}
    loaded = ri.load_rule_classifier(text)
    assert calls == {'dumps': 1, 'loads': 1}
    monkeypatch.undo()
    document = json.loads(text)
    assert document['version'] == 3 and [member['version'] for member in document['members']] == [2, 2, 2]
    assert [member['rule_format'] for member in document['members']] == ['sparse'] * 3
    assert [member.rule_base.rule_format for member in loaded.members] == ['sparse'] * 3
    assert np.array_equal(loaded.predict_proba(X), model.predict_proba(X))
    assert np.array_equal(loaded.predict(X), model.predict(X))
    assert np.array_equal(loaded.firing(X), model.firing(X))
    dense = ri.load_rule_classifier(text, rule_format='dense')
    assert [member.rule_base.rule_format for member in dense.members] == ['dense'] * 3
    assert np.array_equal(dense.predict_proba(X), model.predict_proba(X))
    dense_model = ri.as_rule_classifier(sources['ovr'], rule_format='dense')
    again = ri.load_rule_classifier(ri.save_rule_classifier(dense_model))
    assert [member.rule_base.rule_format for member in again.members] == ['dense'] * 3


def test_a_bad_one_vs_rest_document_fails_as_it_did():
    import json
    _, _, _, sources = _models()
    document = json.loads(ri.save_rule_classifier(ri.as_rule_classifier(sources['ovr'])))
    for broken, message in (
            (dict(document, kind='other'), 'Unknown rule classifier kind'),
            (dict(document, members=['not a document'] + document['members'][1:]), 'Not a rule classifier'),
            (dict(document, members=[dict(document['members'][0], format='x')] + document['members'][1:]),
             'Not a rule classifier'),
            (dict(document, members=[dict(document['members'][0], version=9)] + document['members'][1:]),
             'Unknown rule classifier version')):
        with pytest.raises(ValueError, match=message):
            ri.load_rule_classifier(json.dumps(broken))


def test_a_model_with_rules_of_both_formats_is_saved_as_sparse():
    import json
    X, _, _, sources = _models()
    model = ri.as_rule_classifier(sources['tree'], rule_format='dense')
    base = model.rule_base.get_rulebases()[0]
    base.get_rules()[0] = base.get_rules()[0].as_sparse()
    assert model.rule_base.rule_format == 'mixed'
    text = ri.save_rule_classifier(model)
    assert json.loads(text)['rule_format'] == 'sparse'
    loaded = ri.load_rule_classifier(text)
    assert loaded.rule_base.rule_format == 'sparse'
    assert np.array_equal(loaded.predict_proba(X), model.predict_proba(X))


# ------------------------------------------------------------------------------------------------------------
# IMP-03: the factors and prefixes shared by the product conditions of a fuzzy tree are evaluated once per call
# ------------------------------------------------------------------------------------------------------------

class _CountingGaussian(fs.gaussianFS):
    """A gaussian set that counts how many times its membership is asked for."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def membership(self, x):
        self.calls += 1
        return super().membership(x)


def _shared_variable(seed=0):
    """A variable of products that share factors and prefixes (gaussian factors: the bracketing of a product shows
    in the last bits), a plain set that is also a factor, a factor twice in one term and a nested product."""
    rng = np.random.default_rng(seed)
    g = [_CountingGaussian(f'g{i}', [float(rng.normal()), float(rng.uniform(0.3, 1.5))], [-9.0, 9.0]) for i in range(7)]
    terms = [fs.productFS('p0', [g[0]]), fs.productFS('p1', [g[0], g[1]]), fs.productFS('p2', [g[0], g[1], g[2]]),
             fs.productFS('p3', [g[0], g[1], g[3]]), fs.productFS('p4', [g[4], g[1], g[2]]),
             fs.productFS('p5', [g[4], g[5], g[5]]), fs.productFS('p6', [fs.productFS('q', [g[0], g[1]]), g[6]]),
             g[2], fs.productFS('p7', [g[0], g[1], g[2], g[3], g[6]]), fs.productFS('p8', [g[1], g[0]])]
    return fs.fuzzyVariable('v', terms), g


def _slow_memberships(variable, x):
    """What the variable computed before: each term's own membership, stacked."""
    return np.array([term.membership(x) for term in variable.linguistic_variables])


def _special(rng, n=300):
    x = rng.normal(size=n) * 2
    x[:8] = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, np.nan, 2.0]
    return x


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_product_memberships_equal_the_terms_own_memberships_to_the_bit(dtype):
    rng = np.random.default_rng(1)
    for seed in range(4):
        variable, _ = _shared_variable(seed)
        for x in (_special(rng).astype(dtype), rng.normal(size=1).astype(dtype), rng.normal(size=(50, 3)).astype(dtype)):
            memberships = variable.compute_memberships(x)
            expected = _slow_memberships(variable, x)
            assert memberships.dtype == expected.dtype and memberships.shape == expected.shape
            assert np.array_equal(memberships, expected, equal_nan=True)
            assert memberships.flags.c_contiguous


def test_product_memberships_evaluate_each_distinct_factor_once_per_call():
    variable, factors = _shared_variable()
    x = np.random.default_rng(2).normal(size=200)
    variable.compute_memberships(x)
    assert [factor.calls for factor in factors] == [1] * 7  # g2 is a factor and a term, g5 is twice in one term
    variable.compute_memberships(x)
    assert [factor.calls for factor in factors] == [2] * 7


def test_product_memberships_keep_nothing_between_calls():
    rng = np.random.default_rng(3)
    variable, factors = _shared_variable()
    x = rng.normal(size=100)
    attributes = [set(vars(term)) for term in variable.linguistic_variables]
    first = np.array(variable.compute_memberships(x))
    returned = variable.compute_memberships(x)
    returned[...] = -7.0  # the table handed back is the caller's
    assert np.array_equal(variable.compute_memberships(x), first)
    # a factor that changes between calls is read again, and the input is not modified
    factors[0].membership_parameters = [0.5, 0.4]
    copy = x.copy()
    second = variable.compute_memberships(x)
    assert np.array_equal(x, copy)
    assert np.array_equal(second, _slow_memberships(variable, x))
    assert not np.array_equal(second, first)
    assert [set(vars(term)) for term in variable.linguistic_variables] == attributes


def test_variables_of_other_sets_have_the_memberships_of_each_set():
    x = _special(np.random.default_rng(4))
    ramp, support = fs.rampFS('r', 0.2, 0.5), fs.supportFS('s', -1.0, 1.0, 0.5)
    mixed = fs.fuzzyVariable('m', [ramp, fs.productFS('p', [ramp, support]), fs.intervalFS('i', -0.5, 0.5),
                                   fs.productFS('q', [fs.intervalFS('j', 0.0, 2.0), support]), support])
    assert np.array_equal(mixed.compute_memberships(x), _slow_memberships(mixed, x), equal_nan=True)
    groups = [[fs.FS('a', [-3, -3, -1, 0], [-3, 3]), fs.FS('b', [-1, 0, 1, 2], [-3, 3]), fs.FS('c', [1, 2, 3, 3], [-3, 3])],
              [fs.triangularFS('a', [-3, -1, -1, 0], [-3, 3]), fs.triangularFS('b', [-1, 0, 0, 1], [-3, 3])],
              [fs.gaussianFS('a', [-1.0, 1.0], [-3, 3]), fs.gaussianFS('b', [1.0, 0.5], [-3, 3])],
              [fs.categoricalFS('a', 0.0), fs.categoricalFS('b', 1.0)],
              [fs.intervalFS('a', -np.inf, 0.0), fs.intervalFS('b', 0.0, np.inf)],
              [fs.IVFS('a', [-3, -3, -1, 0], [-3, -3, -0.5, 0.5], [-3, 3]), fs.IVFS('b', [0, 1, 3, 3], [-0.5, 1, 3, 3], [-3, 3])]]
    for group in groups:
        variable = fs.fuzzyVariable('v', group)
        clipped = np.clip(x, *group[0].domain) if group[0].domain else x
        assert np.array_equal(variable.compute_memberships(x), _slow_memberships(variable, clipped), equal_nan=True)


def test_a_scalar_is_still_evaluated_term_by_term_for_products():
    variable, _ = _shared_variable()
    assert np.array_equal(variable.compute_memberships(0.7), _slow_memberships(variable, 0.7))


def _deep_rule_form(depth, bounded_support):
    from ex_fuzzy.ferl_deep import DeepFERL
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 6))
    y = ((X[:, 0] + 0.7 * X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=400)) > 0).astype(int)
    model = DeepFERL(random_state=0, max_depth=depth, min_leaf_w=2.0, n_boot=4, criterion='gini',
                     bounded_support=bounded_support).fit(X, y)
    return ri.as_rule_classifier(model), X


@pytest.mark.parametrize('depth,bounded_support', [(3, True), (7, True), (7, False)])
def test_the_rule_form_of_a_deep_tree_fires_as_it_does_term_by_term(monkeypatch, depth, bounded_support):
    rc, X = _deep_rule_form(depth, bounded_support)
    assert any(isinstance(term, fs.productFS) and len(term.factors) > 1
               for variable in rc.rule_base.antecedents for term in variable.linguistic_variables)
    shared = (rc.firing(X), rc.predict_proba(X), rc.predict(X))
    with monkeypatch.context() as patch:
        patch.setattr(fs, '_product_term_memberships', lambda sets, x: None)  # each term on its own, as before
        alone = (rc.firing(X), rc.predict_proba(X), rc.predict(X))
    for got, want in zip(shared, alone):
        assert got.dtype == want.dtype and np.array_equal(got, want)
    for index, variable in enumerate(rc.rule_base.antecedents):
        assert np.array_equal(variable.compute_memberships(X[:, index]), _slow_memberships(variable, X[:, index]))


def test_product_memberships_multiply_each_distinct_prefix_once_per_call(monkeypatch):
    rng = np.random.default_rng(5)
    a, b, c, d = [_CountingGaussian(name, [float(rng.normal()), 1.0], [-9.0, 9.0]) for name in 'abcd']
    variable = fs.fuzzyVariable('v', [fs.productFS('p1', [a, b]), fs.productFS('p2', [a, b, c]),
                                      fs.productFS('p3', [a, b, d]), fs.productFS('p4', [a, b, c])])
    x = rng.normal(size=60)
    products = []
    original = np.multiply

    def counting(*args, **kwargs):
        products.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(fs.np, 'multiply', counting)
    memberships = variable.compute_memberships(x)
    monkeypatch.undo()
    # a*b once, then (a*b)*c and (a*b)*d once each; the fourth term reads (a*b)*c again
    assert len(products) == 3
    assert np.array_equal(memberships, _slow_memberships(variable, x))


def test_products_that_share_no_factor_have_the_memberships_of_each_term():
    rng = np.random.default_rng(6)
    x = _special(rng)
    sets = [_CountingGaussian(f'g{i}', [float(rng.normal()), 1.0], [-9.0, 9.0]) for i in range(5)]
    variable = fs.fuzzyVariable('v', [fs.productFS('p1', sets[:2]), fs.productFS('p2', sets[2:])])
    assert np.array_equal(variable.compute_memberships(x), _slow_memberships(variable, x), equal_nan=True)


# ------------------------------------------------------------------------------------------------------------
# IMP-04: a one-vs-rest model's union rule base is fired from its members' columns where they are its rules
# ------------------------------------------------------------------------------------------------------------

def _hand_members(spec):
    members = []
    for rules in spec:
        master, _ = ri.rule_base_from_intervals(rules, 3, 2)
        members.append(ri.RuleBasedClassifier(master, classes=np.array([0, 1]), input_dtype=np.float32))
    return ri.one_vs_rest_classifier(members, np.array(['a', 'b', 'c']))


_HAND_SPEC = [[({0: (-np.inf, 0.0)}, 1), ({0: (-np.inf, 0.0)}, 0), ({1: (0.0, np.inf)}, 1)],  # the first two are one rule
              [({1: (-np.inf, 0.5)}, 1), ({2: (0.0, np.inf)}, 1)],
              [({0: (0.0, np.inf), 1: (-1.0, 1.0)}, 1), ({2: (-np.inf, -0.5)}, 1), ({0: (0.0, np.inf)}, 0)]]


def _ovr_trees():
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.tree import DecisionTreeClassifier
    X, _, labels, _ = _models()
    return X, labels, ri.as_rule_classifier(OneVsRestClassifier(DecisionTreeClassifier(max_leaf_nodes=7, random_state=1)).fit(X, labels))


def _union_firing_by_definition(model, prepared):
    """The union rule base's own firing: every rule of the union evaluated on its conditions."""
    return np.asarray(model.rule_base.compute_firing_strengths(prepared), dtype=float)


def _count_firings(monkeypatch, model):
    from ex_fuzzy import rules as rl
    counts = {'union': 0, 'members': 0}
    original = rl.MasterRuleBase.compute_firing_strengths
    member_bases = {id(member.rule_base) for member in model.members}

    def counting(self, *args, **kwargs):
        counts['union' if self is model.rule_base else 'members' if id(self) in member_bases else 'other'] += 1
        return original(self, *args, **kwargs)
    monkeypatch.setattr(rl.MasterRuleBase, 'compute_firing_strengths', counting)
    return counts


def test_the_union_of_hand_made_members_fires_as_its_own_rules_do():
    model = _hand_members(_HAND_SPEC)
    assert len(model.member_rule_) < sum(len(member.rule_base.get_rules()) for member in model.members)  # a rule dropped
    assert model._members_hold()
    X = np.random.default_rng(0).normal(size=(200, 3))
    X[:3, 0] = [0.0, -0.0, np.inf]
    X[3, :] = -np.inf
    prepared = model._inputs(X)
    want = _union_firing_by_definition(model, prepared)
    for got in (model._firing_of(prepared).matrix, model._firing_of(prepared).raw):
        assert got.dtype == want.dtype and got.shape == want.shape and np.array_equal(got, want)
        assert got.flags.c_contiguous and got.strides == want.strides and got.flags.writeable


def test_a_report_fires_each_member_once_and_the_union_not_at_all(monkeypatch):
    from ex_fuzzy import rule_protocol
    model = _hand_members(_HAND_SPEC)
    X = np.random.default_rng(1).normal(size=(120, 3))
    y = np.array(list('abc'))[np.random.default_rng(2).integers(0, 3, 120)]
    counts = _count_firings(monkeypatch, model)
    report = rule_protocol.rule_report(model, X, y)
    assert counts == {'union': 0, 'members': 3}
    monkeypatch.undo()
    # the same report as with the union fired for itself
    with monkeypatch.context() as patch:
        patch.setattr(ri.OneVsRestRuleClassifier, '_members_hold', lambda self: False)
        assert rule_protocol.rule_report(model, X, y) == report


def test_the_routed_trees_of_a_model_fire_its_union_without_evaluating_the_union(monkeypatch):
    from ex_fuzzy import rule_protocol
    X, labels, model = _ovr_trees()
    prepared = model._inputs(X)
    want = _union_firing_by_definition(model, prepared)
    counts = _count_firings(monkeypatch, model)
    firing = model.firing(X)
    assert counts == {'union': 0, 'members': 0}  # members fired by their trees' walk
    assert firing.dtype == want.dtype and np.array_equal(firing, want) and firing.strides == want.strides
    rule_protocol.rule_evidence(model, X, labels, random_state=0)
    assert counts['union'] == 0
    # an infinite input switches the walk off (an interval does not contain -inf, a tree sends it left)
    Z = X.copy()
    Z[0, 0] = -np.inf
    fired = model.firing(Z)
    assert counts['union'] == 1
    assert np.array_equal(fired, _union_firing_by_definition(model, model._inputs(Z)))


def test_a_union_with_a_replaced_rule_is_fired_for_itself(monkeypatch):
    import copy
    model = _hand_members(_HAND_SPEC)
    X = np.random.default_rng(3).normal(size=(80, 3))
    base = model.rule_base.get_rulebases()[0]
    base.get_rules()[0] = copy.copy(base.get_rules()[0])
    assert not model._members_hold()
    counts = _count_firings(monkeypatch, model)
    fired = model._firing_of(model._inputs(X))
    assert counts['union'] == 1
    assert np.array_equal(fired.matrix, _union_firing_by_definition(model, model._inputs(X)))
    # and so is one whose member's rule was replaced
    model = _hand_members(_HAND_SPEC)
    member_base = next(b for b in model.members[1].rule_base.get_rulebases() if b.get_rules())
    member_base.get_rules()[0] = copy.copy(member_base.get_rules()[0])
    assert not model._members_hold()


def test_the_union_of_members_with_linguistic_terms_is_fired_for_itself(monkeypatch):
    rc, X = _deep_rule_form(3, True)
    model = ri.OneVsRestRuleClassifier([rc, rc, rc], classes=np.array(['a', 'b', 'c'])) if rc.nclasses_ == 2 else None
    assert model is not None and model._union_basis is None
    counts = _count_firings(monkeypatch, model)
    model._firing_of(model._inputs(X))
    assert counts['union'] == 1


def test_can_route_is_the_condition_of_the_leaf_hits():
    X, _, model = _ovr_trees()
    member = model.members[0]
    prepared = member._inputs(X)
    assert member._can_route(prepared) and member._leaf_hits(prepared) is not None
    Z = prepared.copy()
    Z[0, 0] = -np.inf
    assert not member._can_route(Z) and member._leaf_hits(Z) is None
    assert not member._can_route(prepared[:0]) and member._leaf_hits(prepared[:0]) is None
