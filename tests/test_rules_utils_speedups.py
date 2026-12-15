"""Exactness of the speed-ups of ``rules.py``, ``utils.py`` and the imports of ``fuzzy_sets.py``, ``vis_rules.py``
and ``persistence.py``.

Each test pins a fast route against a computation written here the slow way, so that it keeps its meaning once the
code it replaced is gone. Everything is compared bit for bit, never with a tolerance."""
import copy

import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


def same_bits(a, b):
    """Same dtype, shape and bytes (so also the sign of zeros and the payload of NaNs)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def make_master(seed, kind='t1', fmt='dense', features=7, terms=3, per_class=(4, 3, 5), max_conditions=4, tnorm=np.prod):
    """A rule base built by hand through the public constructors (one antecedents list for every class)."""
    rng = np.random.default_rng(seed)
    train = rng.normal(size=(150, features)) * 2
    fuzzy_type = fs.FUZZY_SETS.t1 if kind == 't1' else fs.FUZZY_SETS.t2
    variables = utils.construct_partitions(train, fuzzy_type, n_partitions=terms, detect_categorical=False)
    base_class = rl.RuleBaseT1 if kind == 't1' else rl.RuleBaseT2
    bases = []
    for klass, count in enumerate(per_class):
        made = []
        for _ in range(count):
            codes = [-1] * features
            for feature in rng.choice(features, size=int(rng.integers(1, max_conditions + 1)), replace=False):
                codes[int(feature)] = int(rng.integers(0, terms))
            rule = (rl.SparseRule({f: c for f, c in enumerate(codes) if c != -1}, klass, n_features=features) if fmt == 'sparse'
                    else rl.RuleSimple(codes, klass))
            rule.score, rule.weight = float(rng.uniform(0.1, 1.0)), float(rng.uniform(0.1, 1.0))
            made.append(rule)
        bases.append(base_class(variables, made, tnorm=tnorm))
    master = rl.MasterRuleBase(bases)
    master.class_priors = np.array([0.4, 0.4, 0.2][:len(per_class)])
    return master


# --------------------------------------------------------------------------------------------------- RULES-08
@pytest.mark.parametrize('kind', ['t1', 't2'])
@pytest.mark.parametrize('fmt', ['dense', 'sparse'])
def test_a_copy_shares_its_antecedents_between_its_rule_bases_as_the_original_does(kind, fmt):
    master = make_master(3, kind=kind, fmt=fmt)
    assert master._shared_used_features() is not None
    copied = master.copy()
    assert copied._shared_used_features() is not None
    lists = {id(base.antecedents) for base in copied.rule_bases}
    assert len(lists) == 1 and copied.antecedents is copied.rule_bases[0].antecedents
    # a copy of a copy, and a shallow copy, keep the sharing too
    assert copied.copy()._shared_used_features() is not None
    assert master.copy(deep=False)._shared_used_features() is not None


@pytest.mark.parametrize('kind', ['t1', 't2'])
def test_a_copy_shares_nothing_with_the_original(kind):
    master = make_master(5, kind=kind)
    copied = master.copy()
    assert copied.antecedents is not master.antecedents
    for variable, original in zip(copied.antecedents, master.antecedents):
        assert variable is not original
        assert variable.linguistic_variables is not original.linguistic_variables
    for base, original in zip(copied.rule_bases, master.rule_bases):
        assert base is not original and base.rules is not original.rules
        assert all(rule is not other for rule, other in zip(base.rules, original.rules))
    # editing the copy leaves the original alone
    before = list(master.rule_bases[0].rules[0].antecedents)
    copied.rule_bases[0].rules[0][0] = 2 if before[0] != 2 else 1
    assert master.rule_bases[0].rules[0].antecedents == before
    copied.antecedents[0].linguistic_variables[0].name = 'edited'
    assert master.antecedents[0].linguistic_variables[0].name != 'edited'
    assert all(base.antecedents[0].linguistic_variables[0].name == 'edited' for base in copied.rule_bases)


@pytest.mark.parametrize('kind', ['t1', 't2'])
@pytest.mark.parametrize('fmt', ['dense', 'sparse'])
def test_a_copy_answers_as_the_original_does(kind, fmt):
    master = make_master(7, kind=kind, fmt=fmt)
    copied = master.copy()
    X = np.random.default_rng(1).normal(size=(40, 7)) * 3
    assert same_bits(master.compute_firing_strengths(X), copied.compute_firing_strengths(X))
    assert same_bits(master.compute_association_degrees(X), copied.compute_association_degrees(X))
    for original, other in zip(master.winning_rule_predict(X), copied.winning_rule_predict(X)):
        assert same_bits(original, other)
    assert same_bits(master.predict(X), copied.predict(X))


def test_rule_bases_that_did_not_share_their_antecedents_do_not_share_the_copies():
    master = make_master(9)
    other = make_master(9)
    master.rule_bases[1].antecedents = other.rule_bases[1].antecedents      # an equal list that is another object
    assert master._shared_used_features() is None
    copied = master.copy()
    assert copied._shared_used_features() is None
    assert copied.rule_bases[0].antecedents is copied.rule_bases[2].antecedents
    assert copied.rule_bases[1].antecedents is not copied.rule_bases[0].antecedents
    X = np.random.default_rng(2).normal(size=(30, 7)) * 3
    assert same_bits(master.compute_firing_strengths(X), copied.compute_firing_strengths(X))


def test_a_rule_base_class_that_defines_its_own_copy_is_still_copied_by_it():
    calls = []

    class Mine(rl.RuleBaseT1):
        def copy(self):
            calls.append(self)
            return super().copy()

    master = make_master(11)
    bases = [Mine(base.antecedents, base.rules, tnorm=base.tnorm) for base in master.rule_bases]
    copied = rl.MasterRuleBase(bases).copy()
    assert len(calls) == 3 and len(copied.rule_bases) == 3
    assert all(type(base) is rl.RuleBaseT1 for base in copied.rule_bases)


def test_a_copy_keeps_the_other_attributes_of_the_master():
    master = make_master(13)
    master.pruning_tolerance, master.proba_weights = 0.25, (1.0, 2.0)
    master.consequent_names = ['a', 'b', 'c']
    copied = master.copy()
    assert copied.pruning_tolerance == 0.25 and copied.proba_weights == (1.0, 2.0)
    assert copied.consequent_names == ['a', 'b', 'c'] and copied.consequent_names is not master.consequent_names
    assert same_bits(copied.class_priors, master.class_priors) and copied.class_priors is not master.class_priors
    assert copied.ds_mode == master.ds_mode and copied.allow_unknown == master.allow_unknown


# --------------------------------------------------------------------------------------------------- RULES-10 (dropped: the
# boolean AND was not faster, see the report; these tests pin the firing of crisp rule bases that stayed as it was)
def crisp_master(seed, fmt='dense', tnorm=np.prod, features=6, terms=3, per_class=(4, 3, 5), max_conditions=4, empty_rules=0):
    """A rule base whose every term is a crisp interval (the form of an imported tree or forest)."""
    rng = np.random.default_rng(seed)
    variables = []
    for feature in range(features):
        edges = np.sort(rng.normal(size=terms - 1) * 1.5).tolist()
        bounds = [-np.inf] + edges + [np.inf]
        variables.append(fs.fuzzyVariable(f'x{feature}', [fs.intervalFS(f'({bounds[i]:.2f}, {bounds[i + 1]:.2f}]', bounds[i], bounds[i + 1])
                                                          for i in range(terms)]))
    bases = []
    for klass, count in enumerate(per_class):
        made = []
        for index in range(count):
            codes = [-1] * features
            conditions = 0 if index < empty_rules and klass == 0 else int(rng.integers(1, max_conditions + 1))
            for feature in rng.choice(features, size=min(conditions, features), replace=False):
                codes[int(feature)] = int(rng.integers(0, terms))
            made.append(rl.SparseRule({f: c for f, c in enumerate(codes) if c != -1}, klass, n_features=features) if fmt == 'sparse'
                        else rl.RuleSimple(codes, klass))
        bases.append(rl.RuleBaseT1(variables, made, tnorm=tnorm))
    return rl.MasterRuleBase(bases)


def float_firing(master, truth, n):
    """The firing of every rule as floats: the memberships of its conditions multiplied (or minimised) in feature order,
    one rule after the other, the way the rule loop of a rule base does it."""
    columns = []
    for base in master.rule_bases:
        for rule in base.rules:
            features = [f for f, code in enumerate(rule.antecedents) if code >= 0]
            if not features:
                columns.append(np.zeros(n))
                continue
            value = np.asarray(truth[features[0]][rule.antecedents[features[0]]], dtype=float).copy()
            for feature in features[1:]:
                other = np.asarray(truth[feature][rule.antecedents[feature]], dtype=float)
                value = value * other if base.tnorm is np.prod else np.minimum(value, other)
            columns.append(value)
    return np.stack(columns, axis=1)


def crisp_data(n, features=6, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, features)) * 2
    if n > 6:
        X[1, 0], X[2, 0], X[3, features - 1], X[4, 0], X[5, 0] = np.nan, np.inf, -np.inf, 0.0, -0.0
    return X


@pytest.mark.parametrize('fmt', ['dense', 'sparse'])
@pytest.mark.parametrize('tnorm', [np.prod, np.min])
@pytest.mark.parametrize('n', [1, 7, 300, 8193, 17000])
def test_crisp_firing_equals_the_float_products_in_value_dtype_and_layout(fmt, tnorm, n):
    master = crisp_master(21, fmt=fmt, tnorm=tnorm, empty_rules=1)
    X = crisp_data(n)
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    expected = float_firing(master, truth, n)
    got = master.compute_firing_strengths(X)
    assert same_bits(got, expected) and got.strides == expected.strides and got.flags.c_contiguous
    assert got.dtype == np.float64 and set(np.unique(got).tolist()) <= {0.0, 1.0}
    assert same_bits(master.compute_firing_strengths(X, precomputed_truth=truth), expected)


@pytest.mark.parametrize('value', [0.5, -0.0, np.nan, 2.0, 5e-324, np.nextafter(1.0, 0.0), np.inf, -1.0])
@pytest.mark.parametrize('tnorm', [np.prod, np.min])
def test_memberships_that_are_not_exactly_zero_or_one_keep_the_float_products(value, tnorm):
    master = crisp_master(5, tnorm=tnorm)
    X = crisp_data(60)
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    edited = [[term.copy() for term in terms] for terms in truth]
    for feature in range(len(edited)):
        edited[feature][0][::4] = value
    assert same_bits(master.compute_firing_strengths(X, precomputed_truth=edited), float_firing(master, edited, 60))


@pytest.mark.parametrize('dtype', [np.int64, np.float32, bool])
def test_rows_of_other_dtypes_fire_as_the_float_products_do(dtype):
    master = crisp_master(9)
    X = crisp_data(60)
    truth = [[term.astype(dtype) for term in terms] for terms in rl.compute_antecedents_memberships(master.antecedents, X)]
    assert same_bits(master.compute_firing_strengths(X, precomputed_truth=truth), float_firing(master, truth, 60))


def test_a_mixture_of_crisp_and_fuzzy_variables_keeps_the_float_products():
    master = crisp_master(11)
    fuzzy = utils.construct_partitions(np.random.default_rng(0).normal(size=(80, 6)), fs.FUZZY_SETS.t1, n_partitions=3, detect_categorical=False)
    for base in master.rule_bases:
        base.antecedents = list(base.antecedents)
        base.antecedents[2] = fuzzy[2]
    master.antecedents = master.rule_bases[0].antecedents
    X = crisp_data(70)
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    assert any(len(rule.antecedents) and rule.antecedents[2] >= 0 for rule in master.get_rules())
    assert same_bits(master.compute_firing_strengths(X), float_firing(master, truth, 70))


# --------------------------------------------------------------------------------------------------- EVAL-27
def loop_firing(master, X, truth):
    """The firing the rule bases compute one at a time (the rule loop), concatenated."""
    parts = [base.compute_rule_antecedent_memberships(X, antecedents_memberships=truth) for base in master.rule_bases]
    parts = [part for part in parts if part.size > 0]
    return np.concatenate(parts, axis=1) if parts else np.zeros((X.shape[0], 0))


@pytest.mark.parametrize('features, n_rules, n', [(1, 4, 20), (6, 9, 1), (23, 12, 200), (80, 20, 40), (338, 30, 30), (7, 40, 9000)])
@pytest.mark.parametrize('empty_rules', [0, 2])
def test_type2_gathered_firing_equals_the_rule_loop(features, n_rules, n, empty_rules):
    rng = np.random.default_rng(features * 7 + n_rules)
    variables = utils.construct_partitions(rng.normal(size=(120, features)) * 2, fs.FUZZY_SETS.t2, n_partitions=3, detect_categorical=False)
    bases = []
    for klass in range(2):
        made = []
        for index in range(n_rules // 2):
            codes = [-1] * features
            if not (klass == 0 and index < empty_rules):
                for feature in rng.choice(features, size=min(features, int(rng.integers(1, 6))), replace=False):
                    codes[int(feature)] = int(rng.integers(0, 3))
            made.append(rl.RuleSimple(codes, klass))
        bases.append(rl.RuleBaseT2(variables, made))
    master = rl.MasterRuleBase(bases)
    X = rng.normal(size=(n, features)) * 2
    truth = rl.compute_antecedents_memberships(variables, X)
    gathered = rl._gather_rule_firing(master.rule_bases, X, truth)
    expected = loop_firing(master, X, truth)
    assert gathered is not None and same_bits(gathered, expected) and gathered.strides == expected.strides
    assert same_bits(master.compute_firing_strengths(X), expected)
    disabled = [ix for ix, rule in enumerate(master.get_rules()) if all(code == -1 for code in rule.antecedents)]
    assert bool(disabled) == bool(empty_rules) and not gathered[:, disabled].any()


def type2_master(codes_of_first_rule=None, features=9):
    rng = np.random.default_rng(4)
    variables = utils.construct_partitions(rng.normal(size=(100, features)), fs.FUZZY_SETS.t2, n_partitions=3, detect_categorical=False)
    rules_ = []
    for index in range(6):
        codes = [-1] * features
        for feature in rng.choice(features, size=4, replace=False):
            codes[int(feature)] = int(rng.integers(0, 3))
        rules_.append(rl.RuleSimple(codes, index % 2))
    if codes_of_first_rule is not None:
        rules_[0].antecedents = codes_of_first_rule(rules_[0].antecedents)
    master = rl.MasterRuleBase([rl.RuleBaseT2(variables, rules_[0::2]), rl.RuleBaseT2(variables, rules_[1::2])])
    X = rng.normal(size=(40, features))
    return master, X, rl.compute_antecedents_memberships(variables, X)


@pytest.mark.parametrize('make', [lambda c: [np.int64(v) for v in c], lambda c: [np.int8(v) for v in c], lambda c: np.array(c),
                                  lambda c: tuple(c), lambda c: [bool(v > 0) for v in c], lambda c: [np.bool_(v > 0) for v in c]])
def test_integer_like_codes_fire_as_the_integers_they_are(make):
    master, X, truth = type2_master(make)
    plain = type2_master(lambda c: [int(v) for v in make(c)])[0]
    got = rl._gather_rule_firing(master.rule_bases, X, truth)
    assert got is not None and same_bits(got, rl._gather_rule_firing(plain.rule_bases, X, truth))
    assert same_bits(got, loop_firing(plain, X, truth))


@pytest.mark.parametrize('make', [lambda c: [float(v) for v in c], lambda c: ['x' if i == 1 else v for i, v in enumerate(c)],
                                  lambda c: [None if i == 1 else v for i, v in enumerate(c)], lambda c: list(c) + [-1],
                                  lambda c: [2 ** 70 if v == 1 else v for v in c], lambda c: [99 if v == 0 else v for v in c]])
def test_codes_the_gather_cannot_read_go_to_the_rule_loop(make):
    master, X, truth = type2_master(make)
    assert rl._gather_rule_firing(master.rule_bases, X, truth) is None


# --------------------------------------------------------------------------------------------------- UTILS-01
def reference_mask(X, max_unique_numeric=5):
    """The mask the documentation describes, one column at a time: whole-numbered values (NaN left out) that take at
    most ``max_unique_numeric`` different values (0.0 and -0.0 are one value)."""
    X = np.asarray(X)
    mask = np.zeros(X.shape[1], dtype=int)
    for column in range(X.shape[1]):
        values = X[:, column]
        if values.dtype.kind == 'f':
            values = values[~np.isnan(values)]
        if len(values) == 0:
            continue
        distinct = len(set(values.tolist()))
        whole = values.dtype.kind != 'f' or all(float(np.floor(v)) == v for v in values.tolist())      # integers are whole numbers
        if distinct <= max_unique_numeric and whole:
            mask[column] = distinct
    return mask


def mask_matrices():
    rng = np.random.default_rng(11)
    out = {}
    for n in (1, 5, 63, 64, 65, 130, 700):
        d = 12
        continuous = rng.normal(size=(n, d))
        mixed = continuous.copy()
        mixed[:, 0] = rng.integers(0, 2, size=n)
        mixed[:, 1] = rng.integers(0, 5, size=n)           # exactly five values: categorical
        mixed[:, 2] = rng.integers(0, 6, size=n)           # six values: not
        mixed[:, 3] = rng.integers(0, 4, size=n) + 0.5     # few values, not whole
        mixed[:, 4] = 7.0                                  # constant
        mixed[:, 5] = np.sort(rng.integers(0, 9, size=n))  # constant on the first rows, many values later
        mixed[:, 6] = np.where(rng.random(size=n) < 0.3, np.nan, rng.integers(0, 3, size=n))
        mixed[:, 7] = np.nan
        mixed[:, 8] = np.where(rng.random(size=n) < 0.2, np.inf, rng.integers(0, 3, size=n))
        mixed[:, 9] = np.where(rng.random(size=n) < 0.5, 0.0, -0.0)
        mixed[:, 10] = 1e300
        mixed[:, 11] = np.where(rng.random(size=n) < 0.02, 1e-9, 1.0)
        out[f'float64 n={n}'] = mixed
        out[f'float32 n={n}'] = mixed.astype(np.float32)
        out[f'float64 F n={n}'] = np.asfortranarray(mixed)
        out[f'int64 n={n}'] = rng.integers(0, 7, size=(n, d))
        out[f'int64 large n={n}'] = rng.integers(0, 3, size=(n, d)) * 2 ** 60 + (2 ** 53 + 1) * (rng.random(size=(n, d)) < 0.5)
        out[f'uint8 n={n}'] = rng.integers(0, 6, size=(n, d)).astype(np.uint8)
        out[f'uint64 n={n}'] = rng.integers(0, 3, size=(n, d)).astype(np.uint64) + np.uint64(2 ** 63)
        out[f'int8 n={n}'] = rng.integers(-3, 3, size=(n, d)).astype(np.int8)
    return out


@pytest.mark.parametrize('max_unique_numeric', [0, 1, 2, 5, 6, 100])
def test_the_array_route_gives_the_mask_of_each_column_and_of_the_pandas_route(max_unique_numeric):
    import pandas as pd
    for name, X in mask_matrices().items():
        got = utils.detect_categorical_mask(X, max_unique_numeric)
        assert got.dtype == reference_mask(X, max_unique_numeric).dtype and got.shape == (X.shape[1],), name
        assert np.array_equal(got, reference_mask(X, max_unique_numeric)), name
        assert np.array_equal(got, utils.detect_categorical_mask(pd.DataFrame(X), max_unique_numeric)), name   # a DataFrame takes the pandas route


@pytest.mark.parametrize('make', [lambda X: X > 0, lambda X: X.astype(object), lambda X: X.astype(str), lambda X: X.astype(np.float16),
                                  lambda X: X.astype(complex), lambda X: X.astype(np.longdouble), lambda X: X.astype('>f8'),
                                  lambda X: X[:, 0], lambda X: X.reshape(X.shape[0], 3, 4), lambda X: X.tolist()])
def test_other_inputs_take_the_pandas_route_and_keep_their_mask(make):
    import pandas as pd
    X = mask_matrices()['float64 n=65']
    data = make(X)
    assert utils._numeric_categorical_mask(np.asarray(data), 5) is None or np.asarray(data).dtype.kind in 'iuf'
    try:
        expected = utils.detect_categorical_mask(pd.DataFrame(np.asarray(data)))
    except (ValueError, TypeError) as error:
        with pytest.raises(type(error)):
            utils.detect_categorical_mask(data)
        return
    assert np.array_equal(utils.detect_categorical_mask(data), expected)


def test_a_numeric_array_skips_the_pandas_route_and_a_continuous_one_reads_only_its_first_rows(monkeypatch):
    import pandas as pd
    X = np.random.default_rng(0).normal(size=(5000, 40))
    monkeypatch.setattr(pd.DataFrame, 'infer_objects', lambda self: (_ for _ in ()).throw(AssertionError('the pandas route ran')))
    assert not utils.detect_categorical_mask(X).any()
    monkeypatch.undo()

    seen = []
    original = utils._distinct_values
    monkeypatch.setattr(utils, '_distinct_values', lambda values: seen.append(values.shape) or original(values))
    assert not utils.detect_categorical_mask(X).any()
    assert seen == [(utils._MASK_PREFIX_ROWS, 40)]        # only the first rows of the continuous columns were read


def test_columns_with_few_whole_values_after_a_varied_prefix_or_before_it_are_decided_on_every_row():
    n = 400
    late = np.zeros((n, 3))
    late[300:, 0] = 0.5                       # whole for the first rows, not whole later
    late[300:, 1] = np.arange(100)            # two values for the first rows, a hundred later
    late[:, 2] = np.arange(n) % 3             # always three values
    assert utils.detect_categorical_mask(late).tolist() == [0, 0, 3]


# --------------------------------------------------------------------------------------------------- UTILS-02
def quantile_matrices():
    rng = np.random.default_rng(5)
    out = {}
    for n, d in ((1, 1), (2, 3), (7, 4), (60, 13), (400, 1), (400, 6)):
        base = rng.normal(size=(n, d)) * 3
        out[f'normal {n}x{d}'] = base
        out[f'float32 {n}x{d}'] = base.astype(np.float32)
        out[f'int64 {n}x{d}'] = rng.integers(-20, 20, size=(n, d))
        out[f'uint8 {n}x{d}'] = rng.integers(0, 200, size=(n, d)).astype(np.uint8)
        out[f'ties {n}x{d}'] = np.round(base)
        out[f'signed zeros {n}x{d}'] = np.where(rng.random(size=(n, d)) < 0.5, -0.0, 0.0)
        out[f'F order {n}x{d}'] = np.asfortranarray(base)
        if n > 2:
            holes = base.copy()
            holes[rng.random(size=base.shape) < 0.2] = np.nan
            out[f'NaN {n}x{d}'] = holes
            infinite = base.copy()
            infinite[0, 0] = np.inf
            out[f'inf {n}x{d}'] = infinite
            out[f'spread overflows {n}x{d}'] = np.where(rng.random(size=(n, d)) < 0.5, -1e308, 1e308)
    return out


def column_by_column_percentiles(x, quantiles):
    """What ``np.nanpercentile(x, quantiles, axis=0)`` does: every column on its own, its NaNs left out."""
    x = np.asarray(x)
    return np.stack([np.nanpercentile(x[:, column], quantiles) for column in range(x.shape[1])], axis=1)


@pytest.mark.parametrize('n_partitions', [2, 3, 4, 6, 8])
def test_compute_quantiles_equals_the_nanpercentile_of_every_column_in_value_dtype_and_layout(n_partitions):
    import warnings
    for name, X in quantile_matrices().items():
        quantiles = np.linspace(0, 100, n_partitions)
        with warnings.catch_warnings(record=True) as expected_warnings:
            warnings.simplefilter('always')
            expected = np.nanpercentile(X, quantiles, axis=0)
        with warnings.catch_warnings(record=True) as got_warnings:
            warnings.simplefilter('always')
            got = utils.compute_quantiles(X, n_partitions)
        assert got.dtype == expected.dtype and got.shape == expected.shape and got.strides == expected.strides, name
        assert got.tobytes() == expected.tobytes(), name
        assert [str(w.message) for w in got_warnings] == [str(w.message) for w in expected_warnings], name
        if X.dtype.kind != 'f' or not np.isnan(X).any():
            assert np.array_equal(got, column_by_column_percentiles(X, quantiles), equal_nan=True), name


def test_partition_parameters_are_unchanged_with_and_without_nan_for_every_fuzzy_type():
    import warnings
    for name, X in quantile_matrices().items():
        if X.shape[0] < 3:
            continue
        for function in (utils.t1_n_partition_parameters, utils.t1_n_gaussian_partition_parameters, utils.t2_n_partition_parameters):
            for n_partitions in (2, 3, 5):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    got = function(X, n_partitions)
                    reference = utils.np.nanpercentile
                    try:
                        # the reference: the same function with the old column by column quantiles
                        utils._percentile = lambda x, quantiles: np.nanpercentile(x, quantiles, axis=0)
                        expected = function(X, n_partitions)
                    finally:
                        utils._percentile = ORIGINAL_PERCENTILE
                assert got.dtype == expected.dtype and got.strides == expected.strides, (name, function.__name__, n_partitions)
                assert got.tobytes() == expected.tobytes(), (name, function.__name__, n_partitions)


ORIGINAL_PERCENTILE = utils._percentile


def test_a_nan_free_matrix_goes_through_np_percentile_and_any_other_through_nanpercentile(monkeypatch):
    calls = []
    real_percentile, real_nanpercentile = np.percentile, np.nanpercentile
    monkeypatch.setattr(np, 'percentile', lambda *a, **k: calls.append('percentile') or real_percentile(*a, **k))
    monkeypatch.setattr(np, 'nanpercentile', lambda *a, **k: calls.append('nanpercentile') or real_nanpercentile(*a, **k))
    X = np.random.default_rng(0).normal(size=(50, 30))
    utils.compute_quantiles(X, 5)
    assert calls == ['percentile']
    del calls[:]
    X[3, 4] = np.nan
    utils.compute_quantiles(X, 5)
    assert calls == ['nanpercentile']
    del calls[:]
    X[3, 4] = np.inf
    utils.compute_quantiles(X, 5)
    assert calls == ['nanpercentile']
    del calls[:]
    utils.compute_quantiles(np.where(np.arange(30) % 2 == 0, -1e308, 1e308) * np.ones((50, 1)), 5)
    assert calls == ['nanpercentile']          # a spread that overflows warns once per column there
    del calls[:]
    utils.compute_quantiles(np.arange(60).reshape(20, 3), 4)
    assert calls == ['percentile']


def test_the_domain_of_a_variable_still_comes_from_nanmin_and_nanmax_because_the_quantile_rows_lose_the_sign_of_zero():
    X = np.array([[-0.0], [0.0], [0.0]])
    assert np.signbit(np.nanmin(X, axis=0)).all() and not np.signbit(np.percentile(X, [0], axis=0)).any()
    variables = utils.t1_fuzzy_partitions_dataset(X)
    assert np.signbit(variables[0].linguistic_variables[0].domain[0])
