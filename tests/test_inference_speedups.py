"""Exactness of the inference speed-ups of ``fuzzy_sets.py`` and ``rules.py``.

Each test pins a fast route against a computation written here the slow way, so that it keeps its meaning once the
code it replaced is gone: the expression form of the trapezoid, a loop over the terms, a loop over the rules.
Everything is compared bit for bit (dtype, shape, bytes, layout), never with a tolerance."""
import warnings

import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs


def same_bits(a, b):
    """Same type, dtype, shape and bytes (so also the sign of zeros and the payload of NaNs)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def recorded(call, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call(*args)
    return result, [(w.category, str(w.message)) for w in caught]


# --------------------------------------------------------------------------------------------------- SETS-01
def expression_trapezoid(x, params, epsilon=10E-5):
    """``trapezoidal_membership`` as the expression of six temporaries, for an array ``x``."""
    a, b, c, d = params
    if a == d:
        return np.equal(x, a).astype(float)
    if b == a:
        a -= epsilon
        if a == b:
            a = np.nextafter(b, -np.inf)
    if c == d:
        d += epsilon
        if d == c:
            d = np.nextafter(c, np.inf)
    aux1 = (x - a) / (b - a)
    aux2 = (d - x) / (d - c)
    return np.clip(np.minimum(aux1, aux2), 0.0, 1.0)


VERTICES = [
    [1, 2, 3, 4], [0.5, 1.5, 3.5, 4.5], [2.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 4.0], [2.0, 2.0, 4.0, 4.0],
    [1.0, 2.5, 2.5, 4.0], [2.0, 2.0, 2.0, 2.0], [1.0, 0.5, 1.5, 1.0], [4.0, 3.0, 2.0, 1.0],
    [1e13, 1e13, 1e13 + 4, 1e13 + 8], [-np.inf, -np.inf, 0.0, 1.0], [0.0, 1.0, np.inf, np.inf], [np.nan, 1.0, 2.0, 3.0],
    list(np.array([0.0, 1.0, 2.0, 3.0])), list(np.array([1.0, 1.0, 2.0, 2.0])),
    list(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)), list(np.array([0, 1, 2, 3])), [0.0, 5e-324, 1e-323, 2e-323],
]


def input_arrays():
    rng = np.random.default_rng(7)
    base = rng.normal(size=(30, 5)) * 3
    base[2, 1], base[4, 2], base[6, 3] = np.nan, np.inf, -np.inf
    return {
        'float64': base[:, 0].copy(), 'nan and infinities': base[:, 1].copy(), 'strided column': base[:, 3],
        'reversed': base[::-1, 0], 'matrix C': base.copy(), 'matrix F': np.asfortranarray(base), 'transposed': base.T,
        'sliced': base[::2, ::2], 'cube': base.reshape(3, 10, 5), 'broadcast': np.broadcast_to(base[:, 0], (3, 30)),
        'float32': base[:, 0].astype(np.float32), 'float32 F': np.asfortranarray(base.astype(np.float32)),
        'int64': np.arange(-6, 12), 'bool': base[:, 0] > 0, 'empty': np.empty(0), 'empty matrix': np.empty((0, 3)),
        'zeros of both signs': np.array([-0.0, 0.0, -0.0]), 'subnormals': np.array([5e-324, -5e-324, 1e-310]),
    }


@pytest.mark.parametrize('params', VERTICES, ids=lambda p: str(list(map(float, p))))
def test_trapezoid_equals_the_expression_on_every_input(params):
    for label, x in input_arrays().items():
        expected, expected_warnings = recorded(expression_trapezoid, x, params)
        got, got_warnings = recorded(fs.trapezoidal_membership, x, params)
        assert same_bits(got, expected), label
        assert got.flags.c_contiguous == expected.flags.c_contiguous and got.flags.f_contiguous == expected.flags.f_contiguous, label
        assert got.strides == expected.strides, label
        assert got_warnings == expected_warnings, label


def test_trapezoid_equals_a_scalar_loop():
    rng = np.random.default_rng(3)
    x = rng.normal(size=200) * 4
    for params in ([-1.0, 0.0, 1.0, 2.0], [-1.0, -1.0, 1.0, 2.0], [-2.0, 0.0, 1.0, 1.0], [0.0, 0.5, 0.5, 3.0]):
        a, b, c, d = params
        if b == a:
            a -= 10E-5
        if c == d:
            d += 10E-5
        slow = np.array([min(max(min((v - a) / (b - a), (d - v) / (d - c)), 0.0), 1.0) for v in x.tolist()])
        assert same_bits(fs.trapezoidal_membership(x, params), slow)


def test_trapezoid_result_is_new_and_the_input_is_left_alone():
    x = np.linspace(-1.0, 6.0, 15)
    before = x.copy()
    for params in ([0.0, 1.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]):
        result = fs.trapezoidal_membership(x, params)
        assert not np.shares_memory(result, x)
        assert np.array_equal(x, before)
    read_only = x.copy()
    read_only.flags.writeable = False
    assert fs.trapezoidal_membership(read_only, [0.0, 1.0, 3.0, 4.0]).flags.writeable


def test_trapezoid_keeps_the_dtype_the_expression_gives():
    x32 = np.linspace(-1.0, 6.0, 15, dtype=np.float32)
    assert fs.trapezoidal_membership(x32, [0.0, 1.0, 3.0, 4.0]).dtype == np.float32
    assert fs.trapezoidal_membership(x32, list(np.array([0.0, 1.0, 3.0, 4.0]))).dtype == np.float64
    assert fs.trapezoidal_membership(np.arange(6), [0, 1, 3, 4]).dtype == np.float64
    assert type(fs.trapezoidal_membership(np.array(1.5), [0.0, 1.0, 3.0, 4.0])) is np.float64
    assert isinstance(fs.trapezoidal_membership([0.5, 1.5], [0.0, 1.0, 3.0, 4.0]), list)


def test_trapezoid_writes_in_place_exactly_when_its_dtypes_allow():
    x = np.zeros(4)
    assert fs._fills_in_place(x, 0.0, 1.0, 2.0, 3.0)
    assert fs._fills_in_place(x, np.float64(0), 1, np.float32(2), np.int64(3))
    assert not fs._fills_in_place(x.astype(np.float32), np.float64(0), 1.0, 2.0, 3.0)
    assert fs._fills_in_place(x.astype(np.float32), 0.0, 1, 2.0, 3.0)
    assert not fs._fills_in_place(np.zeros(4, dtype=np.float16), 0.0, 1.0, 2.0, 3.0)
    assert not fs._fills_in_place(np.array(1.0), 0.0, 1.0, 2.0, 3.0)
    assert not fs._fills_in_place(x.astype('>f8'), 0.0, 1.0, 2.0, 3.0)
    assert fs._fills_in_place(np.broadcast_to(x, (2, 4)), 0.0, 1.0, 2.0, 3.0)
    assert not fs._fills_in_place(x, 0.0, 1.0, 2.0, np.float16(3))


def test_ivfs_and_the_other_sets_still_give_what_their_formulas_give():
    x = np.linspace(-1.0, 11.0, 40)
    outer, inner = [1.0, 2.0, 4.0, 6.0], [1.5, 2.5, 3.5, 5.0]
    interval = fs.IVFS('iv', inner, outer, [0.0, 10.0], 0.8)
    assert same_bits(interval.membership(x), np.stack([expression_trapezoid(x, inner) * 0.8, expression_trapezoid(x, outer)], axis=-1))
    triangle = fs.triangularFS('t', [1.0, 3.0, 3.0, 5.0], [0.0, 10.0])
    assert same_bits(triangle.membership(x), expression_trapezoid(x, [1.0, 3.0, 3.0, 5.0]))


# --------------------------------------------------------------------------------------------------- SETS-02
def stacked_terms(variable, x):
    """``_term_memberships`` as it was written: the clip, each term's own ``membership``, one stack."""
    sets = variable.linguistic_variables
    domain = getattr(sets[0], 'domain', None)
    if domain is not None:
        x = np.clip(x, domain[0], domain[1])
    return np.array([fuzzy_set.membership(x) for fuzzy_set in sets])


def plain_variable(shapes=((0.0, 0.0, 2.0, 3.0), (2.0, 4.0, 5.0, 7.0), (6.0, 8.0, 10.0, 10.0)), name='v'):
    return fs.fuzzyVariable(name, [fs.FS(f't{i}', list(vertices), [0.0, 10.0]) for i, vertices in enumerate(shapes)])


def term_inputs():
    rng = np.random.default_rng(11)
    base = np.concatenate([rng.uniform(-6.0, 16.0, size=25), [np.nan, np.inf, -np.inf, 0.0, 10.0, -0.0]])
    matrix = np.column_stack([base, base[::-1]])
    return {
        'column': base.copy(), 'strided': matrix[:, 1], 'reversed': base[::-1], 'matrix C': matrix.copy(),
        'matrix F': np.asfortranarray(matrix), 'float32': base.astype(np.float32), 'int': np.arange(-3, 14),
        'empty': np.empty(0), 'list': base[:8].tolist(), 'scalar': 4.5, 'one': base[:1].copy(),
    }


@pytest.mark.parametrize('variable', [
    plain_variable(), plain_variable(((1.0, 1.0, 1.0, 1.0), (0.0, 5.0, 5.0, 5.0), (2.0, 3.0, 4.0, 4.0))),
    plain_variable(((0.0, 1.0, 2.0, 3.0),)), plain_variable(((0, 1, 2, 3), (2, 3, 3, 4))),
    plain_variable(tuple(tuple(np.array([0.0, 1.0, 2.0, 3.0]) + k) for k in range(5))),
    plain_variable(tuple(tuple(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32) + k) for k in range(3))),
    fs.fuzzyVariable('t2', [fs.IVFS('a', [1.5, 2.5, 3.5, 5.0], [1.0, 2.0, 4.0, 6.0], [0.0, 10.0], 0.8),
                            fs.IVFS('b', [5.0, 6.0, 7.0, 8.0], [4.0, 5.0, 8.0, 9.0], [0.0, 10.0])]),
    fs.fuzzyVariable('categorical', [fs.categoricalFS('a', 1.0), fs.categoricalFS('b', 2.0)]),
    fs.fuzzyVariable('mixed', [fs.FS('a', [0.0, 1.0, 2.0, 3.0], [0.0, 10.0]), fs.rampFS('r', 4.0, 1.0, 'above')]),
    fs.fuzzyVariable('no domain', [fs.FS('a', [0.0, 1.0, 2.0, 3.0]), fs.FS('b', [2.0, 3.0, 4.0, 5.0])]),
], ids=['3 terms', 'singleton and shoulders', 'one term', 'integer vertices', 'numpy vertices', 'float32 vertices', 'type 2',
        'categorical', 'mixed kinds', 'no domain'])
def test_term_memberships_equal_the_stacked_terms(variable):
    for label, x in term_inputs().items():
        expected, expected_warnings = recorded(stacked_terms, variable, x.copy() if hasattr(x, 'copy') else x)
        got, got_warnings = recorded(variable._term_memberships, x.copy() if hasattr(x, 'copy') else x)
        assert same_bits(got, expected), label
        assert got.strides == expected.strides, label
        assert got_warnings == expected_warnings, label
        if isinstance(x, np.ndarray):
            assert not np.shares_memory(got, x), label


def test_term_memberships_outside_the_domain_are_clipped_like_the_domain_edge():
    variable = plain_variable()
    outside = np.array([-100.0, -1.0, 0.0, 10.0, 11.0, 1e9])
    inside = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    assert same_bits(variable._term_memberships(outside), variable._term_memberships(inside))
    assert same_bits(variable._term_memberships(outside), stacked_terms(variable, outside))


def test_term_memberships_use_the_table_route_only_for_plain_trapezoids_of_float64():
    variable = plain_variable()
    column = np.linspace(0.0, 10.0, 12)
    assert variable._trapezoid_table(column) is not None
    assert variable._trapezoid_table(np.zeros((4, 2))) is not None
    assert variable._trapezoid_table(column.astype(np.float32)) is None
    assert variable._trapezoid_table(np.arange(5)) is None
    assert variable._trapezoid_table(column.tolist()) is None
    assert variable._trapezoid_table(np.array(1.0)) is None
    assert fs.fuzzyVariable('c', [fs.categoricalFS('a', 1.0)])._trapezoid_table(column) is None
    assert fs.fuzzyVariable('i', [fs.intervalFS('a', 0.0, 1.0)])._trapezoid_table(column) is None
    float32_vertices = plain_variable(tuple(tuple(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32) + k) for k in range(2)))
    assert float32_vertices._trapezoid_table(column) is not None
    float16_vertices = plain_variable(tuple(tuple(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float16) + k) for k in range(2)))
    assert float16_vertices._trapezoid_table(column) is None


def test_term_memberships_respect_a_membership_that_a_subclass_or_an_instance_replaces():
    column = np.linspace(0.0, 10.0, 12)

    class Doubled(fs.FS):
        def membership(self, x):
            return np.clip(2.0 * super().membership(x), 0.0, 1.0)

    variable = fs.fuzzyVariable('v', [fs.FS('a', [0.0, 1.0, 2.0, 3.0], [0.0, 10.0]), Doubled('b', [2.0, 4.0, 6.0, 8.0], [0.0, 10.0])])
    assert same_bits(variable._term_memberships(column), stacked_terms(variable, column))
    patched = plain_variable()
    patched.linguistic_variables[1].membership = lambda x: np.full(np.shape(x), 0.25)
    assert same_bits(patched._term_memberships(column), stacked_terms(patched, column))
    assert np.all(patched._term_memberships(column)[1] == 0.25)


def test_compute_memberships_with_ordinal_conditions_still_sum_the_stacked_terms():
    base = plain_variable(((0.0, 0.0, 2.0, 3.0), (2.0, 4.0, 5.0, 7.0), (4.0, 6.0, 7.0, 9.0), (6.0, 8.0, 10.0, 10.0)))
    variable = fs.enable_conditions([base], True)[0]
    column = np.linspace(-1.0, 11.0, 30)
    terms = stacked_terms(variable, column)
    assert same_bits(variable.compute_memberships(column), variable.condition_memberships(terms))


# --------------------------------------------------------------------------------------------------- RULES-03
from ex_fuzzy import rules as rl  # noqa: E402
from ex_fuzzy import utils  # noqa: E402


def make_master(seed, kind='t1', fmt='dense', tnorm=np.prod, features=7, terms=3, per_class=(4, 3, 5), max_conditions=4,
                empty_rules=0, ordinal=False, ds_mode=0):
    """A rule base built by hand through the public constructors, and the data it fires on."""
    rng = np.random.default_rng(seed)
    train = rng.normal(size=(150, features)) * 2
    fuzzy_type = fs.FUZZY_SETS.t1 if kind == 't1' else fs.FUZZY_SETS.t2
    variables = utils.construct_partitions(train, fuzzy_type, n_partitions=terms, detect_categorical=False)
    if ordinal:
        variables = fs.enable_conditions(variables, True)
    widths = [fs.condition_count(variable) for variable in variables]
    base_class = rl.RuleBaseT1 if kind == 't1' else rl.RuleBaseT2
    bases = []
    for klass, count in enumerate(per_class):
        made = []
        for index in range(count):
            codes = [-1] * features
            conditions = 0 if index < empty_rules and klass == 0 else int(rng.integers(1, max_conditions + 1))
            for feature in rng.choice(features, size=min(conditions, features), replace=False):
                codes[int(feature)] = int(rng.integers(0, widths[int(feature)]))
            rule = (rl.SparseRule({f: c for f, c in enumerate(codes) if c != -1}, klass, n_features=features) if fmt == 'sparse'
                    else rl.RuleSimple(codes, klass))
            rule.score, rule.weight = float(rng.uniform(0.1, 1.0)), float(rng.uniform(0.1, 1.0))
            made.append(rule)
        bases.append(base_class(variables, made, tnorm=tnorm))
    master = rl.MasterRuleBase(bases, ds_mode=ds_mode)
    master.class_priors = np.array([0.4, 0.4, 0.2][:len(per_class)])
    return master


def per_base_firing(master, X, truth=None):
    """What the rule bases fire one at a time, the way ``RuleBase.compute_rule_antecedent_memberships`` does it (the rule
    loop, or the sparse reduceat), concatenated as ``MasterRuleBase`` did before the slot kernel."""
    parts = [base.compute_rule_antecedent_memberships(X, antecedents_memberships=truth) for base in master.rule_bases]
    parts = [part for part in parts if part.size > 0]
    return np.concatenate(parts, axis=1) if parts else np.zeros((X.shape[0], 0))


def scalar_firing(master, truth, n):
    """The firing of every rule as Python floats, one sample at a time: the conditions multiplied (or compared) in feature order."""
    columns = []
    for base in master.rule_bases:
        for rule in base.rules:
            features = [f for f, code in enumerate(rule.antecedents) if code >= 0]
            column = []
            for sample in range(n):
                values = [np.asarray(truth[f][rule.antecedents[f]])[sample] for f in features]
                if not values:
                    column.append(0.0)
                    continue
                value = values[0]
                for other in values[1:]:
                    value = value * other if base.tnorm is np.prod else np.minimum(value, other)
                column.append(value)
            columns.append(column)
    return np.array(columns).T


@pytest.mark.parametrize('kind', ['t1', 't2'])
@pytest.mark.parametrize('fmt', ['dense', 'sparse'])
@pytest.mark.parametrize('tnorm', [np.prod, np.min])
@pytest.mark.parametrize('n', [1, 2, 5, 300])
def test_slot_firing_equals_the_per_base_firing_and_the_scalar_products(kind, fmt, tnorm, n):
    master = make_master(31, kind=kind, fmt=fmt, tnorm=tnorm, empty_rules=1, ordinal=(fmt == 'dense'))
    X = np.random.default_rng(n).normal(size=(n, 7)) * 3
    expected = per_base_firing(master, X)
    fired = master.compute_firing_strengths(X)
    assert same_bits(fired, expected)
    assert fired.flags.c_contiguous
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    assert same_bits(master.compute_firing_strengths(X, precomputed_truth=truth), expected)
    kernel = rl._slot_firing(master.rule_bases, truth, n)
    assert kernel is not None and same_bits(kernel, expected)
    if kind == 't1':
        assert same_bits(kernel, scalar_firing(master, truth, n))


@pytest.mark.parametrize('conditions', [1, 2, 3, 4, 7, 13, 40])
def test_the_product_runs_left_to_right_as_numpy_multiplies_the_conditions(conditions):
    rng = np.random.default_rng(conditions)
    features = max(conditions, 3)
    partitions = utils.construct_partitions(rng.normal(size=(50, features)), fs.FUZZY_SETS.t1, detect_categorical=False)
    rule = rl.RuleSimple([int(rng.integers(0, 3)) if f < conditions else -1 for f in range(features)])
    base = rl.RuleBaseT1(partitions, [rule])
    n = 64
    # values that make the order of the products matter, with zeros, infinities and NaN among them
    truth = [rng.uniform(0.01, 3.0, size=(3, n)) for _ in range(features)]
    truth[0][:, 1] = 0.0
    truth[1 % features][:, 2] = np.inf
    truth[2 % features][:, 3] = np.nan
    truth[0][:, 4] = -0.0
    gathered = np.stack([truth[f][rule.antecedents[f]] for f in range(conditions)], axis=1)
    fired = rl._slot_firing([base], truth, n)
    assert same_bits(fired[:, 0], np.prod(gathered, axis=1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sequential = gathered[:, 0].copy()
        for position in range(1, conditions):
            sequential = sequential * gathered[:, position]
    assert same_bits(fired[:, 0], sequential)
    base.tnorm = np.min
    assert same_bits(rl._slot_firing([base], truth, n)[:, 0], np.min(gathered, axis=1))


def test_the_product_order_is_not_the_reverse_one():
    partitions = utils.construct_partitions(np.random.default_rng(0).normal(size=(20, 3)), fs.FUZZY_SETS.t1, detect_categorical=False)
    base = rl.RuleBaseT1(partitions, [rl.RuleSimple([0, 1, 2])])
    rows = [np.array([0.1 + 1e-17, 0.7]), np.array([0.3, 0.9 / 3]), np.array([0.7 / 3, 0.1])]
    # (a * b) * c differs from a * (b * c) in the last bit for these values
    truth = [[rows[0], rows[0], rows[0]], [rows[1]] * 3, [rows[2]] * 3]
    forward = (rows[0] * rows[1]) * rows[2]
    backward = rows[0] * (rows[1] * rows[2])
    assert not np.array_equal(forward, backward)
    assert same_bits(rl._slot_firing([base], truth, 2)[:, 0], forward)


@pytest.mark.parametrize('block', [1, 2, 3, 7, 64])
def test_slot_firing_does_not_depend_on_the_blocks_of_samples(block, monkeypatch):
    master = make_master(8, kind='t2', features=5, per_class=(3, 4))
    X = np.random.default_rng(3).normal(size=(50, 5)) * 2
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    expected = per_base_firing(master, X, truth)
    monkeypatch.setattr(rl, '_SLOT_BLOCK', block)
    assert same_bits(rl._slot_firing(master.rule_bases, truth, 50), expected)


def test_slot_firing_reads_the_memberships_only_and_returns_a_new_array():
    master = make_master(5, features=6)
    X = np.random.default_rng(1).normal(size=(40, 6))
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    before = [np.array(t, copy=True) for t in truth]
    first = rl._slot_firing(master.rule_bases, truth, 40)
    assert all(np.array_equal(a, b) for a, b in zip(before, truth))
    assert not any(np.shares_memory(first, t) for t in truth)
    single = rl.MasterRuleBase([rl.RuleBaseT1(master.antecedents, [rl.RuleSimple([0, -1, -1, -1, -1, -1])])])
    one = rl._slot_firing(single.rule_bases, truth, 40)
    assert one.shape == (40, 1) and not np.shares_memory(one, truth[0])
    one[:] = 5.0
    assert np.array_equal(truth[0], before[0])


@pytest.mark.parametrize('dtype', [np.float32, np.float16, np.int64, bool])
def test_terms_of_other_dtypes_are_multiplied_as_float64(dtype):
    master = make_master(12, features=4, max_conditions=3)
    rng = np.random.default_rng(2)
    n = 30
    base = [rng.random((3, n)) for _ in range(4)]
    truth = [(a * 3).astype(dtype) if dtype is np.int64 else (a > 0.5 if dtype is bool else a.astype(dtype)) for a in base]
    assert same_bits(master.compute_firing_strengths(rng.normal(size=(n, 4)), precomputed_truth=truth),
                     per_base_firing(master, np.zeros((n, 4)), truth))


def test_slot_firing_declines_what_it_does_not_cover():
    master = make_master(21, features=5)
    X = np.random.default_rng(0).normal(size=(10, 5))
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    bases = master.rule_bases
    assert rl._slot_firing(bases, None, 10) is None
    assert rl._slot_firing(bases, truth, 0) is None
    assert rl._slot_firing([], truth, 10) is None
    assert rl._slot_firing([rl.RuleBaseT1(master.antecedents, [])], truth, 10) is None
    assert rl._slot_firing(bases, truth[:-1], 10) is None or all(
        max(f for f, c in enumerate(rule.antecedents) if c >= 0) < 4 for base in bases for rule in base.rules)
    assert rl._slot_firing(bases, [t[:, :-1] for t in truth], 10) is None  # one sample too few
    assert rl._slot_firing(bases, [[row.tolist() for row in t] for t in truth], 10) is None  # rows that are lists
    assert rl._slot_firing(bases, [{i: row for i, row in enumerate(t)} for t in truth], 10) is None
    assert rl._slot_firing(bases, [t[:1] for t in truth], 10) is None  # a code without a term
    modified = make_master(21, features=5)
    modified.rule_bases[0].rules[0].modifiers = np.array([2.0, -1, -1, -1, -1])
    assert rl._slot_firing(modified.rule_bases, truth, 10) is None
    custom = make_master(21, features=5)
    custom.rule_bases[1].tnorm = lambda memberships, axis=1: np.prod(memberships, axis=axis)
    assert rl._slot_firing(custom.rule_bases, truth, 10) is None
    patched = make_master(21, features=5)
    patched.rule_bases[2].compute_rule_antecedent_memberships = lambda *args, **kwargs: np.ones((10, 5))
    assert rl._slot_firing(patched.rule_bases, truth, 10) is None
    odd = make_master(21, features=5)
    odd.rule_bases[0].rules[0].antecedents[[i for i, c in enumerate(odd.rule_bases[0].rules[0].antecedents) if c >= 0][0]] = 1.0
    assert rl._slot_firing(odd.rule_bases, truth, 10) is None
    gt2 = utils.construct_partitions(X, fs.FUZZY_SETS.gt2)
    assert rl._slot_firing([rl.RuleBaseGT2(gt2, [rl.RuleSimple([0, -1, -1, -1, -1])])], truth, 10) is None


def test_rules_that_the_kernel_declines_still_fire_through_the_rule_loop():
    X = np.random.default_rng(4).normal(size=(25, 5))
    for edit in ('modifiers', 'custom tnorm', 'string code', 'float code'):
        master = make_master(33, features=5, max_conditions=3)
        rule = master.rule_bases[0].rules[0]
        position = [i for i, c in enumerate(rule.antecedents) if c >= 0][0]
        if edit == 'modifiers':
            rule.modifiers = np.array([2.0] * 5)
        elif edit == 'custom tnorm':
            master.rule_bases[1].tnorm = lambda memberships, axis=1: np.prod(memberships, axis=axis) * 0.5
        elif edit == 'string code':
            rule.antecedents[position] = '1'
        else:
            rule.antecedents[position] = 1.0
        outcomes = []
        for call in (lambda: master.compute_firing_strengths(X), lambda: per_base_firing(master, X)):
            try:
                outcomes.append(('ok', call()))
            except Exception as error:  # the same error from both routes
                outcomes.append((type(error).__name__, str(error)))
        assert outcomes[0][0] == outcomes[1][0], edit
        if outcomes[0][0] == 'ok':
            assert same_bits(outcomes[0][1], outcomes[1][1]), edit
        else:
            assert outcomes[0][1] == outcomes[1][1], edit


def test_bool_and_numpy_integer_codes_of_a_dense_type2_base_fire_as_their_integers():
    X = np.random.default_rng(6).normal(size=(30, 5))
    for code in (np.int64(1), True, np.int32(1), 1):
        master = make_master(41, kind='t2', features=5, max_conditions=3)
        rule = master.rule_bases[0].rules[0]
        position = [i for i, c in enumerate(rule.antecedents) if c >= 0][0]
        reference = make_master(41, kind='t2', features=5, max_conditions=3)
        reference.rule_bases[0].rules[0].antecedents[position] = 1
        rule.antecedents[position] = code
        assert same_bits(master.compute_firing_strengths(X), reference.compute_firing_strengths(X)), repr(code)


def test_gather_entry_keeps_its_guards_and_answers_with_the_kernel():
    X = np.random.default_rng(9).normal(size=(12, 5))
    master = make_master(51, kind='t2', features=5)
    truth = rl.compute_antecedents_memberships(master.antecedents, X)
    assert same_bits(rl._gather_rule_firing(master.rule_bases, X, truth), per_base_firing(master, X, truth))
    assert rl._gather_rule_firing(make_master(51, kind='t1', features=5).rule_bases, X, truth) is None  # type 1: not its case
    assert rl._gather_rule_firing(make_master(51, kind='t2', fmt='sparse', features=5).rule_bases, X, truth) is None
    assert rl._gather_rule_firing(master.rule_bases, X[:0], truth) is None


def test_firing_from_truth_calls_the_gather_once_and_then_the_kernel(monkeypatch):
    calls = []
    original_gather, original_slot = rl._gather_rule_firing, rl._slot_firing
    monkeypatch.setattr(rl, '_gather_rule_firing', lambda *args: calls.append('gather') or original_gather(*args))
    monkeypatch.setattr(rl, '_slot_firing', lambda *args, **kwargs: calls.append('slot') or original_slot(*args, **kwargs))
    X = np.random.default_rng(1).normal(size=(10, 7))
    make_master(3, kind='t2').compute_firing_strengths(X)
    assert calls == ['gather', 'slot']  # the gather's own answer is the kernel's
    del calls[:]
    make_master(3, kind='t1').compute_firing_strengths(X)
    assert calls == ['gather', 'slot']
    del calls[:]
    make_master(3, kind='t1', fmt='sparse').compute_firing_strengths(X)
    assert calls == ['gather', 'slot']


def test_blocked_firing_and_one_piece_agree_through_the_kernel(monkeypatch):
    master = make_master(61, kind='t1', fmt='sparse', features=9, per_class=(6, 6, 6))
    X = np.random.default_rng(2).normal(size=(130, 9))
    whole = master.compute_firing_strengths(X)
    monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 4096)
    assert same_bits(master.compute_firing_strengths(X), whole)
    assert same_bits(whole, per_base_firing(master, X))


# --------------------------------------------------------------------------------------------------- RULES-06
def named_conditions(variable):
    """The text of every condition of ``variable`` by the list of all names, built independently of ``condition_label``."""
    terms = [term.name for term in variable.linguistic_variables]
    if not variable.ordinal and not variable.compound:
        return terms
    names = list(terms)
    size = variable._ordinal_size()
    for code in range(len(terms), size):
        operator, term = variable.condition(code)
        names.append({'at_least': 'at least ', 'at_most': 'at most '}[operator] + str(terms[term]))
    return names + [name for name, _ in variable.compound]


def label_variable(kind, terms):
    data = np.random.default_rng(terms).normal(size=(60, 2))
    variable = utils.construct_partitions(data, fs.FUZZY_SETS.t1, n_partitions=terms, detect_categorical=False)
    if kind == 'ordinal':
        return fs.enable_conditions(variable, True)[0]
    if kind == 'compound':
        return fs.enable_conditions(variable, None, {0: [('ends', [0, terms - 1]), ('middle', [1, 2])]})[0]
    if kind == 'both':
        return fs.enable_conditions(variable, True, {0: [('ends', [0, terms - 1])]})[0]
    return variable[0]


@pytest.mark.parametrize('kind', ['plain', 'ordinal', 'compound', 'both'])
@pytest.mark.parametrize('terms', [3, 4, 5])
def test_condition_label_equals_the_name_of_every_condition(kind, terms):
    variable = label_variable(kind, terms)
    names = named_conditions(variable)
    assert len(names) == fs.condition_count(variable)
    for code in range(len(names)):
        for typed in (code, np.int64(code), np.int32(code)):
            assert fs.condition_label(variable, typed) == names[code]
            assert type(fs.condition_label(variable, typed)) is type(names[code])
    # the codes the list of names takes from the end, or refuses
    for code in (-1, -len(names), len(names), len(names) + 3, -len(names) - 1):
        try:
            expected = ('ok', names[code])
        except IndexError as error:
            expected = ('IndexError', str(error))
        try:
            found = ('ok', fs.condition_label(variable, code))
        except IndexError as error:
            found = ('IndexError', str(error))
        assert found == expected, code


def test_condition_label_reads_one_term_and_not_the_whole_list(monkeypatch):
    variable = label_variable('plain', 5)
    ordinal = label_variable('both', 5)
    reads = []
    for owner in (fs.fuzzyVariable,):
        for method in ('linguistic_variable_names', 'condition_names'):
            original = getattr(owner, method)
            monkeypatch.setattr(owner, method, lambda self, _o=original, _m=method: reads.append(_m) or _o(self))
    for code in range(5):
        fs.condition_label(variable, code)
    for code in range(fs.condition_count(ordinal)):
        fs.condition_label(ordinal, code)
    assert reads == []
    assert fs.condition_label(variable, 2) == variable.linguistic_variables[2].name


def test_condition_label_follows_what_the_variable_or_a_subclass_replaces():
    plain = label_variable('plain', 3)
    plain.linguistic_variables[1].name = 'renamed later'
    assert fs.condition_label(plain, 1) == 'renamed later'
    plain.linguistic_variables.append(plain.linguistic_variables[0])
    assert fs.condition_label(plain, 3) == plain.linguistic_variables[0].name

    class Renaming(fs.fuzzyVariable):
        def linguistic_variable_names(self):
            return [f'sub-{term.name}' for term in self.linguistic_variables]
    sub = Renaming('s', label_variable('plain', 3).linguistic_variables)
    assert fs.condition_label(sub, 1) == f'sub-{sub.linguistic_variables[1].name}'

    own = label_variable('plain', 3)
    own.linguistic_variable_names = lambda: ['a', 'b', 'c']
    assert [fs.condition_label(own, code) for code in range(3)] == ['a', 'b', 'c']
    own_conditions = label_variable('ordinal', 3)
    own_conditions.condition_names = lambda: [f'c{code}' for code in range(20)]
    assert fs.condition_label(own_conditions, 7) == 'c7'

    class Duck:
        name = 'duck'

        def linguistic_variable_names(self):
            return ['p', 'q']
    assert fs.condition_label(Duck(), 1) == 'q'


@pytest.mark.parametrize('code', [1.0, '1', None, 2.5, np.float64(1.0), [0], (1,)])
def test_condition_label_of_codes_that_are_not_integers_goes_through_the_names(code):
    variable = label_variable('plain', 3)
    names = named_conditions(variable)
    try:
        expected = ('ok', names[code])
    except Exception as error:
        expected = (type(error).__name__, str(error))
    try:
        found = ('ok', fs.condition_label(variable, code))
    except Exception as error:
        found = (type(error).__name__, str(error))
    assert found == expected


def test_rule_text_over_ordinal_compound_and_interval_conditions_is_what_the_names_give():
    X = np.random.default_rng(5).normal(size=(80, 5))
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=4, detect_categorical=False)
    variables = fs.enable_conditions(variables, {1, 2}, {0: [('ends', [0, 3])], 3: [('low', [0, 1])]})
    widths = [fs.condition_count(variable) for variable in variables]
    rng = np.random.default_rng(6)
    for rule_format in ('dense', 'sparse'):
        for _ in range(40):
            codes = [int(rng.integers(0, widths[f])) if rng.random() < 0.6 else -1 for f in range(5)]
            rule = rl.SparseRule({f: c for f, c in enumerate(codes) if c >= 0}, 1, n_features=5) if rule_format == 'sparse' else rl.RuleSimple(codes, 1)
            expected = 'IF ' + (' AND '.join(f'{variables[f].name} IS {named_conditions(variables[f])[c]}' for f, c in enumerate(codes) if c >= 0)
                                or '(always)')
            assert rl.antecedent_text(rule, variables) == expected
            if any(c >= 0 for c in codes):
                assert rl.generate_rule_string(rule, variables, bootstrap_results=False).startswith(expected)


def test_a_tree_of_hundreds_of_interval_terms_prints_every_condition():
    from sklearn.tree import DecisionTreeClassifier
    from ex_fuzzy import rule_import
    X = np.random.default_rng(1).normal(size=(600, 6))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int) + (X[:, 3] > 1)
    model = rule_import.as_rule_classifier(DecisionTreeClassifier(max_leaf_nodes=120, random_state=0).fit(X, y))
    variables = model.rule_base.antecedents
    assert max(len(v.linguistic_variables) for v in variables) > 30
    for rule in model.rule_base.get_rules():
        expected = 'IF ' + ' AND '.join(f'{variables[f].name} IS {[t.name for t in variables[f].linguistic_variables][c]}'
                                        for f, c in enumerate(rule.antecedents) if c >= 0)
        assert rl.antecedent_text(rule, variables) == expected
