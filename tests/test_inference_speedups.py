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
