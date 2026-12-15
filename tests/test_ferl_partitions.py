"""Tests for the supervised MDLP fuzzy partitions."""

import numpy as np
import pytest

from ex_fuzzy import ferl_partitions as fp


def test_term_names():
    assert fp._term_name(0, 1) == 'all'
    assert [fp._term_name(k, 3) for k in range(3)] == ['low_0', 'med_1', 'high_2']
    assert fp._term_name(6, 7) == 'term_6'


def test_mdlp_cuts_between_classes():
    x = np.r_[np.linspace(0, 1, 30), np.linspace(2, 3, 30)]
    y = np.r_[np.zeros(30), np.ones(30)]
    assert fp.mdlp_cuts(x, y) == [pytest.approx(1.5)]


def test_mdlp_has_nothing_to_cut():
    # A single sample, samples of one class, and equal values that cannot be split.
    assert fp.mdlp_cuts([1.0], [0]) == []
    assert fp.mdlp_cuts(np.arange(6.0), [1] * 6) == []
    assert fp.mdlp_cuts([2.0, 2.0, 2.0, 2.0], [0, 1, 0, 1]) == []


def test_partitions_for_informative_constant_and_noisy_features():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(7), 20)
    informative = y + rng.uniform(0, 0.5, len(y))
    constant = np.full(len(y), 3.0)
    noise = rng.uniform(size=len(y))
    X = np.column_stack([informative, constant, noise])

    variables = fp.learn_partitions_mdlp(X, y)
    assert [variable.name for variable in variables] == ['feature_0', 'feature_1', 'feature_2']
    assert variables[0].linguistic_variable_names() == [f'term_{k}' for k in range(7)]
    # A constant feature keeps one set over a tiny non-empty domain.
    assert variables[1].linguistic_variable_names() == ['all']
    assert np.diff(variables[1][0].domain)[0] == pytest.approx(1e-6)
    # An uninformative feature is split at its median.
    assert len(variables[2]) == 2

    without_fallback = fp.learn_partitions_mdlp(X[:, 2:], y, fallback_median=False)
    assert without_fallback[0].linguistic_variable_names() == ['all']


# --- FERL-23: prefix counts, allowed positions only -------------------------------------------------------------

def _reference_mdlp_cuts(x, y):
    """The textbook form of the recursion: per feature a one-hot matrix, per segment a cumulative sum and the entropy of
    every position, positions between equal values masked out afterwards. Slow and independent of the code under test."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    classes, ys = np.unique(y[order], return_inverse=True)
    onehot = np.eye(len(classes))[ys]
    cuts = []

    def entropy(counts, n):
        p = counts / n[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            terms = np.where(counts > 0, p * np.log2(p), 0.0)
        return -terms.sum(axis=1)

    def recurse(lo, hi):
        m = hi - lo
        if m < 2:
            return
        seg = onehot[lo:hi]
        total = seg.sum(axis=0)
        k = int(np.count_nonzero(total))
        if k < 2:
            return
        nz = total[total > 0]
        base = float(-np.sum((nz / m) * np.log2(nz / m)))
        left = np.cumsum(seg, axis=0)[:-1]
        right = total - left
        nl = np.arange(1, m, dtype=float)
        nr = m - nl
        el, er = entropy(left, nl), entropy(right, nr)
        gain = base - (nl / m) * el - (nr / m) * er
        gain = np.where(xs[lo + 1:hi] != xs[lo:hi - 1], gain, -np.inf)
        j = int(np.argmax(gain))
        if gain[j] == -np.inf:
            return
        i = lo + j + 1
        k1, k2 = int(np.count_nonzero(left[j])), int(np.count_nonzero(right[j]))
        delta = np.log2(3 ** k - 2) - (k * base - k1 * el[j] - k2 * er[j])
        if gain[j] <= (np.log2(m - 1) + delta) / m:
            return
        cuts.append((xs[i - 1] + xs[i]) / 2.0)
        recurse(lo, i)
        recurse(i, hi)

    recurse(0, len(xs))
    return sorted(cuts)


def _mdlp_features():
    rng = np.random.default_rng(23)
    for n in (2, 3, 7, 40, 150, 600):
        for n_classes in (2, 3, 11):
            y = rng.integers(0, n_classes, size=n)
            signal = y + rng.normal(scale=0.35, size=n)
            yield rng.normal(size=n), y
            yield signal, y
            yield np.round(signal * 2) / 2, y                       # ties between different classes
            yield (signal > 1).astype(float), y                     # binary: one allowed position per segment
            yield np.sort(rng.normal(size=n)), np.sort(y)           # classes in blocks
        yield np.full(n, 1.5), rng.integers(0, 3, size=n)           # constant
        yield rng.normal(size=n), np.full(n, 2)                     # one class


def test_mdlp_cuts_equal_the_textbook_recursion_bit_for_bit():
    cases = list(_mdlp_features())
    with_cuts = 0
    for x, y in cases:
        cuts = fp.mdlp_cuts(x, y)
        assert cuts == _reference_mdlp_cuts(x, y)
        with_cuts += bool(cuts)
    assert with_cuts > len(cases) // 3                              # the comparison is not one of empty lists


def test_mdlp_cuts_take_the_first_of_equal_gains():
    # A palindromic class sequence: the cuts after the first and before the last block have exactly the same gain.
    for outer, inner in ((20, 40), (35, 25), (12, 60), (50, 50)):
        y = np.r_[np.zeros(outer), np.ones(inner), np.zeros(outer)].astype(int)
        x = np.arange(len(y), dtype=float)
        assert fp.mdlp_cuts(x, y) == _reference_mdlp_cuts(x, y)
        assert fp.mdlp_cuts(x, y)[0] == outer - 0.5
    # Mirror images whose two best cuts have the same gain and lead to different cuts afterwards: the first one wins.
    for blocks, expected in (([(3, 49), (1, 1), (0, 49)], [48.5]),
                             ([(2, 5), (1, 22), (0, 1), (2, 22), (3, 5)], [4.5, 26.5, 49.5]),
                             ([(1, 24), (3, 6), (1, 15), (3, 13), (0, 12), (3, 13), (1, 15), (3, 6), (1, 24)],
                              [23.5, 29.5, 44.5, 57.5, 69.5, 82.5])):
        y = np.concatenate([np.full(size, label) for label, size in blocks])
        x = np.arange(len(y), dtype=float)
        assert fp.mdlp_cuts(x, y) == _reference_mdlp_cuts(x, y) == expected
    # Equal gains where only the second of two allowed positions can be reached after ties in x.
    x = np.r_[np.zeros(30), np.ones(30), np.full(30, 2.0), np.full(30, 3.0)]
    y = np.r_[np.zeros(30), np.ones(30), np.ones(30), np.zeros(30)].astype(int)
    assert fp.mdlp_cuts(x, y) == _reference_mdlp_cuts(x, y) == [0.5, 2.5]


def test_mdlp_never_cuts_between_equal_values():
    x = np.repeat(np.arange(6.0), 25)
    y = (np.arange(150) % 7 < 3).astype(int)                        # classes mixed inside every value
    cuts = fp.mdlp_cuts(x, y)
    assert cuts == _reference_mdlp_cuts(x, y)
    assert all(cut % 1 == 0.5 for cut in cuts)                      # only midpoints of neighbouring distinct values


def test_row_entropy_does_not_depend_on_the_other_rows():
    # The new recursion evaluates the entropy on the allowed rows only; that equals the full computation row by row only
    # if NumPy sums a row of the term matrix the same way whatever else is in the matrix (checked here against NumPy).
    rng = np.random.default_rng(5)
    for n_classes in (2, 3, 7, 8, 9, 16, 17, 40, 130):
        counts = rng.integers(0, 6, size=(300, n_classes)).astype(float)
        counts[counts.sum(axis=1) == 0, 0] = 1.0
        n = counts.sum(axis=1)
        everything = fp._entropy_rows(counts, n)
        chosen = np.sort(rng.choice(300, size=57, replace=False))
        assert np.array_equal(fp._entropy_rows(counts[chosen], n[chosen]), everything[chosen])
        assert np.array_equal(fp._entropy_rows(counts[chosen[:1]], n[chosen[:1]]), everything[chosen[:1]])


def test_learn_partitions_mdlp_equals_the_feature_by_feature_form(monkeypatch):
    rng = np.random.default_rng(9)
    y = np.array(['a', 'bb', 'c'])[rng.integers(0, 3, size=240)]
    X = rng.normal(size=(240, 6))
    X[:, 0] += (y == 'bb') * 1.5
    X[:, 1] = np.round(X[:, 1] * 2)
    X[:, 2] = (X[:, 2] > 0)
    X[:, 3] = 4.0
    X[:, 4] += (y == 'c') * 2.0

    variables = fp.learn_partitions_mdlp(X, y, overlap_frac=0.6)
    for j, variable in enumerate(variables):
        col = X[:, j]
        cuts = _reference_mdlp_cuts(col, y)
        if not cuts and col.max() > col.min():
            cuts = [float(np.median(col))]
        expected = fp.cuts_to_trapezoids(cuts, float(col.min()), float(col.max()), overlap_frac=0.6)
        assert [s.membership_parameters for s in variable] == [s.membership_parameters for s in expected]
        assert [s.name for s in variable] == [s.name for s in expected]

    # The labels do not depend on the feature: they are encoded once for the whole matrix.
    calls = []
    encode = fp._encode_labels
    monkeypatch.setattr(fp, '_encode_labels', lambda *args: calls.append(1) or encode(*args))
    fp.learn_partitions_mdlp(X, y)
    assert len(calls) == 1


def test_mdlp_labels_and_matrix_edges():
    # Labels longer than the data are read only as far as the data goes, like the first n rows of the old per-feature form.
    x = np.r_[np.zeros(30), np.ones(30)]
    y = np.r_[np.zeros(30), np.ones(30), np.arange(5)].astype(int)
    assert fp.mdlp_cuts(x, y) == [0.5]
    with pytest.raises(IndexError):
        fp.mdlp_cuts(x, y[:40])
    assert fp.learn_partitions_mdlp(np.zeros((8, 0)), np.zeros(8, dtype=int)) == []
    assert fp.mdlp_cuts(np.zeros(0), np.zeros(0, dtype=int)) == []
