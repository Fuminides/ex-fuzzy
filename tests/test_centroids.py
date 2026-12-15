import numpy as np
import math

import pytest

import sys
sys.path.append('../ex_fuzzy/')

import ex_fuzzy as ex_fuzzy

centroid = ex_fuzzy.centroid


def _brute_force_iv_centroid(z, memberships):
    '''Centroid bounds of an IV fuzzy set by trying every switch point.'''
    lower, upper = memberships[:, 0], memberships[:, 1]
    left, right = [], []
    for k in range(len(z) + 1):
        weights_left = np.r_[upper[:k], lower[k:]]
        weights_right = np.r_[lower[:k], upper[k:]]
        if weights_left.sum() > 0:
            left.append(z @ weights_left / weights_left.sum())
        if weights_right.sum() > 0:
            right.append(z @ weights_right / weights_right.sum())
    return min(left), max(right)


def test_t2_centroid():
    '''
    Tests that fuzzy t2 (iv) centroids compute correctly.

    The set is symmetric around 0.5, so its centroid is an interval centred at 0.5
    whose width comes from the footprint of uncertainty.
    '''
    trial_fs = ex_fuzzy.fuzzy_sets.IVFS('trial', [0.35, 0.4, 0.6, 0.65], [0.25 ,0.4, 0.6, 0.75], [0,1], lower_height=0.8)
    z = np.arange(0, 1, 0.001)
    left, right = ex_fuzzy.centroid.compute_centroid_iv(z, trial_fs(z))
    assert left < 0.5 < right
    assert math.isclose(left + right, 1.0, abs_tol=0.01), 'T2 centroid is not symmetric'
    np.testing.assert_allclose((left, right), _brute_force_iv_centroid(z, trial_fs(z)))


def test_t2_centroid_centroids():
    '''
    Tests that the left and right components of a fuzzy t2 (iv) centroid are computed correctly.
    '''
    trial_fs = ex_fuzzy.fuzzy_sets.IVFS('trial', [0.35, 0.4, 0.6, 0.65], [0.25 ,0.4, 0.6, 0.75], [0,1], lower_height=0.8)
    z = np.arange(0, 1, 0.001)
    left, right = _brute_force_iv_centroid(z, trial_fs(z))
    assert math.isclose(ex_fuzzy.centroid.compute_centroid_t2_r(z, trial_fs(z)), right), 'T2 centroid right not correctly computed'
    assert math.isclose(ex_fuzzy.centroid.compute_centroid_t2_l(z, trial_fs(z)), left), 'T2 centroid left not correctly computed'


def test_center_of_masses_is_the_weighted_mean():
    assert centroid.center_of_masses(np.array([1.0, 3.0]), np.array([1.0, 3.0])) == pytest.approx(2.5)


def test_iv_centroid_matches_exhaustive_switch_point_search():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = rng.integers(2, 20)
        z = np.sort(rng.uniform(-3, 5, n))
        upper = rng.uniform(0.05, 1, n)
        memberships = np.stack([upper * rng.uniform(0, 1, n), upper], axis=1)

        expected = _brute_force_iv_centroid(z, memberships)
        np.testing.assert_allclose(centroid.compute_centroid_iv(z, memberships.copy()), expected)


def test_iv_centroid_of_a_wide_footprint_is_an_interval():
    z = np.linspace(0, 1, 11)
    upper = np.clip(1 - np.abs(z - 0.5) * 2, 0, 1)
    memberships = np.stack([upper * 0.5, upper], axis=1)

    left, right = centroid.compute_centroid_iv(z, memberships)
    assert left < 0.5 < right
    assert left == pytest.approx(0.44285714)
    assert right == pytest.approx(0.55714286)


def test_iv_centroid_when_the_centroid_is_left_of_every_point():
    # All the mass sits on the first point, so no referencial value lies below the centroid estimate.
    z = np.array([1.0, 2.0])
    memberships = np.array([[1.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(centroid.compute_centroid_iv(z, memberships.copy()), [1.0, 1.0])


def test_iv_centroid_of_an_empty_set_is_undefined():
    z = np.linspace(0, 1, 5)
    assert np.isnan(centroid.compute_centroid_t2_l(z, np.zeros((5, 2))))
    assert np.isnan(centroid.compute_centroid_t2_r(z, np.zeros((5, 2))))


def test_consequent_centroid_matches_exhaustive_switch_point_search():
    antecedents = np.array([[0.2, 0.5], [0.1, 0.9], [0.0, 0.3]])
    centroids = np.array([[0.1, 0.2], [0.4, 0.6], [0.8, 0.9]])

    left, right = centroid.consequent_centroid(antecedents.copy(), centroids)
    assert left == pytest.approx(_brute_force_iv_centroid(centroids[:, 0], antecedents)[0])
    assert right == pytest.approx(_brute_force_iv_centroid(centroids[:, 1], antecedents)[1])


def test_consequent_centroid_without_firing_rules_is_zero():
    centroids = np.array([[0.1, 0.2], [0.4, 0.6], [0.8, 0.9]])
    np.testing.assert_array_equal(centroid.consequent_centroid(np.zeros((3, 2)), centroids), [0.0, 0.0])


def test_consequent_centroid_below_every_rule_centroid():
    # The first estimate lies below every consequent centroid, which exercises the empty switch point search.
    antecedents = np.array([[1.0, 1.0], [0.0, 0.0]])
    centroids = np.array([[0.5, 0.5], [0.9, 0.9]])
    np.testing.assert_allclose(centroid.consequent_centroid(antecedents.copy(), centroids), [0.5, 0.5])


# ---------------------------------------------------------------------------------------------------------------
# REG-23: the Karnik-Mendel end points are exact for any order of the centroids and always terminate.
# ---------------------------------------------------------------------------------------------------------------

import contextlib
import itertools
import signal
import time


class _TookTooLong(Exception):
    pass


@contextlib.contextmanager
def _within(seconds):
    '''Turns a call that does not return into a failure (the old iteration looped for ever).'''
    def raise_timeout(signum, frame):
        raise _TookTooLong(f'no result within {seconds} s')

    previous = signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _corner_bounds(z, lower, upper):
    '''Smallest and largest weighted mean over the 2^M corners of the box of weights [lower, upper]: the optimum of a
    linear-fractional function over a box is at a corner. Corners with weights summing to zero are skipped.'''
    values = []
    for pick in itertools.product((0, 1), repeat=len(z)):
        weights = np.where(np.array(pick, dtype=bool), upper, lower)
        if weights.sum() > 0:
            values.append(z @ weights / weights.sum())
    return min(values), max(values)


def _random_rule_base(rng, n_rules):
    '''Rule memberships (lower, upper) and centroids with repeats, in no order, zero lowers and zero uppers.'''
    upper = rng.uniform(0.05, 1, n_rules) * (rng.uniform(size=n_rules) < 0.75)
    lower = upper * rng.uniform(0, 1, n_rules) * (rng.uniform(size=n_rules) < 0.5)
    memberships = np.stack([lower, upper], axis=1)
    palette = rng.uniform(0, 2, rng.integers(1, 5))
    centroids = np.stack([rng.choice(palette, n_rules), rng.choice(palette, n_rules)], axis=1)
    return memberships, centroids


@pytest.mark.parametrize('seed', range(6))
def test_consequent_centroid_matches_the_corners_of_the_weight_box(seed):
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(60):
        n_rules = int(rng.integers(1, 11))
        memberships, centroids = _random_rule_base(rng, n_rules)
        if memberships[:, 1].sum() == 0:
            continue
        with _within(2):
            left, right = centroid.consequent_centroid(memberships, centroids)
        expected_left = _corner_bounds(centroids[:, 0], memberships[:, 0], memberships[:, 1])[0]
        expected_right = _corner_bounds(centroids[:, 1], memberships[:, 0], memberships[:, 1])[1]
        assert np.isclose(left, expected_left, rtol=1e-10, atol=1e-12), (memberships, centroids)
        assert np.isclose(right, expected_right, rtol=1e-10, atol=1e-12), (memberships, centroids)
        checked += 1
    assert checked > 30


def test_consequent_centroid_with_the_estimate_cycle_of_the_audit():
    # Unsorted centroids and rules with a zero lower firing: the old iteration went 0.803, 0.0, 0.668, 0.803, ...
    centroids = np.array([1.3448, 0.293, 0.293, 0.803, 0.293, 0.803])
    memberships = np.array([[0.0, 0.1], [0.0, 0.0], [0.0, 0.2], [0.05, 0.4], [0.0, 0.0], [0.0, 0.3]])
    with _within(2):
        right = centroid.consequent_centroid_r(memberships, centroids)
        left = centroid.consequent_centroid_l(memberships, centroids)
    expected = _corner_bounds(centroids, memberships[:, 0], memberships[:, 1])
    assert left == pytest.approx(expected[0], rel=1e-12)
    assert right == pytest.approx(expected[1], rel=1e-12)


def test_consequent_centroid_with_a_single_rule_is_its_centroid():
    with _within(2):
        result = centroid.consequent_centroid(np.array([[0.0, 0.7]]), np.array([[0.3, 0.9]]))
    np.testing.assert_allclose(result, [0.3, 0.9])


def test_consequent_centroid_with_equal_centroids_is_that_centroid():
    memberships = np.array([[0.1, 0.4], [0.0, 0.9], [0.0, 0.2]])
    with _within(2):
        result = centroid.consequent_centroid(memberships, np.full((3, 2), 0.625))
    np.testing.assert_allclose(result, [0.625, 0.625])


def test_consequent_centroid_when_only_some_rules_fire_ignores_the_others():
    memberships = np.array([[0.0, 0.0], [0.2, 0.6], [0.0, 0.0], [0.0, 0.3]])
    centroids = np.array([[9.0, 9.0], [0.2, 0.3], [-5.0, -5.0], [0.8, 0.9]])
    with _within(2):
        left, right = centroid.consequent_centroid(memberships, centroids)
    firing = [1, 3]
    assert left == pytest.approx(_corner_bounds(centroids[firing, 0], memberships[firing, 0], memberships[firing, 1])[0])
    assert right == pytest.approx(_corner_bounds(centroids[firing, 1], memberships[firing, 0], memberships[firing, 1])[1])


def test_consequent_centroid_when_nothing_fires_is_zero_for_any_number_of_rules():
    # The convention callers rely on (forward = mean of the two end points stays finite).
    for n_rules in (1, 2, 7):
        with _within(2):
            result = centroid.consequent_centroid(np.zeros((n_rules, 2)), np.full((n_rules, 2), 0.5))
        np.testing.assert_array_equal(result, [0.0, 0.0])


def test_consequent_centroid_does_not_modify_its_inputs():
    rng = np.random.default_rng(11)
    memberships, centroids = _random_rule_base(rng, 8)
    memberships[0, 1] = 0.5
    memberships_before, centroids_before = memberships.copy(), centroids.copy()
    centroid.consequent_centroid(memberships, centroids)
    centroid.consequent_centroid_l(memberships, centroids[:, 0])
    centroid.consequent_centroid_r(memberships, centroids[:, 1])
    np.testing.assert_array_equal(memberships, memberships_before)
    np.testing.assert_array_equal(centroids, centroids_before)


def test_consequent_centroid_does_not_depend_on_the_order_of_the_rules():
    rng = np.random.default_rng(5)
    memberships, centroids = _random_rule_base(rng, 9)
    memberships[2, 1] = 0.6
    reference = centroid.consequent_centroid(memberships, centroids)
    for _ in range(5):
        order = rng.permutation(9)
        np.testing.assert_allclose(centroid.consequent_centroid(memberships[order], centroids[order]), reference,
                                   rtol=1e-12)


def _audit_rule_base(n_samples=300):
    '''The audit's probe: a Type-2 rule base with 12 random rules over quantile partitions (cycled before the fix).'''
    from ex_fuzzy import fuzzy_sets as fs, rules, utils

    rng = np.random.default_rng(0)
    d, n_rules = 6, 12
    X = rng.uniform(size=(n_samples, d))
    y = X[:, 0] + X[:, 1] * X[:, 2]
    antecedents = utils.construct_partitions(X, fz_type_studied=fs.FUZZY_SETS.t2, n_partitions=3)
    consequent = utils.construct_partitions(y.reshape(-1, 1), fz_type_studied=fs.FUZZY_SETS.t2, n_partitions=3)[0]
    rule_list = [rules.RuleSimple([int(v) for v in np.where(rng.uniform(size=d) < 0.4, rng.integers(0, 3, d), -1)],
                                  consequent=int(rng.integers(0, 3))) for _ in range(n_rules)]
    rule_list = [r for r in rule_list if any(a >= 0 for a in r.antecedents)]
    return rules.RuleBaseT2(antecedents, rule_list, consequent=consequent), X


def test_the_audit_probe_returns_for_every_sample_and_matches_the_corners():
    base, X = _audit_rule_base()
    fired = base.compute_rule_antecedent_memberships(X)
    assert (fired[:, :, 0] == 0).any(), 'the probe needs rules with a zero lower firing'
    centroids = base.consequent_centroids_rules
    assert not np.all(np.diff(centroids[:, 1]) >= 0), 'the probe needs rule centroids out of order'
    start = time.perf_counter()
    for sample in range(len(X)):
        with _within(1):
            left, right = centroid.consequent_centroid(fired[sample], centroids)
        if sample < 25 and fired[sample, :, 1].sum() > 0:
            assert left == pytest.approx(_corner_bounds(centroids[:, 0], fired[sample, :, 0], fired[sample, :, 1])[0])
            assert right == pytest.approx(_corner_bounds(centroids[:, 1], fired[sample, :, 0], fired[sample, :, 1])[1])
    assert time.perf_counter() - start < 1.0 * len(X)


def test_rulebase_t2_inference_returns_finite_ordered_intervals():
    base, X = _audit_rule_base(n_samples=120)
    with _within(30):
        interval = base.inference(X)
        output = base.forward(X)
    assert interval.shape == (120, 2)
    assert np.all(np.isfinite(interval)) and np.all(np.isfinite(output))
    assert np.all(interval[:, 0] <= interval[:, 1] + 1e-12)
    np.testing.assert_allclose(output, interval.mean(axis=1))


def test_iv_centroid_of_a_set_whose_lower_membership_is_zero_on_its_only_support_point():
    # The old iteration reached 0 / 0 on the right end point and then compared NaN with NaN for ever.
    with _within(2):
        left = centroid.compute_centroid_t2_l(np.array([2.5]), np.array([[0.0, 0.16]]))
        right = centroid.compute_centroid_t2_r(np.array([2.5]), np.array([[0.0, 0.16]]))
    assert left == 2.5 and right == 2.5


@pytest.mark.parametrize('seed', range(4))
def test_iv_centroid_matches_the_corners_with_zero_lower_memberships_and_unsorted_points(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(40):
        n = int(rng.integers(1, 11))
        z = rng.uniform(-3, 5, n)
        upper = rng.uniform(0.05, 1, n) * (rng.uniform(size=n) < 0.7)
        if upper.sum() == 0:
            continue
        lower = upper * rng.uniform(0, 1, n) * (rng.uniform(size=n) < 0.5)
        memberships = np.stack([lower, upper], axis=1)
        with _within(2):
            left, right = centroid.compute_centroid_iv(z, memberships)
        expected = _corner_bounds(z, lower, upper)
        assert left == pytest.approx(expected[0], rel=1e-10, abs=1e-12)
        assert right == pytest.approx(expected[1], rel=1e-10, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# REG-25: the two end points of an IV centroid share their sort and products; the numbers are the same.
# ---------------------------------------------------------------------------------------------------------------

def _exact_end_points(z, lower, upper):
    '''The end points as the textbook sums, one switch point at a time: the weights of the first k sorted points
    added from the left, the others from the right (the order of a cumulative sum), each as plain Python floats.'''
    order = sorted(range(len(z)), key=lambda i: (z[i], i))
    zs, lo, up = [float(z[i]) for i in order], [float(lower[i]) for i in order], [float(upper[i]) for i in order]
    n = len(zs)
    ends = []
    for head, tail in ((up, lo), (lo, up)):          # left end point, then right end point
        head_z, head_w, tail_z, tail_w = [0.0], [0.0], [0.0], [0.0]
        for i in range(n):
            head_z.append(head_z[-1] + head[i] * zs[i])
            head_w.append(head_w[-1] + head[i])
        tail_z, tail_w = [0.0] * (n + 1), [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            tail_z[i] = tail_z[i + 1] + tail[i] * zs[i]
            tail_w[i] = tail_w[i + 1] + tail[i]
        values = [(head_z[k] + tail_z[k]) / (head_w[k] + tail_w[k]) for k in range(n + 1) if head_w[k] + tail_w[k] > 0]
        ends.append(min(values) if len(ends) == 0 else max(values))
    return np.array(ends)


def _grid_case(rng, n, kind):
    z = np.sort(rng.uniform(-3, 5, n))
    upper = rng.uniform(0.05, 1, n)
    lower = upper * rng.uniform(0, 1, n)
    if kind == 'ties':
        z = np.sort(np.round(z * 2) / 2)
    elif kind == 'flat':
        upper, lower = np.full(n, 0.6), np.full(n, 0.3)
    elif kind == 'zero-lower':
        lower = np.zeros(n)
        upper = upper * (rng.uniform(size=n) < 0.6)
        upper[n // 2] = 0.4
    elif kind == 'unsorted':
        z = rng.permutation(z)
    return z, np.stack([lower, upper], axis=1)


@pytest.mark.parametrize('kind', ['smooth', 'ties', 'flat', 'zero-lower', 'unsorted'])
@pytest.mark.parametrize('n', [2, 20, 150, 700])
def test_iv_centroid_is_the_exact_switch_point_sum_bit_for_bit(n, kind):
    z, memberships = _grid_case(np.random.default_rng(n), n, kind)
    expected = _exact_end_points(z, memberships[:, 0], memberships[:, 1])
    assert centroid.compute_centroid_iv(z, memberships).tobytes() == expected.tobytes()
    assert centroid.compute_centroid_t2_l(z, memberships) == expected[0]
    assert centroid.compute_centroid_t2_r(z, memberships) == expected[1]


@pytest.mark.parametrize('kind', ['smooth', 'ties', 'flat', 'zero-lower', 'unsorted'])
def test_iv_centroid_is_its_two_end_points_computed_alone(kind):
    z, memberships = _grid_case(np.random.default_rng(3), 60, kind)
    both = centroid.compute_centroid_iv(z, memberships)
    alone = np.array([centroid.compute_centroid_t2_l(z, memberships), centroid.compute_centroid_t2_r(z, memberships)])
    assert both.tobytes() == alone.tobytes()


def test_iv_centroid_of_an_empty_set_or_without_upper_weights_keeps_its_conventions():
    z = np.linspace(0, 1, 6)
    assert np.isnan(centroid.compute_centroid_iv(z, np.zeros((6, 2)))).all()
    # No upper weight but a non-zero mean (negative lower weights): not an empty set, and nothing fires.
    np.testing.assert_array_equal(centroid.compute_centroid_iv(z, np.array([[-0.2, 0.0]] * 6)), [0.0, 0.0])
    assert centroid.compute_centroid_iv(z, np.stack([np.zeros(6), np.eye(6)[2] * 0.3], axis=1)).tolist() == [z[2], z[2]]


def test_a_grid_that_is_increasing_keeps_its_arrays_and_any_other_is_sorted_stably():
    rng = np.random.default_rng(0)
    z = np.array([0.0, 1.0, 1.0, 2.0, 5.0])
    lower, upper = rng.uniform(size=5), rng.uniform(size=5)
    sorted_z, sorted_lower, sorted_upper = centroid._sorted_by_centroid(z, lower, upper, True)
    assert sorted_z is z and sorted_lower is lower and sorted_upper is upper
    shuffled = np.array([2.0, 1.0, 0.0, 1.0, 5.0])
    got = centroid._sorted_by_centroid(shuffled, lower, upper, True)
    order = np.argsort(shuffled, kind='stable')
    for found, expected in zip(got, (shuffled[order], lower[order], upper[order])):
        assert found.tobytes() == expected.tobytes()
    unchecked = centroid._sorted_by_centroid(z, lower, upper, False)
    assert unchecked[0] is not z and unchecked[0].tobytes() == z.tobytes()
    # NaN is not >= anything: it takes the sort, which puts it last.
    with_nan = np.array([0.0, np.nan, 1.0, 2.0, 3.0])
    assert centroid._sorted_by_centroid(with_nan, lower, upper, True)[0].tobytes() == with_nan[
        np.argsort(with_nan, kind='stable')].tobytes()
    # Vectors of different lengths are cut by the permutation, as they always were.
    short = centroid._sorted_by_centroid(z[:3], lower, upper, True)
    assert short[1].shape == (3,) and short[1].tobytes() == lower[:3].tobytes()


def test_iv_centroid_does_not_modify_its_inputs():
    z, memberships = _grid_case(np.random.default_rng(8), 40, 'smooth')
    z_before, memberships_before = z.copy(), memberships.copy()
    centroid.compute_centroid_iv(z, memberships)
    centroid.compute_centroid_t2_l(z, memberships)
    centroid.compute_centroid_t2_r(z, memberships)
    assert z.tobytes() == z_before.tobytes() and memberships.tobytes() == memberships_before.tobytes()
