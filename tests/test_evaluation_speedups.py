"""
Tests of the exact speed-ups of the evaluation and statistics modules (bootstrap and permutation validation of
rules, pattern stability, conformal prediction, loading printed rule bases, rule tables).

Each class pins one change against a slow computation written here, so the test still means something when the
code it replaced is gone. The old and the new code were also compared bit for bit on many models and seeds,
including the state of NumPy's global generator.
"""
import copy

import numpy as np
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import bootstrapping_test as bt
from ex_fuzzy import eval_rules as evr
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import permutation_test as pt
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


def _fit(fuzzy_type, seed=0, n_rules=6):
    X, y = load_iris(return_X_y=True)
    for trial in range(seed, seed + 10):  # a seed whose rule base has more than one rule
        clf = evf.BaseFuzzyRulesClassifier(nRules=n_rules, nAnts=2, fuzzy_type=fuzzy_type, verbose=False)
        clf.fit(X[::2], y[::2], n_gen=4, pop_size=12, random_state=trial)
        if len(clf.rule_base.get_rules()) > 1:
            return clf, X[1::2], y[1::2]
    raise AssertionError("no fit with several rules")


@pytest.fixture(scope='module', params=[fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2], ids=['t1', 't2'])
def fitted(request):
    return _fit(request.param)


def _states_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


class TestBootstrapIntervals:
    """EVAL-05: the bootstrap statistics fire the model once, not once per draw."""

    def test_the_indexes_are_the_draws_of_generate_bootstrap_samples(self):
        X = np.arange(40.0).reshape(20, 2)
        y = np.arange(20) % 3
        np.random.seed(5)
        samples = bt.generate_bootstrap_samples(X, y, 4)
        state = np.random.get_state()
        np.random.seed(5)
        indexes = list(bt.bootstrap_indices(20, 4))
        assert _states_equal(np.random.get_state(), state)
        assert len(indexes) == 4
        for (X_sample, y_sample), idx in zip(samples, indexes):
            assert np.array_equal(X_sample, X[idx]) and np.array_equal(y_sample, y[idx])

    @pytest.mark.parametrize('draws', [1, 5])
    def test_support_and_confidence_equal_the_recomputation_on_each_resample(self, fitted, draws):
        clf, Xv, yv = fitted
        evaluator = evr.evalRuleBase(clf.rule_base, Xv, yv)
        np.random.seed(11)
        idxs = [np.random.choice(len(Xv), len(Xv), replace=True) for _ in range(draws)]
        # Every draw fired and reduced on its own resampled copy of the data.
        slow_support = np.array([evaluator.compute_pattern_support(Xv[idx], yv[idx]) for idx in idxs])
        slow_confidence = np.array([evaluator.compute_pattern_confidence(Xv[idx], yv[idx]) for idx in idxs])

        np.random.seed(11)
        support = evaluator.bootstrap_support_rules(Xv, yv, draws)
        state_after_support = np.random.get_state()
        np.random.seed(11)
        confidence = evaluator.bootstrap_confidence_rules(Xv, yv, draws)

        assert np.array_equal(support, slow_support)
        assert np.array_equal(confidence, slow_confidence)
        # The same draws leave the global generator where the sampling of the copies left it.
        np.random.seed(11)
        for _ in range(draws):
            np.random.choice(len(Xv), len(Xv), replace=True)
        assert _states_equal(state_after_support, np.random.get_state())

    def test_the_model_is_fired_once_and_no_copy_of_the_data_is_resampled(self, fitted, monkeypatch):
        clf, Xv, yv = fitted
        evaluator = evr.evalRuleBase(clf.rule_base, Xv, yv)
        calls = []
        original = rl.MasterRuleBase.compute_firing_strengths

        def counting(self, *args, **kwargs):
            calls.append(1)
            return original(self, *args, **kwargs)

        def forbidden(*args, **kwargs):
            raise AssertionError('the resampled copies of the data are not needed')

        monkeypatch.setattr(rl.MasterRuleBase, 'compute_firing_strengths', counting)
        monkeypatch.setattr(bt, 'generate_bootstrap_samples', forbidden)
        np.random.seed(0)
        evaluator.bootstrap_support_confinterval(Xv, yv, 7)
        assert len(calls) == 1
        calls.clear()
        evaluator.bootstrap_confidence_confinterval(Xv, yv, 7)
        assert len(calls) == 1

    def test_stored_memberships_keep_the_draw_by_draw_path(self, fitted):
        # With memberships stored on the evaluator the firing never follows the resampled rows; that is kept.
        clf, Xv, yv = fitted
        truth = rl.compute_antecedents_memberships(clf.rule_base.antecedents, Xv)
        evaluator = evr.evalRuleBase(clf.rule_base, Xv, yv, precomputed_truth=truth)
        np.random.seed(2)
        idxs = [np.random.choice(len(Xv), len(Xv), replace=True) for _ in range(3)]
        slow = np.array([evaluator.compute_pattern_support(Xv[idx], yv[idx]) for idx in idxs])
        slow_confidence = np.array([evaluator.compute_pattern_confidence(Xv[idx], yv[idx]) for idx in idxs])
        np.random.seed(2)
        assert np.array_equal(evaluator.bootstrap_support_rules(Xv, yv, 3), slow)
        np.random.seed(2)
        assert np.array_equal(evaluator.bootstrap_confidence_rules(Xv, yv, 3), slow_confidence)

    def test_float32_data_and_labels_that_miss_a_class(self, fitted):
        clf, Xv, yv = fitted
        keep = yv != 2
        X32, y2 = Xv[keep].astype(np.float32), yv[keep]
        evaluator = evr.evalRuleBase(clf.rule_base, X32, y2)
        np.random.seed(4)
        idxs = [np.random.choice(len(X32), len(X32), replace=True) for _ in range(3)]
        slow = np.array([evaluator.compute_pattern_confidence(X32[idx], y2[idx]) for idx in idxs])
        np.random.seed(4)
        assert np.array_equal(evaluator.bootstrap_confidence_rules(X32, y2, 3), slow)


# ---------------------------------------------------------------------------------------------- permutation tests
class _Predicts:
    """A classifier stub that predicts what it was given, and counts its calls."""

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return self.predictions


def _hand_rule_base(fuzzy_type, ordinal=False, seed=0):
    """A rule base by hand on random data: a rule per class, a second rule of class 1, a rule without conditions
    (which fires on nothing), and (ordinal) rules with an ``at least`` condition; scored on its data."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(90, 4))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 2] + 0.3 * rng.normal(size=90), [-0.4, 0.4])
    partitions = utils.construct_partitions(X, fuzzy_type)
    codes = [[[0, -1, 0, -1]], [[-1, 1, 1, -1], [1, 1, -1, -1], [-1, -1, -1, -1]], [[-1, -1, 2, 2]]]
    if ordinal:
        partitions = fs.enable_ordinal_conditions(partitions)
        extra = fs.condition_count(partitions[0])
        codes[0].append([extra - 1, -1, -1, 0])
        codes[2].append([-1, extra - 2, -1, -1])
    base_class = {fs.FUZZY_SETS.t1: rl.RuleBaseT1, fs.FUZZY_SETS.t2: rl.RuleBaseT2,
                  fs.FUZZY_SETS.gt2: rl.RuleBaseGT2}[fuzzy_type]
    master = rl.MasterRuleBase([base_class(partitions, [rl.RuleSimple(c) for c in cs]) for cs in codes])
    evr.evalRuleBase(master, X, y).add_full_evaluation()
    return master, X, y


HAND_BASES = [('t1', fs.FUZZY_SETS.t1, False), ('t2', fs.FUZZY_SETS.t2, False), ('gt2', fs.FUZZY_SETS.gt2, False),
              ('ordinal', fs.FUZZY_SETS.t1, True)]


@pytest.fixture(scope='module', params=HAND_BASES, ids=[name for name, _, _ in HAND_BASES])
def hand(request):
    _, fuzzy_type, ordinal = request.param
    return _hand_rule_base(fuzzy_type, ordinal)


def _slow_p_value(error_rates, og_error_rate):
    return (np.sum(np.asarray(error_rates) <= og_error_rate) + 1) / (len(error_rates) + 1)


class TestOriginalPrediction:
    """EVAL-09: the prediction on the unpermuted data is computed once per test, with the same arithmetic."""

    def test_the_mean_of_r_equal_error_rates_is_kept(self):
        # np.mean([e] * r) is not always e, and the p-value counts ties: the helper must not return e itself.
        differs = 0
        for n in (7, 31, 90, 133, 1000):
            for errors in range(0, n + 1, max(1, n // 40)):
                predictions = (np.arange(n) < errors).astype(int)
                labels = np.zeros(n, dtype=int)
                for r in (1, 3, 10):
                    reference = np.mean([np.mean(predictions != labels) for _ in range(r)])
                    assert pt._og_error_rate_of(predictions, labels, r) == reference
                    differs += reference != np.mean(predictions != labels)
        assert differs > 0, 'no error rate where the mean of the copies differs: the check pins nothing'

    def test_no_repetitions_gives_the_mean_of_nothing(self):
        with pytest.warns(RuntimeWarning):
            assert np.isnan(pt._og_error_rate_of(np.zeros(4), np.ones(4), 0))

    def test_label_tests_equal_the_repeated_computation(self, hand):
        master, X, y = hand
        for r in (1, 3, 10):
            slow_og = np.mean([np.mean(master.predict(X) != y) for _ in range(r)])
            rng = np.random.default_rng(4)
            slow = _slow_p_value([np.mean(rng.permutation(y) != master.predict(X)) for _ in range(6)], slow_og)
            assert pt.permutation_labels_test(master, X, y, k=6, r=r, random_state=4) == slow

        winners = master._winning_rules(X)[0]
        rng = np.random.default_rng(4)
        pt.rulewise_label_permutation_test(master, X, y, k=6, r=3, random_state=4)
        for index, rule in enumerate(master.get_rules()):
            labels = y == master.get_consequents()[index]
            og = np.mean([np.mean((winners == index) != labels) for _ in range(3)])
            errors = [np.mean(rng.permutation(labels) != (winners == index)) for _ in range(6)]
            assert rule.p_value_class_structure == _slow_p_value(errors, og)

    def test_the_model_predicts_once_per_test(self, hand, monkeypatch):
        master, X, y = hand
        predictions, winners = [], []
        original_predict, original_winners = rl.MasterRuleBase.winning_rule_predict, rl.MasterRuleBase._winning_rules
        monkeypatch.setattr(rl.MasterRuleBase, 'winning_rule_predict',
                            lambda self, *a, **k: predictions.append(1) or original_predict(self, *a, **k))
        monkeypatch.setattr(rl.MasterRuleBase, '_winning_rules',
                            lambda self, *a, **k: winners.append(1) or original_winners(self, *a, **k))
        pt.permutation_labels_test(master, X, y, k=3, r=10, random_state=0)
        assert len(predictions) == 1
        predictions.clear()
        winners.clear()
        pt.rulewise_label_permutation_test(master, X, y, k=3, r=10, random_state=0)
        assert len(winners) == 1

    def test_other_classifiers_keep_predicting_each_time(self):
        # A classifier that is not a rule base may predict differently each time: nothing is reused.
        labels = np.arange(30) % 2
        stub = _Predicts(labels)
        pt.permutation_labels_test(stub, None, labels, k=2, r=4, random_state=0)
        assert stub.calls == 5


class TestColumnPermutations:
    """EVAL-10: the column tests permute the memberships of the features the rules read, not copies of X."""

    def test_permuted_memberships_are_the_memberships_of_the_permuted_data(self, hand):
        master, X, y = hand
        permuter = pt._ColumnPermuter.of(master, X)
        assert permuter is not None
        for seed in (0, 1):
            truth = permuter.permuted_truth(y, np.random.default_rng(seed))
            permuted = pt._permute_within_classes(X, y, np.random.default_rng(seed))
            used = np.flatnonzero(master._shared_used_features())
            assert len(used) >= 2
            for column in used:
                expected = master.antecedents[column].compute_memberships(permuted[:, column])
                assert np.array_equal(truth[column], expected)
            # What no rule reads is not computed at all.
            for column in set(range(X.shape[1])) - set(used):
                assert len(truth[column]) == 0

    def test_the_generator_is_left_where_the_copy_leaves_it(self, hand):
        master, X, y = hand
        permuter = pt._ColumnPermuter.of(master, X)
        a, b = np.random.default_rng(3), np.random.default_rng(3)
        for _ in range(3):
            permuter.permuted_truth(y, a)
            pt._permute_within_classes(X, y, b)
        assert a.bit_generator.state == b.bit_generator.state

    def test_the_column_tests_equal_the_tests_on_permuted_copies(self, hand):
        master, X, y = hand
        og = np.mean(master.predict(X) != y)
        rng = np.random.default_rng(7)
        errors = [np.mean(master.predict(pt._permute_within_classes(X, y, rng)) != y) for _ in range(5)]
        generator = np.random.default_rng(7)
        assert pt.permute_columns_class_test(master, X, y, k=5, r=1, random_state=generator) == _slow_p_value(errors, og)
        assert generator.bit_generator.state == rng.bit_generator.state

        winners = master._winning_rules(X)[0]
        generator = np.random.default_rng(9)
        pt.rulewise_column_permutation_test(master, X, y, k=4, r=1, random_state=generator)
        rng = np.random.default_rng(9)
        for index, rule in enumerate(master.get_rules()):
            labels = y == master.get_consequents()[index]
            og = np.mean((winners == index) != labels)
            errors = []
            for _ in range(4):
                permuted = pt._permute_within_classes(X, labels, rng)
                errors.append(np.mean((master._winning_rules(permuted)[0] == index) != labels))
            assert rule.p_value_feature_coalitions == _slow_p_value(errors, og)
        assert generator.bit_generator.state == rng.bit_generator.state

    def test_no_copy_of_x_and_one_fuzzification(self, hand, monkeypatch):
        master, X, y = hand

        def forbidden(*args, **kwargs):
            raise AssertionError('the data is not copied and permuted')

        monkeypatch.setattr(pt, '_permute_within_classes', forbidden)
        calls = []
        original = fs.fuzzyVariable.compute_memberships
        monkeypatch.setattr(fs.fuzzyVariable, 'compute_memberships',
                            lambda self, *a, **k: calls.append(self.name) or original(self, *a, **k))
        pt.permute_columns_class_test(master, X, y, k=1, r=2, random_state=0)
        for_one_draw = len(calls)
        calls.clear()
        pt.permute_columns_class_test(master, X, y, k=6, r=2, random_state=0)
        # The prediction on X and the permuted memberships: the used features once each, however many draws.
        assert len(calls) == for_one_draw == 2 * int(np.sum(master._shared_used_features()))

    def test_columns_no_rule_reads_still_draw(self):
        # Skipping their draws would change every later permutation: the stream is the old one.
        master, X, y = _hand_rule_base(fs.FUZZY_SETS.t1)
        X = np.hstack([X, X[:, :2] * 3.0])  # two more columns than the rule base has variables: no rule reads them
        assert len(master._shared_used_features()) == 4 and X.shape[1] == 6
        a, b = np.random.default_rng(1), np.random.default_rng(1)
        pt._ColumnPermuter.of(master, X).permuted_truth(y, a)
        for group in np.unique(y):
            for _ in range(X.shape[1]):
                b.permutation(int(np.sum(y == group)))
        assert a.bit_generator.state == b.bit_generator.state
        og = np.mean(master.predict(X) != y)
        rng = np.random.default_rng(6)
        errors = [np.mean(master.predict(pt._permute_within_classes(X, y, rng)) != y) for _ in range(4)]
        assert pt.permute_columns_class_test(master, X, y, k=4, r=1, random_state=6) == _slow_p_value(errors, og)

    def test_a_rule_base_that_predicts_differently_keeps_the_copy_path(self, hand):
        master, X, y = hand

        class Shifted(rl.MasterRuleBase):
            def predict(self, X):
                return (super().predict(X) + 1) % 3

        shifted = copy.copy(master)
        shifted.__class__ = Shifted
        assert pt._ColumnPermuter.of(shifted, X) is None
        assert not pt._is_plain_rule_base(shifted)

    def test_rule_bases_that_would_fire_in_blocks_keep_the_copy_path(self, hand, monkeypatch):
        master, X, y = hand
        monkeypatch.setattr(rl, 'FIRING_BLOCK_BYTES', 1)
        assert pt._ColumnPermuter.of(master, X) is None
        slow_rng = np.random.default_rng(2)
        errors = [np.mean(master.predict(pt._permute_within_classes(X, y, slow_rng)) != y) for _ in range(3)]
        og = np.mean(master.predict(X) != y)
        assert pt.permute_columns_class_test(master, X, y, k=3, r=1, random_state=2) == _slow_p_value(errors, og)

    def test_float32_data_and_a_data_frame(self, hand):
        import pandas as pd
        master, X, y = hand
        for data in (X.astype(np.float32), pd.DataFrame(X)):
            og = np.mean(master.predict(data) != y)
            rng = np.random.default_rng(5)
            errors = [np.mean(master.predict(pt._permute_within_classes(data, y, rng)) != y) for _ in range(3)]
            assert pt.permute_columns_class_test(master, data, y, k=3, r=1, random_state=5) == _slow_p_value(errors, og)


# ------------------------------------------------------------------------------------------------ null distribution
def _slow_random_rules(n_ants, n_rules, bounds, class_names):
    """generate_random_rules as it was: one generator call per antecedent."""
    out = []
    for _ in range(n_rules):
        antecedents = [np.random.randint(-1, bounds, size=1)[0] for _ in range(n_ants)]
        out.append((antecedents, np.random.choice(class_names)))
    return out


class TestRandomRules:
    """EVAL-12: the antecedents of a random rule come from one draw, with the stream of one call each."""

    @pytest.mark.parametrize('bound', [1, 2, 3, 7, 300, 2 ** 33])
    @pytest.mark.parametrize('n', [1, 5, 40])
    def test_a_batch_of_draws_is_the_draws_one_at_a_time_in_numpy(self, bound, n):
        # The speed-up relies on this of the legacy generator: same values, same state afterwards.
        for bounds in ([bound] * 4, bound):
            np.random.seed(17)
            singles = [np.random.randint(-1, bounds, size=1)[0] for _ in range(n)]
            single_state = np.random.get_state()
            np.random.seed(17)
            batch = np.random.randint(-1, bound, size=n)
            batch_state = np.random.get_state()
            assert singles == list(batch)
            assert single_state[0] == batch_state[0] and np.array_equal(single_state[1], batch_state[1])
            assert single_state[2:] == batch_state[2:]
            assert batch.dtype == np.asarray(singles).dtype

    @pytest.mark.parametrize('bounds', [[3, 3, 2, 3], [4, 2, 5, 3], 3, (2, 2, 2, 2), np.array([5, 2, 2, 2])])
    @pytest.mark.parametrize('classes', [np.array([0, 1]), np.arange(5), np.array(['a', 'bb', 'c'])])
    def test_random_rules_equal_the_draws_one_antecedent_at_a_time(self, bounds, classes):
        np.random.seed(3)
        expected = _slow_random_rules(4, 12, bounds, classes)
        expected_state = np.random.get_state()
        np.random.seed(3)
        got = bt.generate_random_rules(4, 12, bounds, classes)
        got_state = np.random.get_state()
        assert len(got) == len(expected)
        for (antecedents, consequent), (slow_antecedents, slow_consequent) in zip(got, expected):
            assert antecedents == slow_antecedents and consequent == slow_consequent
            assert all(type(code) is np.int64 for code in antecedents)
            assert type(consequent) is type(slow_consequent)
        assert np.array_equal(got_state[1], expected_state[1]) and got_state[2:] == expected_state[2:]

    def test_only_the_first_count_bounds_the_codes(self):
        # As the call has always done: the other variables' counts are not read.
        np.random.seed(0)
        codes = {code for antecedents, _ in bt.generate_random_rules(3, 200, [2, 9, 9], np.array([0, 1]))
                 for code in antecedents}
        assert codes == {-1, 0, 1}

    def test_unusual_bounds_keep_the_old_calls(self):
        assert bt._term_bound([]) is None and bt._term_bound([3.0, 3.0]) is None and bt._term_bound(True) is None
        assert bt._term_bound([[3]]) is None
        for bounds in ([3.0, 3.0, 3.0], [0, 0, 0]):
            np.random.seed(1)
            expected = _slow_random_rules(3, 4, bounds, np.array([0, 1]))
            np.random.seed(1)
            got = bt.generate_random_rules(3, 4, bounds, np.array([0, 1]))
            assert [(list(a), c) for a, c in got] == [(list(a), c) for a, c in expected]

    def test_no_antecedents_and_no_rules(self):
        np.random.seed(2)
        assert bt.generate_random_rules(0, 3, [3], np.array([0, 1]))[0][0] == []
        assert bt.generate_random_rules(4, 0, [3], np.array([0, 1])) == []


class TestNullRuleCache:
    """EVAL-13: memberships that depend on neither the rule nor the labels are computed once."""

    @pytest.fixture(scope='class', params=['t1', 't2', 'ordinal'])
    def base(self, request):
        fuzzy_type, ordinal = {'t1': (fs.FUZZY_SETS.t1, False), 't2': (fs.FUZZY_SETS.t2, False),
                               'ordinal': (fs.FUZZY_SETS.t1, True)}[request.param]
        return _hand_rule_base(fuzzy_type, ordinal)

    def test_a_rule_scored_from_the_cache_equals_quality_metric_rule(self, base):
        master, X, y = base
        lvs = master.antecedents
        cache = bt._NullRuleCache(X, y, lvs)
        np.random.seed(8)
        rules_ = bt.generate_random_rules(X.shape[1], 25, [len(v) for v in lvs], np.unique(y))
        extra = fs.condition_count(lvs[0])
        rules_ += [([extra - 1, -1, -1, 0], 2), ([-1, -1, -1, -1], 1), ([1, 1, 2, 2], 7)]  # ordinal, empty, no such class
        for rule in rules_:
            expected = bt.quality_metric_rule(rule, X, y, lvs)
            for _ in range(2):  # the second time reads what the first one stored
                got = cache.quality(rule)
                assert (got == expected) or (np.isnan(got) and np.isnan(expected))
        assert cache.conditions

    def test_the_null_distribution_equals_scoring_every_rule_alone(self, base):
        master, X, y = base
        lvs = master.antecedents
        np.random.seed(5)
        expected = []
        for _ in range(4):
            drawn = bt.generate_random_rules(X.shape[1], 6, [len(v) for v in lvs], np.unique(y))
            expected.append([bt.quality_metric_rule(rule, X, y, lvs) for rule in drawn])
        expected_state = np.random.get_state()
        np.random.seed(5)
        got = bt.generate_null_distribution(master, X, y, 4, 6)
        assert np.array_equal(got, np.array(expected), equal_nan=True)
        got_state = np.random.get_state()
        assert np.array_equal(got_state[1], expected_state[1]) and got_state[2:] == expected_state[2:]

    def test_each_condition_is_computed_once(self, base, monkeypatch):
        master, X, y = base
        lvs = master.antecedents
        calls = []
        original = bt._condition_membership
        monkeypatch.setattr(bt, '_condition_membership', lambda *a: calls.append(a[2:]) or original(*a))
        cache = bt._NullRuleCache(X, y, lvs)
        np.random.seed(2)
        rules_ = bt.generate_random_rules(X.shape[1], 40, [len(v) for v in lvs], np.unique(y))
        for rule in rules_:
            cache.quality(rule)
        asked = {(i, code) for antecedents, _ in rules_ for i, code in enumerate(antecedents) if code != -1}
        assert sorted(calls) == sorted(asked)

    def test_the_cache_stops_growing_at_its_limit(self, base, monkeypatch):
        master, X, y = base
        lvs = master.antecedents
        np.random.seed(4)
        rules_ = bt.generate_random_rules(X.shape[1], 12, [len(v) for v in lvs], np.unique(y))
        cache = bt._NullRuleCache(X, y, lvs, max_bytes=X.shape[0] * 8 * 2 * 3)
        full = bt._NullRuleCache(X, y, lvs)
        for rule in rules_:
            assert cache.quality(rule) == full.quality(rule) or np.isnan(cache.quality(rule))
        assert 0 < cache.nbytes <= cache.max_bytes < full.nbytes
        assert len(cache.conditions) < len(full.conditions)
        monkeypatch.setattr(bt, '_MEMBERSHIP_CACHE_BYTES', 0)
        assert bt._NullRuleCache(X, y, lvs).max_bytes == 0

    def test_absent_classes_give_the_same_nan(self, base):
        master, X, y = base
        keep = y != 2
        lvs = master.antecedents
        rule = ([0, 0, -1, -1], 2)  # a rule of the class the labels do not have
        cache = bt._NullRuleCache(X[keep], y[keep], lvs)
        with pytest.warns(RuntimeWarning):
            assert np.isnan(cache.quality(rule)) and np.isnan(bt.quality_metric_rule(rule, X[keep], y[keep], lvs))
