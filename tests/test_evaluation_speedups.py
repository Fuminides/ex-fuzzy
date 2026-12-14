"""
Tests of the exact speed-ups of the evaluation and statistics modules (bootstrap and permutation validation of
rules, pattern stability, conformal prediction, loading printed rule bases, rule tables).

Each class pins one change against a slow computation written here, so the test still means something when the
code it replaced is gone. The old and the new code were also compared bit for bit on many models and seeds,
including the state of NumPy's global generator.
"""
import copy
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import bootstrapping_test as bt
from ex_fuzzy import conformal as cf
from ex_fuzzy import eval_rules as evr
from ex_fuzzy import eval_tools
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import pattern_stability as ps
from ex_fuzzy import persistence as pers
from ex_fuzzy import permutation_test as pt
from ex_fuzzy import rules as rl
from ex_fuzzy import utils
from ex_fuzzy import vis_rules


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

    @pytest.mark.parametrize('method', ['bootstrap_support_rules', 'bootstrap_confidence_rules',
                                        'bootstrap_support_confinterval', 'bootstrap_confidence_confinterval'])
    def test_a_data_frame_gives_the_statistics_of_its_values(self, fitted, method):
        # The rows drawn used to index the frame itself, which raised KeyError; the firing of the frame is the firing
        # of its values, and the draws are the same.
        clf, Xv, yv = fitted
        evaluator = evr.evalRuleBase(clf.rule_base, Xv, yv)
        np.random.seed(4)
        from_values = getattr(evaluator, method)(Xv, yv, 6)
        state = np.random.get_state()
        np.random.seed(4)
        from_frame = getattr(evaluator, method)(pd.DataFrame(Xv), yv, 6)
        assert _states_equal(np.random.get_state(), state)
        assert from_frame.dtype == from_values.dtype and from_frame.tobytes() == from_values.tobytes()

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

    # Equal counts only: with unequal ones each variable now draws below its own count (the old draws read the first
    # count for every variable), and tests/test_statistical_tests.py covers them.
    @pytest.mark.parametrize('bounds', [[3, 3, 3, 3], 3, (2, 2, 2, 2), np.array([5, 5, 5, 5])])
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

    def test_each_variable_draws_below_its_own_count(self):
        # The old draws read the first count for every variable.
        np.random.seed(0)
        rules = bt.generate_random_rules(3, 400, [2, 9, 9], np.array([0, 1]))
        assert {antecedents[0] for antecedents, _ in rules} == {-1, 0, 1}
        assert {antecedents[j] for antecedents, _ in rules for j in (1, 2)} == set(range(-1, 9))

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


# ------------------------------------------------------------------------------------------------ pattern stability
def _slow_check_shared_variables(rule_bases):
    """check_shared_variables as it was: the whole spec of every fit, rebuilt for each."""
    def spec(mrule_base):
        return [(str(var.name), [(str(fz.name), np.asarray(fz.membership_parameters, dtype=float).tolist())
                                 for fz in var.linguistic_variables]) for var in mrule_base.antecedents]

    reference = spec(rule_bases[0])
    if any(spec(rb) != reference for rb in rule_bases[1:]):
        raise ValueError('The fits do not share linguistic variables, terms and membership parameters.')


def _slow_summary(rule_bases, pi=None):
    """rule_set_stability_summary as it was: the keys of every fit derived once for the counts, again for Jaccard."""
    ps.check_shared_variables(rule_bases)
    counts = {}
    for rule_base in rule_bases:
        for key in ps.rule_keys(rule_base):
            counts[key] = counts.get(key, 0) + 1
    n = len(rule_bases)
    frequencies = {key: count / n for key, count in counts.items()}
    rows = {key: dict(antecedents=key[0], consequent=key[1], count=counts[key], frequency=frequencies[key]) for key in counts}
    ordered = sorted(rows, key=lambda key: (-frequencies[key], *ps._key_order(key)))
    consensus = None if pi is None else [rows[key] for key in ps.consensus_keys(frequencies, pi)]
    return dict(n_fits=n, n_empty_fits=sum(len(rb.get_rules()) == 0 for rb in rule_bases),
                frequencies=[rows[key] for key in ordered], jaccard=ps.pairwise_jaccard(rule_bases), pi=pi, consensus=consensus)


def _stability_fits(master, variant):
    """Lists of rule bases that exercise the checks: shared variable objects, equal copies, and changes that must be seen."""
    def trimmed(base, keep):
        other = copy.copy(base)  # holds the same variable objects
        other.rule_bases = [copy.copy(r) for r in base.rule_bases]
        for r in other.rule_bases:
            r.rules = list(r.get_rules())[:keep]
        return other

    def term(base, var, index):
        return base.antecedents[var].linguistic_variables[index]

    nan_base = copy.deepcopy(master)
    params = np.array(term(nan_base, 1, 0).membership_parameters, dtype=float)
    params.flat[0] = np.nan
    term(nan_base, 1, 0).membership_parameters = params
    renamed = copy.deepcopy(master)
    term(renamed, 0, 0).name = 'another term'
    moved = copy.deepcopy(master)
    term(moved, -1, -1).membership_parameters = np.asarray(term(moved, -1, -1).membership_parameters, dtype=float) + 0.25
    ragged = copy.deepcopy(master)
    term(ragged, 1, 0).membership_parameters = [[1.0, 2.0], [3.0]]
    both = copy.deepcopy(master)
    term(both, 0, 0).name = 'another term'
    term(both, 1, 0).membership_parameters = [[1.0, 2.0], [3.0]]
    shorter = copy.deepcopy(master)
    del shorter.antecedents[-1]
    repeated = copy.copy(master)  # the first variable twice, the same objects otherwise
    repeated.antecedents = [master.antecedents[0]] + list(master.antecedents[:1]) + list(master.antecedents[2:])
    return {
        'shared': [trimmed(master, 2), trimmed(master, 1), master, trimmed(master, 0)],
        'copies': [copy.deepcopy(master) for _ in range(4)],
        'same twice': [master, master],
        'renamed term': [master, copy.deepcopy(master), renamed],
        'moved parameter': [master, copy.deepcopy(master), moved],
        'fewer variables': [master, shorter],
        'a variable at two positions': [master, repeated],
        'nan, shared objects': [nan_base, trimmed(nan_base, 1), trimmed(nan_base, 2)],
        'nan, the same fit twice': [nan_base, nan_base],
        'nan, copies': [nan_base, copy.deepcopy(nan_base)],
        'ragged parameters in a later fit': [master, copy.deepcopy(master), ragged],
        'ragged parameters in the reference': [ragged, master],
        'mismatch, then ragged in another fit': [master, renamed, ragged],
        'mismatch and ragged in the same fit': [master, both],
    }[variant]


STABILITY_VARIANTS = ['shared', 'copies', 'same twice', 'renamed term', 'moved parameter', 'fewer variables', 'a variable at two positions',
                      'nan, shared objects', 'nan, the same fit twice', 'nan, copies', 'ragged parameters in a later fit',
                      'ragged parameters in the reference', 'mismatch, then ragged in another fit',
                      'mismatch and ragged in the same fit']


def _raised(function, *args):
    try:
        return ('value', function(*args))
    except Exception as error:  # noqa: BLE001
        return ('error', type(error), str(error))


class TestStabilitySummary:
    """EVAL-15: the rule keys of a fit are derived once for the summary, the variables' spec once per variable."""

    @pytest.fixture(params=[('t1', False), ('ordinal', True)], ids=['t1', 'ordinal'])
    def shared_t1(self, request):
        # The check reads membership_parameters, which interval and general Type-2 sets do not have.
        return _hand_rule_base(fs.FUZZY_SETS.t1, request.param[1])

    @pytest.mark.parametrize('fuzzy_type', [fs.FUZZY_SETS.t2, fs.FUZZY_SETS.gt2])
    def test_other_fuzzy_types_are_shared_by_their_copies(self, fuzzy_type):
        # Interval and general Type-2 sets have no membership_parameters: the check describes them by what makes
        # them (it raised AttributeError before), so a fit and its copy share their variables.
        master, _, _ = _hand_rule_base(fuzzy_type)
        ps.check_shared_variables([master, copy.deepcopy(master)])

    @pytest.mark.parametrize('variant', STABILITY_VARIANTS)
    def test_the_variables_check_decides_and_fails_as_before(self, shared_t1, variant):
        master, _, _ = shared_t1
        fits = _stability_fits(master, variant)
        assert _raised(ps.check_shared_variables, fits) == _raised(_slow_check_shared_variables, fits)

    def test_nan_parameters_are_not_equal_even_to_themselves(self, shared_t1):
        # The shortcut "the fits hold the same variable objects, skip the check" would pass here; the check never did.
        master, _, _ = shared_t1
        for variant in ('nan, shared objects', 'nan, the same fit twice', 'nan, copies'):
            with pytest.raises(ValueError, match='do not share'):
                ps.check_shared_variables(_stability_fits(master, variant))

    def test_the_summary_is_the_one_made_of_the_public_pieces(self, shared_t1):
        master, _, _ = shared_t1
        for variant in ('shared', 'copies', 'same twice'):
            fits = _stability_fits(master, variant)
            for pi in (None, 0.3, 0.5, 1.0):
                assert ps.rule_set_stability_summary(fits, pi=pi) == _slow_summary(fits, pi)
            summary = ps.rule_set_stability_summary(fits)
            assert summary['jaccard'] == ps.pairwise_jaccard(fits)
            assert {(row['antecedents'], row['consequent']): row['frequency'] for row in summary['frequencies']} \
                == ps.selection_frequencies(fits)

    @pytest.mark.parametrize('variant', ['duplicated variable names', 'duplicated term names'])
    def test_ambiguous_names_still_fail_in_the_summary_and_the_pieces(self, shared_t1, variant):
        master, _, _ = shared_t1
        fits = [copy.deepcopy(master) for _ in range(3)]
        for fit in fits:
            if variant == 'duplicated variable names':
                fit.antecedents[1].name = fit.antecedents[0].name
            else:
                fit.antecedents[0].linguistic_variables[1].name = fit.antecedents[0].linguistic_variables[0].name
        for function in (ps.rule_set_stability_summary, ps.pairwise_jaccard, ps.selection_frequencies):
            with pytest.raises(ValueError, match='must be unique'):
                function(fits)

    def test_the_names_are_derived_once_for_fits_that_share_their_variables(self, shared_t1, monkeypatch):
        master, _, _ = shared_t1
        fits = _stability_fits(master, 'shared')
        calls = []
        original = ps._variable_names
        monkeypatch.setattr(ps, '_variable_names', lambda base: calls.append(base) or original(base))
        ps.rule_set_stability_summary(fits)
        assert len(calls) == 1  # the same list of variables in the four fits
        calls.clear()
        ps.rule_set_stability_summary(_stability_fits(master, 'copies'))
        assert len(calls) == 4  # four lists of variables: one each, no longer two each
        calls.clear()
        ps.pairwise_jaccard(fits)
        ps.selection_frequencies(fits)
        assert len(calls) == 2

    def test_the_rules_are_scanned_once_per_fit(self, shared_t1, monkeypatch):
        master, _, _ = shared_t1
        fits = _stability_fits(master, 'copies')
        scanned = []
        original = rl.MasterRuleBase.get_consequents_names
        monkeypatch.setattr(rl.MasterRuleBase, 'get_consequents_names', lambda self: scanned.append(id(self)) or original(self))
        ps.rule_set_stability_summary(fits)
        assert sorted(scanned) == sorted(id(fit) for fit in fits)

    def test_the_spec_of_a_variable_object_is_derived_once_for_the_reference_and_once_for_the_others(self, shared_t1, monkeypatch):
        master, _, _ = shared_t1

        class CountingNumpy:
            asarray_calls = 0

            def __getattr__(self, name):
                return getattr(np, name)

            def asarray(self, *args, **kwargs):
                CountingNumpy.asarray_calls += 1
                return np.asarray(*args, **kwargs)

        terms = sum(len(var.linguistic_variables) for var in master.antecedents)
        monkeypatch.setattr(ps, 'np', CountingNumpy())
        ps.check_shared_variables(_stability_fits(master, 'shared'))
        assert CountingNumpy.asarray_calls == 2 * terms  # it was 4 * terms: one spec per fit
        CountingNumpy.asarray_calls = 0
        ps.check_shared_variables([copy.deepcopy(master) for _ in range(4)])
        assert CountingNumpy.asarray_calls == 4 * terms  # copies are different objects: each is derived


# ------------------------------------------------------------------------------------------------ conformal prediction
def _slow_calibration(conf, X_cal, y_cal):
    """What calibrate stores, from the public methods of the classifier: a firing for the class scores, another for the rules."""
    clf = conf.clf
    y_index = conf._encode_labels(np.asarray(y_cal))
    scores = conf._class_nonconformity(np.asarray(X_cal))[np.arange(len(y_index)), y_index]
    class_scores = {int(c): scores[y_index == c] for c in np.unique(y_index)}
    rule_scores = clf.predict_proba_rules(np.asarray(X_cal), truth_degrees=False)
    consequents = clf.rule_base.get_consequents()
    rule_table = {}
    for rule_idx, rule_class in enumerate(consequents):
        correct = y_index == rule_class
        if np.sum(correct) > 0:
            rule_table[rule_idx] = rule_scores[correct, rule_idx]
    return class_scores, rule_table


def _same_tables(a, b):
    return list(a) == list(b) and all(np.array_equal(a[k], b[k], equal_nan=True) and a[k].dtype == b[k].dtype for k in a)


class TestConformalCalibration:
    """EVAL-18: calibration fires the rule base once for the class scores and the rule scores."""

    @pytest.mark.parametrize('score_type', ['membership', 'association', 'entropy'])
    def test_the_calibration_tables_equal_the_ones_from_the_public_methods(self, fitted, score_type):
        clf, X, y = fitted
        for keep in (np.ones(len(y), dtype=bool), y != 2):  # all classes, and one absent from the calibration labels
            conf = cf.ConformalFuzzyClassifier(clf, score_type=score_type)
            assert conf.calibrate(X[keep], y[keep]) is conf
            class_scores, rule_table = _slow_calibration(conf, X[keep], y[keep])
            assert _same_tables(conf._calibration_scores, class_scores)
            assert _same_tables(conf._rule_calibration, rule_table)
            assert conf._calibrated

    def test_one_firing_per_calibration(self, fitted, monkeypatch):
        clf, X, y = fitted
        fired = []
        original = rl.MasterRuleBase._firing_from_truth
        monkeypatch.setattr(rl.MasterRuleBase, '_firing_from_truth',
                            lambda self, *args, **kwargs: fired.append(1) or original(self, *args, **kwargs))
        cf.ConformalFuzzyClassifier(clf).calibrate(X, y)
        assert len(fired) == 1
        fired.clear()
        cf.ConformalFuzzyClassifier(clf, score_type='entropy').calibrate(X, y)
        assert len(fired) == 1

    def test_the_cache_scope_is_left_whatever_happens(self, fitted, monkeypatch):
        clf, X, y = fitted
        conf = cf.ConformalFuzzyClassifier(clf)

        def fail(*args, **kwargs):
            raise RuntimeError('boom')

        monkeypatch.setattr(conf, '_calibrate_rules', fail)
        with pytest.raises(RuntimeError):
            conf.calibrate(X, y)
        assert not hasattr(clf.rule_base, '_scoped_firing_cache')
        assert not conf._calibrated
        monkeypatch.undo()
        conf.calibrate(X, y)
        assert not hasattr(clf.rule_base, '_scoped_firing_cache')

    def test_a_rule_base_without_the_scope_is_calibrated_as_before(self):
        class Rules:
            def get_consequents(self):
                return [0, 1, 1]

        class Stub:
            rule_base = Rules()
            classes_ = None
            nclasses_ = 2
            calls = 0

            def predict_membership_class(self, X):
                Stub.calls += 1
                return np.column_stack([X[:, 0], 1 - X[:, 0]])

            def predict_proba_rules(self, X, truth_degrees=True):
                Stub.calls += 1
                return np.column_stack([X[:, 0], 1 - X[:, 0], X[:, 0] / 2])

        X = np.linspace(0, 1, 9)[:, None]
        y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1])
        conf = cf.ConformalFuzzyClassifier.__new__(cf.ConformalFuzzyClassifier)
        conf.estimator, conf.score_type, conf._calibrated, conf._owns_clf = Stub(), 'membership', False, False
        conf.calibrate(X, y)
        assert Stub.calls == 2  # nothing to share without the scope
        assert conf._calibration_scores[0].tolist() == (1 - X[y == 0, 0]).tolist()
        assert sorted(conf._rule_calibration) == [0, 1, 2]


def _slow_predict_set(conf, X, alpha):
    """predict_set as it was: a p-value per sample and class."""
    X = np.asarray(X)
    nonconformity = conf._class_nonconformity(X)
    sets = []
    for i in range(X.shape[0]):
        accepted = set()
        for c in range(conf.clf.nclasses_):
            if conf._compute_p_value(nonconformity[i, c], c) > alpha:
                accepted.add(conf._class_label(c))
        sets.append(accepted)
    return sets


@pytest.fixture(scope='module')
def calibrated(fitted):
    clf, X, y = fitted
    conf = cf.ConformalFuzzyClassifier(clf)
    conf.calibrate(X[::2], y[::2])
    return conf, X[1::2], y[1::2]


def _tampered(conf, how):
    """A copy of a calibrated conformal classifier whose calibration scores have ties, a NaN, or a missing class."""
    other = copy.copy(conf)
    scores = {c: np.asarray(v, dtype=float).copy() for c, v in conf._calibration_scores.items()}
    if how == 'ties':
        scores = {c: np.round(v * 4) / 4 for c, v in scores.items()}
    elif how == 'nan':
        scores[0] = np.append(scores[0], np.nan)
    elif how == 'missing class':
        scores.pop(1)
    elif how == 'infinite':
        scores[0] = np.append(scores[0], [np.inf, -np.inf])
    other._calibration_scores = scores
    return other


class TestConformalSets:
    """EVAL-16: prediction sets from the p-values of every sample and class at once."""

    @pytest.mark.parametrize('how', ['as calibrated', 'ties', 'nan', 'missing class', 'infinite'])
    @pytest.mark.parametrize('n', [1, 2, 3, 5, 32, 33, 75])
    @pytest.mark.parametrize('loop_below', [0, 3], ids=['vectorised', 'default'])
    def test_prediction_sets_equal_the_loop(self, calibrated, monkeypatch, how, n, loop_below):
        monkeypatch.setattr(cf, '_LOOP_BELOW_SAMPLES', loop_below)
        conf, X, _ = calibrated
        conf = _tampered(conf, how)
        X = np.vstack([X, X, X])[:n]
        for alpha in (-0.5, 0.0, 0.05, 0.1, 0.5, 0.99, 1.0, 2):
            assert conf.predict_set(X, alpha=alpha) == _slow_predict_set(conf, X, alpha)

    @pytest.mark.parametrize('threshold', [0, 10 ** 9], ids=['sorted', 'compared'])
    def test_both_ways_of_counting_agree_with_the_loop(self, calibrated, monkeypatch, threshold):
        monkeypatch.setattr(cf, '_SORT_ABOVE_SAMPLES', threshold)
        monkeypatch.setattr(cf, '_COMPARISON_BLOCK', 50)  # several blocks of test scores
        conf, X, _ = calibrated
        conf = _tampered(conf, 'ties')
        X = np.vstack([X] * 4)
        matrix, absent = conf._class_p_values(conf._class_nonconformity(X), conf.clf.nclasses_, 0.1)
        nonconformity = conf._class_nonconformity(X)
        slow = np.array([[conf._compute_p_value(nonconformity[i, c], c) for c in range(conf.clf.nclasses_)]
                         for i in range(len(X))])
        assert matrix.dtype == slow.dtype and np.array_equal(matrix, slow)
        assert not absent.any()

    @pytest.mark.parametrize('at_least', [True, False])
    @pytest.mark.parametrize('threshold', [0, 10 ** 9], ids=['sorted', 'compared'])
    def test_the_counts_are_the_counts_of_the_comparisons(self, monkeypatch, at_least, threshold):
        monkeypatch.setattr(cf, '_SORT_ABOVE_SAMPLES', threshold)
        monkeypatch.setattr(cf, '_COMPARISON_BLOCK', 30)
        rng = np.random.default_rng(1)
        for with_nan in (False, True):
            cal = np.round(rng.random(40), 1)  # ties
            cal[[3, 9]] = [np.inf, -np.inf]
            if with_nan:
                cal[5] = np.nan
            scores = np.concatenate([np.round(rng.random(60), 1), [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0]])
            compare = (lambda s: np.sum(cal >= s)) if at_least else (lambda s: np.sum(cal <= s))
            expected = np.array([compare(s) for s in scores])
            assert np.array_equal(cf._count_scores(cal, scores, at_least), expected)

    def test_p_values_are_a_count_divided_as_before(self, calibrated):
        # (count + 1) / (m + 1) with an integer count, so the floats are the loop's and a tie counts as at least.
        conf, X, _ = calibrated
        conf = _tampered(conf, 'ties')
        nonconformity = conf._class_nonconformity(X)
        matrix, _ = conf._class_p_values(nonconformity, conf.clf.nclasses_, 0.1)
        for c in range(conf.clf.nclasses_):
            m = len(conf._calibration_scores[c])
            for i in range(len(X)):
                assert matrix[i, c] == (np.sum(conf._calibration_scores[c] >= nonconformity[i, c]) + 1) / (m + 1)
        assert any(s in conf._calibration_scores[0] for s in nonconformity[:, 0])  # some scores tie with a calibration score

    def test_labels_are_resolved_once_per_class_and_only_for_accepted_ones(self, calibrated, monkeypatch):
        conf, X, _ = calibrated
        calls = []
        original = cf.ConformalFuzzyClassifier._class_label
        monkeypatch.setattr(cf.ConformalFuzzyClassifier, '_class_label', lambda self, c: calls.append(c) or original(self, c))
        sets = conf.predict_set(X, alpha=0.1)
        assert len(calls) <= conf.clf.nclasses_ and len(set(calls)) == len(calls)
        assert set().union(*sets) == {original(conf, c) for c in calls}
        calls.clear()
        assert all(len(s) == 0 for s in conf.predict_set(X, alpha=1.0))  # nothing is accepted
        assert calls == []

    def test_other_ways_of_asking_keep_the_loop(self, calibrated, monkeypatch):
        conf, X, _ = calibrated
        # a subclass that changes the p-value is respected
        seen = []

        class Strict(cf.ConformalFuzzyClassifier):
            def _compute_p_value(self, score, class_idx):
                seen.append(class_idx)
                return 0.0

        strict = copy.copy(conf)
        strict.__class__ = Strict
        assert strict.predict_set(X, alpha=0.1) == [set() for _ in range(len(X))]
        assert len(seen) == len(X) * conf.clf.nclasses_
        # a vector alpha raises where the loop raises, a string too
        for alpha in (np.array([0.1, 0.2, 0.3]), '0.1', None):
            with pytest.raises((TypeError, ValueError)) as fast:
                conf.predict_set(X, alpha=alpha)
            with pytest.raises((TypeError, ValueError)) as slow:
                _slow_predict_set(conf, X, alpha)
            assert type(fast.value) is type(slow.value)
        # calibration scores of another type
        listed = copy.copy(conf)
        listed._calibration_scores = {c: v.astype(np.float32) for c, v in conf._calibration_scores.items()}
        assert listed.predict_set(X) == _slow_predict_set(listed, X, 0.1)

    def test_not_calibrated_still_raises(self, fitted):
        clf, X, _ = fitted
        with pytest.raises(ValueError, match='not calibrated'):
            cf.ConformalFuzzyClassifier(clf).predict_set(X)


def _slow_predict_set_with_rules(conf, X, alpha):
    """predict_set_with_rules as it was: a p-value per sample and class, a confidence per firing rule."""
    X = np.asarray(X)
    rule_scores = conf.clf.predict_proba_rules(X, truth_degrees=False)
    rule_consequents = conf.clf.rule_base.get_consequents()
    nonconformity = conf._class_nonconformity(X)
    results = []
    for i in range(X.shape[0]):
        result = {'prediction_set': set(), 'rule_contributions': [], 'class_p_values': {}}
        selected = set()
        for c in range(conf.clf.nclasses_):
            p_value = conf._compute_p_value(nonconformity[i, c], c)
            result['class_p_values'][conf._class_label(c)] = p_value
            if p_value > alpha:
                selected.add(c)
                result['prediction_set'].add(conf._class_label(c))
        for rule_idx, consequent in enumerate(rule_consequents):
            if consequent in selected:
                rule_score = rule_scores[i, rule_idx]
                if rule_score > 0:
                    result['rule_contributions'].append({
                        'rule_index': rule_idx, 'class': conf._class_label(consequent),
                        'firing_strength': float(rule_score), 'rule_confidence': conf._get_rule_confidence(rule_idx, rule_score)})
        result['rule_contributions'].sort(key=lambda x: x['firing_strength'], reverse=True)
        results.append(result)
    return results


def _deep_same(a, b):
    """Equal, with the same types all the way down (a Python float is not a NumPy one)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_deep_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_deep_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return a == b or (a != a and b != b)
    return a == b


class TestConformalRuleExplanations:
    """EVAL-17: rule-level explanations fire the rule base once and count the confidences without a sum per rule."""

    @pytest.mark.parametrize('how', ['as calibrated', 'ties', 'nan', 'missing class', 'rules without calibration'])
    @pytest.mark.parametrize('n', [1, 2, 3, 5, 40])
    @pytest.mark.parametrize('loop_below', [0, 3], ids=['vectorised', 'default'])
    def test_the_explanations_equal_the_loop(self, calibrated, monkeypatch, how, n, loop_below):
        monkeypatch.setattr(cf, '_LOOP_BELOW_SAMPLES', loop_below)
        conf, X, _ = calibrated
        conf = _tampered(conf, how if how != 'rules without calibration' else 'as calibrated')
        if how in ('ties', 'nan'):
            conf._rule_calibration = {k: (np.round(v * 4) / 4 if how == 'ties' else np.append(v, np.nan))
                                      for k, v in conf._rule_calibration.items()}
        if how == 'rules without calibration':
            conf._rule_calibration = dict(list(conf._rule_calibration.items())[::2])
        X = np.vstack([X, X])[:n]
        for alpha in (0.0, 0.1, 0.5, 1.0):
            expected = _slow_predict_set_with_rules(conf, X, alpha)
            assert _deep_same(conf.predict_set_with_rules(X, alpha=alpha), expected)
            if loop_below == 0:
                assert conf._explain_with_rules(X, alpha, *self._pieces(conf, X)) is not None  # the fast path ran

    @staticmethod
    def _pieces(conf, X):
        return (conf.clf.predict_proba_rules(X, truth_degrees=False), conf.clf.rule_base.get_consequents(),
                conf._class_nonconformity(X))

    @pytest.mark.parametrize('score_type', ['association', 'entropy'])
    def test_other_score_types(self, fitted, score_type):
        clf, X, y = fitted
        conf = cf.ConformalFuzzyClassifier(clf, score_type=score_type).calibrate(X[::2], y[::2])
        assert _deep_same(conf.predict_set_with_rules(X[1::2], alpha=0.2), _slow_predict_set_with_rules(conf, X[1::2], 0.2))

    def test_one_firing(self, calibrated, monkeypatch):
        conf, X, _ = calibrated
        fired = []
        original = rl.MasterRuleBase._firing_from_truth
        monkeypatch.setattr(rl.MasterRuleBase, '_firing_from_truth',
                            lambda self, *args, **kwargs: fired.append(1) or original(self, *args, **kwargs))
        conf.predict_set_with_rules(X, alpha=0.1)
        assert len(fired) == 1
        assert not hasattr(conf.clf.rule_base, '_scoped_firing_cache')

    def test_the_cache_scope_is_left_when_it_fails(self, calibrated, monkeypatch):
        conf, X, _ = calibrated
        monkeypatch.setattr(conf, '_class_nonconformity', lambda X: (_ for _ in ()).throw(RuntimeError('boom')))
        with pytest.raises(RuntimeError):
            conf.predict_set_with_rules(X)
        assert not hasattr(conf.clf.rule_base, '_scoped_firing_cache')

    def test_a_subclass_with_its_own_confidence_keeps_the_loop(self, calibrated):
        conf, X, _ = calibrated

        class Sure(cf.ConformalFuzzyClassifier):
            def _get_rule_confidence(self, rule_idx, score):
                return 1.0

        sure = copy.copy(conf)
        sure.__class__ = Sure
        results = sure.predict_set_with_rules(X, alpha=0.5)
        assert any(r['rule_contributions'] for r in results)
        assert all(c['rule_confidence'] == 1.0 for r in results for c in r['rule_contributions'])

    def test_ties_and_odd_firing_strengths_on_a_hand_made_classifier(self):
        consequents = [0, 1, 2, 1, 0, 5, -1]  # the last two are not classes of the prediction sets

        class Rules:
            def get_consequents(self):
                return consequents

        class Stub:
            rule_base = Rules()
            classes_ = np.array(['a', 'b', 'c'])
            nclasses_ = 3

            def predict_membership_class(self, X):
                return evf._class_beliefs(np.clip(X[:, :5], 0, 1), consequents[:5], 3)

            def predict_proba_rules(self, X, truth_degrees=True):
                return X

        rng = np.random.default_rng(0)
        X_cal = np.round(rng.random((60, 7)), 1)
        y_cal = np.array(['a', 'b', 'c'] * 20)
        conf = cf.ConformalFuzzyClassifier.__new__(cf.ConformalFuzzyClassifier)
        conf.estimator, conf.score_type, conf._calibrated, conf._owns_clf = Stub(), 'membership', False, False
        conf.calibrate(X_cal, y_cal)
        X = np.round(rng.random((25, 7)), 1)  # equal strengths among rules, and exact zeros
        X[3, 2] = np.nan
        X[::5, 1] = 0.0
        for alpha in (0.05, 0.3, 0.7):
            fast = conf.predict_set_with_rules(X, alpha=alpha)
            assert _deep_same(fast, _slow_predict_set_with_rules(conf, X, alpha))
            assert any(len({c['firing_strength'] for c in r['rule_contributions']}) < len(r['rule_contributions']) for r in fast)


# ------------------------------------------------------------------------------------------------ persistence
def _printed(master):
    return master.print_rules(return_rules=True)


def _without_empty_rule(text):
    """A rule without conditions prints as ``IF  WITH ...``, which the loader rejects."""
    return ''.join(line + '\n' for line in text.splitlines() if not line.startswith('IF  WITH'))


MODIFIER_VALUES = {name: value for value, name in rl.modifiers_names.items() if name.strip()}


class TestLoadedRuleCodes:
    """EVAL-19: dense rules are loaded from a list of ints, with no round trip through float arrays."""

    @pytest.fixture(params=['t1', 'ordinal'])
    def printed(self, request):
        master, X, y = _hand_rule_base(fs.FUZZY_SETS.t1, ordinal=request.param == 'ordinal')
        return master, _without_empty_rule(_printed(master)), X

    @pytest.mark.parametrize('rule_format', ['dense', 'sparse', 'auto'])
    def test_the_round_trip_gives_the_rules_back(self, printed, rule_format):
        master, text, X = printed
        loaded = pers.load_fuzzy_rules(text, master.antecedents, rule_format=rule_format)
        original = [r for r in master.get_rules() if any(code != -1 for code in r.antecedents)]
        assert len(loaded.get_rules()) == len(original)
        for rule, expected in zip(loaded.get_rules(), original):
            assert list(rule.antecedents) == list(expected.antecedents)
            assert all(type(code) is int for code in rule.antecedents)
            assert rule.score == expected.score and rule.accuracy == expected.accuracy
        assert np.array_equal(loaded.winning_rule_predict(X), master.winning_rule_predict(X))

    def test_the_dense_rules_get_a_list_of_ints_not_a_float_array(self, printed, monkeypatch):
        master, text, _ = printed
        seen = []
        original = rl.RuleSimple.__init__

        def spy(self, antecedents, consequent=0, modifiers=None):
            seen.append(antecedents)
            original(self, antecedents, consequent, modifiers)

        monkeypatch.setattr(rl.RuleSimple, '__init__', spy)
        pers.load_fuzzy_rules(text, master.antecedents, rule_format='dense')
        assert seen and all(type(a) is list and all(type(code) is int for code in a) for a in seen)

    def test_the_modifiers_of_dense_rules_are_still_an_array_of_ones(self, printed):
        # The loaded rules keep their all-ones modifiers (they take part in the identity of a rule): not part of this item.
        master, text, _ = printed
        dense = pers.load_fuzzy_rules(text, master.antecedents, rule_format='dense')
        sparse = pers.load_fuzzy_rules(text, master.antecedents, rule_format='sparse')
        for rule in dense.get_rules():
            assert rule.modifiers.dtype == np.float64 and np.array_equal(rule.modifiers, np.ones(len(master.antecedents)))
        assert all(rule.modifiers is None for rule in sparse.get_rules())

    def test_wide_rule_bases(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(40, 300))
        partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
        lines = ['Rules for consequent: 0', '----------------']
        expected = []
        for _ in range(6):
            chosen = sorted(int(f) for f in rng.choice(300, 4, replace=False))
            codes = [int(rng.integers(0, 3)) for _ in chosen]
            expected.append(dict(zip(chosen, codes)))
            lines.append('IF ' + ' AND '.join(f'{partitions[f].name} IS {partitions[f][c].name}' for f, c in zip(chosen, codes))
                         + ' WITH DS 0.5')
        text = '\n'.join(lines) + '\n'
        for rule_format in ('dense', 'sparse'):
            loaded = pers.load_fuzzy_rules(text, partitions, rule_format=rule_format)
            for rule, conditions in zip(loaded.get_rules(), expected):
                dense = list(rule.antecedents)
                assert len(dense) == 300 and {f: c for f, c in enumerate(dense) if c != -1} == conditions


def _text_with_modifiers(master, words):
    """The printed rules with a ``(MOD word)`` after the first condition of every rule, the words in turn;
    and the modifier values each rule should then hold, by variable index."""
    lines, expected, k = [], [], 0
    for line in _without_empty_rule(_printed(master)).splitlines():
        if line.startswith('IF'):
            head, tail = line.split(' WITH ', 1)
            conditions = head.split(' AND ')
            word = words[k % len(words)]
            k += 1
            conditions[0] += f' (MOD {word})'
            line = ' AND '.join(conditions) + ' WITH ' + tail
            expected.append((conditions[0], MODIFIER_VALUES[word] if word in MODIFIER_VALUES else (float(word) if word.replace('.', '').isdigit() else None)))
        lines.append(line)
    return '\n'.join(lines) + '\n', expected


class TestLoadedModifiers:
    """EVAL-20: the (MOD ...) helpers run only for conditions that have a clause; compound names are read once per variable."""

    @pytest.fixture(params=['t1', 'ordinal'])
    def master(self, request):
        return _hand_rule_base(fs.FUZZY_SETS.t1, ordinal=request.param == 'ordinal')[0]

    @pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
    def test_modifiers_are_read_from_the_clauses(self, master, rule_format):
        text, expected = _text_with_modifiers(master, sorted(MODIFIER_VALUES) + ['2.5', '0.5'])
        loaded = pers.load_fuzzy_rules(text, master.antecedents, rule_format=rule_format)
        rules_ = loaded.get_rules()
        assert len(rules_) == len(expected)
        for rule, (condition, value) in zip(rules_, expected):
            # the clause belongs to the rule's first condition, the others stay at 1.0
            first = min(i for i, code in enumerate(rule.antecedents) if code != -1)
            assert rule.modifiers[first] == value
            assert all(rule.modifiers[i] == 1.0 for i in range(len(rule.modifiers)) if i != first)
        # the clause is not part of the condition text
        assert [list(r.antecedents) for r in rules_] == [list(r.antecedents) for r in pers.load_fuzzy_rules(
            _without_empty_rule(_printed(master)), master.antecedents, rule_format=rule_format).get_rules()]

    def test_an_unknown_word_is_a_float_error_as_before(self, master):
        text, _ = _text_with_modifiers(master, ['whatever'])
        with pytest.raises(ValueError, match="could not convert string to float"):
            pers.load_fuzzy_rules(text, master.antecedents)

    def test_the_helpers_run_only_for_conditions_with_a_clause(self, master, monkeypatch):
        calls = {'extract': 0, 'remove': 0}
        extract, remove = pers._extract_mod_word, pers._remove_mod_completely
        monkeypatch.setattr(pers, '_extract_mod_word', lambda t: calls.__setitem__('extract', calls['extract'] + 1) or extract(t))
        monkeypatch.setattr(pers, '_remove_mod_completely', lambda t: calls.__setitem__('remove', calls['remove'] + 1) or remove(t))
        plain = _without_empty_rule(_printed(master))
        pers.load_fuzzy_rules(plain, master.antecedents)
        assert calls == {'extract': 0, 'remove': 0}
        text, expected = _text_with_modifiers(master, ['Very'])
        pers.load_fuzzy_rules(text, master.antecedents)
        assert calls == {'extract': len(expected), 'remove': len(expected)}  # one condition per rule

    def test_the_helpers_themselves_are_unchanged(self):
        assert pers._extract_mod_word('variable IS value (MOD very)') == 'very'
        assert pers._extract_mod_word('variable IS value') is None
        assert pers._extract_mod_word('x (MOD )') is None
        assert pers._extract_mod_word('x (MOD 2.5) y (MOD z)') == '2.5'
        assert pers._remove_mod_completely('variable IS value (MOD very)') == 'variable IS value '
        assert pers._remove_mod_completely('a (MOD one) b (MOD  two) c') == 'a  b  c'
        assert pers._remove_mod_completely('no clause') == 'no clause'
        assert pers.remove_parentheses('DS 0.85 (ACC 0.92), (WGHT 1.0)') == 'DS 0.85 , '

    def _compound_variables(self):
        master = _hand_rule_base(fs.FUZZY_SETS.t1)[0]
        first = master.antecedents[0]
        return [fs.fuzzyVariable(first.name, first.linguistic_variables, compound_terms=[('Ends', [0, 2])])] + list(master.antecedents[1:])

    def test_compound_names_are_read_once_per_variable(self):
        variables = self._compound_variables()
        reads = []

        class Counted(fs.fuzzyVariable):
            @property
            def compound(self):
                if sys._getframe(1).f_code.co_name == '_condition_code':  # the loader's own reads, not the rule base's
                    reads.append(1)
                return self._compound_terms

        counted = copy.copy(variables[0])
        counted._compound_terms = variables[0].compound
        counted.__class__ = Counted
        variables[0] = counted
        text = 'Rules for consequent: 0\n----------------\n' + ''.join(
            f'IF 0 IS Ends AND 1 IS {a} AND 2 IS {b} WITH DS 0.5\n' for a in ['Low', 'Medium', 'High'] for b in ['Low', 'Medium', 'High'])
        loaded = pers.load_fuzzy_rules(text, variables)
        assert len(loaded.get_rules()) == 9
        assert len(reads) == 1  # nine conditions on the compound term, one read of the variable's list

    def test_a_replaced_variable_gets_its_names_read_again(self):
        variables = self._compound_variables()
        text = ('Rules for consequent: 0\n----------------\nIF 0 IS Ends WITH DS 0.1\nIF 0 IS at least Medium WITH DS 0.2\n'
                'IF 0 IS Ends AND 1 IS Low WITH DS 0.3\nIF 0 IS at most Medium (MOD Very) AND 1 IS High AND 0 IS Ends WITH DS 0.4\n')
        loaded = pers.load_fuzzy_rules(text, variables)  # the variable has no ordinal conditions: it is replaced mid-text
        # The conditions after the replacement still find the compound name, in the replacement's own list.
        codes = [rule.antecedents[0] for rule in loaded.get_rules()]
        ends = loaded.antecedents[0].condition_code('any_of', 'Ends')
        assert codes[-2:] == [ends, ends]
        assert loaded.antecedents[0].ordinal and not variables[0].ordinal  # the caller's list keeps its variable

    def test_the_compound_names_of_each_variable_are_its_own(self):
        # Two variables whose compound terms have other names: a name is searched in the list of the variable of
        # its condition, never in the list read first.
        master = _hand_rule_base(fs.FUZZY_SETS.t1)[0]
        first, second = master.antecedents[0], master.antecedents[1]
        variables = [fs.fuzzyVariable(first.name, first.linguistic_variables, compound_terms=[('Ends', [0, 2])]),
                     fs.fuzzyVariable(second.name, second.linguistic_variables, compound_terms=[('Lower', [0, 1])])]
        variables += list(master.antecedents[2:])
        header = 'Rules for consequent: 0\n----------------\n'
        text = header + ('IF 0 IS Ends AND 1 IS Lower WITH DS 0.1\nIF 1 IS Lower AND 2 IS High WITH DS 0.2\n'
                         'IF 0 IS Ends WITH DS 0.3\n')
        loaded = pers.load_fuzzy_rules(text, variables)
        ends = variables[0].condition_code('any_of', 'Ends')
        lower = variables[1].condition_code('any_of', 'Lower')
        assert [list(rule.antecedents[:2]) for rule in loaded.get_rules()] == [[ends, lower], [-1, lower], [ends, -1]]
        with pytest.raises(ValueError):  # a name of the other variable is not a name of this one
            pers.load_fuzzy_rules(header + 'IF 0 IS Ends AND 1 IS Ends WITH DS 0.1\n', variables)

    def test_unknown_names_fail_as_before(self):
        variables = self._compound_variables()
        for condition in ('0 IS Nothing', '0 IS at least Nothing', '7 IS Low'):
            with pytest.raises((ValueError, IndexError)):
                pers.load_fuzzy_rules(f'Rules for consequent: 0\n----------------\nIF {condition} WITH DS 0.1\n', variables)

    def test_the_names_of_a_replacement_variable_are_the_ones_searched(self, monkeypatch):
        variables = self._compound_variables()
        first = variables[0]
        replacement = fs.fuzzyVariable(first.name, first.linguistic_variables, ordinal_conditions=True,
                                       compound_terms=[('Edges', [0, 2])])  # other names than the original's
        monkeypatch.setattr(pers.fs, 'enable_ordinal_conditions', lambda given: [replacement])
        text = ('Rules for consequent: 0\n----------------\nIF 0 IS Ends WITH DS 0.1\nIF 0 IS at least Medium WITH DS 0.2\n'
                'IF 0 IS Edges AND 1 IS Low WITH DS 0.3\n')
        loaded = pers.load_fuzzy_rules(text, variables)
        assert loaded.antecedents[0] is replacement
        assert loaded.get_rules()[-1].antecedents[0] == replacement.condition_code('any_of', 'Edges')
        with pytest.raises(ValueError):  # the original's name is no longer a name of the variable the rules are loaded with
            pers.load_fuzzy_rules(text + 'IF 0 IS Ends AND 1 IS High WITH DS 0.4\n', self._compound_variables())


# ------------------------------------------------------------------------------------------------ rule matrices
def _slow_matrix_rule_base_form(rule_base):
    """matrix_rule_base_form as it was: one labelled cell at a time."""
    res = pd.DataFrame(np.zeros((len(rule_base.rules), len(rule_base.antecedents))),
                       columns=[jx.name for jx in rule_base.antecedents])
    for ix, rule in enumerate(rule_base):
        for jx, antecedent in enumerate(rule_base.antecedents):
            res.loc[ix, antecedent.name] = rule.antecedents[jx]
    return res


def _same_frame(a, b):
    return (a.equals(b) and list(map(str, a.dtypes)) == list(map(str, b.dtypes)) and list(a.columns) == list(b.columns)
            and str(a.columns.dtype) == str(b.columns.dtype) and list(a.index) == list(b.index)
            and str(a.index.dtype) == str(b.index.dtype) and a.shape == b.shape)


class TestRuleMatrix:
    """EVAL-21: the matrix of codes is built from the rules' lists, not by labelled assignments of cells."""

    def test_the_frame_equals_the_cell_by_cell_one(self, hand):
        master, _, _ = hand
        for base in master.get_rulebases():
            assert _same_frame(vis_rules.matrix_rule_base_form(base), _slow_matrix_rule_base_form(base))

    def test_sparse_rules_empty_and_single_rule_bases(self, hand):
        master, _, _ = hand
        base = master.get_rulebases()[1]
        sparse = copy.copy(base)
        sparse.rules = [rl.SparseRule({i: c for i, c in enumerate(r.antecedents) if c != -1}, r.consequent, n_features=len(r.antecedents))
                        for r in base.rules]
        for rules_ in (sparse.rules, [], base.rules[:1]):
            other = copy.copy(base)
            other.rules = rules_
            fast = vis_rules.matrix_rule_base_form(other)
            assert _same_frame(fast, _slow_matrix_rule_base_form(other))
        assert vis_rules.matrix_rule_base_form(sparse).shape == (len(base.rules), len(base.antecedents))

    def test_no_cell_is_set_by_label(self, hand, monkeypatch):
        master, _, _ = hand
        monkeypatch.setattr(pd.core.indexing._LocIndexer, '__setitem__',
                            lambda *args: (_ for _ in ()).throw(AssertionError('a cell was set by label')))
        vis_rules.matrix_rule_base_form(master.get_rulebases()[1])

    def test_repeated_variable_names_set_every_column_of_the_name_to_the_last_code(self, hand):
        master, _, _ = hand
        base = copy.deepcopy(master.get_rulebases()[1])
        base.antecedents[1].name = base.antecedents[0].name
        base.antecedents[3].name = base.antecedents[0].name
        fast = vis_rules.matrix_rule_base_form(base)
        assert _same_frame(fast, _slow_matrix_rule_base_form(base))
        name = base.antecedents[0].name
        last = [rule.antecedents[3] for rule in base.rules]
        assert all(fast.iloc[:, j].tolist() == [float(c) for c in last] for j in (0, 1, 3))
        assert list(fast.columns)[:2] == [name, name]

    def test_names_that_are_not_strings_and_rules_that_do_not_fit_keep_the_old_path(self, hand):
        master, _, _ = hand
        base = copy.deepcopy(master.get_rulebases()[1])
        for i, variable in enumerate(base.antecedents):
            variable.name = i % 2
        assert _same_frame(vis_rules.matrix_rule_base_form(base), _slow_matrix_rule_base_form(base))
        short = copy.copy(master.get_rulebases()[1])
        short.rules = short.rules[:1] + [rl.RuleSimple([0, 0])]
        with pytest.raises(IndexError):
            _slow_matrix_rule_base_form(short)
        with pytest.raises(IndexError):
            vis_rules.matrix_rule_base_form(short)
        longer = copy.copy(master.get_rulebases()[1])
        longer.rules = [rl.RuleSimple(list(r.antecedents) + [1]) for r in longer.rules]  # a code too many is ignored
        assert _same_frame(vis_rules.matrix_rule_base_form(longer), _slow_matrix_rule_base_form(longer))

    def test_the_dtype_and_the_labels(self, hand):
        master, _, _ = hand
        frame = vis_rules.matrix_rule_base_form(master.get_rulebases()[1])
        assert all(str(dtype) == 'float64' for dtype in frame.dtypes)
        assert isinstance(frame.index, pd.RangeIndex) and list(frame.columns) == [v.name for v in master.antecedents]


def _slow_filter_useless_columns(df):
    """filter_useless_columns as it was: one drop per column."""
    for column in df.columns:
        if (df[column] == -1).all():
            df.drop(column, axis=1, inplace=True)
    return df


def _run(function, frame):
    """The result, or the error, and the state the frame is left in."""
    try:
        out = function(frame)
        return ('returned', out is frame, frame.copy(), None)
    except Exception as error:  # noqa: BLE001
        return ('raised', type(error), frame.copy(), str(error))


FRAMES = {
    'plain': lambda: pd.DataFrame([[-1, 0, -1], [-1, 2, -1], [-1, 1, -1]], columns=list('abc')),
    'floats and nan': lambda: pd.DataFrame([[-1.0, np.nan, -1], [-1.0, 2, -1]], columns=list('abc')),
    'nothing to drop': lambda: pd.DataFrame([[0, 1], [2, 1]], columns=['x', 'y']),
    'all dropped': lambda: pd.DataFrame([[-1, -1], [-1, -1]], columns=['x', 'y']),
    'no rows': lambda: pd.DataFrame(np.zeros((0, 3)), columns=list('abc')),
    'no columns': lambda: pd.DataFrame(np.zeros((3, 0))),
    'integer labels': lambda: pd.DataFrame([[-1, 0, -1], [-1, 1, -1]]),
    'index not a range': lambda: pd.DataFrame([[-1, 0], [-1, 1]], columns=['p', 'q'], index=[5, 7]),
    'objects': lambda: pd.DataFrame([['-1', 0], [-1, 1]], columns=['p', 'q'], dtype=object),
    'repeated labels': lambda: pd.DataFrame([[-1, 0, -1, 4], [-1, 2, -1, 5]], columns=list('abab')),
    'repeated label after others': lambda: pd.DataFrame([[-1, -1, 3, 4], [-1, -1, 5, 6]], columns=list('xyaa')),
    'multi index': lambda: pd.DataFrame([[-1, 0], [-1, 1]], columns=pd.MultiIndex.from_tuples([('a', 1), ('a', 2)])),
}


class TestFilterUselessColumns:
    """EVAL-22: the useless columns are dropped with one call."""

    @pytest.mark.parametrize('label', list(FRAMES))
    def test_the_result_and_the_state_of_the_frame_equal_the_loop(self, label):
        fast, slow = _run(vis_rules.filter_useless_columns, FRAMES[label]()), _run(_slow_filter_useless_columns, FRAMES[label]())
        assert fast[:2] == slow[:2] and fast[3] == slow[3]
        assert _same_frame(fast[2], slow[2])

    def test_one_drop_for_all_the_columns(self, monkeypatch):
        calls = []
        original = pd.DataFrame.drop
        monkeypatch.setattr(pd.DataFrame, 'drop', lambda self, *args, **kwargs: calls.append(1) or original(self, *args, **kwargs))
        wide = pd.DataFrame(-np.ones((4, 50)))
        wide[7] = [0, 1, 2, 3]
        wide[31] = [-1, 5, -1, 5]
        out = vis_rules.filter_useless_columns(wide)
        assert out is wide and list(out.columns) == [7, 31] and calls == [1]
        calls.clear()
        vis_rules.filter_useless_columns(pd.DataFrame([[0, 1], [2, 3]]))
        assert calls == []  # nothing to drop: no call at all

    def test_a_frame_from_a_rule_base(self, hand):
        master, _, _ = hand
        for base in master.get_rulebases():
            fast = vis_rules.filter_useless_columns(vis_rules.matrix_rule_base_form(base))
            slow = _slow_filter_useless_columns(_slow_matrix_rule_base_form(base))
            assert _same_frame(fast, slow)

    def test_a_repeated_label_raises_after_dropping_what_came_before_it(self):
        frame = FRAMES['repeated label after others']()
        with pytest.raises(ValueError):
            vis_rules.filter_useless_columns(frame)
        assert list(frame.columns) == ['a', 'a']  # x and y were dropped in place before the first repeated label


# ------------------------------------------------------------------------------------------------ evaluation report
class _Counting:
    """A classifier that counts the rows it is asked to predict and can fail on one split."""

    def __init__(self, clf, fail_rows=None, classes_names=None):
        self.clf, self.fail_rows, self.calls = clf, fail_rows, []
        self.classes_names = clf.classes_names if classes_names is None else classes_names

    def predict(self, X):
        self.calls.append(len(X))
        if len(X) == self.fail_rows:
            raise RuntimeError('cannot predict these')
        return self.clf.predict(X)

    def print_rules(self, *args, **kwargs):
        return self.clf.print_rules(*args, **kwargs)


class _EachMetricPredicts(eval_tools.FuzzyEvaluator):
    """The evaluator as it was for the report: every metric predicts (an own ``predict`` is why the report does not share)."""

    def predict(self, X):
        return super().predict(X)


@pytest.fixture(scope='module')
def split():
    clf, X, y = _fit(fs.FUZZY_SETS.t1)
    return clf, X[:60], y[:60], X[60:], y[60:]


class TestReport:
    """EVAL-23: the report predicts each split once, in the order it prints."""

    @pytest.mark.parametrize('flags', [(True, True), (True, False), (False, True), (False, False)])
    def test_the_printed_report_equals_the_one_that_predicts_for_every_metric(self, split, capsys, flags):
        clf, X_train, y_train, X_test, y_test = split
        accuracy, matthew = flags
        shared, each = _Counting(clf), _Counting(clf)
        eval_tools.FuzzyEvaluator(shared).eval_fuzzy_model(X_train, y_train, X_test, y_test, plot_partitions=False,
                                                           print_rules=False, print_accuracy=accuracy, print_matthew=matthew)
        shared_out = capsys.readouterr().out
        _EachMetricPredicts(each).eval_fuzzy_model(X_train, y_train, X_test, y_test, plot_partitions=False,
                                                   print_rules=False, print_accuracy=accuracy, print_matthew=matthew)
        assert capsys.readouterr().out == shared_out
        assert len(shared.calls) == (2 if accuracy or matthew else 0)
        assert shared.calls == [60, len(X_test)][:len(shared.calls)]
        assert len(each.calls) == 2 * (accuracy + matthew)  # it was two predictions per metric

    def test_the_order_of_printing_and_failing_is_kept(self, split, capsys):
        clf, X_train, y_train, X_test, y_test = split
        for kwargs in ({}, {'print_accuracy': False}):
            outputs = []
            for evaluator in (eval_tools.FuzzyEvaluator, _EachMetricPredicts):
                with pytest.raises(RuntimeError, match='cannot predict'):
                    evaluator(_Counting(clf, fail_rows=len(X_test))).eval_fuzzy_model(
                        X_train, y_train, X_test, y_test, plot_partitions=False, print_rules=False, **kwargs)
                outputs.append(capsys.readouterr().out)
            assert outputs[0] == outputs[1] and 'Train performance' in outputs[0] and 'Test performance' not in outputs[0]

    def test_an_evaluator_with_its_own_predict_or_get_metric_is_asked_for_every_metric(self, split):
        clf, X_train, y_train, X_test, y_test = split
        asked = []

        class Own(eval_tools.FuzzyEvaluator):
            def get_metric(self, metric, X_true, y_true, **kwargs):
                asked.append(metric)
                return super().get_metric(metric, X_true, y_true, **kwargs)

        Own(clf).eval_fuzzy_model(X_train, y_train, X_test, y_test, plot_partitions=False, print_rules=False)
        assert asked == ['accuracy_score'] * 2 + ['matthews_corrcoef'] * 2
        evaluator = eval_tools.FuzzyEvaluator(clf)
        seen = []
        evaluator.predict = lambda X: seen.append(len(X)) or clf.predict(X)  # an own predict on the instance
        evaluator.eval_fuzzy_model(X_train, y_train, X_test, y_test, plot_partitions=False, print_rules=False)
        assert len(seen) == 4

    def test_get_metric_still_predicts_each_time_it_is_called(self, split):
        clf, X_train, y_train, _, _ = split
        counting = _Counting(clf)
        evaluator = eval_tools.FuzzyEvaluator(counting)
        values = [evaluator.get_metric('accuracy_score', X_train, y_train) for _ in range(3)]
        assert len(counting.calls) == 3 and len(set(values)) == 1
        with pytest.raises(ValueError, match='not found'):
            evaluator.get_metric('nonsense', X_train, y_train)

    @pytest.mark.parametrize('names', [['low', 'mid', 'high'], np.array(['low', 'mid', 'high']), ('low', 'mid', 'high'),
                                       list(np.array(['low', 'mid', 'high'])), ['low', 'mid', 'high', 'mid'], ['low', 5, 'high', 'mid']])
    def test_text_labels_are_indexed_as_list_index_does(self, names):
        labels = np.array(['high', 'low', 'mid', 'low', 'mid', 'high'])
        expected = np.array([list(names).index(str(y)) for y in labels])
        got = eval_tools._label_indexes(names, labels)
        assert np.array_equal(got, expected) and got.dtype == expected.dtype
        assert eval_tools._label_indexes(names, labels[:0]).dtype == np.array([]).dtype

    def test_a_missing_label_is_the_error_of_list_index(self):
        for names in (['low', 'mid'], np.array(['low', 'mid']), [1, 2]):
            with pytest.raises(ValueError) as fast:
                eval_tools._label_indexes(names, np.array(['low', 'zzz']))
            with pytest.raises(ValueError) as slow:
                [list(names).index(str(y)) for y in np.array(['low', 'zzz'])]
            assert str(fast.value) == str(slow.value)

    def test_names_that_can_be_used_up_are_listed_for_every_label(self):
        names = iter(['low', 'mid'])
        with pytest.raises(ValueError):  # the iterator is empty for the second label, as it always was
            eval_tools._label_indexes(names, np.array(['low', 'mid']))

    def test_text_labels_against_class_indexes(self, split):
        clf, X_train, y_train, X_test, y_test = split
        names = ['low', 'mid', 'high']
        counting = _Counting(clf, classes_names=names)
        text = np.array(names)[y_test]
        evaluator = eval_tools.FuzzyEvaluator(counting)
        assert evaluator.get_metric('accuracy_score', X_test, text) == evaluator.get_metric('accuracy_score', X_test, y_test)
