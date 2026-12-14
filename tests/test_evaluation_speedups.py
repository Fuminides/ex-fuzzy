"""
Tests of the exact speed-ups of the evaluation and statistics modules (bootstrap and permutation validation of
rules, pattern stability, conformal prediction, loading printed rule bases, rule tables).

Each class pins one change against a slow computation written here, so the test still means something when the
code it replaced is gone. The old and the new code were also compared bit for bit on many models and seeds,
including the state of NumPy's global generator.
"""
import numpy as np
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import bootstrapping_test as bt
from ex_fuzzy import eval_rules as evr
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules as rl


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
