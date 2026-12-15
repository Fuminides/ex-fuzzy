"""Faster support and confidence of rules (EVAL-06), the report's single firing (EVAL-07) and the imports of the
evaluation modules (EVAL-24, REG-17) give the same numbers as before.

Each test compares with a reference written here from NumPy calls on one rule at a time (the way the evaluator used to
compute), not with the code under test.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from ex_fuzzy import eval_rules
from ex_fuzzy import fuzzy_sets as fs


# ------------------------------------------------------------------------------ EVAL-06: support and confidence
class _Rule:
    pass


class _StubRuleBase:
    """The part of a MasterRuleBase that ``evalRuleBase`` reads, around a given firing matrix."""

    def __init__(self, firing, consequents, fuzzy_type):
        self.firing, self.consequents, self.kind = firing, list(consequents), fuzzy_type
        self.rules = [_Rule() for _ in self.consequents]

    def compute_firing_strengths(self, X, precomputed_truth=None):
        return self.firing

    def get_rules(self):
        return self.rules

    def get_consequents(self):
        return self.consequents

    def get_consequents_names(self):
        return ['a', 'b', 'c', 'd']

    def fuzzy_type(self):
        return self.kind


def _reference_support(firing, y, consequents, interval):
    """Rule by rule: its class mask, its strided column of the firing, one mean."""
    res = np.zeros((len(consequents), 2)) if interval else np.zeros(len(consequents))
    for ix, consequent in enumerate(consequents):
        match = np.array(np.equal(y, consequent), dtype=int)
        column = firing[:, ix]
        if interval:
            res[ix, 0] = np.mean(column[:, 0] * match)
            res[ix, 1] = np.mean(column[:, 1] * match)
        else:
            res[ix] = np.mean(column * match)
    return np.mean(res, axis=1) if interval else res


def _reference_confidence(firing, y, consequents, interval):
    res = np.zeros((len(consequents), 2)) if interval else np.zeros(len(consequents))
    for ix, consequent in enumerate(consequents):
        match = np.equal(y, consequent)
        column = firing[:, ix]
        total = np.sum(column)
        res[ix] = 0 if total == 0 else np.sum(column[match]) / total
    return np.mean(res, axis=1) if interval else res


def _firing(rng, kind, n, n_rules, variant, dtype):
    shape = (n, n_rules) if kind == 't1' else (n, n_rules, 2)
    if variant == 'ties':
        values = rng.integers(0, 5, size=shape) / 4.0
    else:
        values = rng.uniform(size=shape)
    if kind != 't1':
        values = np.sort(values, axis=-1)
    if variant == 'silent':  # rules that fire on nothing, samples that fire nothing
        values[:, ::3] = 0.0
        values[rng.random(n) < 0.3] = 0.0
    if variant == 'nan':
        values[rng.random(n) < 0.2] = np.nan
    return values.astype(dtype)


CASES = [
    # (fuzzy type, samples, rules, classes, consequents, variant, dtype)
    ('t1', 3000, 17, 3, 'grouped', 'uniform', np.float64),
    ('t1', 3000, 17, 3, 'grouped', 'uniform', np.float32),
    ('t1', 1001, 9, 4, 'gap', 'ties', np.float64),
    ('t1', 200, 12, 3, 'interleaved', 'silent', np.float64),
    ('t1', 129, 5, 2, 'one class', 'nan', np.float64),
    ('t1', 1, 4, 3, 'grouped', 'uniform', np.float64),
    ('t1', 7, 1, 2, 'grouped', 'uniform', np.float64),
    ('t2', 3000, 17, 3, 'grouped', 'uniform', np.float64),
    ('t2', 3000, 17, 3, 'grouped', 'uniform', np.float32),
    ('t2', 1001, 9, 4, 'gap', 'ties', np.float64),
    ('t2', 200, 12, 3, 'interleaved', 'silent', np.float64),
    ('t2', 129, 5, 2, 'grouped', 'nan', np.float64),
    ('gt2', 777, 8, 3, 'grouped', 'uniform', np.float64),
    ('gt2', 64, 6, 3, 'interleaved', 'silent', np.float32),
]


def _consequents(rng, pattern, n_rules, n_classes):
    if pattern == 'grouped':
        return sorted(rng.integers(0, n_classes, size=n_rules).tolist())
    if pattern == 'gap':  # no rule speaks for class 1
        return sorted(rng.choice([c for c in range(n_classes) if c != 1], size=n_rules).tolist())
    if pattern == 'one class':
        return [n_classes - 1] * n_rules
    return rng.integers(0, n_classes, size=n_rules).tolist()  # not grouped by class


@pytest.fixture(params=['default', 'grouped'])
def route(request, monkeypatch):
    """The thresholds as shipped, and the grouped route forced on every size of rule base."""
    if request.param == 'grouped':
        monkeypatch.setattr(eval_rules, '_GROUPED_MIN_RULES', 1)
    return request.param


def _evaluator(kind, firing, consequents, y):
    base = _StubRuleBase(firing, consequents, getattr(fs.FUZZY_SETS, kind))
    return eval_rules.evalRuleBase(base, np.zeros((len(y), 1)), y), base


@pytest.mark.parametrize('kind, n, n_rules, n_classes, pattern, variant, dtype', CASES)
def test_support_and_confidence_are_the_per_rule_values_to_the_bit(route, kind, n, n_rules, n_classes, pattern, variant,
                                                                  dtype):
    rng = np.random.default_rng(n * 31 + n_rules)
    firing = _firing(rng, kind, n, n_rules, variant, dtype)
    consequents = _consequents(rng, pattern, n_rules, n_classes)
    y = rng.integers(0, n_classes, size=n)
    evaluator, base = _evaluator(kind, firing, consequents, y)
    interval = kind != 't1'

    support = evaluator.compute_pattern_support()
    confidence = evaluator.compute_pattern_confidence()
    expected_support = _reference_support(firing, y, consequents, interval)
    expected_confidence = _reference_confidence(firing, y, consequents, interval)

    assert support.tobytes() == expected_support.tobytes()
    assert confidence.tobytes() == expected_confidence.tobytes()
    # the weights written on the rules are the same product of the same two arrays
    evaluator.add_rule_weights()
    assert np.array([r.support for r in base.rules]).tobytes() == expected_support.tobytes()
    assert np.array([r.confidence for r in base.rules]).tobytes() == expected_confidence.tobytes()
    assert np.array([r.score for r in base.rules]).tobytes() == (expected_confidence * expected_support).tobytes()


@pytest.mark.parametrize('kind', ['t1', 't2'])
def test_sums_follow_numpys_own_for_every_length(route, kind):
    """The grouped sums reduce contiguous rows of a rules x samples table: they must equal the sum of one strided
    column, whatever the number of samples (NumPy's pairwise bracketing depends on it)."""
    rng = np.random.default_rng(5)
    for n in list(range(1, 40)) + [63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 4097]:
        firing = _firing(rng, kind, n, 4, 'uniform', np.float64)
        y = rng.integers(0, 2, size=n)
        consequents = [0, 0, 1, 1]
        evaluator, _ = _evaluator(kind, firing, consequents, y)
        interval = kind != 't1'
        assert evaluator.compute_pattern_support().tobytes() == _reference_support(
            firing, y, consequents, interval).tobytes(), n
        assert evaluator.compute_pattern_confidence().tobytes() == _reference_confidence(
            firing, y, consequents, interval).tobytes(), n


def test_the_class_masks_are_built_once_per_class_with_rules(monkeypatch):
    monkeypatch.setattr(eval_rules, '_GROUPED_MIN_RULES', 1)
    rng = np.random.default_rng(1)
    firing = _firing(rng, 't1', 50, 9, 'uniform', np.float64)
    consequents = [0, 0, 0, 2, 2, 2, 2, 3, 3]  # class 1 has no rule: its mask is never needed
    y = rng.integers(0, 4, size=50)
    evaluator, _ = _evaluator('t1', firing, consequents, y)
    calls = []
    original = np.equal
    monkeypatch.setattr(eval_rules.np, 'equal', lambda a, b, *args, **kw: calls.append(b) or original(a, b, *args, **kw))
    evaluator.compute_pattern_support()
    evaluator.compute_pattern_confidence()
    assert sorted(calls) == [0, 0, 2, 2, 3, 3]


def test_labels_given_as_a_column_keep_their_old_results_and_errors(route):
    rng = np.random.default_rng(2)
    firing = _firing(rng, 't1', 40, 5, 'uniform', np.float64)
    consequents = [0, 0, 1, 1, 2]
    y = rng.integers(0, 3, size=40)
    evaluator, _ = _evaluator('t1', firing, consequents, y)
    column = y.reshape(-1, 1)
    # the support has always accepted a column of labels; the confidence has always refused it
    assert evaluator.compute_pattern_support(None, column).tobytes() == _reference_support(
        firing, y, consequents, False).tobytes()
    with pytest.raises(IndexError):
        evaluator.compute_pattern_confidence(None, column)
    # labels too short for the samples fail in NumPy's broadcast, as they did
    with pytest.raises(ValueError):
        evaluator.compute_pattern_support(None, y[:-1])


def test_a_rule_base_without_rules_gives_empty_arrays():
    for kind in ('t1', 't2'):
        firing = np.zeros((6, 0) if kind == 't1' else (6, 0, 2))
        evaluator, _ = _evaluator(kind, firing, [], np.zeros(6, dtype=int))
        assert evaluator.compute_pattern_support().shape == (0,)
        assert evaluator.compute_pattern_confidence().shape == (0,)


# ------------------------------------------------------------------------ EVAL-07: the report's one firing
def _wine_like(n=150, d=4, classes=3, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.argmax(X[:, :classes] + 0.5 * rng.normal(size=(n, classes)), axis=1)
    return X, y


@pytest.mark.parametrize('fuzzy_type', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_rule_report_fires_the_rules_once_and_its_rows_are_the_evaluators(monkeypatch, fuzzy_type):
    from ex_fuzzy import evolutionary_fit as evf
    from ex_fuzzy import rule_protocol, rules
    X, y = _wine_like()
    model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=2, fuzzy_type=fuzzy_type, n_linguistic_variables=3)
    model.fit(X, y, n_gen=3, pop_size=10, random_state=0)

    calls = []
    original = rules.MasterRuleBase.compute_firing_strengths

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(rules.MasterRuleBase, 'compute_firing_strengths', counted)
    report = rule_protocol.rule_report(model, X, y)
    # the report's own firing, and no other for the support and the confidence of its rules
    assert len(calls) == 1
    monkeypatch.undo()

    evaluator = eval_rules.evalRuleBase(model.rule_base, X, y)
    assert [row['support'] for row in report['rules']] == evaluator.compute_pattern_support().tolist()
    assert [row['confidence'] for row in report['rules']] == evaluator.compute_pattern_confidence().tolist()


# ------------------------------------------------------------- EVAL-24: what the evaluation modules import
PACKAGE_PARENT = os.path.join(os.path.dirname(__file__), '..')


def _run_isolated(code: str) -> subprocess.CompletedProcess:
    script = f"import sys\nsys.path.insert(0, {PACKAGE_PARENT!r})\n" + textwrap.dedent(code)
    return subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)


@pytest.mark.parametrize('module', ['eval_rules', 'bootstrapping_test', 'utils', 'persistence'])
def test_the_modules_that_need_no_estimator_load_neither_scikit_learn_nor_scipy(module):
    result = _run_isolated(f"""
        import ex_fuzzy.{module}
        loaded = sorted({{name.split('.')[0] for name in sys.modules}} & {{'sklearn', 'scipy'}})
        assert not loaded, loaded
    """)
    assert result.returncode == 0, result.stderr


def test_what_needs_scikit_learn_imports_it_where_it_runs():
    """Each of the evaluation's scikit-learn users still works from an interpreter that imported nothing else."""
    result = _run_isolated("""
        import numpy as np
        import ex_fuzzy.eval_rules as er, ex_fuzzy.eval_tools, ex_fuzzy.bootstrapping_test as bt
        from ex_fuzzy import evolutionary_fit as evf, fuzzy_sets as fs
        rng = np.random.default_rng(0)
        X = rng.normal(size=(80, 3)); y = (X[:, 0] > 0).astype(int)
        model = evf.BaseFuzzyRulesClassifier(nRules=4, nAnts=2).fit(X, y, n_gen=2, pop_size=8, random_state=0)
        evaluation = er.evalRuleBase(model.rule_base, X, y)
        evaluation.add_full_evaluation()
        assert evaluation.acc == (model.predict(X) == y).mean()
        evaluation.p_permutation_classifier_validation(n=3, r=2, random_state=0)
        assert len(bt.compute_rule_p_value(model, X, y, 3, 2)) == len(model.rule_base.get_rules())
        assert 0 <= ex_fuzzy.eval_tools.FuzzyEvaluator(model).get_metric('accuracy_score', X, y) <= 1
    """)
    assert result.returncode == 0, result.stderr


def test_a_classifier_is_told_from_a_rule_base_without_importing_the_mixin():
    from ex_fuzzy import bootstrapping_test as bt
    from ex_fuzzy import evolutionary_fit as evf
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    model = evf.BaseFuzzyRulesClassifier(nRules=4, nAnts=2).fit(X, (X[:, 0] > 0).astype(int), n_gen=2, pop_size=8,
                                                               random_state=0)
    assert bt._is_sklearn_classifier(model)
    assert not bt._is_sklearn_classifier(model.rule_base)
    result = _run_isolated("""
        import ex_fuzzy.bootstrapping_test as bt
        assert 'sklearn.base' not in sys.modules and not bt._is_sklearn_classifier(object())
        assert 'sklearn.base' not in sys.modules      # asking did not import it
    """)
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------ REG-17: the regressor's imports
def test_importing_the_regressor_does_not_load_sklearn_metrics_and_fit_and_score_still_work():
    result = _run_isolated("""
        import ex_fuzzy.evolutionary_fit_regression as efr
        assert 'sklearn.metrics' not in sys.modules, 'sklearn.metrics'
        assert 'ex_fuzzy.utils' not in sys.modules
        import numpy as np
        rng = np.random.default_rng(0)
        X = rng.uniform(size=(60, 3)); y = X[:, 0] + 0.1 * rng.normal(size=60)
        model = efr.BaseFuzzyRulesRegressor(nRules=4, nAnts=2).fit(X, y, n_gen=2, pop_size=8, random_state=0)
        from sklearn.metrics import r2_score
        assert model.score(X, y) == float(r2_score(y, model.predict(X)))
    """)
    assert result.returncode == 0, result.stderr
