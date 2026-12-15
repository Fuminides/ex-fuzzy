"""Faster support and confidence of rules (EVAL-06), the report's single firing (EVAL-07), the imports of the
evaluation modules (EVAL-24, REG-17), and the rule-mixture search (REG-20) give the same numbers as before.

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


# ------------------------------------------------ the pruning of the built-in scorer and the mixture's firing
def _partition_problem(fuzzy_type=fs.FUZZY_SETS.t1):
    from ex_fuzzy import utils
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, size=(400, 2))
    y = np.digitize(X[:, 0] + 0.3 * X[:, 1] + 0.1 * rng.normal(size=400), [0.45, 0.85])
    return X, y, utils.construct_partitions(X, fuzzy_type, n_partitions=3)


def _three_class_rule_base(variables, fuzzy_type=fs.FUZZY_SETS.t1):
    from ex_fuzzy import rules
    rule_lists = [[rules.RuleSimple([0, -1], 0)],
                  [rules.RuleSimple([1, -1], 1), rules.RuleSimple([-1, 1], 1), rules.RuleSimple([-1, 0], 1)],
                  [rules.RuleSimple([2, -1], 2), rules.RuleSimple([-1, 2], 2), rules.RuleSimple([2, 2], 2)]]
    base_class = rules.RuleBaseT1 if fuzzy_type == fs.FUZZY_SETS.t1 else rules.RuleBaseT2
    return rules.MasterRuleBase([base_class(variables, rule_list) for rule_list in rule_lists])


def _rules_of(rule_base):
    return [(tuple(np.asarray(r.antecedents).tolist()), r.consequent) for r in rule_base.get_rules()]


@pytest.mark.parametrize('fuzzy_type', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
@pytest.mark.parametrize('tolerance', [0.0, 0.05, 0.1])
def test_with_rule_weights_the_survivors_are_associated_with_their_own_weights(monkeypatch, fuzzy_type, tolerance):
    # ds_mode 2 weighs the firing by each rule's weight: after pruning, by the weights of the rules that are left.
    from ex_fuzzy import _fitness
    X, y, variables = _partition_problem(fuzzy_type)
    base = _three_class_rule_base(variables, fuzzy_type)
    base.ds_mode = 2
    for k, rule in enumerate(base.get_rules()):
        rule.weight = 0.1 * (k + 1)
    seen = []
    original = _fitness._association

    def association(firing, scores, weights, ds_mode):
        seen.append(np.array(weights, copy=True))
        return original(firing, scores, weights, ds_mode)

    monkeypatch.setattr(_fitness, '_association', association)
    _fitness.score_rulebase(base, X, y, tolerance, 0.0, 0.0, max_conditions=6)
    assert np.array_equal(seen[0], 0.1 * np.arange(1, 8))
    assert np.array_equal(seen[-1], [rule.weight for rule in base.get_rules()])


def test_the_firing_of_an_interval_rule_base_is_the_mean_of_its_bounds():
    from ex_fuzzy import rule_mixture as rm
    X, y, variables = _partition_problem(fs.FUZZY_SETS.t2)
    base = _three_class_rule_base(variables, fs.FUZZY_SETS.t2)
    bounds = np.asarray(base.compute_firing_strengths(X), dtype=float)
    assert bounds.shape == (len(X), 7, 2)
    assert rm.rule_firing(base, X).tobytes() == ((bounds[:, :, 0] + bounds[:, :, 1]) / 2).tobytes()


# ------------------------------------------- REG-20: a chromosome the search decoded before is not decoded again
class _StubObjective:
    """What ``_MixtureSearchProblem._evaluate`` reads of a ``MixtureObjective``: ``score``, ``cache``, ``last_key``."""

    def __init__(self):
        self.cache, self.scored, self.last_key = {}, [], None

    def score(self, rule_base, X, y, tolerance, alpha=0.0, beta=0.0, precomputed_truth=None):
        self.last_key = rule_base[0]              # the rule base's memo key: its first field
        self.scored.append(rule_base)
        if self.last_key not in self.cache:
            self.cache[self.last_key] = float(len(self.cache))
        return self.cache[self.last_key]


class _StubProblem:
    """Binds the real ``_evaluate`` to a problem whose decoder maps the chromosome ``[a, b, ...]`` to ``('a', ...)``."""

    def __init__(self, genotypes):
        import types
        self.mixture_objective, self._mixture_genotypes = _StubObjective(), genotypes
        self.decoded = []
        self.X = self.y = self._precomputed_truth = None
        self.tolerance, self.alpha_, self.beta_, self.fuzzy_type = 0.0, 0.0, 0.0, None
        from ex_fuzzy.evolutionary_fit import _MixtureSearchProblem
        self._evaluate = types.MethodType(_MixtureSearchProblem._evaluate, self)

    def _construct_ruleBase(self, x, fuzzy_type):
        self.decoded.append(np.asarray(x).tobytes())
        return (f'rb{int(np.asarray(x)[0]) // 10}', x.tobytes())   # chromosomes of one tens digit decode to one rule base

    def _objectives(self, score):
        return score

    def evaluate(self, x):
        out = {}
        self._evaluate(np.asarray(x), out)
        return out['F']


def _genotype_memo():
    from ex_fuzzy._fitness import _FitnessCache
    return _FitnessCache(100, 1 << 20)


def test_a_repeated_chromosome_is_neither_decoded_nor_scored_again():
    problem = _StubProblem(_genotype_memo())
    first = problem.evaluate([1.0, 2.0, 3.0])
    assert problem.evaluate([1.0, 2.0, 3.0]) == first
    assert len(problem.decoded) == 1 and len(problem.mixture_objective.scored) == 1
    # another chromosome of the same rule base: decoded, and its score comes from the objective's memo
    assert problem.evaluate([2.0, 2.0, 3.0]) == first
    assert len(problem.decoded) == 2 and len(problem.mixture_objective.scored) == 2
    assert problem.evaluate([2.0, 2.0, 3.0]) == first
    assert len(problem.decoded) == 2 and len(problem.mixture_objective.scored) == 2
    assert problem.evaluate([11.0, 2.0, 3.0]) != first                    # another rule base is not mistaken for it


def test_a_chromosome_whose_score_left_the_objectives_memo_is_scored_again():
    problem = _StubProblem(_genotype_memo())
    problem.evaluate([1.0, 2.0])
    problem.mixture_objective.cache.clear()                                # the objective's memo does not keep it
    problem.evaluate([1.0, 2.0])
    assert len(problem.decoded) == 2 and len(problem.mixture_objective.scored) == 2


def test_chromosomes_are_told_apart_by_dtype_and_by_every_byte():
    problem = _StubProblem(_genotype_memo())
    base = np.array([1.0, 2.0, 3.0, 4.0])
    problem.evaluate(base)
    problem.evaluate(base.astype(np.float32))                              # other dtype, other bytes
    problem.evaluate(base.view(np.int64))                                  # the same bytes as `base`, another dtype
    last = base.copy()
    last[-1] = 5.0                                                         # only the last element differs
    problem.evaluate(last)
    assert len(problem.decoded) == 4


def test_without_a_genotype_memo_every_chromosome_is_decoded_and_scored():
    problem = _StubProblem(None)
    for _ in range(3):
        problem.evaluate([1.0, 2.0])
    assert len(problem.decoded) == 3 and len(problem.mixture_objective.scored) == 3


def test_the_genotype_memo_lives_for_the_fit_and_is_dropped_on_return_and_on_error():
    from ex_fuzzy._fitness import _FitnessCache, _mixture_genotype_scope

    class Problem:
        _mixture_genotypes = None

    problem = Problem()
    with _mixture_genotype_scope(problem, True):
        assert isinstance(problem._mixture_genotypes, _FitnessCache)
    assert 'mixture_genotypes' not in ' '.join(vars(problem))
    with pytest.raises(RuntimeError):
        with _mixture_genotype_scope(problem, True):
            raise RuntimeError('a candidate failed')
    assert 'mixture_genotypes' not in ' '.join(vars(problem))
    with _mixture_genotype_scope(problem, False):
        assert 'mixture_genotypes' not in ' '.join(vars(problem))


def _recorded_search(monkeypatch, memo, pruning, capacity=None, fixed=False, seed=0):
    """A seeded mixture search with or without the genotype memo; what it evaluated, scored and remembered."""
    import contextlib
    from ex_fuzzy import _fitness, evolutionary_fit as evf, rule_mixture as rm, utils
    if not memo:
        monkeypatch.setattr(_fitness, '_mixture_genotype_scope', lambda problem, enabled: contextlib.nullcontext())
    if capacity is not None:
        original_init = rm.MixtureObjective.__init__

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.capacity = capacity

        monkeypatch.setattr(rm.MixtureObjective, '__init__', init)
    seen = dict(evaluated=[], scores=0, problem=None)
    original_evaluate, original_score = evf._MixtureSearchProblem._evaluate, rm.MixtureObjective.score

    def evaluate(self, x, out, *args, **kwargs):
        original_evaluate(self, x, out, *args, **kwargs)
        seen['evaluated'].append((np.asarray(x).tobytes(), np.asarray(out['F']).tobytes()))
        seen['problem'] = self

    def score(self, *args, **kwargs):
        seen['scores'] += 1
        return original_score(self, *args, **kwargs)

    monkeypatch.setattr(evf._MixtureSearchProblem, '_evaluate', evaluate)
    monkeypatch.setattr(rm.MixtureObjective, 'score', score)
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(150, 4))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=150), [0.5, 1.0])
    options = dict(nRules=8, nAnts=2, inference='mixture', mixture_search=True, mixture_pruning=pruning,
                   n_linguistic_variables=3)
    if fixed:
        options['linguistic_variables'] = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    model = evf.BaseFuzzyRulesClassifier(**options).fit(X, y, n_gen=10, pop_size=14, random_state=seed, patience=None)
    objective = seen['problem'].mixture_objective
    return dict(evaluated=seen['evaluated'], scores=seen['scores'], fits=objective.fits,
                memo={k: np.float64(v).tobytes() for k, v in objective.cache.items()},
                rules=model.print_rules(return_rules=True), proba=np.asarray(model.predict_proba(X)),
                problem=seen['problem'])


@pytest.mark.parametrize('pruning', ['winning_rule', 'mixture'])
@pytest.mark.parametrize('capacity, fixed', [(None, False), (None, True), (0, False), (6, True)])
def test_a_mixture_search_returns_what_it_returned_without_the_genotype_memo(monkeypatch, pruning, capacity, fixed):
    with monkeypatch.context() as patch:
        plain = _recorded_search(patch, False, pruning, capacity, fixed)
    with monkeypatch.context() as patch:
        remembered = _recorded_search(patch, True, pruning, capacity, fixed)
    assert remembered['evaluated'] == plain['evaluated']          # the same chromosomes, with the same objectives
    assert remembered['memo'] == plain['memo']                    # the objective's memo, key by key
    assert remembered['fits'] == plain['fits']
    assert remembered['rules'] == plain['rules']
    np.testing.assert_array_equal(remembered['proba'], plain['proba'])
    assert plain['scores'] == len(plain['evaluated'])             # without it every candidate is scored
    if capacity == 0:
        assert remembered['scores'] == plain['scores']            # nothing is in the memo to be found: nothing skipped
    else:
        assert remembered['scores'] < plain['scores']             # the search repeats chromosomes
    for run in (plain, remembered):
        assert 'mixture_genotypes' not in ' '.join(vars(run['problem']))   # dropped when the fit returned


@pytest.mark.parametrize('runner, enabled', [(1, True), (2, False)])
def test_the_genotype_memo_is_used_only_by_a_serial_search(monkeypatch, runner, enabled):
    # A thread runner evaluates candidates off the main thread, where the memo is not kept.
    from ex_fuzzy import _fitness, evolutionary_fit as evf
    scopes = []
    original = _fitness._mixture_genotype_scope

    def scope(problem, on):
        scopes.append(on)
        return original(problem, on)

    monkeypatch.setattr(_fitness, '_mixture_genotype_scope', scope)
    rng = np.random.default_rng(2)
    X = rng.uniform(size=(120, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=120) > 0.5).astype(int)
    evf.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, inference='mixture', mixture_search=True, n_linguistic_variables=3,
                                 runner=runner).fit(X, y, n_gen=3, pop_size=8, random_state=0, patience=None)
    assert scopes == [enabled]
