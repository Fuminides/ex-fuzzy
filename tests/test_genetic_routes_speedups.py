"""Exact speed-ups of the routes of the genetic rule search that the scalar array route does not take: general Type-2
and non-numeric labels, custom losses, thread runners, checkpoints, the batched population decoder, the rule-pool
search and the Type-2 denominator (see LLM/performance/speedup_audit/ga_classifier.md).

Each test pins the new code against a slower computation written here, so it keeps its meaning without the old code.
"""
import numpy as np
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import _fitness
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules
from ex_fuzzy import utils


def _genes(problem, count, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(count, problem.n_var))


class _Counter:
    """Counts the calls of a method of ``evf.FitRuleBase`` (or any class) while it stays in force."""

    def __init__(self, monkeypatch, owner, name):
        self.calls = 0
        original = getattr(owner, name)

        def counted(*arguments, **keywords):
            self.calls += 1
            return original(*arguments, **keywords)
        monkeypatch.setattr(owner, name, counted)


# ---------------------------------------------------------------------------------------------------- GA-12
def _general_type_2(nRules=8, nAnts=2, seed=0, **options):
    X, y = load_iris(return_X_y=True)
    keep = np.random.default_rng(seed).choice(len(X), 60, replace=False)
    X, y = X[keep], y[keep]
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.gt2)
    return evf.FitRuleBase(X, y, nRules, nAnts, 3, fuzzy_type=fs.FUZZY_SETS.gt2, linguistic_variables=partitions,
                           **options)


def _string_labels(nRules=8, nAnts=2):
    X, y = load_iris(return_X_y=True)
    names = np.array(['setosa', 'versicolor', 'virginica'])
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    return evf.FitRuleBase(X, names[y], nRules, nAnts, 3, linguistic_variables=partitions)


def _score_with_repeats(problem, genes, order):
    """The objective of ``genes[i] for i in order``, through ``_evaluate`` in a cache scope."""
    found = []
    with _fitness._fitness_cache_scope(problem, True, 20):
        for index in order:
            out = {}
            problem._evaluate(genes[index].copy(), out)
            found.append(out['F'])
    return found


@pytest.mark.parametrize('make', [_general_type_2, _string_labels], ids=['general-type-2', 'string-labels'])
def test_the_object_route_scores_each_genotype_once_and_gets_the_slow_values(monkeypatch, make):
    problem = make()
    genes = _genes(problem, 6, 1)
    order = [0, 1, 0, 2, 2, 3, 1, 0, 4, 5, 3, 5, 5]
    slow = []
    for gene in genes:                                   # the definition: the object route, no cache
        out = {}
        problem._evaluate_slow(gene.copy(), out)
        slow.append(out['F'])
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_evaluate_slow')
    cached = _score_with_repeats(problem, genes, order)
    assert counter.calls == len(set(order))
    assert [float(value) for value in cached] == [float(slow[index]) for index in order]


@pytest.mark.parametrize('make', [_general_type_2, _string_labels], ids=['general-type-2', 'string-labels'])
def test_the_object_route_without_a_cache_scope_scores_every_call(monkeypatch, make):
    problem = make()
    genes = _genes(problem, 3, 2)
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_evaluate_slow')
    for index in (0, 1, 0, 0, 2, 1):
        problem._evaluate(genes[index].copy(), {})
    assert counter.calls == 6


def test_the_object_route_keeps_no_score_while_a_growing_subset_is_active(monkeypatch):
    """The numeric route keeps the scores of earlier subsets; this route never did, so it must not start."""
    problem = _general_type_2()
    gene = _genes(problem, 1, 3)[0]
    rows = np.arange(0, len(problem.X), 2)
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_evaluate_slow')
    scores = {}
    with _fitness._fitness_cache_scope(problem, True, 20):
        problem._activate_rows(rows)
        for label in ('first', 'second'):
            out = {}
            problem._evaluate(gene.copy(), out)
            scores[label] = out['F']
        subset_calls = counter.calls
        problem._restore_rows()
        for label in ('full', 'full again'):
            out = {}
            problem._evaluate(gene.copy(), out)
            scores[label] = out['F']
    assert subset_calls == 2                              # nothing was read or stored on the subset
    assert counter.calls == 3                             # the full data scores once, then hits
    expected = {}
    problem._activate_rows(rows)
    problem._evaluate_slow(gene.copy(), expected)
    assert scores['first'] == scores['second'] == expected['F']
    problem._restore_rows()
    problem._evaluate_slow(gene.copy(), expected)
    assert scores['full'] == scores['full again'] == expected['F']


def test_a_general_type_2_fit_equals_the_fit_that_scores_every_candidate(monkeypatch):
    X, y = load_iris(return_X_y=True)
    keep = np.random.default_rng(0).choice(len(X), 60, replace=False)
    X, y = X[keep], y[keep]
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.gt2)

    def fit():
        model = evf.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, fuzzy_type=fs.FUZZY_SETS.gt2,
                                             linguistic_variables=partitions)
        model.fit(X, y, n_gen=6, pop_size=14, random_state=0, patience=None, record_incumbents=True)
        return model
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_evaluate_slow')
    cached = fit()
    cached_calls = counter.calls
    monkeypatch.setattr(evf.FitRuleBase, '_evaluate_objects_cached', evf.FitRuleBase._evaluate_slow)
    counter.calls = 0
    plain = fit()
    assert cached_calls < counter.calls
    assert np.array_equal(cached.search_log_['performance'], plain.search_log_['performance'])
    assert cached.performance == plain.performance
    assert cached.rule_base.print_rules(True) == plain.rule_base.print_rules(True)
    assert np.array_equal(cached.predict(X), plain.predict(X))
    assert np.array_equal(cached.predict_proba(X), plain.predict_proba(X))
