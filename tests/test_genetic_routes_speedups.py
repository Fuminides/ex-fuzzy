"""Exact speed-ups of the routes of the genetic rule search that the scalar array route does not take: general Type-2
and non-numeric labels, custom losses, thread runners, checkpoints, the batched population decoder, the rule-pool
search and the Type-2 denominator (see LLM/performance/speedup_audit/ga_classifier.md).

Each test pins the new code against a slower computation written here, so it keeps its meaning without the old code.
"""
import numpy as np
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import _fitness
from ex_fuzzy import eval_rules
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


# ---------------------------------------------------------------------------------------------------- GA-08
def _custom_problem(loss, nRules=8, fixed=True):
    X, y = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1) if fixed else None
    problem = evf.FitRuleBase(X, y, nRules, 2, 3, linguistic_variables=partitions)
    problem.fitness_func = loss
    return problem


def _loss_on_the_problem_data(rule_base, X, y, tolerance, alpha=0.0, beta=0.0, precomputed_truth=None):
    return float(np.mean(rule_base.winning_rule_predict(X, precomputed_truth=precomputed_truth) == y))


def _loss_on_a_copy(rule_base, X, y, tolerance, alpha=0.0, beta=0.0, precomputed_truth=None):
    return float(np.mean(rule_base.winning_rule_predict(X.copy(), precomputed_truth=precomputed_truth) == y))


def _loss_that_does_not_predict(rule_base, X, y, tolerance, alpha=0.0, beta=0.0, precomputed_truth=None):
    return float(sum(rule.score for rule in rule_base.get_rules()))


def _loss_that_edits_the_firing(rule_base, X, y, tolerance, alpha=0.0, beta=0.0, precomputed_truth=None):
    firing = rule_base.compute_firing_strengths(X, precomputed_truth)
    kept = float(firing.sum())
    firing[...] = 0.0                                      # its own array: it may do what it likes with it
    return kept + float(np.mean(rule_base.winning_rule_predict(X, precomputed_truth=precomputed_truth) == y))


def _firing_tables(monkeypatch):
    """The distinct firing arrays ``MasterRuleBase.compute_firing_strengths`` hands out (a cache hit repeats one),
    and the number of requests."""
    seen, requests = [], []
    original = rules.MasterRuleBase.compute_firing_strengths

    def spy(self, X, precomputed_truth=None):
        result = original(self, X, precomputed_truth)
        requests.append(1)
        if not any(result is earlier for earlier in seen):
            seen.append(result)
        return result
    monkeypatch.setattr(rules.MasterRuleBase, 'compute_firing_strengths', spy)
    return seen, requests


@pytest.mark.parametrize('loss, tables_per_candidate', [
    (_loss_on_the_problem_data, 2), (_loss_on_a_copy, 2), (_loss_that_does_not_predict, 1),
    (_loss_that_edits_the_firing, 3)],
    ids=['predicts-on-the-data', 'predicts-on-a-copy', 'does-not-predict', 'edits-the-firing'])
def test_a_custom_loss_fires_the_rules_itself_and_scores_as_without_a_scope(monkeypatch, loss, tables_per_candidate):
    # The weights share one table among themselves; the loss gets fresh ones, so editing them changes nothing.
    problem = _custom_problem(loss)
    genes = _genes(problem, 6, 5)
    reference = []
    for gene in genes:                                     # the definition, with no scope around it
        rule_base = problem._construct_ruleBase(gene, problem.fuzzy_type)
        if rule_base.get_rules():
            eval_rules.evalRuleBase(rule_base, problem.X, problem.y,
                                    precomputed_truth=problem._precomputed_truth).add_rule_weights()
            reference.append(1 - loss(rule_base, problem.X, problem.y, problem.tolerance, problem.alpha_,
                                      problem.beta_, problem._precomputed_truth))
        else:
            reference.append(1 - 0.0)
    tables, _ = _firing_tables(monkeypatch)
    found = []
    for gene in genes:
        out = {}
        problem._evaluate(gene.copy(), out)
        found.append(out['F'])
    assert found == reference
    nonempty = sum(1 for gene in genes if problem._construct_ruleBase(gene, problem.fuzzy_type).get_rules())
    assert len(tables) == nonempty * tables_per_candidate


@pytest.mark.parametrize('fuzzy_type', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_the_built_in_objective_computes_the_firing_of_a_candidate_once(monkeypatch, fuzzy_type):
    X, y = load_iris(return_X_y=True)
    problem = evf.FitRuleBase(X, y, 8, 2, 3, linguistic_variables=utils.construct_partitions(X, fuzzy_type),
                              fuzzy_type=fuzzy_type)
    genes = _genes(problem, 6, 5)
    reference = []
    for gene in genes:                                     # the objective called with no scope around it
        rule_base = problem._construct_ruleBase(gene, problem.fuzzy_type)
        score = problem.fitness_func(rule_base, problem.X, problem.y, problem.tolerance, problem.alpha_,
                                     problem.beta_, problem._precomputed_truth)
        reference.append(problem._objectives(score))
    tables, requests = _firing_tables(monkeypatch)
    found = []
    for gene in genes:
        out = {}
        problem._evaluate_slow(gene.copy(), out)
        found.append(out['F'])
    assert all(np.array_equal(a, b) for a, b in zip(found, reference))
    assert len(requests) > 2 * len(genes) and len(tables) <= 2 * len(genes)


def test_the_firing_scope_of_a_candidate_is_released_after_its_evaluation():
    X, y = load_iris(return_X_y=True)
    problem = evf.FitRuleBase(X, y, 8, 2, 3, linguistic_variables=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    holder = []
    original = problem._construct_ruleBase

    def keep(*arguments, **keywords):
        rule_base = original(*arguments, **keywords)
        holder.append(rule_base)
        return rule_base
    problem._construct_ruleBase = keep
    problem._evaluate_slow(_genes(problem, 1, 6)[0], {})
    assert holder and not hasattr(holder[0], '_scoped_firing_cache')
