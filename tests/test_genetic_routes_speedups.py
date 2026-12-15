"""Exact speed-ups of the routes of the genetic rule search that the scalar array route does not take: general Type-2
and non-numeric labels, custom losses, thread runners, checkpoints, the batched population decoder, the rule-pool
search and the Type-2 denominator (see LLM/performance/speedup_audit/ga_classifier.md).

Each test pins the new code against a slower computation written here, so it keeps its meaning without the old code.
"""
import contextlib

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


# ---------------------------------------------------------------------------------------------------- GA-07
class _RecordingRunner:
    """An elementwise runner that records what it is handed (and whether a worker sees a genotype cache)."""

    def __init__(self, problem):
        self.problem = problem
        self.calls = []
        self.saw_cache = False

    def __call__(self, f, X):
        self.calls.append(np.array(X))
        self.saw_cache = self.saw_cache or hasattr(self.problem, '_fitness_cache')
        return [f(x) for x in X]


def _fixed_problem(runner=None, **options):
    X, y = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    return evf.FitRuleBase(X, y, 8, 2, 3, linguistic_variables=partitions, thread_runner=runner, **options)


def _elementwise(problem, X):
    out = {}
    problem._evaluate_elementwise(X, out)
    return out['F']


@pytest.mark.parametrize('pareto', [False, True], ids=['one-objective', 'pareto'])
def test_a_runner_is_handed_only_the_unseen_genotypes_in_order(pareto):
    recorder = _RecordingRunner(None)
    problem = _fixed_problem(recorder, pareto=pareto)
    recorder.problem = problem
    genes = _genes(problem, 8, 7)
    first = genes[[0, 1, 0, 2, 2, 3]]
    second = genes[[3, 4, 1, 5, 4, 6, 7, 0]]
    reference = _fixed_problem(pareto=pareto)
    expected = [_elementwise(reference, population) for population in (first, second)]    # no scope: every row scored

    with _fitness._runner_cache_scope(problem, True, 10):
        scores = [_elementwise(problem, population) for population in (first, second)]
    assert [np.array_equal(a, b) for a, b in zip(scores, expected)] == [True, True]
    assert scores[0].shape == expected[0].shape
    assert [call.tolist() for call in recorder.calls] == [genes[[0, 1, 2, 3]].tolist(),
                                                           genes[[4, 5, 6, 7]].tolist()]
    assert not recorder.saw_cache                            # workers never see a shared mutable cache
    assert not hasattr(problem, '_runner_cache')             # the scope is released


def test_a_runner_with_every_genotype_cached_is_not_called():
    recorder = _RecordingRunner(None)
    problem = _fixed_problem(recorder)
    recorder.problem = problem
    genes = _genes(problem, 4, 8)
    with _fitness._runner_cache_scope(problem, True, 10):
        _elementwise(problem, genes)
        calls = len(recorder.calls)
        again = _elementwise(problem, genes[::-1])
        assert len(recorder.calls) == calls
    assert np.array_equal(again, _elementwise(_fixed_problem(), genes[::-1]))


def test_a_runner_scores_nothing_from_the_cache_while_a_growing_subset_is_active():
    recorder = _RecordingRunner(None)
    problem = _fixed_problem(recorder)
    recorder.problem = problem
    genes = _genes(problem, 3, 9)
    rows = np.arange(0, len(problem.X), 3)
    with _fitness._runner_cache_scope(problem, True, 10):
        _elementwise(problem, genes)                         # on all the rows: stored
        problem._activate_rows(rows)
        calls = len(recorder.calls)
        subset = _elementwise(problem, genes)
        assert len(recorder.calls) == calls + 1 and len(recorder.calls[-1]) == 3
        problem._restore_rows()
    reference = _fixed_problem()
    reference._activate_rows(rows)
    assert np.array_equal(subset, _elementwise(reference, genes))


@contextlib.contextmanager
def _no_runner_cache(problem, enabled, population=None):
    yield


_REAL_FITNESS_CACHE_SCOPE = _fitness._fitness_cache_scope


@contextlib.contextmanager
def _no_cache(problem, enabled, population=None):
    with _REAL_FITNESS_CACHE_SCOPE(problem, False, population):
        yield


def _iris_fit(init):
    X, y = load_iris(return_X_y=True)
    model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=2, n_linguistic_variables=3, **init)
    model.fit(X, y, n_gen=8, pop_size=20, random_state=0, patience=None, record_incumbents=True)
    return model, X


@pytest.mark.parametrize('init', [dict(runner=2), dict(runner=3, algorithm='nsga2'), dict(runner=2, ds_mode=2)],
                         ids=['two-threads', 'nsga2', 'weights'])
def test_a_fit_with_threads_equals_the_fit_that_scores_every_candidate(monkeypatch, init):
    cached, X = _iris_fit(init=init)
    monkeypatch.setattr(_fitness, '_runner_cache_scope', _no_runner_cache)
    plain, _ = _iris_fit(init=init)
    assert np.array_equal(cached.search_log_['performance'], plain.search_log_['performance'])
    assert cached.rule_base.print_rules(True) == plain.rule_base.print_rules(True)
    assert np.array_equal(cached.predict_proba(X), plain.predict_proba(X))


def test_a_fit_with_threads_scores_fewer_candidates_than_it_draws(monkeypatch):
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_array_score')
    _iris_fit(init=dict(runner=2))
    with_cache = counter.calls
    counter.calls = 0
    monkeypatch.setattr(_fitness, '_runner_cache_scope', _no_runner_cache)
    _iris_fit(init=dict(runner=2))
    assert with_cache < counter.calls


def test_a_runner_given_by_the_caller_is_handed_every_candidate(monkeypatch):
    from multiprocessing.pool import ThreadPool
    X, y = load_iris(return_X_y=True)
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_array_score')
    _iris_fit(init=dict(runner=2))
    owned = counter.calls
    counter.calls = 0
    model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=2, n_linguistic_variables=3)
    with ThreadPool(2) as pool:
        model.thread_runner = evf.StarmapParallelization(pool.starmap)
        model.fit(X, y, n_gen=8, pop_size=20, random_state=0, patience=None)
    assert counter.calls > owned                                   # the caller's runner is handed every candidate


def test_a_checkpointed_fit_writes_the_same_files_with_the_genotype_cache(monkeypatch, tmp_path):
    def run(folder):
        X, y = load_iris(return_X_y=True)
        model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=2, n_linguistic_variables=3)
        folder.mkdir()
        model.fit(X, y, n_gen=8, pop_size=20, random_state=0, patience=None, checkpoints=3,
                  checkpoint_path=str(folder), record_incumbents=True)
        return model, {path.name: path.read_bytes() for path in sorted(folder.iterdir())}
    counter = _Counter(monkeypatch, evf.FitRuleBase, '_array_score')
    cached, cached_files = run(tmp_path / 'cached')
    cached_calls = counter.calls
    counter.calls = 0
    monkeypatch.setattr(_fitness, '_fitness_cache_scope', _no_cache)
    plain, plain_files = run(tmp_path / 'plain')
    assert sorted(cached_files) == ['checkpoint_0', 'checkpoint_3', 'checkpoint_6'] and cached_files == plain_files
    assert cached_calls < counter.calls
    assert np.array_equal(cached.search_log_['performance'], plain.search_log_['performance'])
    assert cached.rule_base.print_rules(True) == plain.rule_base.print_rules(True)


def test_a_checkpointed_fit_with_a_growing_subset_keeps_no_scores_across_subsets(monkeypatch, tmp_path):
    """The growing-data fit holds scores of earlier subsets only through the cache, which a checkpointed fit never had."""
    def run(folder):
        X, y = load_iris(return_X_y=True)
        model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=2, n_linguistic_variables=3, initial_data_fraction=0.3)
        folder.mkdir()
        model.fit(X, y, n_gen=10, pop_size=20, random_state=0, patience=None, checkpoints=3,
                  checkpoint_path=str(folder), record_incumbents=True)
        return model, {path.name: path.read_bytes() for path in sorted(folder.iterdir())}
    cached, cached_files = run(tmp_path / 'cached')
    monkeypatch.setattr(_fitness, '_fitness_cache_scope', _no_cache)
    plain, plain_files = run(tmp_path / 'plain')
    assert cached_files == plain_files
    assert np.array_equal(cached.search_log_['performance'], plain.search_log_['performance'])


# ---------------------------------------------------------------------------------------------------- GA-18
def _planted_population(rng, population, n_rules, n_ants, n_features, n_classes, max_terms):
    """Chromosomes of the fixed-partition layout in which later rules repeat earlier ones (the same rule, its slots
    in another order, another consequent, one term changed, no conditions at all)."""
    features = rng.integers(0, n_features, size=(population, n_rules, n_ants))
    terms = rng.integers(-1, max_terms, size=(population, n_rules, n_ants))
    consequents = rng.integers(-1, n_classes, size=(population, n_rules))
    for candidate in range(population):
        for target in range(1, n_rules):
            if rng.random() < 0.4:
                source = int(rng.integers(0, target))
                features[candidate, target] = features[candidate, source]
                terms[candidate, target] = terms[candidate, source]
                consequents[candidate, target] = consequents[candidate, source]
                kind = int(rng.integers(0, 4))
                if kind == 1:
                    order = rng.permutation(n_ants)
                    features[candidate, target] = features[candidate, source][order]
                    terms[candidate, target] = terms[candidate, source][order]
                elif kind == 2:
                    consequents[candidate, target] = rng.integers(-1, n_classes)
                elif kind == 3:
                    terms[candidate, target, int(rng.integers(n_ants))] = int(rng.integers(-1, max_terms))
    return np.concatenate((features.reshape(population, -1), terms.reshape(population, -1), consequents), axis=1)


def _decode_one_by_one(genes, n_rules, n_ants, n_features, n_classes, term_counts):
    """What ``_decode_population`` returns, one candidate and one rule at a time: the rules of the definition (a
    rule is its consequent and its conditions; the first of equal rules stays), the active ones first in class
    order, the rest after them in their own order."""
    max_terms = int(term_counts.max())
    effective = np.full((len(genes), n_rules, n_features), -1, dtype=np.int64)
    consequents = np.empty((len(genes), n_rules), dtype=np.int64)
    active = np.zeros((len(genes), n_rules), dtype=bool)
    for candidate, gene in enumerate(genes):
        features = gene[:n_rules * n_ants].reshape(n_rules, n_ants)
        terms = gene[n_rules * n_ants:2 * n_rules * n_ants].reshape(n_rules, n_ants)
        rows, klass, seen = [], gene[2 * n_rules * n_ants:], set()
        for rule in range(n_rules):
            row = [-1] * n_features
            for slot in range(n_ants):
                feature = features[rule, slot]
                row[feature] = _fitness.remap_term(int(terms[rule, slot]), int(term_counts[feature]), max_terms)
            rows.append(row)
            if klass[rule] != -1 and any(value != -1 for value in row):
                mark = (int(klass[rule]), tuple(row))
                active[candidate, rule] = mark not in seen
                seen.add(mark)
        key = [int(klass[rule]) if active[candidate, rule] else n_classes for rule in range(n_rules)]
        order = sorted(range(n_rules), key=lambda rule: (key[rule], rule))
        effective[candidate] = np.asarray(rows, dtype=np.int64)[order]
        consequents[candidate] = klass[order]
        active[candidate] = active[candidate][order]
    return effective, consequents, active


@pytest.mark.parametrize('n_rules', [1, 2, 4, 5, 6, 30, 120])
def test_decoded_populations_keep_the_first_of_equal_rules_in_order(n_rules):
    from ex_fuzzy import _population_fitness as popfit
    n_ants, n_features, n_classes = 3, 7, 3
    rng = np.random.default_rng(n_rules)
    term_counts = rng.integers(2, 5, size=n_features)
    genes = _planted_population(rng, 30, n_rules, n_ants, n_features, n_classes, int(term_counts.max()))
    decoded = popfit._decode_population(genes, n_rules, n_ants, n_features, n_classes, term_counts,
                                        2 * n_rules * n_ants)
    expected = _decode_one_by_one(genes, n_rules, n_ants, n_features, n_classes, term_counts)
    for name, found, wanted in zip(('effective', 'consequents', 'active'), decoded, expected):
        assert np.array_equal(found, wanted), name
    # Some rules were dropped as repeats, or the test would not reach the code it is for.
    plain = genes[:, 2 * n_rules * n_ants:] != -1
    assert n_rules == 1 or decoded[2].sum() < plain.sum()


@pytest.mark.parametrize('n_rules', [2, 5, 40])
def test_both_ways_of_finding_repeated_rules_agree(n_rules):
    from ex_fuzzy import _population_fitness as popfit
    rng = np.random.default_rng(100 + n_rules)
    effective = rng.integers(-1, 3, size=(25, n_rules, 3)).astype(np.int64)
    consequents = rng.integers(-1, 3, size=(25, n_rules))
    for candidate in range(25):                           # repeat rules, also of rules that are themselves repeats
        for target in range(1, n_rules):
            if rng.random() < 0.5:
                source = int(rng.integers(0, target))
                effective[candidate, target] = effective[candidate, source]
                consequents[candidate, target] = consequents[candidate, source]
    start = (consequents != -1) & np.any(effective != -1, axis=2)
    by_set, pairwise = start.copy(), start.copy()
    popfit._drop_repeated_rules(by_set, consequents, effective)
    popfit._drop_repeated_rules_pairwise(pairwise, consequents, effective)
    slow = start.copy()
    for candidate in range(25):
        seen = set()
        for rule in range(n_rules):
            if start[candidate, rule]:
                mark = (int(consequents[candidate, rule]), effective[candidate, rule].tobytes())
                slow[candidate, rule] = mark not in seen
                seen.add(mark)
    assert np.array_equal(by_set, slow) and np.array_equal(pairwise, slow)
    assert slow.sum() < start.sum()


def test_a_rule_repeated_with_another_consequent_is_kept():
    from ex_fuzzy import _population_fitness as popfit
    effective = np.array([[[0, 1], [0, 1], [0, 1], [1, 1], [0, 1], [1, 1]]], dtype=np.int64)
    consequents = np.array([[0, 1, 0, 1, 1, 0]])
    active = np.ones((1, 6), dtype=bool)
    popfit._drop_repeated_rules(active, consequents, effective)
    assert active.tolist() == [[True, True, False, True, False, True]]
