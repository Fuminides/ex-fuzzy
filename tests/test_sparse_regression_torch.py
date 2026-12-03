"""
Sparse rules in the genetic regressor and the PyTorch objectives.

The regressor decodes each rule into its conditions (at most ``nAnts``) and gathers only their memberships,
finds repeated rules with a sort, and fits dense or sparse rule bases (``rule_format``); the classifier's PyTorch
objective holds conditions too, so it serves sparse rules. Every route gives the values of the dense one.
"""
import pickle
import sys
import tracemalloc
import types
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import make_classification

from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import evolutionary_fit_regression as efr
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules as rl
from ex_fuzzy import utils
from ex_fuzzy._fitness import _fitness_cache_scope


def _regression_data(samples=120, features=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(samples, features))
    y = 2 * X[:, 0] + np.sin(X[:, 1 % features]) + 0.1 * rng.normal(size=samples)
    return X, y


def _regression_problem(X, y, nRules=12, nAnts=3, **kwargs):
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    return efr.FitRuleBaseRegression(X, y, nRules, nAnts, partitions, **kwargs)


def _regression_genes(problem, count=24, seed=1):
    """Random chromosomes plus repeated features, repeated rules, invalid terms and empty rules."""
    rng = np.random.default_rng(seed)
    genes = rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(count, problem.n_var))
    rules_, ants = problem.nRules, problem.nAnts
    slots = rules_ * ants
    genes[1, 1] = genes[1, 0]  # one feature in two slots of a rule
    genes[2, slots:2 * slots] = -1  # no conditions at all
    genes[3, slots:slots + ants] = int(problem.xu[slots]) + 5  # terms beyond the variable: invalid slots
    for row in (4, 5, 6):  # every rule a repeat of the first
        genes[row, ants:slots] = np.tile(genes[row, :ants], rules_ - 1)
        genes[row, slots + ants:2 * slots] = np.tile(genes[row, slots:slots + ants], rules_ - 1)
    genes[7, ants:2 * ants] = genes[7, :ants]  # one repeated rule
    genes[7, slots + ants:slots + 2 * ants] = genes[7, slots:slots + ants]
    return genes


def _dense_terms(problem, conditions):
    """The ``(rules, features)`` term matrix of decoded conditions, don't-care coded as the problem does."""
    terms = np.full((len(conditions), conditions.n_features), problem._dont_care)
    for row, (features, codes) in enumerate(zip(conditions.features, conditions.codes)):
        present = features >= 0
        terms[row, features[present]] = codes[present]
    return terms


# ---------------------------------------------------------------------------
# NumPy objective of the regressor.

@pytest.mark.parametrize('ordinal', [False, True])
def test_regression_conditions_decode_the_term_matrix(ordinal):
    X, y = _regression_data()
    problem = _regression_problem(X, y, ordinal_conditions=ordinal)
    for gene in _regression_genes(problem):
        conditions = problem._rule_conditions(gene)
        np.testing.assert_array_equal(_dense_terms(problem, conditions), problem._rule_term_matrix(gene))
        for features in conditions.features:
            present = features[features >= 0]
            assert np.all(np.diff(present) > 0) and np.all(features[len(present):] == -1)
        assert conditions.features.shape[1] <= problem.nAnts
    with pytest.raises(ValueError, match='chromosome must have shape'):
        problem._rule_conditions(np.zeros(2))


@pytest.mark.parametrize('consequent_type', ['crisp', 'fuzzy'])
@pytest.mark.parametrize('rule_mode', ['additive', 'sufficient'])
@pytest.mark.parametrize('unique', [False, True])
def test_regression_condition_gather_is_bit_identical(consequent_type, rule_mode, unique):
    X, y = _regression_data(features=30)
    problem = _regression_problem(X, y, consequent_type=consequent_type, rule_mode=rule_mode,
                                  tolerance=0.05, unique_antecedents=unique, rule_format='dense')
    genes = _regression_genes(problem)
    problem.condition_gather_elements = np.inf
    assert not problem._gathers_conditions()
    dense = np.array([problem._fast_predict(gene) for gene in genes])
    problem.condition_gather_elements = -1
    assert problem._gathers_conditions()
    gathered = np.array([problem._fast_predict(gene) for gene in genes])
    np.testing.assert_array_equal(gathered.view(np.uint64), dense.view(np.uint64))
    for gene in genes:
        np.testing.assert_array_equal(problem._condition_active_mask(problem._rule_conditions(gene)),
                                      problem._active_rule_mask(problem._rule_term_matrix(gene)))


def test_condition_gather_is_chosen_by_the_work_it_saves():
    X, y = _regression_data(samples=50, features=4)
    assert not _regression_problem(X, y, nRules=10, nAnts=3)._gathers_conditions()
    assert _regression_problem(X, y, nRules=10, nAnts=3, rule_format='sparse')._gathers_conditions()
    X, y = _regression_data(samples=200, features=40)
    assert _regression_problem(X, y, nRules=10, nAnts=3)._gathers_conditions()


@pytest.mark.parametrize('pairwise_limit', [0, 2 ** 14, 10 ** 9])
def test_repeated_rows_marks_every_later_copy(monkeypatch, pairwise_limit):
    monkeypatch.setattr(efr, '_PAIRWISE_ROW_ELEMENTS', pairwise_limit)
    rng = np.random.default_rng(3)
    for rows, columns in [(0, 3), (1, 4), (7, 2), (40, 6), (300, 20)]:
        table = rng.integers(0, 2, size=(rows, columns))
        expected = np.array([any(np.array_equal(table[row], table[earlier]) for earlier in range(row))
                             for row in range(rows)], dtype=bool)
        np.testing.assert_array_equal(efr._repeated_rows(table), expected)


@pytest.mark.parametrize('consequent_type', ['crisp', 'fuzzy'])
@pytest.mark.parametrize('unique', [False, True])
def test_sparse_regression_problem_matches_the_dense_one(consequent_type, unique):
    X, y = _regression_data(features=10)
    options = dict(consequent_type=consequent_type, unique_antecedents=unique, rule_mode='additive')
    dense = _regression_problem(X, y, rule_format='dense', **options)
    sparse = _regression_problem(X, y, rule_format='sparse', **options)
    for gene in _regression_genes(dense):
        np.testing.assert_array_equal(sparse._fast_predict(gene), dense._fast_predict(gene))
        dense_base, sparse_base = dense._construct_ruleBase(gene), sparse._construct_ruleBase(gene)
        assert dense_base.rule_format == 'dense'
        assert sparse_base.rule_format == ('sparse' if len(sparse_base) else 'dense')
        assert all(isinstance(rule, rl.SparseRule) for rule in sparse_base.rules)
        assert sparse_base.rules == dense_base.rules
        assert [rule.consequent for rule in sparse_base] == [rule.consequent for rule in dense_base]
        np.testing.assert_array_equal(sparse_base.predict(X), dense_base.predict(X))
        assert sparse_base.print_rules(return_rules=True) == dense_base.print_rules(return_rules=True)


def test_sparse_rule_bases_validate_convert_and_fuzzify_only_used_inputs():
    X, y = _regression_data(features=6)
    lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    sparse_rules = [rl.SparseRule({0: 1, 4: 2}, n_features=6), rl.SparseRule({2: 0}, n_features=6)]
    base = efr.RuleBaseT1Regression(lvs, sparse_rules, np.array([1.0, -2.0]), y_mean=0.0)
    dense = efr.RuleBaseT1Regression(lvs, [rule.as_dense() for rule in sparse_rules], np.array([1.0, -2.0]),
                                     y_mean=0.0)
    np.testing.assert_array_equal(base.predict(X), dense.predict(X))
    assert base.rule_format == 'sparse' and dense.rule_format == 'dense'
    assert base.print_rules(return_rules=True) == dense.print_rules(return_rules=True)
    assert dense.set_rule_format('sparse') == 'sparse' and dense.rules == base.rules
    assert base.set_rule_format('dense') == 'dense' and base.rule_format == 'dense'
    np.testing.assert_array_equal(base.predict(X), dense.predict(X))

    # Inputs no rule reads are never fuzzified.
    calls = []
    variable_type = type(lvs[0])
    original = variable_type.compute_memberships

    def counting(self, x, *args, **kwargs):
        calls.append(self.name)
        return original(self, x, *args, **kwargs)

    with patch.object(variable_type, 'compute_memberships', counting):
        dense.predict(X)
    assert sorted(calls) == sorted(lvs[ix].name for ix in (0, 2, 4))

    mamdani = efr.RuleBaseT1MamdaniRegression(
        lvs, [rl.SparseRule({1: 0}, consequent=1, n_features=6)],
        [fs.FS('low', [0, 0, 1, 2], [0, 5]), fs.FS('high', [2, 3, 5, 5], [0, 5])], y_mean=0.0)
    assert mamdani.rule_format == 'sparse' and np.all(np.isfinite(mamdani.predict(X)))

    with pytest.raises(ValueError, match='invalid term index 3 for feature 4'):
        efr.RuleBaseT1Regression(lvs, [rl.SparseRule({4: 3}, n_features=6)], np.array([0.0]))
    with pytest.raises(ValueError, match='has 7 antecedents; expected 6'):
        efr.RuleBaseT1Regression(lvs, [rl.SparseRule({4: 1}, n_features=7)], np.array([0.0]))


def test_wide_sparse_regression_memory_does_not_grow_with_the_inputs():
    peaks = {}
    for features in (200, 2000):
        X, y = _regression_data(samples=200, features=features)
        problem = _regression_problem(X, y, nRules=300, nAnts=3, unique_antecedents=True, rule_format='sparse')
        gene = _regression_genes(problem, count=8)[7]  # a repeated rule among random ones
        tracemalloc.start()
        problem._fast_predict(gene)
        problem._construct_ruleBase(gene).predict(X[:20])
        peaks[features] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    # The dense gather alone would grow by samples x rules x 1800 features x 8 bytes, 864 MB.
    assert peaks[2000] - peaks[200] < 2 * 2 ** 20


# ---------------------------------------------------------------------------
# The regressor estimator.

def test_regressor_rule_format_is_validated_resolved_and_kept_by_old_pickles(monkeypatch):
    X, y = _regression_data()
    with pytest.raises(ValueError, match='rule_format'):
        efr.BaseFuzzyRulesRegressor(rule_format='compact').fit(X, y, n_gen=1, pop_size=4)
    assert efr.BaseFuzzyRulesRegressor().get_params()['rule_format'] == 'auto'
    assert _regression_problem(X, y).rule_format == 'dense'
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', rl.dense_rules_nbytes(12, X.shape[1]) - 1)
    assert _regression_problem(X, y).rule_format == 'sparse'
    model = efr.BaseFuzzyRulesRegressor(nRules=12, nAnts=3).fit(X, y, n_gen=2, pop_size=8, random_state=0)
    assert model.rule_base.rule_format == 'sparse'
    old = efr.BaseFuzzyRulesRegressor()
    del old.__dict__['rule_format']
    assert pickle.loads(pickle.dumps(old)).rule_format == 'auto'


@pytest.mark.parametrize('options', [
    dict(),
    dict(consequent_type='fuzzy', unique_antecedents=True),
    dict(rule_mode='sufficient', tolerance=0.01, ordinal_conditions=True),
])
def test_regressor_fits_the_same_model_in_both_formats(options):
    X, y = _regression_data(features=12)
    fits = {}
    for rule_format in ('dense', 'sparse'):
        model = efr.BaseFuzzyRulesRegressor(nRules=10, nAnts=3, rule_format=rule_format, **options)
        model.fit(X, y, n_gen=6, pop_size=12, random_state=4)
        fits[rule_format] = model
        assert model.rule_base.rule_format in (rule_format, 'dense')
    np.testing.assert_array_equal(fits['dense'].best_chromosome_, fits['sparse'].best_chromosome_)
    assert fits['dense'].performance_ == fits['sparse'].performance_
    np.testing.assert_array_equal(fits['dense'].predict(X), fits['sparse'].predict(X))
    assert fits['dense'].print_rules(return_rules=True) == fits['sparse'].print_rules(return_rules=True)
    restored = pickle.loads(pickle.dumps(fits['sparse']))
    np.testing.assert_array_equal(restored.predict(X), fits['sparse'].predict(X))


# ---------------------------------------------------------------------------
# PyTorch objective of the regressor.

@pytest.fixture
def torch():
    return pytest.importorskip('torch')


def test_torch_regression_conditions_match_the_numpy_decode(torch):
    X, y = _regression_data(features=20)
    problem = _regression_problem(X, y)
    genes = _regression_genes(problem)
    kept, features, codes = problem._torch_rule_conditions(torch.as_tensor(genes), torch)
    for row, gene in enumerate(genes):
        conditions = problem._rule_conditions(gene)
        width = conditions.features.shape[1]
        np.testing.assert_array_equal(kept[row, :, :width].numpy(), conditions.features >= 0)
        assert not kept[row, :, width:].any()
        np.testing.assert_array_equal(np.where(kept[row, :, :width].numpy(), features[row, :, :width].numpy(), -1),
                                      conditions.features)
        np.testing.assert_array_equal(np.where(kept[row, :, :width].numpy(), codes[row, :, :width].numpy(), -1),
                                      conditions.codes)


@pytest.mark.parametrize('consequent_type', ['crisp', 'fuzzy'])
@pytest.mark.parametrize('rule_mode', ['additive', 'sufficient'])
@pytest.mark.parametrize('unique', [False, True])
def test_torch_regression_objective_agrees_in_both_formats(torch, consequent_type, rule_mode, unique):
    X, y = _regression_data(features=25)
    options = dict(consequent_type=consequent_type, rule_mode=rule_mode, tolerance=0.05,
                   unique_antecedents=unique)
    dense = _regression_problem(X, y, rule_format='dense', **options)
    sparse = _regression_problem(X, y, rule_format='sparse', **options)
    genes = _regression_genes(dense)
    reference = -np.array([dense._fitness(dense._fast_predict(gene)) for gene in genes])
    for batches in ({}, dict(population_batch_size=5, sample_batch_size=37)):
        dense_scores = dense._evaluate_torch_population(torch.as_tensor(genes), device='cpu', **batches).numpy()
        sparse_scores = sparse._evaluate_torch_population(torch.as_tensor(genes), device='cpu', **batches).numpy()
        np.testing.assert_allclose(sparse_scores, dense_scores, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(sparse_scores, reference, rtol=1e-4, atol=1e-5)


def test_torch_regression_chunks_do_not_grow_with_the_inputs_for_sparse_rules(torch):
    sizes = {}
    for features in (20, 2000):
        X, y = _regression_data(samples=500, features=features)
        for rule_format in ('dense', 'sparse'):
            problem = _regression_problem(X, y, nRules=200, nAnts=3, rule_format=rule_format)
            sizes[features, rule_format] = problem._torch_chunk_sizes(50, 'cpu')
    assert sizes[20, 'sparse'] == sizes[2000, 'sparse']
    assert sizes[2000, 'dense'][0] * sizes[2000, 'dense'][1] < sizes[2000, 'sparse'][0] * sizes[2000, 'sparse'][1]


# ---------------------------------------------------------------------------
# PyTorch objective of the classifier.

@pytest.fixture
def torchfit(torch):
    from ex_fuzzy import _torch_fitness
    return _torch_fitness


def test_condition_slots_reproduce_the_classifier_decoder(torchfit, torch):
    rng = np.random.default_rng(8)
    features = rng.integers(0, 5, size=(40, 6, 4))
    codes = rng.integers(-1, 3, size=(40, 6, 4))
    kept, slot_features, slot_codes = torchfit._condition_slots(torch.as_tensor(features), torch.as_tensor(codes))
    for candidate in range(40):
        for rule in range(6):
            dense = np.full(5, -1)
            for slot in range(4):  # left to right; -1 makes the feature a don't-care again
                dense[features[candidate, rule, slot]] = codes[candidate, rule, slot]
            used = np.flatnonzero(dense != -1)
            count = len(used)
            assert kept[candidate, rule].tolist() == [True] * count + [False] * (4 - count)
            assert slot_features[candidate, rule, :count].tolist() == used.tolist()
            assert slot_codes[candidate, rule, :count].tolist() == dense[used].tolist()


def test_repeated_rules_are_the_first_occurrences_per_consequent(torchfit, torch):
    rng = np.random.default_rng(9)
    features = rng.integers(0, 3, size=(30, 12, 2))
    codes = rng.integers(-1, 2, size=(30, 12, 2))
    consequents = rng.integers(0, 2, size=(30, 12))
    kept, slot_features, slot_codes = torchfit._condition_slots(torch.as_tensor(features), torch.as_tensor(codes))
    repeated = torchfit._repeated_rules(kept, slot_features, slot_codes, torch.as_tensor(consequents), 2).numpy()
    rows = np.concatenate((np.where(kept, slot_features, -1), np.where(kept, slot_codes, -1),
                           consequents[:, :, None]), axis=2)
    for candidate in range(30):
        expected = [any(np.array_equal(rows[candidate, rule], rows[candidate, earlier]) for earlier in range(rule))
                    for rule in range(12)]
        assert repeated[candidate].tolist() == expected


def _classification_problem(fixed, rule_format, features=40, **kwargs):
    X, y = make_classification(n_samples=150, n_features=features, n_informative=5, n_redundant=0,
                               n_classes=3, n_clusters_per_class=1, random_state=42)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1) if fixed else None
    return evf.FitRuleBase(X, y, kwargs.pop('nRules', 15), kwargs.pop('nAnts', 3), 3,
                           linguistic_variables=partitions, rule_format=rule_format, **kwargs)


def _classification_genes(problem, count=24, seed=7):
    genes = np.random.default_rng(seed).integers(problem.xl.astype(int), problem.xu.astype(int) + 1,
                                                 size=(count, problem.n_var))
    fourth = problem._consequent_pointer(problem.fuzzy_type)
    slots, ants = problem.nRules * problem.nAnts, problem.nAnts
    genes[1, ants:slots] = np.tile(genes[1, :ants], problem.nRules - 1)
    genes[1, slots + ants:2 * slots] = np.tile(genes[1, slots:slots + ants], problem.nRules - 1)
    genes[1, fourth:fourth + problem.nRules] = genes[1, fourth]
    genes[2, 1] = genes[2, 0]
    return genes


@pytest.mark.parametrize('fixed', [True, False])
@pytest.mark.parametrize('ds_mode', [0, 1])
def test_torch_objective_scores_sparse_problems_exactly(torchfit, fixed, ds_mode):
    problem = _classification_problem(fixed, 'sparse', ds_mode=ds_mode, alpha=0.1, beta=0.1, tolerance=0.01)
    genes = _classification_genes(problem)
    scores, declined = torchfit.TorchObjective.build(problem, 'cpu').score(genes)
    assert not declined.any()
    with np.errstate(all='ignore'):
        expected = np.array([1 - problem._array_score(gene) for gene in genes])
    np.testing.assert_array_equal(1 - scores, expected)


def test_torch_objective_budget_has_no_rules_squared_by_features_term(torchfit):
    chunks = {}
    for features in (50, 2000):
        X = np.random.default_rng(0).normal(size=(200, features))
        y = (X[:, 0] > 0).astype(int)
        problem = evf.FitRuleBase(X, y, 1000, 4, 2, linguistic_variables=utils.construct_partitions(
            X, fs.FUZZY_SETS.t1), rule_format='sparse')
        objective = torchfit.TorchObjective.build(problem, 'cpu')
        # The pairwise duplicate check alone took 2 x 1000^2 x 2000 bytes per candidate, far above the budget.
        assert objective is not None
        chunks[features] = objective.chunk
    assert chunks[50] == chunks[2000] >= 1


@pytest.mark.parametrize('fixed', [True, False])
def test_device_route_serves_sparse_rules_exactly(torchfit, fixed):
    problem = _classification_problem(fixed, 'sparse')
    dense = _classification_problem(fixed, 'dense')
    with patch.object(evf.FitRuleBase, 'torch_devices', ('cpu',)), \
            _fitness_cache_scope(problem, True, population=24), \
            _fitness_cache_scope(dense, True, population=24):
        assert not problem._can_batch_population() and problem._standard_population_objective()
        assert dense._can_batch_population() == (dense.lvs is not None)
        used = []
        for generation in range(4):
            genes = _classification_genes(problem, seed=50 + generation)
            fitness, on_device = problem._evaluate_gene_population(genes, device='cpu')
            with np.errstate(all='ignore'):
                np.testing.assert_array_equal(fitness, [1 - dense._array_score(gene) for gene in genes])
            used.append(on_device)
        assert problem._torch_route.verified and not problem._torch_route.rejected
    assert any(used)


@pytest.fixture
def fake_evox(monkeypatch, torch):
    """Minimal EvoX operators whose mutation varies offspring with torch RNG (as in test_evox_population)."""
    evox = types.ModuleType('evox')
    operators = types.ModuleType('evox.operators')
    operators.crossover = types.SimpleNamespace(
        simulated_binary=lambda population, **kwargs: population.clone())
    operators.mutation = types.SimpleNamespace(
        polynomial_mutation=lambda population, **kwargs: population + torch.randint(
            -2, 3, population.shape, device=population.device).float())
    evox.operators = operators
    monkeypatch.setitem(sys.modules, 'evox', evox)
    monkeypatch.setitem(sys.modules, 'evox.operators', operators)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    return torch


def test_evox_fit_with_sparse_rules_on_the_device_route_equals_the_dense_fit(fake_evox, torchfit):
    X, y = make_classification(n_samples=150, n_features=30, n_informative=5, n_redundant=0, n_classes=3,
                               n_clusters_per_class=1, random_state=42)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    outcomes = {}
    scored = []
    original = torchfit.TorchObjective.score

    def counting(self, genes):
        scored.append(len(genes))
        return original(self, genes)

    for rule_format, devices in (('dense', ()), ('sparse', ('cpu',))):
        model = evf.BaseFuzzyRulesClassifier(nRules=10, nAnts=3, backend='evox', linguistic_variables=partitions,
                                             rule_format=rule_format)
        with patch.object(evf.FitRuleBase, 'torch_devices', devices), \
                patch.object(torchfit.TorchObjective, 'score', counting):
            model.fit(X, y, n_gen=8, pop_size=16, random_state=5, patience=None)
        result = model.optimization_result_
        outcomes[rule_format] = (result['history']['best_fitness'], result['pop'], result['fitness'],
                                 result['X'], model.predict(X))
        assert model.rule_base.rule_format == rule_format
    assert scored  # the sparse fit went through the device objective
    for left, right in zip(outcomes['dense'], outcomes['sparse']):
        np.testing.assert_array_equal(left, right)
