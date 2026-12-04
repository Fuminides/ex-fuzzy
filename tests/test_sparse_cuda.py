"""
The PyTorch objectives on a real CUDA device, dense and sparse rules.

``test_sparse_regression_torch`` checks every route on the CPU; the device code is the same, but summation
order and kernels are the device's, so these tests check what CPU tests cannot: that the GPU reproduces the
CPU's values (exactly for the classifier, whose device route is trusted only then), that memory budgets read
from the device stay independent of the inputs for sparse rules, and that EvoX fits on the GPU give the same
model in both formats. Skipped without CUDA.
"""
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import make_classification

from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import evolutionary_fit_regression as efr
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import utils
from ex_fuzzy._fitness import _fitness_cache_scope

from test_sparse_regression_torch import (_classification_genes, _classification_problem, _regression_data,
                                          _regression_genes, _regression_problem)

torch = pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')


@pytest.fixture
def torchfit():
    from ex_fuzzy import _torch_fitness
    return _torch_fitness


@pytest.fixture
def evox():
    try:
        import evox as module
    except Exception as error:  # EvoX raises more than ImportError when its torch does not match
        pytest.skip(f'EvoX cannot be imported: {error}')
    return module


# ---------------------------------------------------------------------------
# Regressor.

def test_regression_conditions_decode_on_the_device_as_on_the_cpu():
    X, y = _regression_data(features=20)
    problem = _regression_problem(X, y)
    genes = torch.as_tensor(_regression_genes(problem))
    on_cpu = problem._torch_rule_conditions(genes, torch)
    on_gpu = problem._torch_rule_conditions(genes.cuda(), torch)
    for cpu_part, gpu_part in zip(on_cpu, on_gpu):
        assert gpu_part.device.type == 'cuda'
        np.testing.assert_array_equal(gpu_part.cpu().numpy(), cpu_part.numpy())


@pytest.mark.parametrize('consequent_type', ['crisp', 'fuzzy'])
@pytest.mark.parametrize('rule_mode', ['additive', 'sufficient'])
@pytest.mark.parametrize('unique', [False, True])
def test_regression_objective_on_the_device_agrees_in_both_formats(consequent_type, rule_mode, unique):
    X, y = _regression_data(features=25)
    options = dict(consequent_type=consequent_type, rule_mode=rule_mode, tolerance=0.05,
                   unique_antecedents=unique)
    dense = _regression_problem(X, y, rule_format='dense', **options)
    sparse = _regression_problem(X, y, rule_format='sparse', **options)
    genes = _regression_genes(dense)
    reference = -np.array([dense._fitness(dense._fast_predict(gene)) for gene in genes])
    for batches in ({}, dict(population_batch_size=5, sample_batch_size=37)):
        scores = {}
        for name, problem in (('dense', dense), ('sparse', sparse)):
            for device in ('cpu', 'cuda'):
                output = problem._evaluate_torch_population(torch.as_tensor(genes), device=device, **batches)
                assert output.device.type == device
                scores[name, device] = output.cpu().numpy()
        for name in ('dense', 'sparse'):
            np.testing.assert_allclose(scores[name, 'cuda'], scores[name, 'cpu'], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(scores['sparse', 'cuda'], scores['dense', 'cuda'], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(scores['sparse', 'cuda'], reference, rtol=1e-4, atol=1e-5)


def test_regression_device_chunks_do_not_grow_with_the_inputs_for_sparse_rules():
    sizes = {}
    for features in (20, 2000):
        X, y = _regression_data(samples=500, features=features)
        for rule_format in ('dense', 'sparse'):
            problem = _regression_problem(X, y, nRules=200, nAnts=3, rule_format=rule_format)
            sizes[features, rule_format] = problem._torch_chunk_sizes(50, 'cuda')
    assert sizes[20, 'sparse'] == sizes[2000, 'sparse']
    assert sizes[2000, 'dense'][0] * sizes[2000, 'dense'][1] < sizes[2000, 'sparse'][0] * sizes[2000, 'sparse'][1]


def test_wide_sparse_regression_scores_on_the_device():
    """2000 inputs and 300 rules: the dense gather would need rules x inputs per sample and candidate."""
    X, y = _regression_data(samples=400, features=2000)
    problem = _regression_problem(X, y, nRules=300, nAnts=3, rule_format='sparse')
    genes = _regression_genes(problem, count=16)
    reference = -np.array([problem._fitness(problem._fast_predict(gene)) for gene in genes])
    scores = problem._evaluate_torch_population(torch.as_tensor(genes), device='cuda').cpu().numpy()
    np.testing.assert_allclose(scores, reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('options', [dict(), dict(consequent_type='fuzzy', unique_antecedents=True)])
def test_evox_regressor_on_the_device_fits_the_same_model_in_both_formats(evox, options):
    X, y = _regression_data(features=12)
    fits = {}
    for rule_format in ('dense', 'sparse'):
        model = efr.BaseFuzzyRulesRegressor(nRules=10, nAnts=3, backend='evox', rule_format=rule_format, **options)
        model.fit(X, y, n_gen=6, pop_size=16, random_state=4)
        assert model.optimization_device_ == 'cuda' and model.gpu_accelerated_
        fits[rule_format] = model
    # Float32 rounding may separate two candidates the formats score a hair apart; on these data it does not.
    np.testing.assert_array_equal(fits['dense'].best_chromosome_, fits['sparse'].best_chromosome_)
    np.testing.assert_allclose(fits['dense'].predict(X), fits['sparse'].predict(X), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Classifier.

def test_condition_slots_and_repeated_rules_on_the_device(torchfit):
    rng = np.random.default_rng(9)
    features = torch.as_tensor(rng.integers(0, 5, size=(30, 12, 3)))
    codes = torch.as_tensor(rng.integers(-1, 3, size=(30, 12, 3)))
    consequents = torch.as_tensor(rng.integers(0, 2, size=(30, 12)))
    on_cpu = torchfit._condition_slots(features, codes)
    on_gpu = torchfit._condition_slots(features.cuda(), codes.cuda())
    for cpu_part, gpu_part in zip(on_cpu, on_gpu):
        np.testing.assert_array_equal(gpu_part.cpu().numpy(), cpu_part.numpy())
    repeated_cpu = torchfit._repeated_rules(*on_cpu, consequents, 3)
    repeated_gpu = torchfit._repeated_rules(*on_gpu, consequents.cuda(), 3)
    np.testing.assert_array_equal(repeated_gpu.cpu().numpy(), repeated_cpu.numpy())


@pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
@pytest.mark.parametrize('fixed', [True, False])
@pytest.mark.parametrize('ds_mode', [0, 1])
def test_device_objective_scores_exactly(torchfit, rule_format, fixed, ds_mode):
    problem = _classification_problem(fixed, rule_format, ds_mode=ds_mode, alpha=0.1, beta=0.1, tolerance=0.01)
    genes = _classification_genes(problem)
    objective = torchfit.TorchObjective.build(problem, 'cuda')
    assert objective is not None and objective.device.type == 'cuda'
    scores, declined = objective.score(genes)
    assert not declined.any()
    with np.errstate(all='ignore'):
        expected = np.array([1 - problem._array_score(gene) for gene in genes])
    np.testing.assert_array_equal(1 - scores, expected)


def test_device_objective_budget_reads_the_device_and_ignores_the_inputs(torchfit):
    chunks = {}
    for features in (50, 2000):
        X = np.random.default_rng(0).normal(size=(200, features))
        y = (X[:, 0] > 0).astype(int)
        problem = evf.FitRuleBase(X, y, 1000, 4, 2, linguistic_variables=utils.construct_partitions(
            X, fs.FUZZY_SETS.t1), rule_format='sparse')
        objective = torchfit.TorchObjective.build(problem, 'cuda')
        assert objective is not None
        chunks[features] = objective.chunk
        genes = np.random.default_rng(1).integers(problem.xl.astype(int), problem.xu.astype(int) + 1,
                                                  size=(8, problem.n_var))
        scores, declined = objective.score(genes)
        with np.errstate(all='ignore'):
            expected = np.array([1 - problem._array_score(gene) for gene in genes])
        np.testing.assert_array_equal((1 - scores)[~declined], expected[~declined])
    assert chunks[50] == chunks[2000] >= 1


@pytest.mark.parametrize('fixed', [True, False])
def test_device_route_is_verified_on_the_gpu(fixed):
    problem = _classification_problem(fixed, 'sparse')
    dense = _classification_problem(fixed, 'dense')
    assert 'cuda' in evf.FitRuleBase.torch_devices
    with _fitness_cache_scope(problem, True, population=24), _fitness_cache_scope(dense, True, population=24):
        used = []
        for generation in range(4):
            genes = _classification_genes(problem, seed=50 + generation)
            fitness, on_device = problem._evaluate_gene_population(genes, device='cuda')
            with np.errstate(all='ignore'):
                np.testing.assert_array_equal(fitness, [1 - dense._array_score(gene) for gene in genes])
            used.append(on_device)
        assert problem._torch_route.verified and not problem._torch_route.rejected
    assert any(used)


def test_evox_classifier_on_the_device_fits_the_same_model_in_both_formats(evox, torchfit):
    X, y = make_classification(n_samples=150, n_features=30, n_informative=5, n_redundant=0, n_classes=3,
                               n_clusters_per_class=1, random_state=42)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    outcomes = {}
    scored = []
    original = torchfit.TorchObjective.score

    def counting(self, genes):
        scored.append(self.device.type)
        return original(self, genes)

    for rule_format, devices in (('dense', ()), ('sparse', ('cuda',))):
        model = evf.BaseFuzzyRulesClassifier(nRules=10, nAnts=3, backend='evox', linguistic_variables=partitions,
                                             rule_format=rule_format)
        with patch.object(evf.FitRuleBase, 'torch_devices', devices), \
                patch.object(torchfit.TorchObjective, 'score', counting):
            model.fit(X, y, n_gen=8, pop_size=16, random_state=5, patience=None)
        result = model.optimization_result_
        outcomes[rule_format] = (result['history']['best_fitness'], result['pop'], result['fitness'],
                                 result['X'], model.predict(X))
        assert model.rule_base.rule_format == rule_format
    assert scored and set(scored) == {'cuda'}  # the sparse fit was scored on the GPU
    for left, right in zip(outcomes['dense'], outcomes['sparse']):
        np.testing.assert_array_equal(left, right)
