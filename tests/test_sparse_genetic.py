"""
The genetic learner with sparse rules (``rule_format``): every evaluation route gives the scores of the dense
rules bit for bit, the fitted models are the same, and a sparse search holds no rules x features structure.
"""
import copy
import itertools
import pickle
import tracemalloc
import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification

from ex_fuzzy import _array_fitness as arrfit
from ex_fuzzy import _fitness
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import evolutionary_search as evs
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


@pytest.fixture(scope='module')
def data():
    return make_classification(240, 14, n_informative=6, n_classes=3, random_state=0)


def _problem(X, y, fmt, kind=fs.FUZZY_SETS.t1, fixed=True, ratio=None, array=True, **kwargs):
    if fixed:
        kwargs.setdefault('linguistic_variables', utils.construct_partitions(X, kind, n_partitions=4))
    problem = evf.FitRuleBase(X, y, nRules=kwargs.pop('nRules', 12), nAnts=kwargs.pop('nAnts', 3), n_classes=3,
                              fuzzy_type=kind, rule_format=fmt, **kwargs)
    if ratio is not None:
        problem.condition_gather_ratio = ratio
    problem.array_evaluation = array
    return problem


def _genes(problem, count=20, seed=1):
    genes = np.random.default_rng(seed).integers(problem.xl.astype(int), problem.xu.astype(int) + 1,
                                                 size=(count, problem.n_var))
    slots = problem.nRules * problem.nAnts
    genes[0, :slots] = genes[0, 0]  # every slot of every rule on one feature: the last slot wins
    genes[1, slots:2 * slots] = -1  # no conditions at all
    return genes


def _scores(problem, genes):
    scores = []
    with _fitness._fitness_cache_scope(problem, True, len(genes)):
        for _ in range(2):  # the second pass reads the fitness and firing caches
            for gene in genes:
                out = {}
                problem._evaluate(gene, out)
                scores.append(np.atleast_1d(out['F']).tolist())
    return scores


# The configurations and the routes: dense rules with the dense gather, dense rules gathering their conditions,
# sparse rules, and the object decoder over either.
CONFIGURATIONS = [
    (kind, fixed, ds_mode, pareto, batch)
    for kind, fixed, ds_mode, pareto, batch in itertools.product(
        (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2), (True, False), (0, 1, 2), (False, True), (None, 50))
    if not (pareto and batch)
]
ROUTES = [('conditions', 'dense', 0, True), ('sparse', 'sparse', 10 ** 9, True),
          ('object_dense', 'dense', 0, False), ('object_sparse', 'sparse', 0, False)]


@pytest.mark.parametrize('kind, fixed, ds_mode, pareto, batch', CONFIGURATIONS)
def test_every_route_scores_random_candidates_as_the_dense_gather(data, kind, fixed, ds_mode, pareto, batch):
    X, y = data
    options = dict(kind=kind, fixed=fixed, ds_mode=ds_mode, pareto=pareto, batch_size=batch)
    reference = _problem(X, y, 'dense', ratio=10 ** 9, **options)
    genes = _genes(reference)
    expected = _scores(reference, genes)
    for name, fmt, ratio, array in ROUTES:
        assert _scores(_problem(X, y, fmt, ratio=ratio, array=array, **options), genes) == expected, name


def test_ordinal_and_compound_conditions_score_the_same_sparse(data):
    X, y = data
    options = dict(ordinal_conditions=True, compound_terms={2: [('ends', [0, 3])]})
    reference = _problem(X, y, 'dense', ratio=10 ** 9, **options)
    genes = _genes(reference)
    expected = _scores(reference, genes)
    for name, fmt, ratio, array in ROUTES:
        assert _scores(_problem(X, y, fmt, ratio=ratio, array=array, **options), genes) == expected, name


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2, fs.FUZZY_SETS.gt2])
@pytest.mark.parametrize('ds_mode', [0, 2])
def test_sparse_decoder_builds_the_dense_rules(data, kind, ds_mode):
    X, y = data
    dense = _problem(X, y, 'dense', kind=kind, ds_mode=ds_mode)
    sparse = _problem(X, y, 'sparse', kind=kind, ds_mode=ds_mode, linguistic_variables=dense.lvs)
    for gene in _genes(dense, count=12):
        expected = dense._construct_ruleBase(gene, kind)
        built = sparse._construct_ruleBase(gene, kind)
        assert all(isinstance(rule, rl.SparseRule) for rule in built.get_rules())
        assert built.get_rules() == expected.get_rules()
        assert [getattr(r, 'weight', None) for r in built.get_rules()] == \
            [getattr(r, 'weight', None) for r in expected.get_rules()]
        assert [len(base) for base in built] == [len(base) for base in expected]
        assert np.array_equal(built.compute_firing_strengths(X), expected.compute_firing_strengths(X))


def test_condition_rows_decode_the_dense_rows_in_the_same_order(data):
    X, y = data
    problem = _problem(X, y, 'dense', nRules=30, nAnts=4)
    term_counts = np.asarray(problem.n_term_codes)
    pointer = problem._consequent_pointer(problem.fuzzy_type)
    for gene in _genes(problem, count=30, seed=4):
        dense = arrfit.decode_rule_arrays(gene, 30, 4, X.shape[1], 3, term_counts, 0, pointer)
        rows = arrfit.decode_rule_arrays(gene, 30, 4, X.shape[1], 3, term_counts, 0, pointer, sparse=True)
        assert np.array_equal(rows.consequents, dense.consequents)
        rebuilt = np.full(dense.antecedents.shape, -1)
        for index, (features, codes) in enumerate(zip(rows.antecedents.features, rows.antecedents.codes)):
            count = int(np.count_nonzero(features >= 0))
            # The conditions first, by increasing feature, then -1 in both arrays.
            assert np.all(features[:count] >= 0) and np.all(features[count:] == -1) and np.all(codes[count:] == -1)
            assert np.all(np.diff(features[:count]) > 0)
            rebuilt[index, features[:count]] = codes[:count]
        assert np.array_equal(rebuilt, dense.antecedents)
        assert rows.antecedents.n_conditions() == np.count_nonzero(dense.antecedents != -1)


@pytest.mark.parametrize('tail', [(), (2,)])
@pytest.mark.parametrize('packed', [False, True])
def test_condition_gather_equals_the_dense_gather_bit_for_bit(tail, packed):
    rng = np.random.default_rng(3)
    n_samples, n_features, n_terms = 70, 25, 4
    truth = [[rng.random((n_samples,) + tail) for _ in range(n_terms)] for _ in range(n_features)]
    dense = np.full((40, n_features), -1)
    for row in dense[:-2]:  # the last two rules have no conditions
        chosen = rng.choice(n_features, size=rng.integers(1, 6), replace=False)
        row[chosen] = rng.integers(0, n_terms, size=len(chosen))
    features = np.full((40, 5), -1)
    codes = np.full((40, 5), -1)
    for index, row in enumerate(dense):
        used = np.flatnonzero(row >= 0)
        features[index, :len(used)] = used
        codes[index, :len(used)] = row[used]
    table = rl.pack_membership_table(truth, n_samples, tail) if packed else None
    expected = rl._gather_firing_from_arrays(dense, truth, n_samples, tail, table)
    rows = rl._ConditionRows(features, codes, n_features)
    gathered = rl._gather_firing_from_arrays(rows, truth, n_samples, tail, table)
    assert gathered.shape == expected.shape and np.array_equal(gathered, expected)
    assert np.all(gathered[:, -2:] == 0)
    # Small scratch: many blocks of samples and rules give the same values.
    budget = rl._CONDITION_GATHER_BYTES
    try:
        rl._CONDITION_GATHER_BYTES = 64
        assert np.array_equal(rl._gather_firing_from_arrays(rows, truth, n_samples, tail, table), expected)
    finally:
        rl._CONDITION_GATHER_BYTES = budget
    # An out-of-range code is not gathered.
    codes[0, 0] = n_terms
    assert rl._gather_firing_from_arrays(rl._ConditionRows(features, codes, n_features), truth, n_samples,
                                         tail, table) is None


@pytest.mark.parametrize('kind, fixed', [(fs.FUZZY_SETS.t1, True), (fs.FUZZY_SETS.t1, False),
                                         (fs.FUZZY_SETS.t2, True), (fs.FUZZY_SETS.t2, False),
                                         (fs.FUZZY_SETS.gt2, True)])
def test_sparse_fit_is_the_dense_fit(data, kind, fixed):
    X, y = data
    partitions = utils.construct_partitions(X, kind) if fixed else None
    fitted = {}
    for fmt in ('dense', 'sparse'):
        model = evf.BaseFuzzyRulesClassifier(nRules=12, nAnts=3, fuzzy_type=kind, linguistic_variables=partitions,
                                             rule_format=fmt, n_gen=4, pop_size=12, random_state=2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(X, y)
        fitted[fmt] = model
    dense, sparse = fitted['dense'], fitted['sparse']
    assert sparse.rule_base.rule_format == 'sparse' and dense.rule_base.rule_format == 'dense'
    assert sparse.performance == dense.performance
    assert np.array_equal(sparse.predict(X), dense.predict(X))
    assert np.array_equal(sparse.predict_proba(X), dense.predict_proba(X))
    assert sparse.rule_base.get_rules() == dense.rule_base.get_rules()
    assert sparse.print_rules(True) == dense.print_rules(True)


def test_nsga2_front_counts_the_same_conditions(data):
    X, y = data
    fronts = {}
    for fmt in ('dense', 'sparse'):
        model = evf.BaseFuzzyRulesClassifier(nRules=10, nAnts=3, algorithm='nsga2', rule_format=fmt, n_gen=4,
                                             pop_size=12, random_state=0,
                                             linguistic_variables=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
        model.fit(X, y)
        fronts[fmt] = [(entry['fitness'], entry['rules'], entry['conditions']) for entry in model.pareto_front_]
    assert fronts['sparse'] == fronts['dense']


def test_mixture_search_is_the_same_sparse(data):
    X, y = data
    results = {}
    for fmt in ('dense', 'sparse'):
        model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=3, inference='mixture', mixture_search=True,
                                             rule_format=fmt, n_gen=3, pop_size=8, random_state=0,
                                             linguistic_variables=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
        model.fit(X, y)
        results[fmt] = (model.performance, model.predict(X).tolist(), model.predict_proba(X).tolist())
    assert results['sparse'] == results['dense']


def test_rule_selection_scores_sparse_candidates_as_dense_ones(data):
    X, y = data
    problem = _problem(X, y, 'dense', nRules=20)
    master = problem._construct_ruleBase(_genes(problem, count=3, seed=9)[2], fs.FUZZY_SETS.t1)
    sparse = copy.deepcopy(master)
    sparse.set_rule_format('sparse')
    genes = np.random.default_rng(0).integers(0, len(master.get_rules()), size=(15, 6))
    scores = {}
    for name, pool in (('dense', master), ('sparse', sparse)):
        search = evs.ExploreRuleBases(X, y, nRules=6, n_classes=3, candidate_rules=pool)
        assert search._max_conditions == 6 * max(rl.rule_length(rule) for rule in master.get_rules())
        values = []
        for gene in genes:
            out = {}
            search._evaluate(gene, out)
            values.append(float(out['F']))
        scores[name] = values
    assert scores['sparse'] == scores['dense']


def test_rule_format_is_validated_resolved_and_kept_by_old_pickles(data, monkeypatch):
    X, y = data
    with pytest.raises(ValueError, match='rule_format'):
        evf.BaseFuzzyRulesClassifier(rule_format='compact')
    assert evf.BaseFuzzyRulesClassifier().get_params()['rule_format'] == 'auto'
    assert _problem(X, y, 'auto').rule_format == 'dense'
    # 'auto' follows the importers' limit, read when the problem is built.
    monkeypatch.setattr(rl, 'DENSE_RULES_MAX_BYTES', rl.dense_rules_nbytes(12, X.shape[1]) - 1)
    problem = _problem(X, y, 'auto')
    assert problem.rule_format == 'sparse' and problem._gathers_conditions()
    # The CPU batched route holds dense rule arrays; the device route holds conditions and serves sparse rules.
    assert problem._standard_population_objective() and not problem._can_batch_population()
    model = evf.BaseFuzzyRulesClassifier(nRules=12, nAnts=3, n_gen=2, pop_size=8, random_state=0).fit(X, y)
    assert model.rule_base.rule_format == 'sparse'
    old = evf.BaseFuzzyRulesClassifier()
    del old.__dict__['rule_format']
    assert pickle.loads(pickle.dumps(old)).rule_format == 'auto'


def test_the_dense_gather_stays_on_narrow_data(data):
    X, y = data
    narrow = _problem(X[:, :4], y, 'dense', fixed=True, nAnts=3)
    assert not narrow._gathers_conditions()
    assert _problem(X, y, 'dense')._gathers_conditions()


def test_rule_length_counts_conditions_in_both_formats():
    dense = rl.RuleSimple([-1, 2, 0, -1, 1])
    assert rl.rule_length(dense) == 3 == rl.rule_length(dense.as_sparse())
    assert rl.rule_length(rl.SparseRule({}, n_features=4)) == 0


def _search_peaks(X, y, partitions, n_rules):
    """Traced peaks of scoring candidates on the array route, and of decoding and scoring one as objects."""
    problem = evf.FitRuleBase(X, y, nRules=n_rules, nAnts=3, n_classes=3, linguistic_variables=partitions,
                              rule_format='sparse')
    genes = _genes(problem, count=4)
    tracemalloc.start()
    try:
        with _fitness._fitness_cache_scope(problem, True, 4):
            for gene in genes:
                problem._evaluate(gene, {})
            _, array_peak = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            base = problem._construct_ruleBase(genes[2], fs.FUZZY_SETS.t1)
            decoded = len(base.get_rules())
            _fitness.score_rulebase(base, X, y, 0.0, 0.03, 0.05, problem._precomputed_truth,
                                    max_conditions=problem._max_conditions)
            _, object_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert base.rule_format == 'sparse' and decoded > n_rules // 2
    return array_peak, object_peak


def test_a_wide_sparse_search_holds_no_rules_by_features_array():
    # Over 4,000 features a dense rule takes 32 KB; going from 200 to 1,000 rules adds 25 MB of dense rules.
    # The sparse search grows by a small part of that: what grows is per rule and per sample, not per feature.
    n_features = 4000
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, n_features))
    y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    small = _search_peaks(X, y, partitions, 200)
    large = _search_peaks(X, y, partitions, 1000)
    dense_growth = 8 * (1000 - 200) * n_features
    for before, after in zip(small, large):
        assert after - before < dense_growth / 4, (before, after, dense_growth)
    assert rl.resolve_rule_format('auto', 1000, n_features) == 'sparse'
    model = evf.BaseFuzzyRulesClassifier(nRules=1000, nAnts=3, linguistic_variables=partitions, n_gen=2,
                                         pop_size=6, random_state=0).fit(X, y)
    assert model.rule_base.rule_format == 'sparse'
    assert model.predict(X).shape == (len(X),)


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_decoding_skips_the_genes_of_a_constant_categorical_column(kind):
    # A constant column is a categorical variable with one category, which has 3 membership genes in a Type-1
    # chromosome and 2 in a Type-2 one. The partitions of the other variables are decoded from their own genes,
    # as without the column.
    X, y = make_classification(200, 5, n_informative=3, n_redundant=0, n_classes=3, random_state=0)
    widened = np.column_stack([np.zeros(len(X)), X])
    plain = evf.FitRuleBase(X, y, nRules=6, nAnts=2, n_classes=3, fuzzy_type=kind, n_linguistic_variables=3)
    padded = evf.FitRuleBase(widened, y, nRules=6, nAnts=2, n_classes=3, fuzzy_type=kind,
                             n_linguistic_variables=3, categorical_mask=np.r_[1, np.zeros(5)])
    assert padded.n_lv_possible[0] == 1
    skipped = evf._partition_genes(1, kind)
    assert skipped == (3 if kind == fs.FUZZY_SETS.t1 else 2)
    start = 2 * 6 * 2
    for gene in _genes(plain, count=5):
        memberships = gene[start:plain._consequent_pointer(kind)]
        other = np.zeros(padded.n_var, dtype=int)
        other[start + skipped:padded._consequent_pointer(kind)] = memberships
        other[padded._consequent_pointer(kind):] = -1  # consequents that are not membership genes
        expected = plain._decode_membership_functions(gene, kind)
        decoded = padded._decode_membership_functions(other, kind)
        assert decoded[0] is padded.categorical_variables[0]
        for variable, reference in zip(decoded[1:], expected):
            for fuzzy_set, reference_set in zip(variable.linguistic_variables, reference.linguistic_variables):
                if kind == fs.FUZZY_SETS.t1:
                    assert np.array_equal(fuzzy_set.membership_parameters, reference_set.membership_parameters)
                else:
                    assert np.array_equal(fuzzy_set.secondMF_lower, reference_set.secondMF_lower)
                    assert np.array_equal(fuzzy_set.secondMF_upper, reference_set.secondMF_upper)
    model = evf.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, fuzzy_type=kind, n_gen=2, pop_size=8, random_state=0)
    model.fit(widened, y)
    assert model.predict(widened).shape == (len(y),)
