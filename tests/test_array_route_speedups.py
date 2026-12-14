"""Exact speed-ups of the genetic classifier's scalar array route (see LLM/performance/speedup_audit/ga_classifier.md).

Each test pins the new code against a slower computation written here, so it keeps its meaning without the old code.
"""
import numpy as np
import pytest

from ex_fuzzy import _array_fitness as arrfit
from ex_fuzzy import _fitness
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules


def _data(n=120, d=9, categorical=(2, 6), seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    for column in categorical:
        X[:, column] = rng.integers(0, 3, size=n)
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int) + (X[:, 1] > 0.7)
    return X, y


def _problem(X, y, kind=fs.FUZZY_SETS.t1, nRules=10, nAnts=3, n_lv=3, **kwargs):
    from ex_fuzzy import utils
    mask = utils.detect_categorical_mask(X)
    mask = mask if np.any(mask > 0) else None
    return evf.FitRuleBase(X, y, nRules, nAnts, len(np.unique(y)), fuzzy_type=kind, n_linguistic_variables=n_lv,
                           categorical_mask=mask, **kwargs)


def _genes(problem, count, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(count, problem.n_var))


# ---------------------------------------------------------------------------------------------------- GA-01
@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
def test_decoding_only_the_used_features_gives_the_same_variables(kind):
    X, y = _data()
    problem = _problem(X, y, kind)
    rng = np.random.default_rng(4)
    for gene in _genes(problem, 12, 1):
        used = rng.random(X.shape[1]) < 0.4
        used[-1] = True                      # the last variable sits behind every skipped one
        full = problem._decode_antecedents(gene, kind)
        partial = problem._decode_antecedents(gene, kind, used)
        raw_full = problem._decode_membership_functions(gene, kind)
        raw_partial = problem._decode_membership_functions(gene, kind, used)
        for feature in range(X.shape[1]):
            assert (partial[feature] is None) == (not used[feature])
            assert (raw_partial[feature] is None) == (not used[feature])
            if not used[feature]:
                continue
            for a, b in ((full[feature], partial[feature]), (raw_full[feature], raw_partial[feature])):
                assert a.name == b.name and len(a.linguistic_variables) == len(b.linguistic_variables)
                for u, v in zip(a.linguistic_variables, b.linguistic_variables):
                    if isinstance(u, (fs.categoricalFS, fs.categoricalIVFS)):      # the problem's own, shared
                        assert u is v
                        continue
                    if kind == fs.FUZZY_SETS.t1:
                        assert np.array_equal(u.membership_parameters, v.membership_parameters)
                    else:
                        assert np.array_equal(u.secondMF_lower, v.secondMF_lower)
                        assert np.array_equal(u.secondMF_upper, v.secondMF_upper)
                    assert u.domain == v.domain


def test_decoding_without_a_mask_decodes_every_feature():
    X, y = _data()
    problem = _problem(X, y)
    gene = _genes(problem, 1, 2)[0]
    assert all(variable is not None for variable in problem._decode_membership_functions(gene, problem.fuzzy_type))
    assert all(variable is not None for variable in problem._decode_antecedents(gene, problem.fuzzy_type))


# ------------------------------------------------------------------------------- GA-13 with GA-04 and GA-16
def _scalar_dominance(table, y, consequents):
    """The per-rule definition of the dominance score on a ``(rules, samples)`` table (Type-1)."""
    scores = np.empty(len(consequents))
    for index, consequent in enumerate(consequents):
        values = table[index]
        match = y == consequent
        support = np.mean(values * match)
        denominator = np.sum(values)
        confidence = np.sum(values[match]) / denominator if denominator != 0 else 0.0
        scores[index] = support * confidence
    return scores


def _condition_rows(rng, n_rules, width, n_features, n_terms):
    features = np.full((n_rules, width), -1, dtype=np.int64)
    codes = np.full((n_rules, width), -1, dtype=np.int64)
    for rule in range(n_rules):
        count = rng.integers(0, width + 1)
        chosen = np.sort(rng.choice(n_features, size=count, replace=False))
        features[rule, :count] = chosen
        codes[rule, :count] = rng.integers(0, n_terms, size=count)
    return rules._ConditionRows(features, codes, n_features)


@pytest.mark.parametrize('n_samples', [1, 7, 130, 1000])
@pytest.mark.parametrize('width', [1, 2, 4, 6])
def test_rule_major_firing_is_the_left_to_right_product(n_samples, width):
    rng = np.random.default_rng(width * 100 + n_samples)
    n_features, n_terms = 9, 3
    truth = [[rng.random(n_samples) for _ in range(n_terms)] for _ in range(n_features)]
    truth[2][1][::3] = 0.0                      # exact zeros and ones in the memberships
    truth[4][0][1::4] = 1.0
    rows = _condition_rows(rng, 17, width, n_features, n_terms)
    asked = []

    def term_row(feature, code):
        asked.append((feature, code))
        return truth[feature][code]

    table = rules._rule_major_firing(rows, term_row, n_samples)
    assert table.flags.c_contiguous and table.shape == (17, n_samples)
    assert len(asked) == len(set(asked))        # each distinct condition once
    for rule in range(len(rows)):
        expected = np.zeros(n_samples)
        factors = [truth[f][c] for f, c in zip(rows.features[rule], rows.codes[rule]) if f >= 0]
        if factors:
            expected = factors[0].copy()
            for values in factors[1:]:
                expected = expected * values
        assert table[rule].tobytes() == expected.tobytes()
    # The gather of the sample-major route gives the transpose.
    block = rules._gather_firing_from_conditions(rows, truth, n_samples, (), None)
    assert block.tobytes() == np.ascontiguousarray(table.T).tobytes()


@pytest.mark.parametrize('n_samples,n_rules', [(40, 40), (9, 30), (500, 6), (3, 5)])
def test_dominance_on_a_rule_major_table_is_the_same_as_on_the_transposed_one(n_samples, n_rules):
    rng = np.random.default_rng(n_samples + n_rules)
    table = rng.random((n_rules, n_samples)) * (rng.random((n_rules, n_samples)) < 0.7)
    table[1] = 0.0
    labels = rng.integers(0, 3, size=n_samples)
    labels[labels == 2] = 1                      # a class no sample has
    consequents = np.sort(rng.integers(0, 3, size=n_rules))
    expected = _scalar_dominance(table, labels, consequents)
    sample_major = np.ascontiguousarray(table.T)
    class_rows = _fitness._ClassRows(labels)
    for kwargs in (dict(), dict(class_rows=class_rows)):
        assert np.array_equal(_fitness._dominance(sample_major, labels, consequents, **kwargs), expected)
        assert np.array_equal(_fitness._dominance(table, labels, consequents, rule_major=True, **kwargs), expected)


def test_numpy_reductions_the_rule_major_route_relies_on():
    rng = np.random.default_rng(3)
    for n_rules, n in ((30, 533), (30, 40000), (4, 5), (12, 12)):
        table = rng.random((n_rules, n))
        # row sums of a C-contiguous table are those of the transposed copy
        assert np.array_equal(np.sum(table, axis=1), np.sum(np.ascontiguousarray(table.T.copy().T), axis=1))
        mask = rng.random(n) < 0.4
        taken = np.take(table, np.flatnonzero(mask), axis=1)
        assert np.array_equal(np.sum(taken, axis=1), np.sum(np.ascontiguousarray(table[:, mask]), axis=1))
        # the first maximum over the rule axis, and the value read at it
        table[3 % n_rules, ::5] = table[1, ::5]               # ties
        winners = np.argmax(table, axis=0)
        assert np.array_equal(winners, np.argmax(table.T, axis=1))
        assert np.array_equal(table[winners, np.arange(n)], np.max(table.T, axis=1))


def _reference(problem, gene):
    """The objective through rule objects."""
    rulebase = problem._construct_ruleBase(gene.copy(), problem.fuzzy_type)
    return _fitness.score_rulebase(rulebase, problem.X, problem.y, problem.tolerance, problem.alpha_, problem.beta_,
                                   problem._precomputed_truth, max_conditions=problem._max_conditions,
                                   pareto=problem.pareto)


def _variants(problem, count, seed):
    """Random chromosomes, and ones with few rules, one class, repeated conditions and no rule."""
    rng = np.random.default_rng(seed)
    out = list(_genes(problem, count, seed))
    n, a = problem.nRules, problem.nAnts
    pointer = problem._consequent_pointer(problem.fuzzy_type)
    for gene in list(out[:count // 2]):
        gene = gene.copy()
        gene[n * a:2 * n * a] = np.where(rng.random(n * a) < 0.5, -1, gene[n * a:2 * n * a])
        out.append(gene)
        one = gene.copy()
        one[pointer:pointer + n] = 0
        out.append(one)
        dup = gene.copy()
        dup[a:2 * a] = dup[:a]
        dup[n * a + a:n * a + 2 * a] = dup[n * a:n * a + a]
        out.append(dup)
    empty = out[0].copy()
    empty[pointer:pointer + n] = -1
    out.append(empty)
    return out


@pytest.mark.parametrize('shape', [(120, 9), (150, 4), (60, 14)])
@pytest.mark.parametrize('ds_mode', [0, 1, 2])
@pytest.mark.parametrize('allow_unknown', [False, True])
def test_rule_major_route_scores_as_the_object_decoder(monkeypatch, shape, ds_mode, allow_unknown):
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    X, y = _data(*shape, categorical=(2,) if shape[1] > 4 else ())
    problem = _problem(X, y, ds_mode=ds_mode, allow_unknown=allow_unknown, tolerance=0.01)
    assert problem._rule_major_route()
    scored = 0
    for gene in _variants(problem, 24, 5):
        actual = problem._array_score(gene.copy())
        assert actual is not None
        assert actual == _reference(problem, gene)
        scored += 1
    assert scored > 24


def test_rule_major_route_declines_what_it_does_not_cover(monkeypatch):
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    X, y = _data()
    assert _problem(X, y)._rule_major_route()
    assert not _problem(X, y, fs.FUZZY_SETS.t2)._rule_major_route()
    assert not _problem(X, y, ordinal_conditions=True)._rule_major_route()
    assert not _problem(X, y, batch_size=7)._rule_major_route()
    from ex_fuzzy import utils
    fixed = evf.FitRuleBase(X, y, 6, 3, 3, linguistic_variables=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    assert not fixed._rule_major_route()
    monkeypatch.undo()
    assert _problem(*_data(n=120, d=4, categorical=()))._rule_major_route()
    few = _problem(*_data(n=evf.FitRuleBase.rule_major_min_rows - 1, d=4, categorical=()))
    assert not few._rule_major_route()                        # few rows: the gather


def test_rule_major_route_agrees_with_the_gather_route(monkeypatch):
    X, y = _data(300, 4, categorical=(1,))
    problem = _problem(X, y, nAnts=3, tolerance=0.01)
    genes = _variants(problem, 30, 8)
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 10 ** 9)
    assert not problem._rule_major_route()
    gather = [problem._array_score(g.copy()) for g in genes]
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    assert problem._rule_major_route()
    assert [problem._array_score(g.copy()) for g in genes] == gather


def test_genes_below_minus_one_stay_on_the_dense_route(monkeypatch):
    X, y = _data(300, 4, categorical=())
    problem = _problem(X, y, nAnts=3)
    gene = _genes(problem, 1, 1)[0].copy()
    gene[problem.nRules * problem.nAnts] = -3                 # outside the bounds: only the dense decoder scores it
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 10 ** 9)
    expected = problem._array_score(gene.copy())
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    assert problem._array_score(gene.copy()) == expected


def test_fit_constants_follow_the_rows(monkeypatch):
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    X, y = _data(200, 8)
    problem = _problem(X, y)
    genes = _variants(problem, 10, 2)
    full = [problem._array_score(g.copy()) for g in genes]
    assert problem._rule_major_cache.X is problem.X
    rows = np.arange(0, 200, 3)
    problem._activate_rows(rows)
    subset = _problem(X[rows], y[rows])
    subset._normalization_domain_cache = problem._normalization_domain_cache
    assert '_rule_major_cache' not in problem.__dict__
    assert [problem._array_score(g.copy()) for g in genes] == [subset._array_score(g.copy()) for g in genes]
    problem._restore_rows()
    assert [problem._array_score(g.copy()) for g in genes] == full


def test_rows_outside_the_normalisation_domain_are_clipped_as_the_gather_clips_them(monkeypatch):
    # A problem keeps the domain of the rows it first saw; rows that arrive later can lie outside it.
    X, y = _data(400, 5, categorical=())
    inner = np.flatnonzero(np.all(np.abs(X) < 1.2, axis=1))
    assert 20 < len(inner) < 300
    problem = _problem(X, y)
    problem._normalization_domain_cache = _problem(X[inner], y[inner])._normalization_domain()
    minimum, maximum, _ = problem._normalization_domain()
    assert np.any(X < minimum) and np.any(X > maximum)
    genes = _variants(problem, 12, 3)
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 10 ** 9)
    assert not problem._rule_major_route()
    gather = [problem._array_score(g.copy()) for g in genes]
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    assert problem._rule_major_route()
    assert [problem._array_score(g.copy()) for g in genes] == gather
    assert len(set(gather)) > 3


def test_fit_constants_are_read_only_and_bounded():
    X, y = _data(100, 7)
    problem = _problem(X, y)
    constants = problem._rule_major_constants()
    variables = problem._decode_antecedents(_genes(problem, 1, 0)[0], problem.fuzzy_type)
    first = constants.term_row(variables, 0, 1)
    assert constants.columns[0].flags.writeable is False
    assert constants.term_row(variables, 0, 1).tobytes() == first.tobytes()
    categorical = constants.term_row(variables, 2, 1)
    assert constants.fixed[2].flags.writeable is False
    # past the byte budget nothing is kept, and the rows are the same
    small = arrfit._FitConstants(problem.X, problem.y, *problem._normalization_domain()[:2],
                                 problem.categorical_boolean_mask, problem.categorical_variables, max_bytes=0)
    assert small.term_row(variables, 0, 1).tobytes() == first.tobytes()
    assert small.term_row(variables, 2, 1).tobytes() == categorical.tobytes()
    assert not small.columns and not small.fixed and small.bytes == 0


# ---------------------------------------------------------------------------------------------------- GA-14
def _single_rule_variants(problem, genes):
    """Chromosomes with one active rule (nothing is pruned when it wins a sample it gets right)."""
    pointer = problem._consequent_pointer(problem.fuzzy_type)
    out = []
    for gene in genes[:6]:
        for rule in range(problem.nRules):
            for consequent in range(problem.n_classes):
                single = gene.copy()
                single[pointer:pointer + problem.nRules] = -1
                single[pointer + rule] = consequent
                out.append(single)
    return out


@pytest.mark.parametrize('kind', [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2])
@pytest.mark.parametrize('ds_mode', [0, 1, 2])
@pytest.mark.parametrize('fixed', [True, False])
def test_survivors_keep_the_scores_of_the_first_pass(monkeypatch, kind, ds_mode, fixed):
    """Type-1: one dominance pass whatever is pruned; Type-2 keeps its second pass. Same scores as the objects."""
    from ex_fuzzy import utils
    X, y = _data(150, 6, categorical=())
    partitions = utils.construct_partitions(X, kind) if fixed else None
    seen = {'passes': 0, 'before': None, 'after': None}
    dominance, objective = arrfit._dominance, arrfit._objective

    def counted(*args, **kwargs):
        seen['passes'] += 1
        return dominance(*args, **kwargs)

    def recording_objective(prediction, consequents, antecedents, *args):
        seen['after'] = len(consequents)
        return objective(prediction, consequents, antecedents, *args)

    def wrap(function):
        def wrapped(decoded, *args, **kwargs):
            seen['before'] = len(decoded.consequents)
            return function(decoded, *args, **kwargs)
        return wrapped

    monkeypatch.setattr(arrfit, '_dominance', counted)
    monkeypatch.setattr(arrfit, '_objective', recording_objective)
    monkeypatch.setattr(arrfit, 'score_candidate', wrap(arrfit.score_candidate))
    monkeypatch.setattr(arrfit, 'score_candidate_rule_major', wrap(arrfit.score_candidate_rule_major))
    pruned = set()
    for tolerance in (0.0, 0.05, 0.3):
        problem = evf.FitRuleBase(X, y, 12, 3, 3, linguistic_variables=partitions, fuzzy_type=kind, ds_mode=ds_mode,
                                  tolerance=tolerance)
        genes = _variants(problem, 20, 6)
        for gene in genes + _single_rule_variants(problem, genes):
            seen.update(passes=0, before=None, after=None)
            actual = problem._array_score(gene.copy())
            assert actual == _reference(problem, gene)
            if seen['after'] is not None:       # some rule survived: the objective was computed
                pruned.add('none' if seen['after'] == seen['before'] else 'some')
                if kind == fs.FUZZY_SETS.t1:
                    assert seen['passes'] == 1
                elif kind == fs.FUZZY_SETS.t2:
                    assert seen['passes'] == 2
    assert pruned == {'none', 'some'}
