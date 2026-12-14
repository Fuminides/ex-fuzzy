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


# ---------------------------------------------------------------------------------------------------- GA-03
def _product_rows(rows, truth):
    """Each rule's firing row as the left-to-right product of its conditions' membership rows (the definition)."""
    out = []
    for rule in range(len(rows)):
        factors = [truth[f][c] for f, c in zip(rows.features[rule], rows.codes[rule]) if f >= 0]
        row = factors[0].copy()
        for values in factors[1:]:
            row = row * values
        out.append(row)
    return np.asarray(out)


def _rows_with_conditions(rng, n_rules, width, n_features, n_terms):
    """Condition rows of rules with one to ``width`` conditions each."""
    features = np.full((n_rules, width), -1, dtype=np.int64)
    codes = np.full((n_rules, width), -1, dtype=np.int64)
    for rule in range(n_rules):
        count = rng.integers(1, width + 1)
        features[rule, :count] = np.sort(rng.choice(n_features, size=count, replace=False))
        codes[rule, :count] = rng.integers(0, n_terms, size=count)
    return rules._ConditionRows(features, codes, n_features)


def test_rule_row_keys_hold_the_conditions_and_their_partitions_without_the_padding():
    rows = rules._ConditionRows(np.array([[1, 4, -1], [2, -1, -1], [1, 4, -1]]),
                                np.array([[0, 2, -1], [1, -1, -1], [0, 2, -1]]), 6)
    keys = arrfit.rule_row_keys(rows, lambda feature: bytes([feature]))
    assert keys[0] == keys[2] and len(set(keys)) == 2
    # the same rule beside wider rules, and with the other partition of one of its features
    wide = rules._ConditionRows(np.array([[1, 4, 5, 6], [0, 1, 4, 5]]), np.array([[0, 2, 1, 1], [1, 0, 2, 2]]), 7)
    assert arrfit.rule_row_keys(rows[:1], lambda feature: bytes([feature]))[0] == keys[0]
    assert arrfit.rule_row_keys(rows[:1], lambda feature: bytes([feature, feature == 4]))[0] != keys[0]
    assert arrfit.rule_row_keys(wide, lambda feature: b'')[0][:6] == (1, 0, b'', 4, 2, b'')
    # a different term of a feature, or another feature, is another rule
    other = rules._ConditionRows(np.array([[1, 4]]), np.array([[0, 1]]), 6)
    assert arrfit.rule_row_keys(other, lambda feature: bytes([feature]))[0] != keys[0]


def test_a_stored_firing_row_is_a_copy_that_owns_its_bytes():
    # The rows stored when a table is computed are copies of its rows: writing to that table (a scorer may) cannot
    # change them, and each owns its bytes, so the bytes the cache counts are the bytes it keeps alive (a view
    # would hold the whole table of its candidate).
    rng = np.random.default_rng(3)
    n_samples, n_features, n_terms = 50, 5, 3
    truth = [[rng.random(n_samples) for _ in range(n_terms)] for _ in range(n_features)]
    rows = _rows_with_conditions(rng, 9, 3, n_features, n_terms)
    keys = arrfit.rule_row_keys(rows, lambda feature: b'p')
    cache = _fitness._RuleRowCache()
    cache.fit_to(n_samples)
    first = arrfit.cached_rule_major_firing(rows, keys, cache, lambda used: (lambda f, c: truth[f][c]), n_samples)
    expected = first.copy()
    assert cache.entries and all(row.base is None and not np.shares_memory(row, first) for row in cache.entries.values())
    assert cache.bytes == sum(row.nbytes for row in cache.entries.values())
    first[:] = -1.0

    def nothing_is_missing(used):
        raise AssertionError('every row is stored')

    again = arrfit.cached_rule_major_firing(rows, keys, cache, nothing_is_missing, n_samples)
    assert again.tobytes() == expected.tobytes()


def test_a_rule_without_conditions_fires_zero_from_the_cache_too():
    # rules._rule_major_firing gives a rule without conditions a row of zeros. The decoder of the search drops such
    # rules before a table is built, so only a direct call reaches this: the cached builder gives the same table,
    # computed and then served from the cache.
    rng = np.random.default_rng(5)
    n_samples = 40
    truth = [[rng.random(n_samples) + 0.1 for _ in range(3)] for _ in range(4)]
    rows = rules._ConditionRows(np.array([[0, 2, -1], [-1, -1, -1], [1, -1, -1], [-1, -1, -1]]),
                                np.array([[1, 0, -1], [-1, -1, -1], [2, -1, -1], [-1, -1, -1]]), 4)
    expected = rules._rule_major_firing(rows, lambda f, c: truth[f][c], n_samples)
    assert not expected[1].any() and not expected[3].any() and expected[0].all() and expected[2].all()
    keys = arrfit.rule_row_keys(rows, lambda feature: b'p')
    cache = _fitness._RuleRowCache()
    cache.fit_to(n_samples)
    computed = arrfit.cached_rule_major_firing(rows, keys, cache, lambda used: (lambda f, c: truth[f][c]), n_samples)
    assert computed.tobytes() == expected.tobytes()

    def nothing_is_missing(used):
        raise AssertionError('every row is stored')

    served = arrfit.cached_rule_major_firing(rows, keys, cache, nothing_is_missing, n_samples)
    assert served.tobytes() == expected.tobytes()


@pytest.mark.parametrize('n_samples', [1, 9, 130, 2000])
@pytest.mark.parametrize('width', [1, 3, 5])
def test_cached_rule_major_firing_is_the_left_to_right_product(n_samples, width):
    rng = np.random.default_rng(n_samples + width)
    n_features, n_terms = 7, 3
    truth = [[rng.random(n_samples) for _ in range(n_terms)] for _ in range(n_features)]
    truth[1][2][::3] = 0.0
    truth[3][0][1::4] = 1.0
    rows = _rows_with_conditions(rng, 14, width, n_features, n_terms)
    partitions = [bytes([f]) for f in range(n_features)]
    keys = arrfit.rule_row_keys(rows, lambda feature: partitions[feature])
    expected = _product_rows(rows, truth)
    asked = []

    def make_term_row(used):
        asked.append(used.copy())
        return lambda feature, code: truth[feature][code]

    cache = _fitness._RuleRowCache()
    cache.fit_to(n_samples)
    first = arrfit.cached_rule_major_firing(rows, keys, cache, make_term_row, n_samples)
    assert first.flags.c_contiguous and first.shape == (14, n_samples)
    assert first.tobytes() == expected.tobytes()
    assert first.tobytes() == rules._rule_major_firing(rows, lambda f, c: truth[f][c], n_samples).tobytes()
    # nothing is missing now: no term is asked for, the rows come from the cache, copied
    asked.clear()
    second = arrfit.cached_rule_major_firing(rows, keys, cache, make_term_row, n_samples)
    assert not asked and second.tobytes() == expected.tobytes()
    second[:] = -1.0                                 # writing the table cannot change a stored row
    assert all(not row.flags.writeable for row in cache.entries.values())
    third = arrfit.cached_rule_major_firing(rows, keys, cache, make_term_row, n_samples)
    assert third.tobytes() == expected.tobytes()
    # another partition of one feature: only the rules that read it are computed, from the features they read
    partitions[2] = b'other'
    changed = arrfit.rule_row_keys(rows, lambda feature: partitions[feature])
    truth[2] = [rng.random(n_samples) for _ in range(n_terms)]
    asked.clear()
    fourth = arrfit.cached_rule_major_firing(rows, changed, cache, make_term_row, n_samples)
    reading = [2 in rows.features[rule] for rule in range(len(rows))]
    assert fourth.tobytes() == _product_rows(rows, truth).tobytes()
    if any(reading):
        wanted = np.zeros(n_features, dtype=bool)
        for rule in np.flatnonzero(reading):
            wanted[rows.features[rule][rows.features[rule] >= 0]] = True
        assert len(asked) == 1 and np.array_equal(asked[0], wanted)
    else:
        assert not asked


def test_rule_row_cache_is_bounded_and_follows_the_rows():
    cache = _fitness._RuleRowCache()
    cache.fit_to(1000)
    assert cache.max_bytes == min(cache.capacity_rows * 8 * 1000, cache.max_bytes_limit)
    cache.fit_to(10 ** 7)                            # long data: the limit binds
    assert cache.max_bytes == cache.max_bytes_limit
    cache.fit_to(50)
    row = np.arange(50.0)
    row.flags.writeable = False
    cache.put('a', row)
    assert cache.get('a') is row and cache.hits == 1 and cache.lookups == 1
    cache.fit_to(50)                                 # the same rows: kept
    assert cache.get('a') is row
    cache.fit_to(51)                                 # other rows: emptied
    assert cache.get('a') is None and not cache.entries and cache.bytes == 0
    cache.capacity_rows, cache.n_samples = 3, None
    cache.fit_to(40)
    for index in range(10):
        cache.put(index, np.zeros(40))
    assert list(cache.entries) == [7, 8, 9] and cache.bytes == 3 * 40 * 8


def _scored_in_scope(problem, genes, **settings):
    scope = _fitness._fitness_cache_scope(problem, True, 30)
    with scope:
        for name, value in settings.items():
            setattr(problem._rule_rows, name, value)
        problem._rule_rows.n_samples = None
        return [problem._array_score(g.copy()) for g in genes], problem._rule_rows.hits, problem._rule_rows.lookups


def _partition_changes(problem, genes, seed):
    """Copies of ``genes`` with the same rules and other genes for the partitions of a few features."""
    rng = np.random.default_rng(seed)
    pointer = 2 * problem.nAnts * problem.nRules
    widths = [evf._partition_genes(n_terms, problem.fuzzy_type) for n_terms in problem.n_lv_possible]
    starts = pointer + np.concatenate(([0], np.cumsum(widths)))
    out = []
    for gene in genes:
        for feature in rng.choice(len(widths), size=3, replace=False):
            changed = gene.copy()
            window = slice(starts[feature], starts[feature] + widths[feature])
            changed[window] = rng.integers(problem.xl.astype(int)[window], problem.xu.astype(int)[window] + 1)
            out.append(changed)
    return out


@pytest.mark.parametrize('settings', [{}, dict(capacity_rows=4), dict(capacity_rows=1)])
@pytest.mark.parametrize('ds_mode', [0, 2])
def test_cached_rows_score_as_the_object_decoder(monkeypatch, settings, ds_mode):
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    X, y = _data(150, 9)
    problem = _problem(X, y, ds_mode=ds_mode, tolerance=0.01)
    assert problem._rule_major_route()
    base = _variants(problem, 16, 5)
    swapped = _partition_changes(problem, base[:12], 2)
    # the sequence is played twice (everything cached), then shuffled with other partitions of the same rules
    order = base + swapped + base + swapped[::-1] + base[::-1]
    scores, hits, lookups = _scored_in_scope(problem, order, **settings)
    assert scores == [_reference(problem, g) for g in order]
    assert lookups > 0 and hits > 0                  # (with a row or two held, the repeated rules of a candidate)


def test_rows_cached_for_one_partition_are_not_served_for_another(monkeypatch):
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    X, y = _data(200, 6, categorical=())
    problem = _problem(X, y, tolerance=0.0)
    gene = _genes(problem, 1, 7)[0]
    others = _partition_changes(problem, [gene], 3)
    scores, hits, lookups = _scored_in_scope(problem, [gene] + others + [gene])
    assert scores == [_reference(problem, g) for g in [gene] + others + [gene]]
    assert len(set(scores)) > 1 and scores[0] == scores[-1]


def test_the_rule_row_cache_lives_with_the_fit_scope(monkeypatch):
    monkeypatch.setattr(evf.FitRuleBase, 'rule_major_min_rows', 0)
    X, y = _data(120, 7)
    problem = _problem(X, y)
    genes = _variants(problem, 6, 1)
    assert getattr(problem, '_rule_rows', None) is None
    expected = [problem._array_score(g.copy()) for g in genes]            # no scope: no cache
    with _fitness._fitness_cache_scope(problem, True, 30):
        cache = problem._rule_rows
        assert [problem._array_score(g.copy()) for g in genes] == expected
        assert cache.entries and cache.n_samples == len(X)
        problem._activate_rows(np.arange(0, 120, 2))                      # other rows: the rows are dropped
        assert not cache.entries
        assert [problem._array_score(g.copy()) for g in genes] and cache.n_samples == 60
        problem._restore_rows()
        assert not cache.entries
    assert '_rule_rows' not in problem.__dict__
    with pytest.raises(RuntimeError):
        with _fitness._fitness_cache_scope(problem, True, 30):
            problem._array_score(genes[0].copy())
            raise RuntimeError
    assert '_rule_rows' not in problem.__dict__
    # fixed partitions keep the firing cache of their own, and no row cache
    from ex_fuzzy import utils
    fixed = evf.FitRuleBase(X, y, 6, 3, 3, linguistic_variables=utils.construct_partitions(X, fs.FUZZY_SETS.t1))
    with _fitness._fitness_cache_scope(fixed, True, 30):
        assert '_rule_rows' not in fixed.__dict__ and fixed._firing_cache is not None
    assert '_rule_rows' not in fixed.__dict__


def test_a_fitted_model_does_not_carry_the_rule_row_cache():
    import pickle
    X, y = _data(160, 7)
    model = evf.BaseFuzzyRulesClassifier(nRules=8, nAnts=3, n_linguistic_variables=3)
    model.fit(X, y, n_gen=4, pop_size=10, random_state=0)
    assert b'_RuleRowCache' not in pickle.dumps(model)


def test_gene_keys_are_the_genes_of_each_partition():
    gene = np.arange(40)
    keys = arrfit.GeneKeys(gene, [(2, 5), None, (10, 14)])
    assert keys(0) == gene[2:5].tobytes() and keys(1) == b'' and keys(2) == gene[10:14].tobytes()
    assert keys(2) is keys(2)


def _reserved(problem, feature):
    """The genes a feature's partition takes in a chromosome, whether or not the feature is categorical."""
    pointer = 2 * problem.nAnts * problem.nRules
    for earlier in range(feature):
        pointer += evf._partition_genes(problem.n_lv_possible[earlier], problem.fuzzy_type)
    return pointer, pointer + evf._partition_genes(problem.n_lv_possible[feature], problem.fuzzy_type)


# ---------------------------------------------------------------------------------------------------- GA-09
def _trapezoids_by_hand(genes, n_terms):
    """The raw trapezoids ``[a, b, c, d]`` of a Type-1 variable, from the genes: neighbours share their borders."""
    terms, shared, last = [], None, None
    position = 0
    for term in range(n_terms):
        if term == 0:
            a = genes[0]
            b = a
            c = b + genes[1]
            shared = c + genes[2]
            d = shared + genes[3]
            position = 4
        elif term == n_terms - 1:
            a = shared
            b = last + genes[position]
            c = b + genes[position + 1]
            d = c
            position += 2
        else:
            a = shared
            b = last + genes[position]
            c = b + genes[position + 1]
            shared = c + genes[position + 2]
            d = shared + genes[position + 3]
            position += 4
        terms.append([a, b, c, d])
        last = d
    return np.array(terms, dtype=np.int64)


def _normalized_by_hand(problem, gene, feature):
    """One term at a time, as the object route normalised the partition of a variable."""
    minimum, maximum, span = problem._normalization_domain()
    start, stop = _reserved(problem, feature)
    raw = _trapezoids_by_hand([int(g) for g in gene[start:stop]], problem.n_lv_possible[feature])
    low, high = raw.min(), raw.max()
    with np.errstate(all='ignore'):
        return [((term - low) / (high - low) * span[feature] + minimum[feature]).tolist() for term in raw]


@pytest.mark.parametrize('n_terms', [2, 3, 5])
def test_normalized_parameters_are_those_of_the_term_by_term_arithmetic(n_terms):
    X, y = _data(150, 7, categorical=(3,))
    problem = _problem(X, y, n_lv=n_terms)
    genes = list(_genes(problem, 20, n_terms))
    flat = genes[0].copy()
    flat[2 * problem.nAnts * problem.nRules:problem._consequent_pointer(problem.fuzzy_type)] = 0      # no range
    genes += [flat, np.full_like(flat, 99)]
    for gene in genes:
        decoded = problem._decode_antecedents(gene, problem.fuzzy_type)
        for feature in range(7):
            if feature == 3:
                assert decoded[feature] is problem.categorical_variables[3]
                continue
            expected = _normalized_by_hand(problem, gene, feature)
            actual = problem._normalized_t1_parameters(gene, feature)
            assert [np.float64(v).tobytes() for row in actual for v in row] \
                == [np.float64(v).tobytes() for row in expected for v in row]
            assert [term.membership_parameters for term in decoded[feature].linguistic_variables] == actual \
                or np.isnan(np.array(actual)).any()
            for term in decoded[feature].linguistic_variables:
                assert term.domain == (problem._normalization_domain()[0][feature],
                                       problem._normalization_domain()[1][feature])


def test_type_1_partitions_are_built_once_and_the_rule_major_route_builds_none(monkeypatch):
    X, y = _data(150, 7, categorical=(3,))
    problem = _problem(X, y)
    gene = _genes(problem, 1, 4)[0]
    built = {'sets': 0, 'variables': 0}
    set_init, variable_init = fs.FS.__init__, fs.fuzzyVariable.__init__

    def counting_set(self, *args, **kwargs):
        built['sets'] += 1
        return set_init(self, *args, **kwargs)

    def counting_variable(self, *args, **kwargs):
        built['variables'] += 1
        return variable_init(self, *args, **kwargs)

    monkeypatch.setattr(fs.FS, '__init__', counting_set)
    monkeypatch.setattr(fs.fuzzyVariable, '__init__', counting_variable)
    problem._decode_antecedents(gene, problem.fuzzy_type)
    assert built == {'sets': 6 * 3, 'variables': 6}                      # six numeric features of three terms
    used = np.zeros(7, dtype=bool)
    used[[0, 3, 5]] = True
    built.update(sets=0, variables=0)
    problem._decode_antecedents(gene, problem.fuzzy_type, used)
    assert built == {'sets': 2 * 3, 'variables': 2}
    built.update(sets=0, variables=0)
    parameters = problem._decode_t1_parameters(gene, used)
    assert built == {'sets': 0, 'variables': 0}
    assert [p is not None for p in parameters] == [True, False, False, False, False, True, False]


@pytest.mark.parametrize('dtype', [np.float64, np.float32, np.int64])
def test_membership_rows_from_parameters_are_those_of_the_variables(dtype):
    X, y = _data(150, 7, categorical=(3,))
    X = (X * 50).astype(dtype) if np.issubdtype(dtype, np.integer) else X.astype(dtype)
    problem = _problem(X, y)
    constants = problem._rule_major_constants()
    for gene in _genes(problem, 8, 3):
        variables = problem._decode_antecedents(gene, problem.fuzzy_type)
        parameters = problem._decode_t1_parameters(gene, np.ones(7, dtype=bool))
        for feature in range(7):
            for code in range(problem.n_lv_possible[feature]):
                if constants.is_categorical(feature):
                    row = constants.categorical_row(feature, code)
                else:
                    row = constants.parameter_row(parameters[feature], feature, code)
                reference = constants.term_row(variables, feature, code)
                assert row.dtype == reference.dtype and row.tobytes() == reference.tobytes()


# ---------------------------------------------------------------------------------------------------- GA-15
def _condition_rows_by_scanning(features, codes, consequents, raw_weights, n_classes, ds_mode):
    """
    The rules of a chromosome as ``(consequent, ((feature, code), ...), weight)`` in class-major order, by the
    definition: slots are written left to right (a feature chosen twice keeps its last slot, a slot of -1 makes the
    feature a don't-care), a rule without conditions or consequent is dropped, and of the rules of a class with the
    same conditions the first is kept.
    """
    out = []
    for klass in range(n_classes):
        seen = set()
        for rule in range(len(features)):
            if consequents[rule] != klass:
                continue
            slots = {}
            for feature, code in zip(features[rule], codes[rule]):
                slots[int(feature)] = int(code)
            conditions = tuple(sorted((f, c) for f, c in slots.items() if c != -1))
            if not conditions or conditions in seen:
                continue
            seen.add(conditions)
            out.append((klass, conditions, float(raw_weights[rule]) if ds_mode == 2 else 1.0))
    return out


@pytest.mark.parametrize('ds_mode', [0, 2])
@pytest.mark.parametrize('shape', [(3, 2, 2, 3), (4, 3, 3, 5), (6, 4, 3, 40), (1, 4, 2, 6), (12, 1, 2, 8)])
def test_condition_rows_are_the_rules_of_the_definition(ds_mode, shape):
    n_features, n_ants, n_classes, n_rules = shape
    rng = np.random.default_rng(sum(shape) + ds_mode)
    term_counts = rng.integers(2, 5, size=n_features)
    pointer = 2 * n_rules * n_ants
    consequent_at = pointer + 7
    for trial in range(200):
        x = np.zeros(consequent_at + 2 * n_rules, dtype=np.int64)
        x[:n_rules * n_ants] = rng.integers(0, n_features, size=n_rules * n_ants)
        x[n_rules * n_ants:pointer] = rng.integers(-1, 4, size=n_rules * n_ants)
        x[consequent_at:consequent_at + n_rules] = rng.integers(-1, n_classes, size=n_rules)
        x[consequent_at + n_rules:consequent_at + 2 * n_rules] = rng.integers(0, 100, size=n_rules)
        if trial % 7 == 0:                                           # many repeats of the same rule
            x[:n_ants] = x[n_ants:2 * n_ants] if n_rules > 1 else x[:n_ants]
            x[n_rules * n_ants:n_rules * n_ants + n_ants] = x[n_rules * n_ants + n_ants:n_rules * n_ants + 2 * n_ants] \
                if n_rules > 1 else x[n_rules * n_ants:n_rules * n_ants + n_ants]
        decoded = arrfit.decode_rule_arrays(x, n_rules, n_ants, n_features, n_classes, term_counts, ds_mode,
                                            consequent_at, sparse=True)
        features = x[:n_rules * n_ants].reshape(n_rules, n_ants)
        codes = _fitness.remap_terms(x[n_rules * n_ants:pointer].reshape(n_rules, n_ants), term_counts[features],
                                     int(term_counts.max()))
        expected = _condition_rows_by_scanning(features, codes, x[consequent_at:consequent_at + n_rules],
                                               x[consequent_at + n_rules:consequent_at + 2 * n_rules] / 100,
                                               n_classes, ds_mode)
        actual = [(int(klass), tuple((int(f), int(c)) for f, c in zip(row_f, row_c) if f >= 0), float(weight))
                  for klass, row_f, row_c, weight in zip(decoded.consequents, decoded.antecedents.features,
                                                         decoded.antecedents.codes, decoded.weights)]
        assert actual == expected
        # the padding, dtypes and layout the rest of the route reads
        assert decoded.antecedents.features.dtype == np.int64 and decoded.antecedents.codes.dtype == np.int64
        assert decoded.antecedents.features.flags.c_contiguous and decoded.antecedents.codes.flags.c_contiguous
        assert decoded.consequents.dtype == np.dtype(int) and decoded.weights.dtype == np.float64
        assert np.array_equal(decoded.antecedents.features >= 0, decoded.antecedents.codes >= 0)
        # the dense decoder gives the same rules
        dense = arrfit.decode_rule_arrays(x, n_rules, n_ants, n_features, n_classes, term_counts, ds_mode,
                                          consequent_at, sparse=False)
        assert [(int(k), tuple((f, int(c)) for f, c in enumerate(row) if c >= 0), float(w))
                for k, row, w in zip(dense.consequents, dense.antecedents, dense.weights)] == expected


def test_condition_rows_decline_terms_below_minus_one_and_consequents_out_of_range():
    n_features, n_ants, n_classes, n_rules = 4, 2, 2, 3
    term_counts = np.array([3, 3, 3, 3])
    consequent_at = 2 * n_rules * n_ants
    x = np.zeros(consequent_at + n_rules, dtype=np.int64)
    x[:n_rules * n_ants] = [0, 1, 2, 3, 1, 2]
    x[n_rules * n_ants:consequent_at] = [0, 1, 2, 0, 1, 2]
    x[consequent_at:] = [0, 1, 0]
    assert arrfit.decode_rule_arrays(x, n_rules, n_ants, n_features, n_classes, term_counts, 0, consequent_at,
                                     sparse=True) is not None
    for value in (-2, -3):                                  # negative genes reach the decoder as they are
        below = x.copy()
        below[n_rules * n_ants + 1] = value
        assert arrfit.decode_rule_arrays(below, n_rules, n_ants, n_features, n_classes, term_counts, 0,
                                         consequent_at, sparse=True) is None
    above = x.copy()
    above[consequent_at] = n_classes
    assert arrfit.decode_rule_arrays(above, n_rules, n_ants, n_features, n_classes, term_counts, 0, consequent_at,
                                     sparse=True) is None
