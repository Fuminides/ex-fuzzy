"""Exact speed-ups of the genetic classifier's scalar array route (see LLM/performance/speedup_audit/ga_classifier.md).

Each test pins the new code against a slower computation written here, so it keeps its meaning without the old code.
"""
import numpy as np
import pytest

from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs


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
