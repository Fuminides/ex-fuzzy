"""Tests for the fuzzy association rule mining, prescreening and selection stages."""

import contextlib

import numpy as np
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import _fuzzy_association as association
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import utils


@pytest.fixture(scope='module')
def iris_memberships():
    X, y = load_iris(return_X_y=True)
    partitions = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    return association.membership_matrices(partitions, X), y


def test_callable_partitions_with_a_single_term():
    memberships = association.membership_matrices([lambda values: values], np.array([[0.2], [0.8]]))
    np.testing.assert_array_equal(memberships[0], [[0.2, 0.8]])


def test_mining_caps_each_class_and_falls_back_to_the_best_rules(iris_memberships):
    memberships, y = iris_memberships

    capped = association.mine_candidates(memberships, y, 3, max_conditions=2, min_support=0.0,
                                         min_confidence=0.0, per_class_cap=1)
    assert np.bincount(capped['consequent'], minlength=3).tolist() == [1, 1, 1]

    # No rule can be that confident, so every class takes its relaxed best rules.
    strict = association.mine_candidates(memberships, y, 3, max_conditions=2, min_confidence=1.01)
    assert set(strict['consequent']) == {0, 1, 2}
    assert np.all(strict['weight'] >= 1e-3)


def test_best_rules_for_a_class_that_nothing_covers():
    memberships = [np.zeros((2, 4))]
    empty = association.best_rules_for_class(memberships, np.array([0, 1, 0, 1]), 2, 1)
    assert len(empty['consequent']) == 0 and empty['firing'] is None


def test_prescreen_skips_missing_classes_and_keeps_one_rule_per_present_class():
    y = np.array([0, 0, 1, 1])
    pool = dict(features=[(0,), (0,)], terms=[(0,), (1,)], consequent=np.array([1, 1]), weight=np.ones(2),
                confidence=np.zeros(2), support=np.zeros(2), quality=np.array([0.2, 0.1]),
                firing=np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))

    screened = association.prescreen(pool, y, 2, per_class=2)
    # Class 0 has no candidates. Class 1's rules only cover class 0, so its best rule is kept anyway.
    assert screened['terms'] == [(0,)]
    assert screened['consequent'].tolist() == [1]


def test_selecting_from_an_empty_or_unsorted_pool():
    assert association.select_rules(association._empty_pool(), np.array([0, 1]), 2, 0).size == 0

    unsorted = dict(features=[(0,), (0,)], terms=[(0,), (1,)], consequent=np.array([1, 0]), weight=np.ones(2),
                    confidence=np.ones(2), support=np.ones(2), quality=np.ones(2), firing=np.ones((2, 2)))
    with pytest.raises(ValueError, match='sorted by consequent'):
        association.select_rules(unsorted, np.array([0, 1]), 2, 0)


def test_merging_ignores_empty_pools(iris_memberships):
    memberships, y = iris_memberships
    mined = association.mine_candidates(memberships, y, 3, max_conditions=1)

    merged = association._merge([association._empty_pool(), mined])
    assert merged['terms'] == mined['terms']
    np.testing.assert_array_equal(merged['firing'], mined['firing'])


def test_selection_keeps_a_minority_rule_that_accuracy_would_drop():
    # 100 samples, 10 of class 1. The class-1 rule fires on 8 of them and on 12 of class 0, the class-0 rule on
    # every other sample. Predicting class 1 where its rule fires gives accuracy 0.86, below the 0.90 of the
    # empty rule base (every sample takes the majority class 0), but macro F1 0.73 against 0.47.
    y = np.r_[np.ones(10, dtype=int), np.zeros(90, dtype=int)]
    minority = np.r_[np.ones(8), np.zeros(2), np.ones(12), np.zeros(78)]
    pool = dict(features=[(0,), (1,)], terms=[(0,), (0,)], consequent=np.array([0, 1]),
                weight=np.array([0.9, 1e-3]), confidence=np.array([0.97, 0.4]), support=np.array([0.87, 0.8]),
                quality=np.array([0.01, 0.024]), firing=np.vstack([1.0 - minority, minority]))
    mask = association.select_rules(pool, y, 2, default_class=0, n_gen=20, pop_size=10, rng=0)
    assert mask[1]
    prediction = association.predict_from_scores(
        association.class_scores(pool['firing'][mask], pool['weight'][mask], pool['consequent'][mask], 2,
                                 'additive'), default_class=0)
    assert np.mean(prediction == y) == pytest.approx(0.86)
    assert np.mean(prediction == y) < np.mean(y == 0)


# ---------------------------------------------------------------------------------------------------------------
# Rule selection scores each mask from its selected rules only, on the distinct samples, once per distinct mask.
# The references below are slow and dense: they multiply every mask by the whole pool and reduce with NumPy.

def _dense_reference(pool, y_index, n_classes, default_class, rule_mode, masks):
    """Macro F1 of each mask: masks x weighted firing, ``np.*.reduceat`` over the class runs, counted by loops."""
    association = (pool['firing'] * pool['weight'][:, None]).T                       # (n, N)
    consequents = pool['consequent']
    starts = np.flatnonzero(np.r_[True, np.diff(consequents) != 0])
    selected = masks.astype(float)[:, None, :] * association[None, :, :]
    reduce = np.maximum.reduceat if rule_mode == 'sufficient' else np.add.reduceat
    scores = np.zeros(selected.shape[:2] + (n_classes,))
    scores[:, :, consequents[starts]] = reduce(selected, starts, axis=2)
    prediction = scores.argmax(2)
    prediction[scores.max(2) <= 0.0] = default_class
    result = []
    for row in prediction:
        total = 0.0
        for c in range(n_classes):
            predicted, actual = int((row == c).sum()), int((y_index == c).sum())
            true_positive = int(((row == c) & (y_index == c)).sum())
            if predicted + actual:
                total += 2 * true_positive / (predicted + actual)
        result.append(total / n_classes)
    return np.array(result)


def _synthetic_pool(runs, n=70, density=0.3, weights=(0.05, 1.0), prototypes=None, silent=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n_rules = sum(runs)
    if prototypes:                                           # samples copied from a few distinct ones
        base = rng.random((n_rules, prototypes)) * (rng.random((n_rules, prototypes)) < density)
        firing = base[:, rng.integers(0, prototypes, n)]
    else:
        firing = rng.random((n_rules, n)) * (rng.random((n_rules, n)) < density)
    firing[:, rng.random(n) < silent] = 0.0                  # samples no rule fires on
    pool = dict(features=[(0,)] * n_rules, terms=[(0,)] * n_rules, consequent=np.repeat(np.arange(len(runs)), runs),
                weight=rng.uniform(*weights, n_rules), confidence=np.zeros(n_rules), support=np.zeros(n_rules),
                quality=rng.random(n_rules), firing=np.ascontiguousarray(firing))
    y_index = np.r_[np.arange(len(runs)), rng.integers(0, len(runs), n - len(runs))]
    return pool, y_index


@contextlib.contextmanager
def _forced_route(route):
    """Make ``_mask_scorer`` take one route whatever the problem's size (None: the natural rule)."""
    saved = association.DENSE_SCORING_SAMPLES
    if route is not None:
        limit = 10 ** 9 if route == 'dense' else 0
        association.DENSE_SCORING_SAMPLES = {'additive': limit, 'sufficient': limit}
    try:
        yield
    finally:
        association.DENSE_SCORING_SAMPLES = saved


def _scorer_for(pool, y_index, n_classes, default_class, rule_mode, budget=association.MEMORY_BUDGET, route=None):
    consequents = pool['consequent']
    starts = np.flatnonzero(np.r_[True, np.diff(consequents) != 0])
    weighted = np.ascontiguousarray(pool['firing'] * pool['weight'][:, None])
    with _forced_route(route):
        return association._mask_scorer(weighted, starts, consequents[starts], y_index, n_classes, default_class,
                                        rule_mode, budget)


def _random_masks(n_rules, seed=0):
    rng = np.random.default_rng(seed)
    masks = [np.zeros(n_rules, bool), np.ones(n_rules, bool)]
    masks += [rng.random(n_rules) < density for density in (0.03, 0.1, 0.3, 0.5, 0.9) for _ in range(3)]
    return np.array(masks + [masks[4].copy()])


RUN_LENGTHS = [1, 2, 7, 8, 9, 16, 130, 137]
SCORING_CASES = {
    'distinct samples': dict(),
    'repeated samples': dict(prototypes=12, silent=0.2),
    'sparse, silent samples': dict(density=0.03, silent=0.3),
    'negative weights': dict(weights=(-0.6, 1.0)),
    'negative weights, repeated samples': dict(weights=(-1.0, 0.4), prototypes=10),
    'only negative weights': dict(weights=(-1.0, -0.1)),
}


@pytest.mark.parametrize('route', ['per-mask', 'dense'])
@pytest.mark.parametrize('rule_mode', ['additive', 'sufficient'])
@pytest.mark.parametrize('case', list(SCORING_CASES))
def test_scoring_matches_the_dense_reference(case, rule_mode, route):
    pool, y_index = _synthetic_pool(RUN_LENGTHS, seed=len(case), **SCORING_CASES[case])
    masks = _random_masks(len(pool['consequent']), seed=3)
    expected = _dense_reference(pool, y_index, len(RUN_LENGTHS), 1, rule_mode, masks)
    for budget in (association.MEMORY_BUDGET, 300):
        scorer = _scorer_for(pool, y_index, len(RUN_LENGTHS), 1, rule_mode, budget=budget, route=route)
        assert scorer.route == route
        np.testing.assert_array_equal(scorer(masks), expected)


@pytest.mark.parametrize('rule_mode', ['additive', 'sufficient'])
def test_problems_under_the_sample_limit_take_the_dense_route_and_the_others_do_not(rule_mode):
    limit = association.DENSE_SCORING_SAMPLES[rule_mode]
    for n, route in ((limit - 1, 'dense'), (limit, 'per-mask'), (4, 'dense'), (2 * limit, 'per-mask')):
        pool, y_index = _synthetic_pool([3, 9, 20], n=n, prototypes=max(3, n // 3), silent=0.1, seed=n)
        masks = _random_masks(len(pool['consequent']), seed=n)
        natural = _scorer_for(pool, y_index, 3, 1, rule_mode)
        other = _scorer_for(pool, y_index, 3, 1, rule_mode, route='per-mask' if route == 'dense' else 'dense')
        assert natural.route == route and other.route != route
        np.testing.assert_array_equal(natural(masks), other(masks))      # same bits on both routes
        np.testing.assert_array_equal(natural(masks), _dense_reference(pool, y_index, 3, 1, rule_mode, masks))


@pytest.mark.filterwarnings('ignore:invalid value encountered')
def test_a_non_finite_value_takes_the_dense_path():
    pool, y_index = _synthetic_pool([3, 9], n=40, seed=5)
    pool['weight'][4] = np.inf                                # 0 * inf is nan: an unselected rule still counts
    masks = _random_masks(12, seed=1)
    for rule_mode in ('additive', 'sufficient'):
        scorer = _scorer_for(pool, y_index, 2, 0, rule_mode, route='per-mask')
        assert scorer.route == 'dense'
        np.testing.assert_array_equal(scorer(masks), _dense_reference(pool, y_index, 2, 0, rule_mode, masks))


def test_additive_sums_follow_numpys_reduceat_order_for_every_run_length():
    rng = np.random.default_rng(0)
    for length in range(1, 301):
        # Values of very different sizes, so that any other order of the additions changes the last bits.
        rows = rng.random((length, 4)) * 10.0 ** rng.integers(-6, 7, (length, 4))
        plan = association._additive_run_plan(0, length)
        masks = np.vstack([np.zeros(length, bool), np.ones(length, bool), rng.random((6, length)) < 0.5,
                           rng.random((3, length)) < 0.1, rng.random((3, length)) < 0.9])
        expected = np.add.reduceat(masks.astype(float)[:, None, :] * rows.T[None, :, :], [0], axis=2)[:, :, 0]
        for mask, want in zip(masks, expected):
            total = association._additive_run_sum(rows, mask.tolist(), 0, plan)
            np.testing.assert_array_equal(np.zeros(4) if total is None else total, want)


def test_additive_sums_in_a_run_that_does_not_start_at_zero():
    rng = np.random.default_rng(1)
    runs = [5, 9, 140, 1, 33]
    starts = np.cumsum([0] + runs[:-1])
    rows = rng.random((sum(runs), 6)) * 10.0 ** rng.integers(-4, 5, (sum(runs), 6))
    masks = rng.random((10, sum(runs))) < 0.4
    expected = np.add.reduceat(masks.astype(float)[:, None, :] * rows.T[None, :, :], starts, axis=2)
    for i, mask in enumerate(masks):
        for j, (start, length) in enumerate(zip(starts, runs)):
            plan = association._additive_run_plan(int(start), int(start + length))
            total = association._additive_run_sum(rows, mask.tolist(), int(start), plan)
            np.testing.assert_array_equal(np.zeros(6) if total is None else total, expected[i, :, j])


def test_grouping_finds_the_identical_samples_and_declines_when_few_repeat():
    pool, _ = _synthetic_pool([4, 6], n=200, prototypes=12, seed=2)
    rows = np.ascontiguousarray(pool['firing'] * pool['weight'][:, None])
    first, inverse = association._group_identical_rows(rows, association.MEMORY_BUDGET)
    np.testing.assert_array_equal(rows[:, first][:, inverse], rows)
    assert len(first) == len(np.unique(rows, axis=1).T)
    # A small budget works through the rules in blocks and finds the same groups.
    again = association._group_identical_rows(rows, 400)
    np.testing.assert_array_equal(again[0], first)
    np.testing.assert_array_equal(again[1], inverse)

    distinct, _ = _synthetic_pool([4, 6], n=200, seed=2)
    assert association._group_identical_rows(np.ascontiguousarray(distinct['firing']), 10 ** 6) is None
    # Samples differing only in the sign of a zero have different bytes and are not merged.
    signed = np.array([[0.0, -0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])
    first, inverse = association._group_identical_rows(signed, 10 ** 6)
    assert len(first) == 3 and inverse[0] != inverse[1] and len(set(inverse[2:])) == 1


def _reference_selection(pool, y_index, n_classes, default_class, rule_mode, max_rules, rule_penalty, n_gen,
                         pop_size, patience, rng):
    """The genetic algorithm of ``select_rules`` with every mask scored afresh by the dense reference."""
    n_rules = len(pool['consequent'])
    priority = np.argsort(-pool['quality'], kind='stable')

    def repair(masks):
        if max_rules is None:
            return masks
        for row in np.flatnonzero(masks.sum(1) > max_rules):
            keep = priority[masks[row, priority]][:max_rules]
            masks[row] = False
            masks[row, keep] = True
        return masks

    def evaluate(masks):
        score = _dense_reference(pool, y_index, n_classes, default_class, rule_mode, masks)
        return score - rule_penalty * masks.sum(1) / n_classes

    starts = np.flatnonzero(np.r_[True, np.diff(pool['consequent']) != 0])
    per_class_best = np.zeros(n_rules, dtype=bool)
    for start, end in zip(starts, np.r_[starts[1:], n_rules]):
        per_class_best[start + int(np.argmax(pool['quality'][start:end]))] = True
    population = [np.ones(n_rules, dtype=bool), per_class_best]
    target = n_rules if max_rules is None else min(n_rules, max_rules)
    densities = np.clip(np.array([0.5, 2.0 * target / n_rules, target / n_rules]), 1.0 / n_rules, 1.0)
    while len(population) < pop_size:
        population.append(rng.random(n_rules) < densities[len(population) % 3])
    population = repair(np.array(population[:pop_size]))
    fitness = evaluate(population)
    best, stale = fitness.max(), 0
    for _ in range(n_gen):
        first, second = rng.integers(pop_size, size=(pop_size, 2)), rng.integers(pop_size, size=(pop_size, 2))
        parents_a = population[np.where(fitness[first[:, 0]] >= fitness[first[:, 1]], first[:, 0], first[:, 1])]
        parents_b = population[np.where(fitness[second[:, 0]] >= fitness[second[:, 1]], second[:, 0], second[:, 1])]
        children = np.where(rng.random((pop_size, n_rules)) < 0.5, parents_a, parents_b)
        children ^= rng.random((pop_size, n_rules)) < 1.0 / n_rules
        children = repair(children)
        merged = np.vstack([population, children])
        merged_fitness = np.concatenate([fitness, evaluate(children)])
        order = np.argsort(-merged_fitness, kind='stable')[:pop_size]
        population, fitness = merged[order], merged_fitness[order]
        if fitness[0] > best + 1e-12:
            best, stale = fitness[0], 0
        else:
            stale += 1
            if stale >= patience:
                break
    return population[int(np.argmax(fitness))].copy()


@pytest.mark.parametrize('route', ['per-mask', 'dense'])
@pytest.mark.parametrize('rule_mode', ['additive', 'sufficient'])
@pytest.mark.parametrize('max_rules', [None, 5])
def test_selection_matches_a_search_that_scores_every_mask_densely(rule_mode, max_rules, route, monkeypatch):
    pool, y_index = _synthetic_pool([5, 9, 12], n=80, prototypes=25, silent=0.1, seed=4)
    seen = []
    original = association._mask_scorer

    def recording(*args, **kwargs):
        score = original(*args, **kwargs)

        def scored(masks):
            seen.extend(mask.tobytes() for mask in masks)
            return score(masks)
        return scored

    monkeypatch.setattr(association, '_mask_scorer', recording)
    generator = np.random.default_rng(3)
    with _forced_route(route):
        mask = association.select_rules(pool, y_index, 3, 1, rule_mode=rule_mode, max_rules=max_rules, n_gen=10,
                                        pop_size=20, patience=50, rng=generator)
    reference_generator = np.random.default_rng(3)
    expected = _reference_selection(pool, y_index, 3, 1, rule_mode, max_rules, 1e-3, 10, 20, 50,
                                    reference_generator)
    np.testing.assert_array_equal(mask, expected)
    assert generator.bit_generator.state == reference_generator.bit_generator.state
    assert len(seen) == len(set(seen)) < 20 * 11             # no mask is scored twice, and some repeat


def test_prescreen_picks_what_a_plain_covering_loop_picks(iris_memberships):
    memberships, y = iris_memberships
    mined = association.mine_candidates(memberships, y, 3, max_conditions=2, min_support=0.0, min_confidence=0.0)
    screened = association.prescreen(mined, y, 3, per_class=6)

    n, expected = len(y), []
    for c in range(3):
        rows = np.flatnonzero(mined['consequent'] == c)
        rows = rows[np.argsort(-mined['quality'][rows], kind='stable')[:500]]
        positives, prior = y == c, max((y == c).mean(), 1e-12)
        weights, coverage, picked = np.ones(n), np.zeros(n), []
        for _ in range(min(6, len(rows))):
            best, best_wracc = None, 0.0
            for r, row in enumerate(rows):
                cover = mined['firing'][row] @ weights
                if r in picked or cover <= 0:
                    continue
                wracc = cover / weights.sum() * (mined['firing'][row][positives] @ weights[positives] / cover - prior)
                if wracc > best_wracc:
                    best, best_wracc = r, wracc
            if best is None:
                break
            picked.append(best)
            coverage[positives] += mined['firing'][rows[best]][positives]
            weights[positives] = 1.0 / (1.0 + coverage[positives])
            if np.all(coverage[positives] >= 2.0):
                break
        expected += rows[picked or [0]].tolist()
    reference = association._take(mined, sorted(expected, key=lambda r: (mined['consequent'][r], r)))
    assert screened['terms'] == reference['terms'] and screened['features'] == reference['features']
    np.testing.assert_array_equal(screened['firing'], reference['firing'])
    np.testing.assert_array_equal(screened['weight'], reference['weight'])


def _rows_of_class(pool, c):
    rows = np.flatnonzero(pool['consequent'] == c)
    return association._take(pool, rows) if rows.size else association._empty_pool()


def _assert_same_pool(got, expected):
    assert got['features'] == expected['features'] and got['terms'] == expected['terms']
    for key in ('consequent', 'weight', 'confidence', 'support', 'quality'):
        np.testing.assert_array_equal(got[key], expected[key])
        assert got[key].dtype == expected[key].dtype
    if expected['firing'] is None:
        assert got['firing'] is None
    else:
        np.testing.assert_array_equal(got['firing'], expected['firing'])


@pytest.mark.parametrize('prune, depth', [(False, 1), (False, 2), (False, 3), (True, 3), (True, 4)])
@pytest.mark.parametrize('min_support, min_confidence, cap', [(0.0, 0.0, None), (0.0, 0.0, 2), (0.05, 0.5, 5),
                                                              (0.0, 0.8, 3), (0.0, 1.01, None)])
def test_only_class_returns_that_classs_rows_of_the_full_pool(iris_memberships, prune, depth, min_support,
                                                              min_confidence, cap):
    """Every class, including ones that store nothing (fallback rules) and ones with several trims."""
    memberships, y = iris_memberships
    kwargs = dict(max_conditions=depth, min_support=min_support, min_confidence=min_confidence,
                  per_class_cap=cap, prune=prune)
    full = association.mine_candidates(memberships, y, 3, **kwargs)

    for c in range(3):
        only = association.mine_candidates(memberships, y, 3, only_class=c, **kwargs)
        _assert_same_pool(only, _rows_of_class(full, c))


def test_only_class_when_no_rule_covers_anything_is_the_empty_pool():
    y = np.arange(60) % 3
    memberships = [np.zeros((3, 60)), np.zeros((2, 60))]    # not even the fallback finds a rule
    kwargs = dict(max_conditions=2, min_support=0.0, min_confidence=0.0)

    _assert_same_pool(association.mine_candidates(memberships, y, 3, **kwargs), association._empty_pool())
    for c in range(3):
        only = association.mine_candidates(memberships, y, 3, only_class=c, **kwargs)
        _assert_same_pool(only, association._empty_pool())
