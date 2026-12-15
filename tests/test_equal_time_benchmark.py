"""Tests for the equal-time protocol of the TabArena harness: ``benchmarks/equal_time.py`` and ``--equal-time``.

Nothing here touches the network. The protocol module is checked on fake learners whose validation scores and
fit times are known; the harness on small synthetic tables.
"""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / 'benchmarks'
sys.path.insert(0, str(BENCHMARKS))

import equal_time as et  # noqa: E402
import benchmark_tabarena as bench  # noqa: E402
import aggregate_tabarena  # noqa: E402


# --------------------------------------------------------------------------- configurations

SPACE = dict(a=et.Int(1, 10), b=et.Real(0.1, 10.0, log=True), c=et.Choice((None, 'x', 3)))
DEFAULT = dict(a=5, b=1.0, c='x', fixed=7)


def test_configuration_zero_is_the_default_and_the_others_depend_on_the_name_and_index_only():
    assert et.configuration('learner', 0, DEFAULT, SPACE) == DEFAULT
    draws = [et.configuration('learner', index, DEFAULT, SPACE) for index in range(1, 300)]
    # The same index gives the same configuration, whatever order the space was written in.
    reordered = dict(reversed(list(SPACE.items())))
    assert draws[:20] == [et.configuration('learner', index, DEFAULT, reordered) for index in range(1, 21)]
    assert all(draw['fixed'] == 7 for draw in draws)
    assert all(1 <= draw['a'] <= 10 and 0.1 <= draw['b'] <= 10 and draw['c'] in (None, 'x', 3) for draw in draws)
    assert {draw['a'] for draw in draws} == set(range(1, 11))
    assert all(type(draw['a']) is int and type(draw['b']) is float for draw in draws)
    assert draws[:20] != [et.configuration('other', index, DEFAULT, SPACE) for index in range(1, 21)]
    json.dumps(draws)
    with pytest.raises(ValueError):
        et.configuration('learner', -1, DEFAULT, SPACE)


def test_log_scaled_settings_reach_both_ends_and_favour_small_values():
    rng = np.random.default_rng(0)
    integers = np.array([et.Int(2, 128, log=True).sample(rng) for _ in range(5000)])
    assert integers.min() == 2 and integers.max() == 128
    assert 0.4 < np.mean(integers <= 16) < 0.6  # log-uniform: half the draws below the geometric middle
    reals = np.array([et.Real(0.01, 100.0, log=True).sample(rng) for _ in range(5000)])
    assert 0.45 < np.mean(reals <= 1.0) < 0.55


def test_the_space_is_described_as_plain_data():
    described = et.describe_space(SPACE)
    assert described['a'] == dict(kind='int', low=1, high=10, log=False)
    assert described['c'] == dict(choice=[None, 'x', 3])
    json.dumps(described)


# ----------------------------------------------------------------------------- inner split

def test_the_inner_split_is_stratified_seeded_and_fits_on_a_class_of_one():
    y = np.array([0] * 50 + [1] * 30 + [2])
    fit, validation, info = et.inner_split(y, seed=4)
    assert np.array_equal(np.sort(np.r_[fit, validation]), np.arange(len(y)))
    assert np.bincount(y[validation], minlength=3).tolist() == [10, 6, 0]
    assert 80 in fit  # the only member of class 2
    assert info == dict(kind='iid', stratified=True, n_fit=65, n_validation=16, classes_missing_from_fit=[],
                        classes_missing_from_validation=[2])
    again = et.inner_split(y, seed=4)
    assert np.array_equal(again[0], fit) and np.array_equal(again[1], validation)
    assert not np.array_equal(et.inner_split(y, seed=5)[1], validation)
    with pytest.raises(ValueError, match='0 to validate'):
        et.inner_split(np.array([0, 1]), seed=0)


def test_time_intervals_keep_equal_times_together_and_follow_the_clock():
    time = np.array([5, 1, 1, 2, 3, 3, 3, 4, 9, 7], dtype=float)
    labels, n = et.time_intervals(time, 3)
    assert n == 3 and labels.tolist() == [2, 0, 0, 0, 1, 1, 1, 1, 2, 2]  # cuts after 3 and 7 rows of 10
    order = np.argsort(time, kind='stable')
    assert np.all(np.diff(labels[order]) >= 0)  # later never in an earlier interval
    assert et.time_intervals(np.array([1.0, 1.0, 2.0]), 5) == (pytest.approx([0, 0, 1]), 2)
    with pytest.raises(ValueError, match='2 distinct'):
        et.time_intervals(np.ones(4), 3)
    with pytest.raises(ValueError, match='missing'):
        et.time_intervals(np.array([1.0, np.nan]), 2)


def test_a_temporal_task_validates_on_its_latest_fifth():
    rng = np.random.default_rng(0)
    time = np.repeat(np.arange(100.0), rng.integers(1, 4, 100))[rng.permutation(np.arange(100).repeat(2))[:200]]
    y = rng.integers(0, 2, len(time))
    fit, validation, info = et.inner_split(y, seed=3, time=time)
    assert time[validation].min() > time[fit].max()  # forward: nothing validated is older than what is fitted
    assert info['kind'] == 'temporal' and info['intervals'] == 5 and not info['stratified']
    assert 0.12 < len(validation) / len(y) < 0.28
    assert np.array_equal(et.inner_split(y, seed=9, time=time)[1], validation)  # time decides, not the seed
    y_late = np.where(time >= np.quantile(time, 0.9), 2, y)  # a class seen only lately
    assert et.inner_split(y_late, seed=3, time=time)[2]['classes_missing_from_fit'] == [2]


def _grouped(per_group, n_groups=40, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 9, n_groups)
    groups = np.repeat([f'p{i}' for i in range(n_groups)], sizes)
    if per_group:
        y = np.repeat(rng.integers(0, 3, n_groups), sizes)
    else:
        y = rng.integers(0, 3, len(groups))
    order = rng.permutation(len(groups))
    return y[order], groups[order]


@pytest.mark.parametrize('group_labels', ['per_group', 'per_sample'])
def test_a_grouped_task_never_puts_a_group_on_both_sides(group_labels):
    y, groups = _grouped(group_labels == 'per_group')
    fit, validation, info = et.inner_split(y, seed=1, groups=groups, group_labels=group_labels)
    assert not set(groups[fit]) & set(groups[validation])
    assert np.array_equal(np.sort(np.r_[fit, validation]), np.arange(len(y)))
    assert 0.08 < len(validation) / len(y) < 0.35
    assert info['kind'] == 'grouped' and info['stratified'] and info['group_labels'] == group_labels
    assert info['n_groups_fit'] + info['n_groups_validation'] == 40
    assert set(y[validation]) == {0, 1, 2}
    again = et.inner_split(y, seed=1, groups=groups, group_labels=group_labels)
    assert np.array_equal(again[1], validation)


def test_a_grouped_split_drops_stratification_only_when_it_must_and_refuses_bad_labels():
    y, groups = _grouped(True, n_groups=12, seed=4)
    y = np.where(groups == groups[0], 3, y)  # a class with a single group cannot be stratified on
    fit, validation, info = et.inner_split(y, seed=0, groups=groups, group_labels='per_group')
    assert not info['stratified'] and not set(groups[fit]) & set(groups[validation])
    mixed_y, mixed_groups = _grouped(False)
    with pytest.raises(ValueError, match='more than one class'):
        et.inner_split(mixed_y, seed=0, groups=mixed_groups, group_labels='per_group')
    with pytest.raises(ValueError, match="'per_group' or 'per_sample'"):
        et.inner_split(mixed_y, seed=0, groups=mixed_groups, group_labels='')
    with pytest.raises(ValueError, match='not both'):
        et.inner_split(mixed_y, seed=0, groups=mixed_groups, group_labels='per_sample', time=np.arange(len(mixed_y)))


# -------------------------------------------------------------------------------- stop rule

def test_a_search_stops_once_past_the_budget_with_enough_configurations_or_at_a_cap():
    assert et.stop_reason(5, 10.0, 5.0, 26, 200, 20.0) is None  # past the budget, too few configurations
    assert et.stop_reason(26, 10.0, 5.0, 26, 200, 20.0) == 'budget'
    assert et.stop_reason(30, 4.0, 5.0, 26, 200, 20.0) is None  # enough configurations, budget not spent
    assert et.stop_reason(200, 1.0, 5.0, 26, 200, 20.0) == 'max_configs'
    assert et.stop_reason(5, 20.0, 5.0, 26, 200, 20.0) == 'hard_cap'


# --------------------------------------------------------------- random search on fake learners

def _fake_search(errors, sleeps=None, **settings):
    """A search whose configuration ``k`` sleeps ``sleeps[k]`` while fitting and validates at ``errors[k]``
    (None: the fit raises). Entries past the lists sleep nothing and validate at 1."""
    sleeps = sleeps or [0.0] * len(errors)
    seen = []

    def configurations(index):
        return dict(k=index, error=errors[index] if index < len(errors) else 1.0,
                    sleep=sleeps[index] if index < len(sleeps) else 0.0)

    def fit(config):
        time.sleep(config['sleep'])
        if config['error'] is None:
            raise ValueError('this configuration cannot be fitted')
        return config

    def validate(model):
        return dict(selection_error=model['error'])

    def measure(model):
        return dict(test=dict(metric_value=1 - model['error']), size=dict(n_rules=model['k'] + 1))

    settings = dict(dict(budget=0.0, cut=None, min_configs=len(errors), max_configs=len(errors)), **settings)
    search = et.random_search('search', configurations, fit, validate, measure, on_entry=seen.append, **settings)
    return search, seen


def test_a_search_keeps_only_the_models_that_can_still_be_chosen():
    search, seen = _fake_search([0.5, 0.4, 0.45, 0.3, 0.3])
    assert seen == search.entries and [entry['index'] for entry in search.entries] == [0, 1, 2, 3, 4]
    assert search.stopped == 'max_configs'
    assert sorted(search.models) == [0, 1, 3]  # the best on validation when they finished
    assert et.best_within(search.entries, math.inf) == 3  # tied with 4, which finished later
    finished = [entry['finished'] for entry in search.entries]
    assert np.all(np.diff(finished) > 0)
    assert np.allclose(finished, np.cumsum([entry['fit_seconds'] + entry['validation_seconds']
                                            for entry in search.entries]))
    assert search.charged == finished[-1]


def test_a_search_runs_past_its_budget_until_the_minimum_then_stops():
    search, _ = _fake_search([0.5] * 4, sleeps=[0.05] * 4, budget=0.01, min_configs=3, max_configs=100)
    assert search.stopped == 'budget' and len(search.entries) == 3
    search, _ = _fake_search([0.5] * 50, sleeps=[0.02] * 50, budget=0.1, min_configs=2, max_configs=100)
    assert search.stopped == 'budget' and 2 <= len(search.entries) < 50
    assert search.entries[-2]['finished'] < 0.1 <= search.entries[-1]['finished']


def test_a_fit_past_the_cutoff_is_cut_and_one_that_fails_is_recorded_and_the_search_goes_on():
    start = time.perf_counter()
    search, _ = _fake_search([0.5, 0.2, None, 0.4], sleeps=[0.0, 3.0, 0.0, 0.0], cut=0.2)
    assert time.perf_counter() - start < 2.0
    statuses = [entry['status'] for entry in search.entries]
    assert statuses == ['ok', 'cut', 'failed', 'ok']
    cut, failed = search.entries[1], search.entries[2]
    assert 0.15 < cut['fit_seconds'] < 1.5 and cut['finished'] > search.entries[0]['finished']
    assert 'selection_error' not in cut and 'cannot be fitted' in failed['error']
    assert et.best_within(search.entries, math.inf) == 3  # a cut or failed configuration is never chosen
    assert sorted(search.models) == [0, 3]


def test_cutoffs_do_not_nest():
    with et.Cutoff(5.0):
        with pytest.raises(RuntimeError, match='cannot nest'):
            with et.Cutoff(1.0):
                pass


def test_a_learner_that_stops_itself_gets_a_grace_period():
    assert et.cut_seconds(10.0, False) == 10.0
    assert et.cut_seconds(10.0, True) == 10.0 * et.GRACE_FACTOR + et.GRACE_SECONDS


def test_a_learner_that_stops_itself_is_told_the_time_left_less_the_reserve():
    reserve = 600.0 * et.RESERVE_SHARE
    assert et.time_limit(600.0, 0.0) == (600.0 - reserve, False)  # its own limit: returns within T
    assert et.time_limit(600.0, 100.0) == (500.0 - reserve, True)
    assert et.time_limit(600.0, 600.0 - reserve - et.MIN_TIME_LEFT / 2) == (600.0 - reserve, False)
    assert et.time_limit(600.0, 900.0) == (600.0 - reserve, False)  # past T: for the TabArena column only
    assert et.time_limit(600.0, math.inf) == (600.0 - reserve, False)


def _limited_search(errors, sleeps, short, min_configs):
    """A search of a learner that stops itself: configuration ``k`` sleeps ``sleeps[k]`` or its time limit if
    shorter, then validates at ``errors[k]`` (None: the fit raises), or at ``short[k]`` if the limit stopped it.
    A 0.3 s budget; the default and every fit with under 0.02 s left get their own limit of 1 s."""
    calls = []

    def time_limits(start):
        left = 0.3 - start
        return (left, True) if start > 0 and left >= 0.02 else (1.0, False)

    def fit(config, limit):
        calls.append((config['k'], limit))
        time.sleep(min(config['sleep'], limit))
        if config['error'] is None:
            raise ValueError('this configuration cannot be fitted')
        return dict(config, error=config['short'] if limit < config['sleep'] else config['error'])

    search = et.random_search(
        'search', lambda k: dict(k=k, error=errors[k], sleep=sleeps[k], short=short.get(k)), fit,
        lambda model: dict(selection_error=model['error']),
        lambda model: dict(test=dict(metric_value=1 - model['error'])), budget=0.0, cut=None,
        min_configs=min_configs, max_configs=len(errors), time_limits=time_limits)
    return search, calls


def test_the_fit_the_time_left_shortened_is_fitted_again_under_its_own_limit_for_the_tabarena_column():
    # Configuration 1 is shortened, and its shortened model is the best one: it is what the run within the
    # budget returns. The TabArena column reads it fitted under its own limit (0.3) and so chooses 2.
    search, calls = _limited_search([0.5, 0.3, 0.2, 0.4], [0.05, 0.6, 0.0, 0.0], {1: 0.1}, min_configs=4)
    entries = search.entries
    assert [entry['time_left'] for entry in entries] == [False, True, False, False, False]
    assert [entry['shortened'] for entry in entries] == [False, True, False, False, False]
    assert [k for k, _ in calls] == [0, 1, 2, 3, 1] and calls[-1][1] == 1.0 and 0.2 < calls[1][1] < 0.26
    assert entries[1]['time_limit'] == calls[1][1] and entries[1]['fit_seconds'] >= calls[1][1]
    again = entries[4]
    assert again['phase'] == et.OWN_LIMIT and again['index'] == 1 and again['own_limit_of'] == 1
    assert entries[1]['own_limit_at'] == 4 and again['selection_error'] == 0.3 and again['test']
    assert search.charged == entries[3]['finished'] < again['finished']
    assert 0.55 < search.own_limit_seconds < 1.5
    assert et.best_within(entries, math.inf) == 1
    assert et.best_of_first(entries, 4, 'search') == 2
    # 2 was never the best overall (the shortened 1 was), but it is the best of the TabArena column's.
    assert sorted(search.models) == [0, 1, 2, 4]

    # A shortened fit that failed would have under its own limit too: it is not fitted again.
    search, calls = _limited_search([0.5, None], [0.05, 0.6], {}, min_configs=2)
    assert len(search.entries) == 2 and search.entries[1]['shortened'] and search.own_limit_seconds == 0.0
    assert 'own_limit_at' not in search.entries[1] and len(calls) == 2


# ---------------------------------------------------------------------------- reading back

def _entries():
    rows = [('search', 0, 1.0, 0.5, 10), ('search', 1, 2.0, 0.3, 40), ('search', 2, 3.0, 0.3, 5),
            ('search', 3, 4.0, 0.2, 80)]
    entries = [dict(phase=phase, index=index, status='ok', finished=finished, selection_error=error,
                    size=dict(n_rules=rules)) for phase, index, finished, error, rules in rows]
    entries.append(dict(phase='search', index=4, status='cut', finished=5.0))
    entries.append(dict(phase='tuning', index=0, status='ok', finished=0.1, selection_error=0.0,
                        size=dict(n_rules=1)))
    return entries


def test_the_model_within_a_budget_is_the_best_finished_by_then_with_ties_to_the_first():
    entries = _entries()
    assert et.best_within(entries, 0.5) is None  # nothing finished: the run falls back
    assert et.best_within(entries, 1.5) == 0  # only the default
    assert et.best_within(entries, 3.5) == 1  # 1 and 2 tie; 1 finished first
    assert et.best_within(entries, 100.0) == 3  # the overall best
    assert et.best_within(entries, 100.0, phases=('tuning',)) == 5


def test_the_tuned_column_and_matched_size_read_the_same_trajectory():
    entries = _entries()
    assert et.best_of_first(entries, 3, 'search') == 1
    assert et.best_of_first(entries, 1, 'tuning') == 5
    assert et.best_under_size(entries, 100.0, cap=20) == 2
    assert et.best_under_size(entries, 2.5, cap=20) == 0
    assert et.best_under_size(entries, 100.0, cap=0) is None
    assert et.budget_grid(16.0) == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_an_anytime_search_charges_every_finalization_and_validation_up_to_each_incumbent():
    class Model:
        stopped_by_time_ = True
        search_log_ = dict(seconds=np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    first = object()
    model = Model()
    model.incumbents_ = [dict(generation=0, seconds=0.1, performance=0.5, finalize_seconds=0.01, model=first),
                         dict(generation=3, seconds=0.4, performance=0.6, finalize_seconds=0.02, model=None)]

    def validate(candidate):
        time.sleep(0.01)
        return dict(selection_error=0.2 if candidate is first else 0.1)

    search = et.anytime_entries(model, dict(pop_size=30), validate, lambda candidate: dict(size=dict(n_rules=3)))
    a, b = search.entries
    assert a['phase'] == b['phase'] == 'anytime' and (a['generation'], b['generation']) == (0, 3)
    assert a['finished'] == pytest.approx(0.1 + 0.01 + a['validation_seconds'])
    assert b['finished'] == pytest.approx(0.4 + 0.01 + a['validation_seconds'] + 0.02 + b['validation_seconds'])
    assert search.models == {0: first, 1: model} and search.stopped == 'budget'
    assert search.charged == pytest.approx(0.5 + b['finished'] - 0.4)
    assert et.best_within(search.entries, a['finished']) == 0 and et.best_within(search.entries, 10.0) == 1


# ------------------------------------------------------------------------------------ harness

@pytest.fixture(scope='module')
def split():
    rng = np.random.default_rng(3)
    n = 240
    y = np.arange(n) % 3
    X = np.column_stack([y + rng.normal(scale=0.6, size=n), rng.normal(size=n), (y == 2) + rng.normal(size=n)])
    train, test = np.arange(n) % 4 != 0, np.arange(n) % 4 == 0
    return X[train], y[train], X[test], y[test]


def _unit(method, task='anneal'):
    return bench.Unit(task, method, 0, 0)


def test_every_learner_builds_its_first_configurations():
    y = np.array([0, 1, 2] * 10)
    for learner in bench.EQUAL_TIME_REGISTRY.values():
        if not learner.available():
            continue
        for index in range(4):
            config = et.configuration(learner.name, index, learner.default, learner.space)
            model, fit_kwargs = learner.build(config, 0, 3, y, 1.0 if learner.stops_itself else None,
                                              learner.anytime and index == 0)
            if isinstance(model, bench.OneVsRestRules):
                model.make_binary()  # the binary learner is made at fit time
            assert isinstance(fit_kwargs, dict), learner.name
            json.dumps(config)


def _built(learner, config):
    """What a learner builds from ``config``: its fit arguments and the settings of the estimator (of the binary
    estimator, for one-vs-rest wrappers), before fitting."""
    model, fit_kwargs = learner.build(config, 0, 3, np.array([0, 1, 2] * 10), None, False)
    if isinstance(model, bench.OneVsRestRules):
        model = model.make_binary()
    settings = model.get_params(deep=True) if hasattr(model, 'get_params') else {}
    return repr(sorted(fit_kwargs.items(), key=str)), repr(sorted(settings.items(), key=str)), \
        repr(sorted(vars(model).items(), key=str))


@pytest.mark.parametrize('name', list(bench.EQUAL_TIME_REGISTRY))
def test_every_searched_setting_reaches_the_estimator(name):
    learner = bench.EQUAL_TIME_REGISTRY[name]
    if not learner.available():
        pytest.skip(f'{name} is not installed')
    for key, dimension in learner.space.items():
        a, b = (dimension.options[:2] if isinstance(dimension, et.Choice) else (dimension.low, dimension.high))
        first = _built(learner, dict(learner.default, **{key: a}))
        assert first == _built(learner, dict(learner.default, **{key: a})), f'{name}: building is not repeatable'
        assert first != _built(learner, dict(learner.default, **{key: b})), f'{name}: {key} changes nothing'


def test_ebm_stops_its_boosting_at_the_limit_without_a_manager_process():
    pytest.importorskip('interpret')
    from interpret.glassbox._ebm import _ebm
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
    learner = bench.EQUAL_TIME_REGISTRY['interpret-ebm']
    assert learner.stops_itself
    config = dict(interactions=0, max_rounds=300)
    unlimited, _ = learner.build(config, 0, 2, y, None, False)
    unlimited.fit(X, y)
    limited, _ = learner.build(config, 0, 2, y, 1000.0, False)
    start = time.perf_counter()
    limited.fit(X, y)
    assert time.perf_counter() - start < 5.0  # a manager process would cost a second here
    assert _ebm.SharedMemoryManager is bench._LocalSharedMemory
    np.testing.assert_allclose(limited.predict_proba(X), unlimited.predict_proba(X))
    assert not limited.callback.stopped
    stopped, _ = learner.build({}, 0, 2, y, 0.05, False)
    start = time.perf_counter()
    stopped.fit(X, y)
    assert time.perf_counter() - start < 1.0 and stopped.predict_proba(X).shape == (300, 2)
    assert stopped.callback.stopped


def test_ebm_counts_its_limit_from_the_fit_not_from_its_first_boosting_step():
    callback = bench.EbmTimeLimit(0.05)
    time.sleep(0.1)  # binning, before the first boosting step
    assert callback() and callback.stopped


def test_a_learner_that_stops_itself_gets_the_time_left_and_its_shortened_configuration_again(
        split, tmp_path, monkeypatch):
    pytest.importorskip('interpret')
    monkeypatch.setattr(et, 'MIN_TIME_LEFT', 0.01)  # time left on a budget of a fraction of a second
    X_train, y_train, X_test, y_test = split
    record = bench.run_equal_time_unit(_unit('interpret-ebm'), X_train, y_train, X_test, y_test, 3, 'multiclass',
                                       ['a', 'b', 'c'], seed=1, budget=0.3, hard_cap=3.0, min_configs=4,
                                       max_configs=25, output_dir=tmp_path)
    assert record['protocol']['reserve_share'] == et.RESERVE_SHARE and 'time_limits' in record['protocol']
    trajectory = record['trajectory']
    search = [entry for entry in trajectory if entry['phase'] == 'search']
    assert search[0]['time_limit'] == 0.3 * (1 - et.RESERVE_SHARE) and not search[0]['time_left']
    for entry in search:
        assert entry['time_limit'] == et.time_limit(0.3, entry['start'])[0] > 0
    again = [entry for entry in trajectory if entry['phase'] == et.OWN_LIMIT]
    shortened = [entry for entry in search if entry['shortened'] and entry['status'] == 'ok' and entry['index'] < 4]
    assert len(again) == len(shortened) <= 1
    assert record['search']['own_limit_seconds'] == sum(entry['fit_seconds'] + entry['validation_seconds']
                                                        for entry in again)
    tuned = record['selections']['tuned']
    assert tuned == et.best_of_first(trajectory, 4, 'search') and str(tuned) in record['reports']
    json.dumps(record)


def test_the_tabarena_column_reports_a_configuration_fitted_again_under_its_own_limit(
        split, tmp_path, monkeypatch):
    import dataclasses
    from sklearn.tree import DecisionTreeClassifier

    class SlowTree(DecisionTreeClassifier):  # takes 0.3 s; stopped sooner by its time limit, it is worse
        def fit(self, X, y, time_limit=None):
            time.sleep(min(0.3, time_limit))
            if time_limit < 0.3:
                self.max_depth = 3  # the deeper, the worse on log-loss here (stump 0.83, depth 2 1.57, 3 1.65)
            return super().fit(X, y)

    builds = []

    def build(config, seed, n_classes, y_train, time_limit=None, anytime=False):
        builds.append(time_limit)
        return SlowTree(max_depth=config['depth'], random_state=seed), dict(time_limit=time_limit)

    # Configuration 0 has depth 2, the others are stumps. With a 0.5 s budget, 1 starts at 0.3 s and is told
    # 0.175 s: within the budget it is worse than 0, but fitted again under its own limit it is the best stump.
    fake = dataclasses.replace(bench.EQUAL_TIME_REGISTRY['sklearn-tree'], build=build, default=dict(depth=2),
                               space=dict(depth=et.Choice((1,))), stops_itself=True)
    monkeypatch.setitem(bench.EQUAL_TIME_REGISTRY, 'sklearn-tree', fake)
    monkeypatch.setattr(et, 'MIN_TIME_LEFT', 0.01)
    X_train, y_train, X_test, y_test = split
    record = bench.run_equal_time_unit(_unit('sklearn-tree'), X_train, y_train, X_test, y_test, 3, 'multiclass',
                                       ['a', 'b', 'c'], seed=1, budget=0.5, hard_cap=3.0, min_configs=2,
                                       max_configs=2, output_dir=tmp_path)
    trajectory = record['trajectory']
    assert [entry['phase'] for entry in trajectory] == ['search', 'search', et.OWN_LIMIT]
    assert [entry['shortened'] for entry in trajectory] == [False, True, False]
    assert len(builds) == len(trajectory) + 1  # the first, before the clock, only loads the libraries
    tuned = record['selections']['tuned']
    assert tuned == 2 and trajectory[2]['own_limit_of'] == 1 and trajectory[1]['own_limit_at'] == 2
    assert trajectory[2]['selection_error'] < trajectory[1]['selection_error']
    assert record['selections']['at_budget'] == 0  # the shortened 1 counts within the budget, but is worse
    assert str(tuned) in record['reports'] and record['reports'][str(tuned)]['report'] is not None
    assert (tmp_path / 'anneal' / 'rules' / 'sklearn-tree__r0f0__o1.json.gz').exists()
    assert record['search']['own_limit_seconds'] > 0.3
    json.dumps(record)


def test_a_one_shot_learner_searches_chooses_on_validation_and_reports_the_choice(split, tmp_path):
    X_train, y_train, X_test, y_test = split
    unit = _unit('sklearn-tree')
    record = bench.run_equal_time_unit(unit, X_train, y_train, X_test, y_test, 3, 'multiclass',
                                       ['a', 'b', 'c'], seed=1, budget=0.3, hard_cap=2.0, min_configs=4,
                                       max_configs=25, output_dir=tmp_path)
    trajectory = record['trajectory']
    assert record['n_fit'] + record['n_validation'] == len(y_train) and record['n_validation'] == 36
    assert 4 <= len(trajectory) <= 25 and record['search']['stopped'] in ('budget', 'max_configs')
    assert trajectory[0]['config'] == bench.EQUAL_TIME_REGISTRY['sklearn-tree'].default
    chosen = record['selections']['at_budget']
    assert chosen == et.best_within(trajectory, 0.3) and record['used_fallback'] is False
    assert record['metric_value'] == trajectory[chosen]['test']['metric_value']
    assert record['selections']['tuned'] == et.best_of_first(trajectory, 4, 'search')
    assert record['size'] == trajectory[chosen]['size'] and record['selected'] == trajectory[chosen]['config']
    assert str(chosen) in record['reports'] and record['interpretability']['report'] is not None
    assert record['interpretability']['rule_form']['reload_agreement'] == 1.0
    assert (tmp_path / 'anneal' / 'rules' / f'sklearn-tree__r0f0__s{trajectory[chosen]["index"]}.json.gz').exists()
    lines = unit.trajectory_path(tmp_path).read_text().splitlines()
    assert [json.loads(line)['index'] for line in lines] == [entry['index'] for entry in trajectory]
    json.dumps(record)


def test_the_genetic_learner_fills_the_budget_with_one_search_and_tunes_apart(split, tmp_path):
    X_train, y_train, X_test, y_test = split
    record = bench.run_equal_time_unit(_unit('exfuzzy-ga'), X_train, y_train, X_test, y_test, 3, 'multiclass',
                                       ['a', 'b', 'c'], seed=1, budget=0.6, hard_cap=3.0, min_configs=2,
                                       output_dir=tmp_path)
    phases = [entry['phase'] for entry in record['trajectory']]
    assert phases.count('tuning') == 2 and set(phases[:phases.index('tuning')]) == {'anytime'}
    assert record['anytime']['stopped_by_time'] and record['anytime']['generations'] > 1
    assert record['search']['charged_seconds'] >= 0.6
    anytime = [entry for entry in record['trajectory'] if entry['phase'] == 'anytime']
    assert np.all(np.diff([entry['generation'] for entry in anytime]) > 0)
    assert np.all(np.diff([entry['finished'] for entry in anytime]) > 0)
    chosen, tuned = record['selections']['at_budget'], record['selections']['tuned']
    assert record['trajectory'][chosen]['phase'] == 'anytime' and record['trajectory'][tuned]['phase'] == 'tuning'
    assert record['trajectory'][tuned]['config'] == bench.EQUAL_TIME_REGISTRY['exfuzzy-ga'].default
    assert record['learner']['anytime'] and record['tuning']['stopped'] == 'max_configs'
    json.dumps(record)


def test_a_budget_nothing_finishes_in_falls_back_to_the_class_frequencies(split):
    X_train, y_train, X_test, y_test = split
    record = bench.run_equal_time_unit(_unit('sklearn-tree'), X_train, y_train, X_test, y_test, 3, 'multiclass',
                                       ['a', 'b', 'c'], seed=1, budget=1e-9, hard_cap=1e-9, min_configs=1)
    assert record['used_fallback'] and record['selected'] is None and record['size']['n_rules'] is None
    assert record['log_loss'] == record['fallback']['log_loss']
    assert record['fallback']['accuracy'] == pytest.approx(np.mean(y_test == np.bincount(y_train).argmax()), abs=0.1)


def _synthetic(task, splits='openml', cache_dir=None):
    rng = np.random.default_rng(task.task_id)
    n = 120
    y = np.arange(n) % task.n_classes
    frame = pd.DataFrame({'signal': y + rng.normal(scale=0.3, size=n), 'noise': rng.normal(size=n)})
    return bench.TaskData(task, frame, y, [str(label) for label in range(task.n_classes)],
                          lambda repeat, fold: bench.local_split(y, repeat, fold), splits)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(bench, 'load_task', _synthetic)


def test_the_command_line_runs_equal_time_units_into_their_own_results(offline, tmp_path, capsys):
    assert bench.main(['--tasks', 'diabetes', '--methods', 'sklearn-tree', 'imodels-figs', '--equal-time', '0.2',
                       '--min-configs', '3', '--max-configs', '10', '--output-dir', str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ['[1/2]', '[2/2]'] and all('entries=' in line for line in lines)
    record = json.loads((tmp_path / 'diabetes' / 'sklearn-tree__r0f0.json').read_text())
    assert record['budget'] == 'equal-time' and record['status'] == 'ok' and record['threads'] == 1
    assert record['protocol']['budget_seconds'] == 0.2 and record['protocol']['hard_cap_seconds'] == 0.8
    assert record['configuration']['space']['max_leaf_nodes']['kind'] == 'int'
    assert not list(tmp_path.glob('*/.*.trajectory.jsonl'))
    with pytest.raises(ValueError, match='equal-time protocol'):
        aggregate_tabarena.read_results(tmp_path)


def test_equal_time_options_are_checked(offline, tmp_path, capsys):
    common = ['--tasks', 'diabetes', '--output-dir', str(tmp_path)]
    for wrong in (['--equal-time', '1', '--unit-timeout', '5'], ['--hard-cap', '5'],
                  ['--equal-time', '1', '--smoke'], ['--equal-time', '0'],
                  ['--equal-time', '1', '--hard-cap', '0.5'], ['--equal-time', '1', '--min-configs', '0'],
                  ['--equal-time', '1', '--methods', 'sklearn-tree-4']):  # a stated-protocol method
        with pytest.raises(SystemExit):
            bench.main(common + wrong)
    assert bench.main(['--list-methods', '--equal-time', '1']) == 0
    out = capsys.readouterr().out
    assert 'exfuzzy-ferl [exfuzzy] FERL' in out and 'sklearn-tree-4' not in out and 'searched:' in out
    assert bench.EQUAL_TIME_OUTPUTS['tabarena-v0.1'] != bench.DEFAULT_OUTPUTS['tabarena-v0.1']


def test_workers_claim_each_unit_once_and_take_over_the_claims_of_dead_ones(tmp_path):
    import os
    import platform
    import subprocess
    unit = bench.Unit('diabetes', 'sklearn-tree', 0, 0)
    assert bench.claim_unit(unit, tmp_path)
    assert not bench.claim_unit(unit, tmp_path)  # held by a live process (this one)
    path = unit.claim_path(tmp_path)
    assert json.loads(path.read_text())['pid'] == os.getpid() and path.name.startswith('.')
    dead = subprocess.Popen([sys.executable, '-c', 'pass'])
    dead.wait()
    path.write_text(json.dumps(dict(host=platform.node(), pid=dead.pid)))
    assert bench.claim_unit(unit, tmp_path) and json.loads(path.read_text())['pid'] == os.getpid()
    path.write_text(json.dumps(dict(host='another-machine', pid=dead.pid)))
    assert not bench.claim_unit(unit, tmp_path)  # a claim of another host is never touched
    path.write_text('')  # being written
    assert not bench.claim_unit(unit, tmp_path)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_claiming_workers_skip_what_another_holds_and_leave_no_claims(offline, tmp_path, capsys):
    import platform
    held = bench.Unit('diabetes', 'imodels-figs', 0, 0)
    held.claim_path(tmp_path).parent.mkdir(parents=True)
    held.claim_path(tmp_path).write_text(json.dumps(dict(host=platform.node(), pid=__import__('os').getppid())))
    assert bench.main(['--tasks', 'diabetes', '--methods', 'sklearn-tree', 'imodels-figs', '--equal-time', '0.1',
                       '--min-configs', '2', '--max-configs', '4', '--claim', '--output-dir', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert 'imodels-figs r0f0 skipped: claimed by another worker' in out
    assert (tmp_path / 'diabetes' / 'sklearn-tree__r0f0.json').exists()
    assert not (tmp_path / 'diabetes' / 'imodels-figs__r0f0.json').exists()
    assert [p.name for p in (tmp_path / 'diabetes').glob('.*.claim')] == ['.imodels-figs__r0f0.claim']
    record = json.loads((tmp_path / 'diabetes' / 'sklearn-tree__r0f0.json').read_text())
    assert len(record['load_average']['start']) == 3 and len(record['load_average']['end']) == 3


def test_a_process_runs_at_most_max_units_and_says_when_none_is_left(offline, tmp_path, capsys):
    grid = ['--tasks', 'diabetes', '--methods', 'sklearn-tree', 'imodels-figs', '--equal-time', '0.1',
            '--min-configs', '2', '--max-configs', '4', '--claim', '--output-dir', str(tmp_path)]
    assert bench.main(grid + ['--max-units', '1']) == 0
    assert [line.split()[:3] for line in capsys.readouterr().out.splitlines()] == [['[1/2]', 'diabetes',
                                                                                  'sklearn-tree']]
    assert bench.main(grid + ['--max-units', '1']) == 0
    assert [line.split()[2] for line in capsys.readouterr().out.splitlines()] == ['imodels-figs']  # no skipped lines
    assert bench.main(grid + ['--max-units', '1']) == bench.NOTHING_LEFT
    assert capsys.readouterr().out == ''
    for method in ('sklearn-tree', 'imodels-figs'):  # each was its process's first unit
        assert json.loads((tmp_path / 'diabetes' / f'{method}__r0f0.json').read_text())[
            'units_before_in_process'] == 0
    other = tmp_path / 'together'
    assert bench.main(grid[:-1] + [str(other)]) == 0  # one process for both: the second ran after one unit
    assert [json.loads((other / 'diabetes' / f'{method}__r0f0.json').read_text())['units_before_in_process']
            for method in ('sklearn-tree', 'imodels-figs')] == [0, 1]


def test_isolate_starts_one_process_per_unit_until_none_is_left():
    calls = []

    def fake(codes):
        codes = iter(codes)

        def call(command):
            calls.append(command)
            return next(codes)
        return call

    argv = ['--equal-time', '600', '--isolate', '--claim']
    assert bench.run_isolated(argv, fake([0, 0, bench.NOTHING_LEFT])) == 0
    assert len(calls) == 3 and calls[0][0] == sys.executable and calls[0][2].endswith('benchmark_tabarena.py')
    assert calls[0][3:8] == ['--equal-time', '600', '--claim', '--max-units', '1']
    assert calls[0][8] == '--unit-file'  # where the process says which unit it took
    calls.clear()
    assert bench.run_isolated(argv, fake([0, 1, 0, bench.NOTHING_LEFT])) == 1  # a failed unit: go on, report it
    assert len(calls) == 4
    calls.clear()
    assert bench.run_isolated(argv, fake([0, 2])) == 2 and len(calls) == 2  # no data: stop
    calls.clear()
    assert bench.run_isolated(argv, fake([-9, -9, -9])) == 1 and len(calls) == 3  # crashes in a row: stop


def test_isolate_and_max_units_are_checked(offline, tmp_path):
    common = ['--tasks', 'diabetes', '--methods', 'sklearn-tree', '--equal-time', '1', '--output-dir', str(tmp_path)]
    for wrong in (['--max-units', '0'], ['--isolate', '--max-units', '1']):
        with pytest.raises(SystemExit):
            bench.main(common + wrong)


def _beyondarena(task, splits=None, cache_dir=None):
    """A synthetic stand-in for a BeyondArena task, with the time column or the groups its regime needs."""
    rng = np.random.default_rng(7)
    n = 150
    y = np.arange(n) % task.n_classes
    frame = pd.DataFrame({'signal': y + rng.normal(scale=0.4, size=n), 'noise': rng.normal(size=n)})
    if task.time_on:
        frame[task.time_on] = pd.date_range('2021-01-01', periods=n, freq='h')
    groups = np.array([f'g{index // 3}' for index in range(n)]) if task.group_on else None
    if task.group_labels == 'per_group':
        y = np.array([int(group[1:]) % task.n_classes for group in groups])
    return bench.TaskData(task, frame, y, [str(label) for label in range(task.n_classes)],
                          lambda repeat, fold: (np.arange(100), np.arange(100, n)), 'beyondarena', groups=groups)


@pytest.mark.parametrize('regime', ['temporal', 'per_group', 'per_sample'])
def test_temporal_and_grouped_tasks_run_with_their_own_inner_split(monkeypatch, tmp_path, regime):
    import beyondarena_tasks as ba
    monkeypatch.setattr(bench, 'load_task', _beyondarena)
    task = next(task for task in ba.TASKS if (task.regime == 'temporal' if regime == 'temporal'
                                              else task.group_labels == regime))
    assert bench.main(['--benchmark', 'beyondarena', '--tasks', task.name, '--methods', 'sklearn-tree',
                       '--equal-time', '0.2', '--min-configs', '3', '--max-configs', '6',
                       '--output-dir', str(tmp_path)]) == 0
    record = json.loads((tmp_path / task.name / 'sklearn-tree__r0f0.json').read_text())
    assert record['status'] == 'ok' and record['split_regime'] == task.regime
    split = record['inner_split']
    assert split['kind'] == ('temporal' if regime == 'temporal' else 'grouped')
    assert split['n_fit'] + split['n_validation'] == 100 == record['n_fit'] + record['n_validation']
    if regime == 'temporal':
        assert record['n_validation'] == 20  # the latest fifth of 100 hourly rows
    else:
        assert split['group_labels'] == regime


def test_ferl_searches_its_gini_criterion_only_with_fixed_splits():
    learner = bench.EQUAL_TIME_REGISTRY['exfuzzy-ferl']
    built = set()
    for index in range(60):
        model, fit_kwargs = learner.build(et.configuration(learner.name, index, learner.default, learner.space),
                                          0, 2, None)
        built.add((model.split_mode, model.target_metric))
        assert set(fit_kwargs) == {'patience'}
    assert built == {('fixed', 'cci'), ('learned', 'cci'), ('fixed', 'purity')}
    default, _ = learner.build(learner.default, 0, 2, None)
    assert (default.split_mode, default.target_metric) == ('fixed', 'cci')
