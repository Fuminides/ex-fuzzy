"""Time-limited genetic searches and their incumbents: one search gives the model of every shorter budget."""
import time

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris

from ex_fuzzy import evolutionary_backends as backends
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy.classifiers import FuzzyRulesClassifier


@pytest.fixture(scope='module')
def iris():
    return load_iris(return_X_y=True)


def _classifier(**settings):
    return evf.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, verbose=False, **settings)


def _same_model(a, b, X) -> bool:
    return (a.rule_base.print_rules(return_rules=True) == b.rule_base.print_rules(return_rules=True)
            and np.array_equal(a.predict_proba(X), b.predict_proba(X)))


def test_a_time_limit_stops_the_search_after_the_generation_that_crosses_it(iris):
    X, y = iris
    start = time.perf_counter()
    model = _classifier().fit(X, y, n_gen=100_000, pop_size=10, patience=None, random_state=0, time_limit=0.4)
    assert time.perf_counter() - start < 5.0
    assert model.stopped_by_time_ and model.stopped_early_ and model.n_generations_run_ < 100_000
    log = model.search_log_
    assert len(log['generation']) == model.n_generations_run_
    assert np.array_equal(log['generation'], np.arange(model.n_generations_run_))
    assert np.all(np.diff(log['seconds']) >= 0) and log['seconds'][-2] < 0.4
    assert np.all(np.diff(log['performance']) >= 0)
    assert model.incumbents_ is None


def test_the_constructor_time_limit_is_the_default_and_is_checked(iris):
    X, y = iris
    model = _classifier(time_limit=0.2, n_gen=100_000, pop_size=10, patience=None).fit(X, y)
    assert model.stopped_by_time_
    for wrong in (0, -1.0, 'soon'):
        with pytest.raises(ValueError, match='time_limit'):
            _classifier().fit(X, y, n_gen=2, pop_size=6, time_limit=wrong)


def test_the_record_does_not_change_the_search(iris):
    X, y = iris
    plain = _classifier().fit(X, y, n_gen=15, pop_size=10, patience=None, random_state=3)
    assert plain.search_log_ is None and plain.incumbents_ is None and not plain.stopped_by_time_
    recorded = _classifier().fit(X, y, n_gen=15, pop_size=10, patience=None, random_state=3, time_limit=1e6,
                                 record_incumbents=True)
    assert _same_model(plain, recorded, X) and not recorded.stopped_by_time_
    assert recorded.incumbents_[-1]['model'] is None


@pytest.mark.parametrize('algorithm', ['ga', 'nsga2'])
def test_every_incumbent_is_the_model_of_a_shorter_search(iris, algorithm):
    X, y = iris
    settings = dict(pop_size=10, patience=None, random_state=1)
    model = _classifier(algorithm=algorithm).fit(X, y, n_gen=30, record_incumbents=True, **settings)
    incumbents = model.incumbents_
    assert len(incumbents) >= 3
    assert all(a['generation'] < b['generation'] and a['seconds'] <= b['seconds']
               for a, b in zip(incumbents, incumbents[1:]))
    assert all(entry['finalize_seconds'] > 0 for entry in incumbents)
    for position in (0, len(incumbents) // 2, len(incumbents) - 2):
        entry, following = incumbents[position], incumbents[position + 1]
        assert entry['model'] is not None and entry['model'].incumbents_ is None
        # Any number of generations from this incumbent's up to the next one's returns it.
        for n_gen in sorted({entry['generation'] + 1, following['generation']}):
            shorter = _classifier(algorithm=algorithm).fit(X, y, n_gen=n_gen, **settings)
            assert _same_model(shorter, entry['model'], X), (position, n_gen)


def test_incumbents_of_mixture_inference_have_their_own_weights(iris):
    X, y = iris
    model = _classifier(inference='mixture').fit(X, y, n_gen=12, pop_size=10, patience=None, random_state=2,
                                                 record_incumbents=True)
    first = model.incumbents_[0]['model']
    assert first.mixture_ is not None and first.mixture_ is not model.mixture_
    shorter = _classifier(inference='mixture').fit(X, y, n_gen=model.incumbents_[0]['generation'] + 1,
                                                   pop_size=10, patience=None, random_state=2)
    assert np.array_equal(shorter.predict_proba(X), first.predict_proba(X))


def test_the_evox_backend_stops_on_time_and_records_its_best(iris):
    if not backends.EvoXBackend().is_available():
        pytest.skip('EvoX is not installed.')
    X, y = iris
    model = _classifier(backend='evox').fit(X, y, n_gen=100_000, pop_size=10, patience=None, random_state=0,
                                            time_limit=0.5, record_incumbents=True)
    assert model.stopped_by_time_ and model.n_generations_run_ < 100_000
    assert np.all(np.diff(model.search_log_['performance']) >= 0)
    assert model.incumbents_[-1]['model'] is None and len(model.incumbents_) >= 1


def test_mine_and_search_stops_its_selection_on_time():
    X, y = load_breast_cancer(return_X_y=True)
    start = time.perf_counter()
    model = FuzzyRulesClassifier(random_state=0, n_gen=10_000_000, patience=10_000_000, time_limit=0.3).fit(X, y)
    assert time.perf_counter() - start < 5.0 and model.n_rules_ >= 1
    assert FuzzyRulesClassifier(random_state=0, n_gen=10_000_000, patience=10_000_000).fit(
        X, y, time_limit=0.3).n_rules_ >= 1
    with pytest.raises(ValueError, match='time_limit'):
        FuzzyRulesClassifier().fit(X, y, time_limit=0)
