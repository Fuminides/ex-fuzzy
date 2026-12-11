"""Tests for the TabArena benchmark harness in ``benchmarks/``.

Nothing here touches the network: the tasks are replaced by small synthetic
tables. The measurement itself is opt-in and is not run; what is checked is the
grid, the sharding and resuming, the shared preprocessing, the metrics, the size
counters and the aggregation that turn into published numbers.
"""
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / 'benchmarks'
sys.path.insert(0, str(BENCHMARKS))

import tabarena_tasks  # noqa: E402
import benchmark_tabarena as bench  # noqa: E402
import aggregate_tabarena  # noqa: E402


# ---------------------------------------------------------------------- task table

def test_task_table_matches_the_published_suite():
    tasks = tabarena_tasks.TASKS
    assert len(tasks) == 38
    assert sum(task.problem_type == 'binary' for task in tasks) == 30
    assert sum(task.problem_type == 'multiclass' for task in tasks) == 8
    assert len({task.task_id for task in tasks}) == len({task.name for task in tasks}) == 38
    # 10 repeats of the 3 folds under 2,500 rows, 3 repeats above.
    assert all(task.repeats == (10 if task.n_rows < 2500 else 3) for task in tasks)
    assert sum(len(task.splits('full')) for task in tasks) == 594
    assert all(task.splits('lite') == [(0, 0)] for task in tasks)
    assert tabarena_tasks.get_task('anneal').metric == 'log_loss'
    assert tabarena_tasks.get_task('diabetes').metric == 'roc_auc'
    with pytest.raises(ValueError, match='Unknown TabArena'):
        tabarena_tasks.get_task('iris')
    with pytest.raises(ValueError, match='protocol'):
        tasks[0].splits('half')


# ------------------------------------------------------------------ grid and shards

def test_units_cover_the_grid_once_in_split_order():
    methods = ['sklearn-tree-4', 'sklearn-logreg']
    units = bench.enumerate_units(['diabetes', 'churn'], methods, 'full')
    assert len(units) == (30 + 9) * 2 and len(set(units)) == len(units)
    # The methods of one split are neighbours, so its data is prepared once.
    assert [unit.method for unit in units[:2]] == methods
    assert {(unit.repeat, unit.fold) for unit in units[:2]} == {(0, 0)}
    assert len(bench.enumerate_units(['diabetes', 'churn'], methods, 'lite')) == 4
    assert bench.Unit('diabetes', 'sklearn-tree', 2, 1).split_index == 7
    assert bench.Unit('diabetes', 'sklearn-tree', 2, 1).path(Path('out')) == \
        Path('out') / 'diabetes' / 'sklearn-tree__r2f1.json'


def test_shards_partition_the_grid():
    units = bench.enumerate_units(['diabetes', 'anneal'], list(bench.METHODS), 'full')
    shards = [bench.shard_units(units, index, 7) for index in range(1, 8)]
    assert sorted(sum(shards, []), key=units.index) == units
    assert sum(len(shard) for shard in shards) == len(units)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert bench.parse_shard('3/8') == (3, 8)
    for bad in ('0/4', '5/4', 'two', '', None):
        with pytest.raises(ValueError):
            bench.parse_shard(bad)


# -------------------------------------------------------------------- preprocessing

def test_preprocessing_is_fitted_on_the_training_fold_only():
    train = pd.DataFrame({
        'amount': [1.0, np.nan, 3.0, 5.0],
        'full': [1.0, 2.0, 3.0, 4.0],
        'grade': pd.Categorical(['low', 'high', 'low', None], categories=['low', 'mid', 'high']),
        'city': pd.Series(['b', 'a', 'b', 'a'], dtype=object),
        'flag': [True, False, True, True],
        'constant': [7, 7, 7, 7],
    })
    test = pd.DataFrame({
        'amount': [np.nan, 100.0],
        'full': [np.nan, 0.0],
        'grade': pd.Categorical(['mid', 'high'], categories=['low', 'mid', 'high']),
        'city': pd.Series(['c', 'a'], dtype=object),
        'flag': [False, True],
        'constant': [8, 7],
    })
    prep = bench.Preprocessor().fit(train)
    assert prep.feature_names_ == ['amount', 'amount__missing', 'full', 'grade', 'city', 'flag']
    assert prep.dropped_constant_ == ['constant']
    np.testing.assert_array_equal(prep.categorical_, [False, True, False, True, True, True])

    X_train = prep.transform(train)
    # The training median of the observed values (1, 3, 5), and the indicator beside it.
    np.testing.assert_allclose(X_train[:, 0], [1.0, 3.0, 3.0, 5.0])
    np.testing.assert_array_equal(X_train[:, 1], [0, 1, 0, 0])
    # Declared order restricted to the levels seen in training: low=0, high=1; missing takes the extra code.
    np.testing.assert_array_equal(X_train[:, 3], [0, 1, 0, 2])
    np.testing.assert_array_equal(X_train[:, 4], [1, 0, 1, 0])
    np.testing.assert_array_equal(X_train[:, 5], [1, 0, 1, 1])

    X_test = prep.transform(test)
    assert X_test.shape == (2, 6) and not np.isnan(X_test).any()
    # Test values are imputed with training statistics, and a column without missing
    # values in training gets no indicator even when the test fold has some.
    np.testing.assert_allclose(X_test[:, 0], [3.0, 100.0])
    np.testing.assert_allclose(X_test[:, 2], [2.5, 0.0])
    # A level the training fold never saw shares the extra code with the missing values.
    np.testing.assert_array_equal(X_test[:, 3], [2, 1])
    np.testing.assert_array_equal(X_test[:, 4], [2, 0])
    summary = prep.summary()
    assert summary['n_columns_in'] == 6 and summary['n_features_out'] == 6
    assert summary['n_categorical'] == 3 and summary['n_missing_indicators'] == 1


def test_local_splits_are_seeded_stratified_and_disjoint():
    y = np.array([0] * 20 + [1] * 10)
    folds = [bench.local_split(y, 0, fold) for fold in range(3)]
    assert sorted(np.concatenate([test for _, test in folds]).tolist()) == list(range(30))
    for train, test in folds:
        assert not set(train) & set(test) and len(test) == 10
        assert np.bincount(y[test]).tolist() in ([7, 3], [6, 4])
    again = bench.local_split(y, 0, 1)
    np.testing.assert_array_equal(again[1], folds[1][1])
    assert not np.array_equal(bench.local_split(y, 1, 1)[1], folds[1][1])


# -------------------------------------------------------------------------- metrics

def test_binary_metrics_use_roc_auc_as_an_error():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.6, 0.4], [0.2, 0.8]])
    out = bench.compute_metrics(y, proba, np.argmax(proba, axis=1), 'binary')
    assert out['metric'] == 'roc_auc' and out['roc_auc'] == pytest.approx(0.75)
    assert out['metric_value'] == pytest.approx(0.75) and out['metric_error'] == pytest.approx(0.25)
    assert out['accuracy'] == 0.5 and out['balanced_accuracy'] == 0.5 and out['unclassified'] == 0
    assert out['log_loss'] == pytest.approx(-np.mean(np.log([0.9, 0.4, 0.4, 0.8])))


def test_multiclass_metrics_use_log_loss_and_count_abstentions():
    y = np.array([0, 1, 2, 2])
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.25, 0.25]])
    predicted = np.array([0, 1, 2, -1])  # the last one is an abstention
    out = bench.compute_metrics(y, proba, predicted, 'multiclass')
    expected = -np.mean(np.log([0.7, 0.8, 0.6, 0.25]))
    assert out['metric'] == 'log_loss' and out['metric_error'] == pytest.approx(expected)
    assert out['accuracy'] == 0.75 and out['unclassified'] == 1
    assert out['balanced_accuracy'] == pytest.approx((1 + 1 + 0.5) / 3)
    assert 0.5 < out['roc_auc'] <= 1.0


def test_roc_auc_is_null_when_the_test_fold_lacks_a_class():
    out = bench.compute_metrics(np.array([0, 0]), np.array([[0.6, 0.4], [0.7, 0.3]]), np.array([0, 0]), 'binary')
    assert out['roc_auc'] is None and out['metric_error'] is None and out['accuracy'] == 1.0


def test_class_probabilities_are_placed_by_class_and_normalised():
    class Partial:  # trained on a fold without class 1
        classes_ = np.array([0, 2])

        def predict_proba(self, X):
            return np.array([[0.25, 0.75], [0.0, 0.0], [np.nan, 1.0]])

    proba = bench.class_probabilities(Partial(), np.zeros((3, 1)), 3)
    np.testing.assert_allclose(proba[0], [0.25, 0.0, 0.75])
    np.testing.assert_allclose(proba[1], [1 / 3] * 3)  # no mass: uniform
    np.testing.assert_allclose(proba[2], [0.0, 0.0, 1.0])

    class Labels:
        def predict(self, X):
            return np.array([1, -1])

    proba = bench.class_probabilities(Labels(), np.zeros((2, 1)), 2)
    np.testing.assert_allclose(proba, [[0.0, 1.0], [0.5, 0.5]])

    class TooMany:
        def predict_proba(self, X):
            return np.ones((1, 4))

    with pytest.raises(ValueError, match='the task has 3'):
        bench.class_probabilities(TooMany(), np.zeros((1, 1)), 3)


# ----------------------------------------------------------------------- model size

@pytest.fixture(scope='module')
def blobs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 5))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int) + (X[:, 3] > 1).astype(int)
    return X, y


def test_leaf_path_count_equals_the_native_rule_base(blobs):
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from ex_fuzzy.rule_import import as_rule_classifier

    X, y = blobs
    binary = y == y[0]
    models = [(DecisionTreeClassifier(max_leaf_nodes=8, random_state=0), y), (DecisionTreeClassifier(random_state=0), y),
              (DecisionTreeClassifier(max_depth=1, random_state=0), binary),
              (RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0), y),
              (RandomForestClassifier(n_estimators=5, random_state=0), y),
              (ExtraTreesClassifier(n_estimators=5, max_depth=4, random_state=0), y),
              (GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=0), y),
              (GradientBoostingClassifier(n_estimators=4, max_depth=3, random_state=0), binary)]
    for model, labels in models:
        model.fit(X, labels)
        counted = bench.count_leaf_paths(model)
        native = as_rule_classifier(model).complexity()
        assert {key: counted[key] for key in bench.SIZE_KEYS} == pytest.approx(native), type(model).__name__
        assert counted['extra']['n_conditions_path'] >= counted['n_conditions']
        # The harness sizes tree models by the count, which is faster and gives these same numbers.
        sized = bench.size_tree_model(model)
        assert sized['source'] == 'leaf-path count' and sized['reason'] is None
        assert {key: sized[key] for key in bench.SIZE_KEYS} == pytest.approx(native)


def test_capped_tree_has_its_leaves_as_rules_and_a_repeated_feature_counts_once():
    from sklearn.tree import DecisionTreeClassifier

    X = np.arange(8.0)[:, None]
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    size = bench.size_tree_model(DecisionTreeClassifier(max_leaf_nodes=4, random_state=0).fit(X, y))
    # Four intervals of the one feature: one condition per rule although the paths are deeper.
    assert (size['n_rules'], size['n_conditions'], size['n_features_used']) == (4, 4, 1)
    assert size['mean_rule_length'] == 1.0 and size['extra']['n_conditions_path'] > 4


def test_hist_gradient_boosting_is_counted_without_the_rule_base(blobs):
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, y = blobs
    boosted = HistGradientBoostingClassifier(max_iter=3, max_depth=2, random_state=0).fit(X, y)
    size = bench.size_tree_model(boosted)
    assert size['source'] == 'leaf-path count' and size['extra']['n_trees'] == 3 * 3
    assert 0 < size['n_rules'] <= size['extra']['n_leaves'] <= 4 * 9
    assert size['n_conditions'] >= size['n_rules']


def test_models_without_a_rule_form_record_null_and_a_reason(blobs):
    X, y = blobs
    model, fit_kwargs = bench.REGISTRY['sklearn-logreg'].build(0, 3, y, False)
    size = bench.REGISTRY['sklearn-logreg'].size(model.fit(X, y, **fit_kwargs))
    assert all(size[key] is None for key in bench.SIZE_KEYS)
    assert 'linear' in size['reason'] and size['extra']['n_parameters'] == 5 * 3 + 3


def test_exfuzzy_sizes_have_the_same_fields(blobs):
    X, y = blobs
    for name in ('exfuzzy-frc-additive', 'exfuzzy-ferl-compact', 'exfuzzy-ferl-deep'):
        unit = bench.Unit('anneal', name, 0, 0)
        record = bench.run_unit(unit, X[:160], y[:160], X[160:], y[160:], 3, 'multiclass',
                                [f'x{index}' for index in range(5)])
        size = record['size']
        assert size['reason'] is None and size['n_rules'] >= 1, name
        assert size['n_conditions'] >= size['n_rules'] and 1 <= size['n_features_used'] <= 5, name
        assert size['mean_rule_length'] == pytest.approx(size['n_conditions'] / size['n_rules'])
        info = record['interpretability']
        assert info['complexity'] == size
        assert info['report']['size'] == {key: size[key] for key in bench.SIZE_KEYS}, name
        assert info['rule_form_agreement'] == 1.0 and info['report_samples'] == 160, name
        if name.startswith('exfuzzy-ferl'):  # counted on the rule form; FERL's own counter in extra
            assert size['source'] == 'rule_import' and size['extra']['leaves'] >= 1, name
            assert size['extra']['leaves'] <= size['n_rules'], name
        assert record['metric'] == 'log_loss' and np.isfinite(record['log_loss'])


def test_genetic_size_matches_the_keel_counter(blobs):
    from benchmark_keel import _size_exfuzzy_ga

    X, y = blobs
    model, fit_kwargs = bench.REGISTRY['exfuzzy-ga'].build(0, 3, y, True)
    assert fit_kwargs['n_gen'] == bench.SMOKE_GA_SEARCH['n_gen']  # the token budget of --smoke
    model.fit(X, y, **fit_kwargs)
    size, keel_size = bench.size_genetic(model), _size_exfuzzy_ga(model)
    assert (size['n_rules'], size['n_conditions']) == (keel_size['rules'], keel_size['conditions'])


def test_exfuzzy_methods_keep_the_keel_configurations():
    import benchmark_keel

    for name in benchmark_keel.EXFUZZY_METHODS:
        assert bench.method_configuration(name) == benchmark_keel.method_configuration(name)
    assert bench.method_configuration('exfuzzy-ga', smoke=True)['n_gen'] == bench.SMOKE_GA_SEARCH['n_gen']
    assert bench.method_configuration('sklearn-tree-16')['max_leaf_nodes'] == 16
    assert {bench.REGISTRY[name].family for name in bench.METHODS} == {'exfuzzy', 'interpretable', 'black-box'}


def test_one_vs_rest_wraps_a_binary_learner():
    class Threshold:  # a binary "rule learner": positive when its own feature is large
        def fit(self, X, y, **kwargs):
            self.column = int(np.argmax([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])]))
            return self

        def predict_proba(self, X):
            positive = (X[:, self.column] > 0.5).astype(float)
            return np.column_stack([1 - positive, positive])

    X = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    y = np.array([0, 1, 2, 0, 1, 2])
    model = bench.OneVsRestRules(Threshold).fit(X, y)
    assert len(model.models_) == 3
    np.testing.assert_array_equal(model.predict(X), y)
    np.testing.assert_allclose(model.predict_proba(np.zeros((1, 3))), [[1 / 3] * 3])  # nobody fires: uniform
    binary = bench.OneVsRestRules(Threshold).fit(X[:, :2][[0, 1, 3, 4]], np.array([0, 1, 0, 1]))
    assert len(binary.models_) == 1 and binary.predict_proba(X[:2, :2]).shape == (2, 2)


def test_one_vs_rest_models_are_scored_with_one_pass_of_predict_proba():
    calls = []

    class Covering:  # a binary rule model that is slow to give probabilities, like RIPPER
        def fit(self, X, y, pos_class=1):
            self.column = int(np.argmax([np.mean(X[y == 1, j]) for j in range(X.shape[1])]))
            return self

        def predict_proba(self, X):
            calls.append(len(X))
            positive = np.where(X[:, self.column] > 0.5, 0.8, 0.3)  # ties and a weak rule: argmax still decides
            return np.column_stack([1 - positive, positive])

    X = np.eye(3)[[0, 1, 2, 0, 1, 2, 0]] * np.array([[1.0], [1.0], [1.0], [0.4], [1.0], [1.0], [1.0]])
    y = np.array([0, 1, 2, 0, 1, 2, 0])
    for labels in (y, (y > 0).astype(int)):
        model = bench.OneVsRestRules(Covering, fit_kwargs=dict(pos_class=1)).fit(X, labels)
        n_classes = len(np.unique(labels))
        calls.clear()
        predicted, proba = bench.labels_and_probabilities(model, X, n_classes)
        assert len(calls) == len(model.models_)  # each binary model asked once
        np.testing.assert_array_equal(predicted, model.predict(X))
        np.testing.assert_array_equal(proba, bench.class_probabilities(model, X, n_classes))

    class Labels:  # any other model: its own predict, as before
        def predict(self, X):
            return np.array([1, -1])

    predicted, proba = bench.labels_and_probabilities(Labels(), np.zeros((2, 1)), 2)
    np.testing.assert_array_equal(predicted, [1, -1])
    np.testing.assert_allclose(proba, [[0.0, 1.0], [0.5, 0.5]])


def test_ripper_probabilities_are_the_librarys_to_the_bit():
    wittgenstein = pytest.importorskip('wittgenstein')
    import copy
    from wittgenstein.base import Rule

    rng = np.random.default_rng(0)
    X = rng.normal(size=(900, 5))
    X[:, 4] = rng.integers(0, 3, 900)
    y = (X[:, 0] + X[:, 1] > 0.2).astype(int) + (X[:, 2] - X[:, 4] > 0.5).astype(int)
    model = bench.OneVsRestRules(lambda: wittgenstein.RIPPER(random_state=0),
                                 fit_kwargs=dict(pos_class=1)).fit(X[:600], y[:600])
    X_test = X[600:]

    def library(binary):
        return np.asarray(binary.predict_proba(X_test), dtype=float)

    covering = []
    for binary in model.models_:
        assert np.array_equal(bench.ruleset_probabilities(binary, X_test), library(binary))
        covering += [len(rules) for rules in binary.predict(X_test, give_reasons=True)[1]]
    assert {0, 1, 2} <= set(covering)  # rows covered by no rule, by one and by several
    positive = np.column_stack([library(binary)[:, 1] for binary in model.models_])
    assert np.array_equal(model.predict_proba(X_test), positive / positive.sum(axis=1, keepdims=True))

    binary = copy.deepcopy(model.models_[0])
    universal = Rule()  # no conditions: covers every row, alongside the others
    universal.smoothed_class_freqs_ = [0.25, 0.75]
    binary.ruleset_.rules.append(universal)
    assert np.array_equal(bench.ruleset_probabilities(binary, X_test), library(binary))
    binary.ruleset_.rules = []  # no rules: every row gets the uncovered frequencies
    expected = library(binary)
    library_classes, binary.classes_ = binary.classes_, None
    assert np.array_equal(bench.ruleset_probabilities(binary, X_test), expected)
    assert np.array_equal(binary.classes_, library_classes)  # left as the library leaves it


# ------------------------------------------------------------------ running the grid

def _synthetic(task, splits='openml', cache_dir=None):
    rng = np.random.default_rng(task.task_id)
    n = 90
    y = np.arange(n) % task.n_classes
    frame = pd.DataFrame({
        'signal': y + rng.normal(scale=0.3, size=n),
        'noise': rng.normal(size=n),
        'kind': pd.Categorical(np.where(y == 0, 'a', 'b'), categories=['a', 'b', 'c']),
    })
    frame.loc[::7, 'noise'] = np.nan
    return bench.TaskData(task, frame, y, [str(label) for label in range(task.n_classes)],
                          lambda repeat, fold: bench.local_split(y, repeat, fold), splits)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(bench, 'load_task', _synthetic)


def _run(output, *extra):
    return bench.main(['--tasks', 'diabetes', 'anneal', '--methods', 'sklearn-tree-4', 'sklearn-logreg',
                       '--output-dir', str(output), *extra])


def test_run_writes_one_result_per_unit_and_reports_progress(offline, tmp_path, capsys):
    assert _run(tmp_path) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ['[1/4]', '[2/4]', '[3/4]', '[4/4]']
    assert 'roc_auc=' in lines[0] and 'log_loss=' in lines[2] and 'rules=' in lines[0] and 'fit=' in lines[0]
    files = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.glob('*/*.json'))
    assert files == ['anneal/sklearn-logreg__r0f0.json', 'anneal/sklearn-tree-4__r0f0.json',
                     'diabetes/sklearn-logreg__r0f0.json', 'diabetes/sklearn-tree-4__r0f0.json']

    record = json.loads((tmp_path / 'diabetes' / 'sklearn-tree-4__r0f0.json').read_text())
    assert record['status'] == 'ok' and record['budget'] == 'stated' and record['splits_source'] == 'openml'
    assert record['task_id'] == 363629 and record['problem_type'] == 'binary' and record['metric'] == 'roc_auc'
    assert record['tabarena_split_index'] == 0 and record['n_train'] + record['n_test'] == 90
    for key in ('accuracy', 'balanced_accuracy', 'log_loss', 'roc_auc', 'fit_seconds', 'predict_seconds'):
        assert isinstance(record[key], float), key
    assert 2 <= record['size']['n_rules'] <= 4 and record['size']['source'] == 'leaf-path count'
    info = record['interpretability']
    assert info['complexity'] == record['size'] and info['reason'] is None
    assert info['report']['inference'] == 'winning_rule' and info['report']['terms'] == 'crisp'
    assert len(info['report']['rules']) == record['size']['n_rules'] and info['rule_form_agreement'] == 1.0
    assert info['report_samples'] == record['n_train'] and not info['subsampled'] and info['per_rule']
    assert record['configuration'] == {'estimator': 'DecisionTreeClassifier', 'max_leaf_nodes': 4}
    assert record['preprocessing']['n_missing_indicators'] == 1
    assert record['environment']['packages']['numpy']

    linear = json.loads((tmp_path / 'anneal' / 'sklearn-logreg__r0f0.json').read_text())
    assert linear['size']['n_rules'] is None and linear['size']['reason']
    assert linear['interpretability']['report'] is None
    assert linear['interpretability']['reason'] == linear['size']['reason']
    assert linear['metric'] == 'log_loss' and linear['metric_error'] == linear['log_loss']


def test_rerun_skips_finished_units_unless_forced(offline, tmp_path, capsys):
    target = tmp_path / 'diabetes' / 'sklearn-tree-4__r0f0.json'
    target.parent.mkdir(parents=True)
    target.write_text('{"status": "sentinel"}\n')
    assert _run(tmp_path) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == '[1/4] diabetes sklearn-tree-4 r0f0 skipped: result exists'
    assert json.loads(target.read_text())['status'] == 'sentinel'
    # --retry-failed recomputes what is not a success; --force everything.
    assert _run(tmp_path, '--retry-failed') == 0
    lines = capsys.readouterr().out.splitlines()
    assert json.loads(target.read_text())['status'] == 'ok'
    assert sum('skipped' in line for line in lines) == 3
    assert _run(tmp_path, '--force') == 0
    assert not any('skipped' in line for line in capsys.readouterr().out.splitlines())


def test_shards_of_a_run_do_not_overlap(offline, tmp_path, capsys):
    assert _run(tmp_path, '--shard', '1/2') == 0
    first = {path.relative_to(tmp_path).as_posix() for path in tmp_path.glob('*/*.json')}
    assert len(first) == 2 and '[2/2]' in capsys.readouterr().out
    assert _run(tmp_path, '--shard', '2/2') == 0
    assert 'skipped' not in capsys.readouterr().out
    assert len(list(tmp_path.glob('*/*.json'))) == 4


def test_failed_unit_is_recorded_and_the_run_goes_on(offline, tmp_path, monkeypatch, capsys):
    real = bench.run_unit

    def explode(unit, *args, **kwargs):
        if unit.method == 'sklearn-logreg':
            raise RuntimeError('no estimator today')
        return real(unit, *args, **kwargs)

    monkeypatch.setattr(bench, 'run_unit', explode)
    assert _run(tmp_path) == 1
    out = capsys.readouterr().out
    assert out.count('FAILED') == 2 and '[4/4]' in out
    record = json.loads((tmp_path / 'anneal' / 'sklearn-logreg__r0f0.json').read_text())
    assert record['status'] == 'failed' and 'no estimator today' in record['error']
    assert json.loads((tmp_path / 'anneal' / 'sklearn-tree-4__r0f0.json').read_text())['status'] == 'ok'


def test_unavailable_data_stops_the_run_without_a_result(tmp_path, monkeypatch, capsys):
    def offline_loader(task, splits='openml', cache_dir=None):
        raise RuntimeError('OpenML is down')

    monkeypatch.setattr(bench, 'load_task', offline_loader)
    assert _run(tmp_path) == 2
    assert 'OpenML is down' in capsys.readouterr().err
    assert not list(tmp_path.glob('*/*.json'))


def test_missing_optional_package_skips_the_method_with_a_message(offline, tmp_path, monkeypatch, capsys):
    real = bench.importlib.util.find_spec
    monkeypatch.setattr(bench.importlib.util, 'find_spec',
                        lambda name, *args: None if name == 'interpret' else real(name, *args))
    assert bench.main(['--tasks', 'diabetes', '--methods', 'interpret-ebm', 'sklearn-tree-4',
                       '--output-dir', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Skipping interpret-ebm: the optional package 'interpret' is not installed" in out
    assert '[1/1] diabetes sklearn-tree-4' in out
    assert [path.name for path in tmp_path.glob('*/*.json')] == ['sklearn-tree-4__r0f0.json']


def test_smoke_and_local_runs_are_marked(offline, tmp_path, capsys):
    assert bench.main(['--tasks', 'diabetes', '--methods', 'exfuzzy-ga', '--smoke', '--splits', 'local',
                       '--output-dir', str(tmp_path)]) == 0
    record = json.loads((tmp_path / 'diabetes' / 'exfuzzy-ga__r0f0.json').read_text())
    assert record['budget'] == 'smoke' and record['splits_source'] == 'local'
    assert record['configuration']['n_gen'] == bench.SMOKE_GA_SEARCH['n_gen']
    assert record['size']['source'] == 'rule_import' and record['size']['n_rules'] >= 0
    info = record['interpretability']
    if record['size']['n_rules']:
        assert info['rule_form_agreement'] == 1.0 and info['report']['inference'] == 'winning_rule'


def test_the_report_hook_receives_the_model_and_the_training_fold(offline, tmp_path, monkeypatch):
    seen = []

    def hook(record, model, X_train, y_train, feature_names, seed=0, X_test=None, y_test=None, rule_form_path=None):
        seen.append((type(model).__name__, X_train.shape, len(y_train), feature_names))
        assert X_test.shape == (30, 4) and len(y_test) == 30
        assert rule_form_path == tmp_path / 'diabetes' / 'rules' / 'sklearn-tree-4__r0f0.json.gz'
        record['interpretability'] = dict(complexity=record['size'], marker=True)

    monkeypatch.setattr(bench, 'attach_interpretability_report', hook)
    assert bench.main(['--tasks', 'diabetes', '--methods', 'sklearn-tree-4', '--output-dir', str(tmp_path)]) == 0
    assert seen == [('DecisionTreeClassifier', (60, 4), 60, ['signal', 'noise', 'noise__missing', 'kind'])]
    record = json.loads((tmp_path / 'diabetes' / 'sklearn-tree-4__r0f0.json').read_text())
    assert record['interpretability']['marker'] is True


def test_listing_prints_the_grid_without_running(tmp_path, capsys):
    assert bench.main(['--list-units', '--tasks', 'diabetes', '--methods', 'sklearn-tree', '--protocol', 'full',
                       '--output-dir', str(tmp_path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 30 and printed[0] == 'diabetes sklearn-tree r0f0' and printed[-1].endswith('r9f2')
    assert bench.main(['--list-tasks']) == 0
    assert len(capsys.readouterr().out.splitlines()) == 38
    assert bench.main(['--list-methods']) == 0
    assert len(capsys.readouterr().out.splitlines()) == len(bench.METHODS)
    with pytest.raises(SystemExit):
        bench.main(['--tasks', 'iris'])


def test_units_store_rule_forms_and_rule_evidence(offline, tmp_path):
    import gzip
    from ex_fuzzy.rule_import import load_rule_classifier
    assert bench.main(['--tasks', 'diabetes', '--methods', 'sklearn-tree-4', 'sklearn-logreg',
                       '--output-dir', str(tmp_path)]) == 0
    record = json.loads((tmp_path / 'diabetes' / 'sklearn-tree-4__r0f0.json').read_text())
    assert record['null_draw'] == 0 and record['labels'] == 'real' and record['labels_seed'] is None
    info = record['interpretability']
    assert info['report_test']['n_samples'] == record['n_test'] == info['report_test_samples']
    assert info['evidence_samples'] == {'train': record['n_train'], 'test': record['n_test']}
    for fold in ('train', 'test'):
        evidence = info['evidence'][fold]
        assert evidence['n_rules'] == record['size']['n_rules'] and len(evidence['rules']) == evidence['n_rules']
        assert evidence['max_z'] == pytest.approx(max(row['z'] for row in evidence['rules']))
        assert {row['p_method'] for row in evidence['rules']} <= {'exact', 'none'}
    stored = info['rule_form']
    assert stored['file'] == 'rules/sklearn-tree-4__r0f0.json.gz' and stored['reload_agreement'] == 1.0
    with gzip.open(tmp_path / 'diabetes' / stored['file'], 'rt') as handle:
        model = load_rule_classifier(handle.read())
    assert len(model.rule_base.get_rules()) == record['size']['n_rules']
    linear = json.loads((tmp_path / 'diabetes' / 'sklearn-logreg__r0f0.json').read_text())
    assert 'rule_form' not in linear['interpretability'] and 'evidence' not in linear['interpretability']
    assert not (tmp_path / 'diabetes' / 'rules' / 'sklearn-logreg__r0f0.json.gz').exists()


def test_null_draws_refit_on_shuffled_labels_beside_the_real_units(offline, tmp_path, capsys):
    assert bench.main(['--tasks', 'diabetes', '--methods', 'sklearn-tree-4', '--null-draws', '2',
                       '--output-dir', str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == ['[1/3]', '[2/3]', '[3/3]'] and 'null d2' in lines[2]
    files = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob('*.json*'))
    assert files == ['diabetes/null/sklearn-tree-4__r0f0__d1.json', 'diabetes/null/sklearn-tree-4__r0f0__d2.json',
                     'diabetes/rules/sklearn-tree-4__r0f0.json.gz', 'diabetes/rules/sklearn-tree-4__r0f0__d1.json.gz',
                     'diabetes/rules/sklearn-tree-4__r0f0__d2.json.gz', 'diabetes/sklearn-tree-4__r0f0.json']
    real = json.loads((tmp_path / 'diabetes' / 'sklearn-tree-4__r0f0.json').read_text())
    nulls = [json.loads((tmp_path / 'diabetes' / 'null' / f'sklearn-tree-4__r0f0__d{draw}.json').read_text())
             for draw in (1, 2)]
    assert [null['null_draw'] for null in nulls] == [1, 2] and {null['labels'] for null in nulls} == {'shuffled'}
    assert [null['labels_seed'] for null in nulls] == [bench.shuffle_seed(0, 0, draw) for draw in (1, 2)]
    assert nulls[0]['labels_seed'] != nulls[1]['labels_seed']
    # Same learner seed and samples; only the training labels differ, and the learner no longer finds the signal.
    assert {null['seed'] for null in nulls} == {real['seed']}
    assert all(null['n_train'] == real['n_train'] for null in nulls)
    real_z = real['interpretability']['evidence']['train']['max_z']
    assert all(null['interpretability']['evidence']['train']['max_z'] < real_z for null in nulls)
    assert all(null['roc_auc'] < real['roc_auc'] for null in nulls)

    # --null-only runs the draws alone; finished draws are skipped like any unit.
    capsys.readouterr()
    assert bench.main(['--tasks', 'diabetes', '--methods', 'sklearn-tree-4', '--null-draws', '3', '--null-only',
                       '--output-dir', str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and sum('skipped' in line for line in lines) == 2 and 'null d3' in lines[2]


def test_null_draws_skip_tasks_whose_split_is_not_iid():
    units = bench.enumerate_units(['hepatitis_survival_prediction', 'dementia_prediction'], ['sklearn-tree-4'],
                                  'lite', 'beyondarena', draws=(0, 1, 2))
    assert [(unit.task, unit.draw) for unit in units] == [('hepatitis_survival_prediction', 0),
                                                         ('hepatitis_survival_prediction', 1),
                                                         ('hepatitis_survival_prediction', 2),
                                                         ('dementia_prediction', 0)]
    assert bench.main(['--benchmark', 'beyondarena', '--tasks', 'dementia_prediction', '--null-draws', '1',
                       '--null-only', '--methods', 'sklearn-tree-4', '--list-units']) == 0


def test_evidence_reads_the_same_samples_for_any_model(monkeypatch):
    monkeypatch.setattr(bench, 'EVIDENCE_MAX_SAMPLES', 50)
    assert bench._evidence_rows(40, 3, 1) is None
    rows = bench._evidence_rows(200, 3, 1)
    assert len(rows) == 50 and np.array_equal(rows, bench._evidence_rows(200, 3, 1))
    assert not np.array_equal(rows, bench._evidence_rows(200, 3, 2))


def test_a_null_draw_needs_its_label_seed(blobs):
    X, y = blobs
    with pytest.raises(ValueError, match='seed of its shuffled labels'):
        bench.run_unit(bench.Unit('anneal', 'sklearn-tree-4', 0, 0, draw=1), X[:100], y[:100], X[100:], y[100:], 3,
                       'multiclass', None)


def test_aggregation_never_reads_null_draws(tmp_path):
    results, destination = tmp_path / 'results', tmp_path / 'out.json'
    _fill(results)
    assert _aggregate(results, destination) == 0
    first = json.loads(destination.read_text())
    for path in list(results.glob('*/*.json')):
        record = json.loads(path.read_text())
        record.update(null_draw=1, metric_error=0.0)
        (path.parent / 'null').mkdir(exist_ok=True)
        (path.parent / 'null' / path.name.replace('.json', '__d1.json')).write_text(json.dumps(record))
    assert _aggregate(results, destination) == 0
    second = json.loads(destination.read_text())
    assert second['summary'] == first['summary']


@pytest.mark.skipif(not hasattr(bench.signal, 'SIGALRM'), reason='needs POSIX timers')
def test_deadline_interrupts_a_unit():
    with pytest.raises(bench.UnitTimeout):
        with bench._Deadline(0.05):
            end = time.time() + 5
            while time.time() < end:
                pass
    with bench._Deadline(None):  # disabled: nothing is armed
        pass


# ---------------------------------------------------------------------- aggregation

def _record(task, method, error, rules, repeat=0, fold=0, **changes):
    problem = tabarena_tasks.get_task(task).problem_type
    size = dict(n_rules=rules, n_conditions=None if rules is None else rules * 2,
                mean_rule_length=None if rules is None else 2.0,
                n_features_used=None if rules is None else 3, source='test',
                reason='not rules' if rules is None else None, extra={})
    record = dict(status='ok', task=task, method=method, repeat=repeat, fold=fold, budget='stated',
                  splits_source='openml', configuration={'c': 1}, environment={'packages': {}},
                  problem_type=problem, metric_error=error, accuracy=1 - error, balanced_accuracy=1 - error,
                  log_loss=error, roc_auc=1 - error, fit_seconds=1.0, predict_seconds=0.1, unclassified=0,
                  size=size)
    record.update(changes)
    return record


def _write(directory, record):
    path = bench.Unit(record['task'], record['method'], record['repeat'], record['fold']).path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


AGG_METHODS = ['exfuzzy-ferl-compact', 'sklearn-tree-4', 'sklearn-logreg']
AGG_ERRORS = {'exfuzzy-ferl-compact': 0.30, 'sklearn-tree-4': 0.20, 'sklearn-logreg': 0.10}


def _fill(directory, tasks=('diabetes', 'anneal'), methods=AGG_METHODS, **changes):
    for task in tasks:
        for method in methods:
            _write(directory, _record(task, method, AGG_ERRORS[method],
                                      None if method == 'sklearn-logreg' else 4, **changes))


def _aggregate(results, destination, *extra):
    return aggregate_tabarena.main(['--results', str(results), '--output', str(destination), '--tasks', 'diabetes',
                                    'anneal', '--methods', *AGG_METHODS, *extra])


def test_aggregation_ranks_on_the_task_metric_and_reports_sizes(tmp_path):
    results = tmp_path / 'results'
    _fill(results)
    destination = tmp_path / 'summary.json'
    assert _aggregate(results, destination) == 0
    report = json.loads(destination.read_text())
    assert report['n_tasks_compared'] == 2 and report['n_units_present'] == report['n_units_expected'] == 6
    assert report['tasks_incomplete'] == [] and report['splits_source'] == 'openml'
    summary = report['summary']
    assert summary['sklearn-logreg']['mean_rank'] == 1.0 and summary['sklearn-logreg']['best_on'] == 2
    assert summary['exfuzzy-ferl-compact']['mean_rank'] == 3.0
    # One binary and one multiclass task: each metric is averaged over its own kind.
    assert summary['sklearn-tree-4']['binary_tasks'] == summary['sklearn-tree-4']['multiclass_tasks'] == 1
    assert summary['sklearn-tree-4']['mean_roc_auc_binary'] == pytest.approx(0.8)
    assert summary['sklearn-tree-4']['mean_log_loss_multiclass'] == pytest.approx(0.2)
    assert summary['sklearn-tree-4']['median_rules'] == 4 and summary['sklearn-tree-4']['median_conditions'] == 8
    assert summary['sklearn-logreg']['median_rules'] is None and summary['sklearn-logreg']['size_reason']
    table = destination.with_suffix('.md').read_text()
    assert '| Logistic regression |' in table and '—' in table and '**0.1000**' in table
    assert 'No rule count: Logistic regression (not rules).' in table
    assert 'local seeded splits' not in table


def test_aggregation_averages_the_splits_of_the_full_protocol(tmp_path):
    results = tmp_path / 'results'
    for repeat, fold in tabarena_tasks.get_task('churn').splits('full'):
        _write(results, _record('churn', 'sklearn-tree-4', 0.1 * (fold + 1), 4 + fold, repeat=repeat, fold=fold))
    destination = tmp_path / 'summary.json'
    assert aggregate_tabarena.main(['--results', str(results), '--output', str(destination), '--tasks', 'churn',
                                    '--methods', 'sklearn-tree-4', '--protocol', 'full']) == 0
    row = json.loads(destination.read_text())['per_task'][0]
    assert row['n_splits'] == 9
    assert row['methods']['sklearn-tree-4']['metric_error'] == pytest.approx(0.2)
    assert row['methods']['sklearn-tree-4']['n_rules'] == pytest.approx(5.0)


def test_incomplete_grid_is_refused_or_clearly_marked(tmp_path, capsys):
    results = tmp_path / 'results'
    _fill(results)
    (results / 'anneal' / 'sklearn-logreg__r0f0.json').unlink()
    _write(results, dict(status='failed', task='anneal', method='sklearn-tree-4', repeat=0, fold=0,
                         budget='stated', error='RuntimeError: boom'))
    destination = tmp_path / 'summary.json'
    with pytest.raises(SystemExit):
        _aggregate(results, destination)
    assert '2 of 6 units are missing or failed' in capsys.readouterr().err
    assert not destination.exists()

    assert _aggregate(results, destination, '--allow-partial') == 0
    report = json.loads(destination.read_text())
    assert report['tasks_compared'] == ['diabetes'] and report['tasks_incomplete'] == ['anneal']
    assert len(report['missing_units']) == 2
    assert report['failures'] == [dict(task='anneal', method='sklearn-tree-4', split='r0f0',
                                       error='RuntimeError: boom')]
    table = destination.with_suffix('.md').read_text()
    assert '**Partial grid**' in table and '`anneal`: 2 unit(s) missing or failed.' in table
    assert 'RuntimeError: boom' in table


def test_smoke_results_are_never_aggregated(tmp_path, capsys):
    results = tmp_path / 'results'
    _fill(results, budget='smoke')
    with pytest.raises(SystemExit):
        _aggregate(results, tmp_path / 'summary.json')
    captured = capsys.readouterr()
    assert 'Left out 6 result(s) of a --smoke run' in captured.out and 'No successful result' in captured.err


def test_local_splits_need_an_explicit_flag_and_are_marked(tmp_path):
    results = tmp_path / 'results'
    _fill(results, splits_source='local')
    destination = tmp_path / 'summary.json'
    with pytest.raises(SystemExit):
        _aggregate(results, destination)
    assert _aggregate(results, destination, '--allow-local-splits') == 0
    assert 'local seeded splits, not the OpenML splits' in destination.with_suffix('.md').read_text()


def test_mixed_configurations_are_refused(tmp_path, capsys):
    results = tmp_path / 'results'
    _fill(results)
    _write(results, _record('anneal', 'sklearn-tree-4', 0.2, 4, configuration={'c': 2}))
    with pytest.raises(SystemExit):
        _aggregate(results, tmp_path / 'summary.json')
    assert 'sklearn-tree-4: 2 different configurations' in capsys.readouterr().err


def test_a_task_without_roc_auc_ranks_nobody(tmp_path):
    results = tmp_path / 'results'
    _fill(results)
    _write(results, _record('diabetes', 'sklearn-tree-4', 0.2, 4, roc_auc=None, metric_error=None))
    destination = tmp_path / 'summary.json'
    assert _aggregate(results, destination) == 0
    summary = json.loads(destination.read_text())['summary']
    assert summary['sklearn-logreg']['ranked_tasks'] == 1 and summary['sklearn-tree-4']['mean_roc_auc_binary'] is None


# ----------------------------------------------------------- rule forms and reports

def test_large_models_are_reported_on_a_subsample_or_not_at_all(blobs, monkeypatch):
    from sklearn.ensemble import RandomForestClassifier
    X, y = blobs
    forest = RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0).fit(X, y)
    size = bench.size_tree_model(forest)
    monkeypatch.setattr(bench, 'REPORT_MAX_ENTRIES', size['n_rules'] * 120)
    monkeypatch.setattr(bench, 'REPORT_MIN_SAMPLES', 100)
    monkeypatch.setattr(bench, 'REPORT_MAX_RULE_ROWS', 10)
    record = dict(size=size)
    bench.attach_interpretability_report(record, forest, X, y, None, seed=3)
    info = record['interpretability']
    assert info['subsampled'] and info['report_samples'] == 120 and info['report']['n_samples'] == 120
    assert not info['per_rule'] and 'rules' not in info['report']
    assert info['rule_form_agreement'] == 1.0 and info['report']['inference'] == 'additive'
    json.dumps(record)

    monkeypatch.setattr(bench, 'REPORT_MIN_SAMPLES', 200)
    record = dict(size=size)
    bench.attach_interpretability_report(record, forest, X, y, None)
    assert record['interpretability']['report'] is None and 'firing degrees' in record['interpretability']['reason']


def test_a_failing_report_keeps_the_unit(blobs, monkeypatch):
    from sklearn.tree import DecisionTreeClassifier
    import ex_fuzzy.rule_protocol as protocol
    X, y = blobs

    def broken(*args, **kwargs):
        raise RuntimeError('boom')

    monkeypatch.setattr(protocol, 'rule_report', broken)
    tree = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0).fit(X, y)
    record = dict(size=bench.size_tree_model(tree))
    bench.attach_interpretability_report(record, tree, X, y, None)
    assert record['interpretability']['report'] is None
    assert record['interpretability']['reason'] == 'report failed: RuntimeError: boom'


@pytest.mark.parametrize('name', ['imodels-rulefit', 'wittgenstein-ripper', 'imodels-figs', 'imodels-hstree',
                                  'imodels-boosted-rules'])
@pytest.mark.parametrize('n_classes', [2, 3])
def test_imported_baselines_have_an_exact_rule_form_and_a_report(blobs, name, n_classes):
    method = bench.REGISTRY[name]
    if not method.available():
        pytest.skip(f'{method.requires} is not installed')
    if name == 'imodels-hstree':
        import importlib.metadata
        if int(importlib.metadata.version('imodels').split('.')[0]) < 3:
            pytest.skip('HSTree needs imodels >= 3')
    from ex_fuzzy.rule_import import as_rule_classifier
    X, y = blobs
    if n_classes == 2:
        y = (y > 0).astype(int)
    train, test = slice(0, 180), slice(180, None)
    unit = bench.Unit('anneal', name, 0, 0)
    record = bench.run_unit(unit, X[train], y[train], X[test], y[test], n_classes,
                            'binary' if n_classes == 2 else 'multiclass', [f'x{index}' for index in range(5)])
    info = record['interpretability']
    assert record['size']['source'] == 'rule_import' and record['size']['n_rules'] >= 1
    assert info['reason'] is None and info['rule_form_agreement'] == 1.0
    assert info['report']['size'] == {key: record['size'][key] for key in bench.SIZE_KEYS}
    if name in ('imodels-rulefit', 'wittgenstein-ripper'):
        assert info['report']['inference'] == ('one_vs_rest' if n_classes == 3 else 'additive')
        assert record['size']['extra']['n_binary_models'] == (3 if n_classes == 3 else 1)
    # The rule form gives the model's probabilities, not only its labels.
    model, fit_kwargs = method.build(0, n_classes, y[train], False)
    model.fit(X[train], y[train], **fit_kwargs)
    np.testing.assert_allclose(as_rule_classifier(model).predict_proba(X), model.predict_proba(X), atol=1e-12)


def test_hierarchical_shrinkage_tree_is_seeded():
    method = bench.REGISTRY['imodels-hstree']
    if not method.available():
        pytest.skip('imodels is not installed')
    import importlib.metadata
    if int(importlib.metadata.version('imodels').split('.')[0]) < 3:
        pytest.skip('HSTree needs imodels >= 3')
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 2))
    X = np.hstack([base] * 6)  # every split has five equally good copies
    y = (base[:, 0] + 0.5 * base[:, 1] > 0).astype(int)
    features = []
    for _ in range(4):
        model, _ = method.build(7, 2, y, False)
        model.fit(X, y)
        assert model.estimator_.random_state == 7
        features.append(model.estimator_.tree_.feature.tolist())
    assert all(feature == features[0] for feature in features)


@pytest.mark.parametrize('name', ['imodels-figs', 'imodels-boosted-rules', 'imodels-rulefit', 'wittgenstein-ripper',
                                  'imodels-hstree', 'sklearn-tree-8'])
@pytest.mark.parametrize('n_classes', [2, 3])
def test_units_are_reproducible_on_tied_splits(name, n_classes, tmp_path):
    method = bench.REGISTRY[name]
    if not method.available():
        pytest.skip(f'{method.requires} is not installed')
    import importlib.metadata
    if name == 'imodels-hstree' and int(importlib.metadata.version('imodels').split('.')[0]) < 3:
        pytest.skip('HSTree needs imodels >= 3')
    rng = np.random.default_rng(0)
    base = rng.normal(size=(240, 2))
    X = np.hstack([base] * 4)  # every split has three equally good copies
    score = base[:, 0] + 0.5 * base[:, 1]
    y = (score > 0).astype(int) if n_classes == 2 else np.digitize(score, [-0.5, 0.5])
    stored = []
    for attempt in range(3):
        path = tmp_path / f'{attempt}.json.gz'
        bench.run_unit(bench.Unit('anneal', name, 0, 0), X[:180], y[:180], X[180:], y[180:], n_classes,
                       'binary' if n_classes == 2 else 'multiclass', None, seed=5, rule_form_path=path)
        stored.append(gzip.decompress(path.read_bytes()))
    assert stored[0] == stored[1] == stored[2]


def test_rulefit_predicts_with_its_rules_alone():
    assert bench.REGISTRY['imodels-rulefit'].configuration['include_linear'] is False


def test_the_harness_measures_its_own_checkout(tmp_path):
    """Not an installed copy of ex_fuzzy (BURRITA has an old one in site-packages); the record says which."""
    import os
    import subprocess
    script = ('import sys; sys.path.insert(0, sys.argv[1]); import benchmark_tabarena as b, ex_fuzzy, json; '
              'print(json.dumps([ex_fuzzy.__file__, b.environment()["ex_fuzzy_code"]]))')
    environment = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    found = subprocess.run([sys.executable, '-c', script, str(BENCHMARKS)], cwd=tmp_path, env=environment,
                           capture_output=True, text=True, check=True)
    imported, code = json.loads(found.stdout.strip().splitlines()[-1])
    checkout = BENCHMARKS.parent / 'ex_fuzzy'
    assert Path(imported).parent == checkout and code['path'] == str(checkout)
    assert code['commit'] is None or len(code['commit']) == 40


def test_a_pilot_keeps_each_tasks_first_splits():
    units = bench.enumerate_units(['diabetes', 'bank-marketing'], ['sklearn-tree-4'], 'full', max_splits=3)
    assert [(unit.task, unit.split_name) for unit in units] == [
        ('diabetes', 'r0f0'), ('diabetes', 'r0f1'), ('diabetes', 'r0f2'),
        ('bank-marketing', 'r0f0'), ('bank-marketing', 'r0f1'), ('bank-marketing', 'r0f2')]
    assert len(bench.enumerate_units(['diabetes'], ['sklearn-tree-4'], 'full')) == 30
    with pytest.raises(SystemExit):
        bench.main(['--max-splits', '0', '--list-units'])


def test_the_largest_tasks_can_go_first(capsys):
    assert bench.main(['--list-units', '--largest-first', '--tasks', 'diabetes', 'Bioresponse', 'bank-marketing',
                       '--methods', 'sklearn-tree-4']) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [
        'Bioresponse', 'bank-marketing', 'diabetes']
