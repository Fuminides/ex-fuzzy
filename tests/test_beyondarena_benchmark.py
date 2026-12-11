"""Tests for the BeyondArena side of the TabArena harness in ``benchmarks/``.

Nothing here touches the network: a dataset is written as the four files of a
Hugging Face container in a temporary cache, and a download goes through a
stand-in for ``urlopen``. Checked: the task table, the loader (features, labels,
published splits, hashes), dates in the shared preprocessing, the records of a
run and the aggregation of BeyondArena results.
"""
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / 'benchmarks'
sys.path.insert(0, str(BENCHMARKS))

import beyondarena_tasks as ba  # noqa: E402
import benchmark_tabarena as bench  # noqa: E402
import aggregate_tabarena  # noqa: E402
import tabarena_tasks  # noqa: E402


# ---------------------------------------------------------------------- task table

def test_table_holds_the_classification_tasks_of_beyondarena():
    tasks = ba.TASKS
    assert len(tasks) == len({task.name for task in tasks}) == 98
    assert sum(task.problem_type == 'binary' for task in tasks) == 73
    assert sum(task.problem_type == 'multiclass' for task in tasks) == 25
    assert {task.metric for task in tasks if task.problem_type == 'binary'} == {'roc_auc'}
    assert {task.metric for task in tasks if task.problem_type == 'multiclass'} == {'log_loss'}
    assert {regime: sum(task.regime == regime for task in tasks) for regime in ('iid', 'temporal', 'grouped')} == \
        dict(iid=77, temporal=10, grouped=11)
    # The leaderboard's core2k holds 1,446 classification splits, the first of each dataset among them.
    assert sum(task.core2k for task in tasks) == 1446
    assert all(1 <= task.core2k <= task.n_repeats * task.n_folds for task in tasks)
    assert all(task.splits('lite') == [(0, 0)] for task in tasks)
    assert all(bool(task.group_on) == (task.regime == 'grouped') for task in tasks)
    assert [task.n_rows for task in tasks] == sorted(task.n_rows for task in tasks)

    maternal = ba.get_task('maternal_health_risk')
    assert (maternal.n_rows, maternal.n_features, maternal.n_classes) == (1014, 6, 3)
    assert (maternal.n_repeats, maternal.n_folds, maternal.core2k) == (10, 3, 20)
    assert maternal.splits('core2k')[-1] == (6, 1) and maternal.split_index(6, 1) == 19
    assert len(maternal.splits('full')) == 30 and maternal.task_id is None
    holdout = next(task for task in tasks if task.n_folds == 1)
    assert holdout.splits('full') == [(repeat, 0) for repeat in range(holdout.n_repeats)]
    with pytest.raises(ValueError, match='Unknown BeyondArena'):
        ba.get_task('iris')
    with pytest.raises(ValueError, match='protocol'):
        maternal.splits('half')


def test_units_number_splits_by_the_folds_of_their_dataset():
    holdout = next(task for task in ba.TASKS if task.n_folds == 1 and task.n_repeats > 4)
    assert bench.Unit(holdout.name, 'sklearn-tree-4', 4, 0, 'beyondarena').split_index == 4
    assert bench.Unit('maternal_health_risk', 'sklearn-tree-4', 2, 1, 'beyondarena').split_index == 7
    assert bench.Unit('maternal_health_risk', 'sklearn-tree-4', 2, 1).split_index == 7  # TabArena-v0.1
    units = bench.enumerate_units(['maternal_health_risk'], ['sklearn-tree-4'], 'core2k', 'beyondarena')
    assert len(units) == 20 and units[-1].split_name == 'r6f1' and units[-1].benchmark == 'beyondarena'


# ------------------------------------------------------------------- the loader

def _git_oid(data: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _container_files(n=60):
    """The four files of a small grouped dataset, as bytes, and the task row that describes them."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        'when': pd.date_range('2020-01-01', periods=n, freq='D', tz='UTC'),
        'x': rng.normal(size=n),
        'kind': pd.Categorical(rng.choice(['a', 'b'], n), categories=['a', 'b']),
        'patient': np.repeat(np.arange(n // 3), 3).astype(str),
        'label': pd.Categorical(np.where(np.arange(n) % 2 == 0, 'yes', 'no'), categories=['yes', 'no']),
    })
    frame.loc[[3, 7], 'when'] = pd.NaT
    first = np.flatnonzero(frame['patient'].astype(int) < n // 6)
    second = np.flatnonzero(frame['patient'].astype(int) >= n // 6)
    splits = {'0': {'0': [first.tolist(), second.tolist()], '1': [second.tolist(), first.tolist()]}}
    buffer = io.BytesIO()
    frame.to_parquet(buffer)
    files = {
        ba.TABLE_FILE: buffer.getvalue(),
        ba.DTYPES_FILE: json.dumps({name: str(dtype) for name, dtype in frame.dtypes.items()}).encode(),
        ba.TASK_FILE: json.dumps(dict(target_column_name='label', problem_type='binary_classification',
                                      objective_metric_name='roc_auc', group_on='patient', time_on=None)).encode(),
        ba.SPLITS_FILE: json.dumps(dict(splits=splits)).encode(),
    }
    task = ba.BeyondArenaTask(
        name='toy_grouped', tabarena_name='toy_grouped-000000000000', path='toy_grouped/0000-uuid',
        regime='grouped', problem_type='binary', metric='roc_auc', target='label', group_on=('patient',),
        time_on='', group_labels='per_sample', stratify_on='label', n_rows=n,
        n_features=3, n_classes=2, n_repeats=1, n_folds=2, core2k=1, max_train_rows=n // 2, n_text_columns=0,
        n_datetime_columns=1, table_sha256=hashlib.sha256(files[ba.TABLE_FILE]).hexdigest(),
        table_bytes=len(files[ba.TABLE_FILE]), dtypes_oid=_git_oid(files[ba.DTYPES_FILE]),
        task_oid=_git_oid(files[ba.TASK_FILE]), splits_oid=_git_oid(files[ba.SPLITS_FILE]))
    return task, files, splits


def _cached(root: Path):
    task, files, splits = _container_files()
    folder = root / ba.HF_REVISION[:12] / task.path
    folder.mkdir(parents=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return task, splits


def test_loader_reads_features_labels_and_published_splits(tmp_path):
    task, splits = _cached(tmp_path)
    data = bench.load_task(task, None, str(tmp_path))
    assert data.splits_source == 'beyondarena'
    assert list(data.X.columns) == ['when', 'x', 'kind']  # neither the target nor the group column
    assert data.class_names == ['no', 'yes'] and data.y[:2].tolist() == [1, 0]
    for fold in (0, 1):
        train, test = data.split(0, fold)
        assert train.tolist() == splits['0'][str(fold)][0] and test.tolist() == splits['0'][str(fold)][1]
    with pytest.raises(ValueError, match='no split r3f0'):
        data.split(3, 0)
    prepared = bench.prepare_split(data, 0, 0)
    assert prepared['preprocessing']['n_datetime'] == 1 and 'when__missing' in prepared['feature_names']
    assert np.isfinite(prepared['X_train']).all() and np.isfinite(prepared['X_test']).all()
    assert prepared['structure'] is None  # only the equal-time protocol divides the training fold
    assert data.groups[:4].tolist() == ['0', '0', '0', '1']  # the group column, kept out of the features
    structure = bench.prepare_split(data, 0, 0, structure=True)['structure']
    train = data.split(0, 0)[0]
    assert structure['group_labels'] == 'per_sample' and structure['stratify'] is True
    assert structure['groups'].tolist() == data.groups[train].tolist()


def test_loader_refuses_data_that_disagree_with_the_task_table(tmp_path):
    task, _ = _cached(tmp_path)
    with pytest.raises(ValueError, match='records'):
        bench.load_task(dataclasses.replace(task, n_features=4), None, str(tmp_path))
    with pytest.raises(ValueError, match='declares'):
        bench.load_task(dataclasses.replace(task, target='x'), None, str(tmp_path))
    with pytest.raises(ValueError, match='published splits only'):
        bench.load_task(task, 'local', str(tmp_path))
    with pytest.raises(ValueError, match='--benchmark beyondarena'):
        bench.load_task(tabarena_tasks.get_task('diabetes'), 'beyondarena')


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_downloads_are_kept_only_when_their_hash_matches(tmp_path, monkeypatch):
    task, files, _ = _container_files()
    served, asked = dict(files), []

    def urlopen(request, timeout=None):
        asked.append(request.full_url)
        return _Response(served[request.full_url.rsplit('/', 1)[-1]])

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    folder = bench.fetch_beyondarena_files(task, str(tmp_path / 'cache'))
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == files
    assert all(f'/resolve/{ba.HF_REVISION}/{task.path}/' in url for url in asked) and len(asked) == 4
    bench.fetch_beyondarena_files(task, str(tmp_path / 'cache'))
    assert len(asked) == 4  # kept: nothing is downloaded twice

    served[ba.TABLE_FILE] = files[ba.TABLE_FILE] + b'tampered'
    with pytest.raises(ValueError, match='hash'):
        bench.fetch_beyondarena_files(task, str(tmp_path / 'other'))
    left = tmp_path / 'other' / ba.HF_REVISION[:12] / task.path
    assert not (left / ba.TABLE_FILE).exists() and not any(path.name.startswith('.') for path in left.iterdir())


def test_cache_location_follows_the_argument_then_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('EX_FUZZY_BEYONDARENA_CACHE', str(tmp_path / 'env'))
    assert bench.beyondarena_cache() == tmp_path / 'env' / ba.HF_REVISION[:12]
    assert bench.beyondarena_cache(str(tmp_path / 'arg')) == tmp_path / 'arg' / ba.HF_REVISION[:12]


# -------------------------------------------------------------- dates as numbers

@pytest.mark.parametrize('tz', [None, 'Europe/Madrid'])
def test_dates_are_seconds_since_1970_and_keep_their_order(tz):
    when = pd.Series(pd.to_datetime(['2021-01-01 00:00', None, '2021-01-03 12:00', '2021-01-02 06:00']))
    if tz:
        when = when.dt.tz_localize(tz)
    train = pd.DataFrame({'when': when})
    preprocessor = bench.Preprocessor().fit(train)
    matrix = preprocessor.transform(train)
    assert preprocessor.feature_names_ == ['when', 'when__missing']
    first = pd.Timestamp('2021-01-01', tz=tz).timestamp()
    assert matrix[0, 0] == first and matrix[2, 0] == first + 2.5 * 86400
    assert matrix[1, 0] == np.median(matrix[[0, 2, 3], 0]) and matrix[:, 1].tolist() == [0, 1, 0, 0]
    later = pd.DataFrame({'when': pd.Series(pd.to_datetime(['2022-06-01'])).dt.tz_localize(tz)})
    assert preprocessor.transform(later)[0, 0] > matrix[:, 0].max()  # an unseen later date stays later


# ------------------------------------------------------------- runs and aggregation

def _synthetic(task, splits=None, cache_dir=None):
    rng = np.random.default_rng(task.n_rows)
    n = 90
    y = np.arange(n) % task.n_classes
    frame = pd.DataFrame({'signal': y + rng.normal(scale=0.3, size=n), 'noise': rng.normal(size=n)})
    return bench.TaskData(task, frame, y, [str(label) for label in range(task.n_classes)],
                          lambda repeat, fold: bench.local_split(y, repeat, fold), 'beyondarena')


def test_run_records_the_benchmark_split_and_regime(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, 'load_task', _synthetic)
    grouped = next(task for task in ba.TASKS if task.regime == 'grouped' and task.n_classes == 2)
    assert bench.main(['--benchmark', 'beyondarena', '--tasks', grouped.name, '--methods', 'sklearn-tree-4',
                       '--output-dir', str(tmp_path)]) == 0
    record = json.loads((tmp_path / grouped.name / 'sklearn-tree-4__r0f0.json').read_text())
    assert record['benchmark'] == 'beyondarena' and record['splits_source'] == 'beyondarena'
    assert record['tabarena_task_name'] == grouped.tabarena_name and record['split_regime'] == 'grouped'
    assert record['task_id'] is None and record['tabarena_split_index'] == 0 and record['status'] == 'ok'
    assert record['interpretability']['rule_form_agreement'] == 1.0


@pytest.mark.parametrize('arguments, message', [
    (['--benchmark', 'beyondarena', '--splits', 'local'], 'runs on'),
    (['--benchmark', 'beyondarena', '--splits', 'openml'], 'runs on'),
    (['--splits', 'beyondarena'], 'runs on'),
    (['--protocol', 'core2k'], 'protocols'),
])
def test_each_benchmark_keeps_its_own_protocols_and_splits(arguments, message, capsys):
    with pytest.raises(SystemExit):
        bench.main([*arguments, '--list-units'])
    assert message in capsys.readouterr().err


def test_listing_names_the_beyondarena_grid(capsys):
    assert bench.main(['--benchmark', 'beyondarena', '--protocol', 'core2k', '--tasks', 'maternal_health_risk',
                       '--methods', 'sklearn-tree-4', '--list-units']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 20 and lines[-1] == 'maternal_health_risk sklearn-tree-4 r6f1'
    assert bench.main(['--benchmark', 'beyondarena', '--list-tasks']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 98 and 'regime=' in lines[0] and 'splits_core2k=' in lines[0]


def _record(task, method, error, **changes):
    record = dict(status='ok', benchmark='beyondarena', task=task, method=method, repeat=0, fold=0, budget='stated',
                  splits_source='beyondarena', configuration={'c': 1}, environment={'packages': {}},
                  problem_type=ba.get_task(task).problem_type, metric_error=error, accuracy=1 - error,
                  balanced_accuracy=1 - error, log_loss=error, roc_auc=1 - error, fit_seconds=1.0,
                  predict_seconds=0.1, unclassified=0,
                  size=dict(n_rules=4, n_conditions=8, mean_rule_length=2.0, n_features_used=3, source='test',
                            reason=None, extra={}))
    record.update(changes)
    return record


def _write(directory, record):
    path = bench.Unit(record['task'], record['method'], 0, 0, 'beyondarena').path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def test_beyondarena_results_aggregate_on_their_official_splits(tmp_path):
    results, destination = tmp_path / 'results', tmp_path / 'summary.json'
    tasks = ['maternal_health_risk', 'blood_transfusion']
    for task in tasks:
        _write(results, _record(task, 'sklearn-tree-4', 0.2))
        _write(results, _record(task, 'sklearn-logreg', 0.1))
    arguments = ['--benchmark', 'beyondarena', '--results', str(results), '--output', str(destination),
                 '--tasks', *tasks, '--methods', 'sklearn-tree-4', 'sklearn-logreg']
    assert aggregate_tabarena.main(arguments) == 0  # no --allow-local-splits needed
    report = json.loads(destination.read_text())
    assert report['benchmark'] == 'beyondarena' and report['splits_source'] == report['official_splits'] == 'beyondarena'
    assert report['n_tasks_compared'] == 2 and report['summary']['sklearn-logreg']['mean_rank'] == 1.0
    assert ba.SOURCE == report['task_source']
    table = destination.with_suffix('.md').read_text()
    assert table.startswith('# BeyondArena classification tasks') and 'local seeded splits' not in table

    _write(results, _record('maternal_health_risk', 'sklearn-tree-4', 0.2, benchmark='tabarena-v0.1'))
    with pytest.raises(SystemExit):  # a TabArena-v0.1 result in a BeyondArena folder
        aggregate_tabarena.main(arguments)
