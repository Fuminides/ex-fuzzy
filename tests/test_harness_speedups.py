"""Tests for how the TabArena harness (``benchmarks/benchmark_tabarena.py``) handles a unit whose process dies, how it
prepares a split and how an isolated worker scans the grid.

Nothing here touches the network or runs a learner: the children of an isolated worker are ``main`` calls in this
process, with a fake search that dies, fails or returns on demand and a fake process id for each child.
"""
import contextlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / 'benchmarks'
sys.path.insert(0, str(BENCHMARKS))

import equal_time as et  # noqa: E402
import benchmark_tabarena as bench  # noqa: E402


# ----------------------------------------------------------------------------- a fake grid of isolated children

class _Died(BaseException):
    """The process ended with this exit code at that point, with no cleanup (a signal, a fault)."""

    def __init__(self, code):
        self.code = code


def _tiny_task(task, splits='openml', cache_dir=None):
    rng = np.random.default_rng(task.task_id)
    n = 60
    y = np.arange(n) % task.n_classes
    frame = pd.DataFrame({'signal': y + rng.normal(scale=0.3, size=n), 'noise': rng.normal(size=n)})
    return bench.TaskData(task, frame, y, [str(label) for label in range(task.n_classes)],
                          lambda repeat, fold: bench.local_split(y, repeat, fold), splits)


def _ok_record():
    return dict(metric='roc_auc', metric_value=0.5, accuracy=0.5, size=dict(n_rules=1),
                n_entries=dict(ok=1, cut=0, failed=0), search=dict(charged_seconds=0.0), used_fallback=False)


class Grid:
    """Units 'sklearn-tree' and 'sklearn-logreg' of two tasks (in that order), run by children that follow
    ``script[(task, method)]``: a list with one action for each time that unit is run (the last one repeats)."""

    ACTIONS = ('ok', 'kill', 'exit1', 'fitcut', 'unencodable', 'circular', 'partial-kill', 'ok-then-kill')

    def __init__(self, monkeypatch, output_dir, script=None, claim=True):
        self.output_dir, self.script, self.claim = output_dir, script or {}, claim
        self.runs, self.claims_seen, self.next_pid, self.last_action = [], [], 5000, None
        monkeypatch.setattr(bench, 'load_task', _tiny_task)
        monkeypatch.setattr(bench, 'environment', lambda: {})
        monkeypatch.setattr(bench, 'run_equal_time_unit', self.run_unit)
        self.alive, self.commands, self.hook = set(), [], None  # a fake process is alive while its call runs
        self.parent = 4000  # the isolated worker: alive throughout, the parent its children record in their claims
        self.alive.add(self.parent)
        monkeypatch.setattr(bench, '_alive', lambda pid: pid in self.alive)
        self.monkeypatch = monkeypatch

    def argv(self, extra=()):
        return ['--tasks', 'diabetes', 'credit-g', '--methods', 'sklearn-tree', 'sklearn-logreg', '--equal-time',
                '1', '--output-dir', str(self.output_dir), *(['--claim'] if self.claim else []), *extra]

    def action(self, unit):
        sequence = self.script.get((unit.task, unit.method), ['ok'])
        times = sum(run == (unit.task, unit.method) for run in self.runs)
        return sequence[min(times, len(sequence) - 1)]

    def run_unit(self, unit, *args, **kwargs):
        action = self.last_action = self.action(unit)
        claim = unit.claim_path(self.output_dir)
        self.claims_seen.append(json.loads(claim.read_text()).get('attempts', 0) if claim.exists() else None)
        self.runs.append((unit.task, unit.method))
        if self.hook:
            self.hook(unit)
        if action in ('kill', 'partial-kill'):
            if action == 'partial-kill':  # two entries of the search written, the process dies in the third
                path = unit.trajectory_path(self.output_dir)
                path.write_text(json.dumps(dict(index=0, status='ok')) + '\n' + json.dumps(dict(index=1, status='cut'))
                                + '\n{"index": 2, "sta')
            raise _Died(-9)
        if action == 'exit1':
            raise _Died(1)
        if action == 'fitcut':
            raise et.FitCut('cut after 3.0 s')
        record = _ok_record()
        if action == 'unencodable':
            record.update(selected={'configuration': {1, 2}}, path=Path('x'), weights=np.float32(0.25))
        if action == 'circular':
            record['loop'] = record
        return record

    def call(self, command):
        """A child process: ``main`` with a process id of its own, and the exit code Python would give it."""
        self.next_pid += 1
        pid = self.next_pid
        self.last_action = None
        self.commands.append(command)
        self.alive.add(pid)
        self.monkeypatch.setattr(os, 'getpid', lambda: pid)
        self.monkeypatch.setattr(os, 'getppid', lambda: self.parent)
        try:
            code = bench.main(command[3:])
            return -9 if self.last_action == 'ok-then-kill' else code  # ended after its result was written
        except _Died as died:
            return died.code
        except SystemExit as exit_:
            return exit_.code
        except BaseException:  # an exception that escapes main: Python exits with 1
            return 1
        finally:
            self.alive.discard(pid)
            self.monkeypatch.setattr(os, 'getpid', _REAL_GETPID)
            self.monkeypatch.setattr(os, 'getppid', _REAL_GETPPID)

    def results(self):
        found = {}
        for path in sorted(self.output_dir.glob('*/*.json')):
            found[(path.parent.name, path.name.split('__')[0])] = json.loads(path.read_text())
        return found

    def leftovers(self):
        """Claims, locks, staging files and trajectories: nothing of them stays once every unit has a result."""
        return sorted(path.name for path in self.output_dir.glob('*/.*'))


_REAL_GETPID = os.getpid
_REAL_GETPPID = os.getppid


@pytest.fixture
def grid(monkeypatch, tmp_path):
    return Grid(monkeypatch, tmp_path)


def _isolated(grid, extra=()):
    return bench.run_isolated(grid.argv(['--isolate', *extra]), grid.call)


UNITS = [('diabetes', 'sklearn-tree'), ('diabetes', 'sklearn-logreg'), ('credit-g', 'sklearn-tree'),
         ('credit-g', 'sklearn-logreg')]


def test_a_clean_grid_gives_each_unit_one_result_and_leaves_nothing(grid):
    assert _isolated(grid) == 0
    assert grid.runs == UNITS
    assert sorted(grid.results()) == sorted(UNITS) and all(r['status'] == 'ok' for r in grid.results().values())
    assert grid.leftovers() == []


@pytest.mark.parametrize('claim', [True, False])
def test_a_unit_whose_process_is_killed_is_run_once_more_and_then_the_worker_goes_on(monkeypatch, tmp_path, claim):
    grid = Grid(monkeypatch, tmp_path, {UNITS[1]: ['kill', 'ok']}, claim=claim)
    assert _isolated(grid) == 0  # the retry finished it: nothing failed
    assert grid.runs == [UNITS[0], UNITS[1], UNITS[1], UNITS[2], UNITS[3]]
    assert all(r['status'] == 'ok' for r in grid.results().values()) and len(grid.results()) == 4
    assert grid.leftovers() == []
    if claim:  # the retry was counted in the claim it took over
        assert grid.claims_seen[1:3] == [0, 1]


@pytest.mark.parametrize('claim', [True, False])
@pytest.mark.parametrize('action, how', [('kill', 'signal 9'), ('exit1', 'exit code 1'), ('circular', 'exit code 1'),
                                          ('partial-kill', 'signal 9')])
def test_a_unit_that_ends_its_process_twice_without_a_result_is_recorded_as_failed(monkeypatch, tmp_path, action, how,
                                                                                    claim):
    grid = Grid(monkeypatch, tmp_path, {UNITS[1]: [action]}, claim=claim)
    assert _isolated(grid) == 1  # a failure is reported, and the other units were run
    assert grid.runs == [UNITS[0], UNITS[1], UNITS[1], UNITS[2], UNITS[3]]
    results = grid.results()
    assert len(results) == 4 and [key for key, r in results.items() if r['status'] != 'ok'] == [UNITS[1]]
    failed = results[UNITS[1]]
    assert failed['status'] == 'failed' and 'UnitProcessDied' in failed['error'] and how in failed['error']
    assert failed['task'] == 'diabetes' and failed['method'] == 'sklearn-logreg' and failed['n_train'] > 0
    if action == 'partial-kill':  # the entries its trajectory file kept, without the line it died in
        assert failed['trajectory_partial'] == [dict(index=0, status='ok'), dict(index=1, status='cut')]
    assert grid.leftovers() == []


def test_a_unit_that_raises_fitcut_is_recorded_as_failed_by_its_own_process(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path, {UNITS[0]: ['fitcut']})
    assert _isolated(grid) == 1
    assert grid.runs == UNITS  # not run again: its process wrote the failure
    failed = grid.results()[UNITS[0]]
    assert failed['status'] == 'failed' and failed['error'].startswith('FitCut: cut after 3.0 s')
    assert 'UnitProcessDied' not in failed['error'] and 'FitCut' in failed['traceback']
    assert grid.leftovers() == []


def test_a_record_json_cannot_encode_is_written_as_text(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path, {UNITS[0]: ['unencodable']})
    assert _isolated(grid) == 0 and grid.runs == UNITS
    record = grid.results()[UNITS[0]]
    assert record['status'] == 'ok' and record['path'] == 'x' and record['weights'] == '0.25'
    assert record['selected']['configuration'] in ('{1, 2}', '{2, 1}')
    path = tmp_path / 'out' / 'record.json'
    bench.write_result(dict(set={3}, path=Path('a/b'), nested=[Path('c')]), path)
    assert json.loads(path.read_text()) == dict(set='{3}', path='a/b', nested=['c'])


def test_a_process_that_ends_after_writing_its_result_is_not_a_failure(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path, {UNITS[0]: ['ok-then-kill']})
    assert _isolated(grid) == 0 and grid.runs == UNITS
    assert grid.results()[UNITS[0]]['status'] == 'ok' and grid.leftovers() == []


def test_a_worker_stops_after_three_processes_in_a_row_end_without_a_result(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path, {unit: ['kill'] for unit in UNITS[:2]})
    assert _isolated(grid) == 1
    # the first unit twice (failed), then the second once: three in a row. Its claim stays, counted once.
    assert grid.runs == [UNITS[0], UNITS[0], UNITS[1]]
    assert sorted(grid.results()) == [UNITS[0]] and grid.results()[UNITS[0]]['status'] == 'failed'
    claim = json.loads(bench.Unit(*UNITS[1], 0, 0).claim_path(tmp_path).read_text())
    assert claim['attempts'] == 1
    # another worker takes the unit over, still counting its first death: one more death and it is failed
    grid.script[UNITS[1]] = ['kill']
    grid.script[UNITS[2]] = ['ok']
    grid.script[UNITS[3]] = ['ok']
    assert _isolated(grid) == 1
    assert grid.runs[3:] == [UNITS[1], UNITS[2], UNITS[3]]
    assert grid.results()[UNITS[1]]['status'] == 'failed' and len(grid.results()) == 4
    assert grid.leftovers() == []


def test_a_process_that_ends_before_taking_a_unit_does_not_loop_forever(monkeypatch, tmp_path):
    calls = []

    def call(command):
        calls.append(command)
        return -11

    assert bench.run_isolated(['--equal-time', '1', '--isolate', '--claim', '--output-dir', str(tmp_path)],
                              call) == 1
    assert len(calls) == 3


def test_a_stale_result_is_not_taken_for_the_new_one_when_a_failed_unit_is_retried(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path, {UNITS[0]: ['kill']})
    old = tmp_path / 'diabetes' / 'sklearn-tree__r0f0.json'
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps(dict(status='failed', error='an old failure')))
    assert _isolated(grid, ['--retry-failed']) == 1
    assert grid.runs[:2] == [UNITS[0], UNITS[0]]
    assert 'UnitProcessDied' in json.loads(old.read_text())['error']


def test_the_exit_code_of_a_missing_data_stop_still_ends_the_worker_at_once(monkeypatch, tmp_path):
    codes = iter([0, 2, 0])
    assert bench.run_isolated(['--isolate'], lambda command: next(codes)) == 2


def test_the_parent_leaves_a_unit_another_worker_holds_alone(tmp_path):
    unit = bench.Unit('diabetes', 'sklearn-tree', 0, 0)
    claim = unit.claim_path(tmp_path)
    claim.parent.mkdir(parents=True)
    claim.write_text(json.dumps(dict(host=platform.node(), pid=222, utc='x')))
    info = dict(pid=111, host=platform.node(), task='diabetes', method='sklearn-tree', split='r0f0', draw=0,
                result=str(unit.path(tmp_path)), result_mtime_ns=None, claim=str(claim),
                trajectory=str(unit.trajectory_path(tmp_path)), header=None)
    assert bench.settle_unit(info, -9, 1.0, {}) == 'left'
    assert json.loads(claim.read_text())['pid'] == 222 and not unit.path(tmp_path).exists()
    assert [path.name for path in claim.parent.iterdir()] == [claim.name]


# ------------------------------------------------------------------------------------ taking over a dead claim

@contextlib.contextmanager
def _as_process(monkeypatch, pid):
    monkeypatch.setattr(os, 'getpid', lambda: pid)
    try:
        yield
    finally:
        monkeypatch.setattr(os, 'getpid', _REAL_GETPID)


def _dead_claim(tmp_path, pid=111, **extra):
    unit = bench.Unit('diabetes', 'sklearn-tree', 0, 0)
    claim = unit.claim_path(tmp_path)
    claim.parent.mkdir(parents=True, exist_ok=True)
    claim.write_text(json.dumps(dict(host=platform.node(), pid=pid, utc='x', **extra)))
    return unit, claim


@pytest.mark.parametrize('settled, parent_alive, taken', [(False, True, False), (True, True, True), (False, False, True)])
def test_a_dead_childs_claim_is_left_to_its_living_parent_until_it_is_settled(monkeypatch, tmp_path, settled,
                                                                               parent_alive, taken):
    unit, claim = _dead_claim(tmp_path, parent=900, attempts=1, **(dict(settled=True) if settled else {}))
    monkeypatch.setattr(bench, '_alive', lambda pid: parent_alive and pid == 900)
    before = claim.read_text()
    with _as_process(monkeypatch, 333):
        assert bench.claim_unit(unit, tmp_path) == taken
    if taken:  # the count is carried over, and the new claim is nobody's to settle yet
        holder = json.loads(claim.read_text())
        assert holder['pid'] == 333 and holder['attempts'] == 1 and 'settled' not in holder and 'parent' not in holder
    else:
        assert claim.read_text() == before
    assert [path.name for path in claim.parent.iterdir()] == [claim.name]


def test_a_worker_that_meets_a_dead_childs_claim_before_its_parent_settles_it_does_not_run_the_unit(monkeypatch, tmp_path):
    # Another worker scans the unit between the death of the child and its parent's settling: it must leave the unit,
    # so that the parent counts the death, runs the unit once more, and records it as failed on the second death.
    grid = Grid(monkeypatch, tmp_path, {UNITS[1]: ['kill']})
    unit = bench.Unit(*UNITS[1], 0, 0)
    settle, tried = bench.settle_unit, []

    def settle_after_another_worker_looked(info, code, seconds, attempts):
        holder = json.loads(unit.claim_path(tmp_path).read_text())
        assert holder['parent'] == grid.parent and 'settled' not in holder  # the dead child's claim, not settled
        with _as_process(monkeypatch, 7777):
            tried.append(bench.claim_unit(unit, tmp_path))
        return settle(info, code, seconds, attempts)

    monkeypatch.setattr(bench, 'settle_unit', settle_after_another_worker_looked)
    assert _isolated(grid) == 1
    assert tried == [False, False]
    assert grid.runs == [UNITS[0], UNITS[1], UNITS[1], UNITS[2], UNITS[3]] and grid.claims_seen[1:3] == [0, 1]
    assert grid.results()[UNITS[1]]['status'] == 'failed' and grid.leftovers() == []


def test_two_workers_racing_for_one_dead_claim_leave_one_owner(monkeypatch, tmp_path):
    unit, claim = _dead_claim(tmp_path, attempts=1)
    alive, race = {222}, []

    def interleaved(pid):
        if pid == 111 and not race:
            race.append(pid)  # worker A has read the dead holder and is about to act: worker B goes first
            with _as_process(monkeypatch, 222):
                assert bench.claim_unit(unit, tmp_path)
        return pid in alive

    monkeypatch.setattr(bench, '_alive', interleaved)
    with _as_process(monkeypatch, 333):
        assert not bench.claim_unit(unit, tmp_path)  # A finds B's live claim under the lock and leaves it
    holder = json.loads(claim.read_text())
    assert holder['pid'] == 222 and holder['attempts'] == 1  # B's claim, with the count it took over
    assert [path.name for path in claim.parent.iterdir()] == [claim.name]  # no lock, no staging file


def test_a_takeover_puts_the_new_claim_in_place_at_once_and_removes_its_lock(monkeypatch, tmp_path):
    unit, claim = _dead_claim(tmp_path, attempts=2)
    monkeypatch.setattr(bench, '_alive', lambda pid: False)
    seen = []
    replace = os.replace

    def watching(source, target):
        seen.append(Path(target).exists())  # the claim is never absent: another worker cannot claim in a gap
        seen.append(claim.with_name(f'{claim.name}.takeover').exists())  # the lock is held while it moves
        replace(source, target)

    monkeypatch.setattr(os, 'replace', watching)
    with _as_process(monkeypatch, 444):
        assert bench.claim_unit(unit, tmp_path)
    assert seen == [True, True]
    assert json.loads(claim.read_text())['pid'] == 444 and json.loads(claim.read_text())['attempts'] == 2
    assert [path.name for path in claim.parent.iterdir()] == [claim.name]


def test_a_worker_that_does_not_get_the_lock_leaves_the_unit_alone(monkeypatch, tmp_path):
    unit, claim = _dead_claim(tmp_path)
    monkeypatch.setattr(bench, '_alive', lambda pid: False)
    lock = claim.with_name(f'{claim.name}.takeover')
    lock.write_text('')  # another worker is taking the claim over
    assert not bench.claim_unit(unit, tmp_path)
    assert json.loads(claim.read_text())['pid'] == 111 and lock.exists()  # not its lock: it stays
    old = lock.stat().st_mtime - 10 * bench.TAKEOVER_LOCK_STALE_SECONDS  # a lock whose holder died with it
    os.utime(lock, (old, old))
    assert not bench.claim_unit(unit, tmp_path) and not lock.exists()  # this attempt clears it
    assert bench.claim_unit(unit, tmp_path)  # the next one takes the unit
    assert [path.name for path in claim.parent.iterdir()] == [claim.name]


def test_the_lock_is_removed_when_the_takeover_fails(monkeypatch, tmp_path):
    unit, claim = _dead_claim(tmp_path)
    monkeypatch.setattr(bench, '_alive', lambda pid: False)

    def fail(source, target):
        raise OSError('disk full')

    monkeypatch.setattr(os, 'replace', fail)
    with pytest.raises(OSError, match='disk full'):
        bench.claim_unit(unit, tmp_path)
    assert [path.name for path in claim.parent.iterdir()] == [claim.name]
    assert json.loads(claim.read_text())['pid'] == 111  # the dead claim is still there to be taken later


# ------------------------------------------------------------------------------------------- preparing a split

def _slow_codes(column, levels):
    """The code of each row by one dictionary lookup per row: the definition the fast encoding must keep."""
    codes = {level: float(index) for index, level in enumerate(levels)}
    other = float(len(levels))
    return np.array([codes.get(value, other) for value in column.astype(object).tolist()], dtype=float)


def _categorical_columns():
    rng = np.random.default_rng(5)
    n = 300
    strings = pd.Series(rng.choice(['a', 'b', 'c', 'zz'], n).tolist(), dtype=object)
    strings[::7], strings[3::11], strings[5::13] = None, np.nan, pd.NA
    pool = [1, 1.0, True, 0, False, 2.0, 'x']  # a Python list: NumPy would turn it into strings
    mixed = pd.Series([pool[i] for i in rng.integers(0, len(pool), n)], dtype=object)
    ordered = pd.Series(pd.Categorical(rng.choice(['lo', 'mid', 'hi'], n), categories=['hi', 'mid', 'lo', 'none'],
                                       ordered=True))
    ordered[::9] = np.nan
    nullable = pd.Series(pd.array(rng.random(n) < 0.5, dtype='boolean'))
    nullable[::8] = pd.NA
    return dict(strings=strings, mixed=mixed, ordered=ordered, nullable=nullable,
                integers=pd.Series(pd.Categorical(rng.integers(0, 6, n))), flags=pd.Series(rng.random(n) < 0.3),
                nothing=pd.Series([None] * n, dtype=object))


@pytest.mark.parametrize('name', list(_categorical_columns()))
def test_level_codes_are_the_dictionary_lookup_of_every_row_with_missing_and_unseen_on_the_extra_code(name):
    column = _categorical_columns()[name]
    seen = column.iloc[:200]
    levels = sorted(seen.dropna().unique().tolist(), key=str)
    if isinstance(column.dtype, pd.CategoricalDtype):
        present = set(seen.dropna().unique().tolist())
        levels = [level for level in column.cat.categories.tolist() if level in present]
    for part in (seen, column.iloc[200:], column):  # the training rows, rows with levels it never saw, all
        fast = bench._level_codes(part, levels)
        assert fast.dtype == np.float64 and np.array_equal(fast, _slow_codes(part, levels))
    if name in ('strings', 'ordered', 'nullable', 'nothing'):  # columns with missing values: the extra code is used
        assert (bench._level_codes(column, levels) == len(levels)).any()


def test_the_extra_code_goes_to_missing_values_and_to_levels_the_training_fold_lacks():
    frame = pd.DataFrame({'c': pd.Series(['b', 'a', None, 'b', 'a'], dtype=object)})
    preprocessor = bench.Preprocessor().fit(frame)
    test = pd.DataFrame({'c': pd.Series(['a', 'b', 'new', None, np.nan], dtype=object)})
    assert preprocessor.transform(test).ravel().tolist() == [0.0, 1.0, 2.0, 2.0, 2.0]
    assert preprocessor.transform(frame).ravel().tolist() == [1.0, 0.0, 2.0, 1.0, 0.0]


def _preprocessing_frames():
    rng = np.random.default_rng(11)
    n = 200
    tiny = rng.normal(size=n) * 1e-300
    return pd.DataFrame({
        'plain': rng.normal(size=n), 'tiny': tiny, 'huge': rng.normal(size=n) * 1e300,
        'constant': np.full(n, 2.5), 'constant_int': np.full(n, 4), 'allnan': np.full(n, np.nan),
        'signed_zero': np.where(rng.random(n) < 0.5, 0.0, -0.0), 'infinite': np.where(rng.random(n) < 0.1, np.inf, 1.0),
        'both_infinite': np.where(rng.random(n) < 0.5, np.inf, -np.inf), 'only_infinite': np.full(n, np.inf),
        'missing_once': pd.Series([1.0] * (n - 1) + [np.nan]),
        'inf_pair_missing': pd.Series([np.inf, -np.inf] + [np.nan] * (n - 2)),
        'letters': pd.Series(rng.choice(list('abc'), n),
                                                                                      dtype=object),
        'one_letter': pd.Series(['q'] * n, dtype=object), 'letter_or_missing': pd.Series(
            ['q'] * (n - 2) + [None, None], dtype=object)})


@pytest.mark.filterwarnings('ignore:invalid value encountered')  # the median of both infinities
def test_columns_constant_in_the_training_fold_are_found_as_the_sorting_np_unique_finds_them():
    frame = _preprocessing_frames()
    preprocessor = bench.Preprocessor().fit(frame)
    matrix = preprocessor._encode(frame)[0]
    slow = np.array([np.unique(matrix[:, index]).size > 1 for index in range(matrix.shape[1])])
    assert np.array_equal(preprocessor.keep_, slow)
    dropped = set(preprocessor.dropped_constant_)
    # a column the median fills to one value is constant: only its missing-value indicator varies
    assert {'constant', 'constant_int', 'allnan', 'signed_zero', 'only_infinite', 'one_letter',
            'missing_once'} <= dropped
    # the median of both infinities is NaN: the column keeps two infinities and the NaN
    assert {'plain', 'tiny', 'huge', 'infinite', 'both_infinite', 'inf_pair_missing', 'inf_pair_missing__missing',
            'missing_once__missing', 'letters', 'letter_or_missing'}.isdisjoint(dropped)


@pytest.mark.filterwarnings('ignore:invalid value encountered')
def test_fit_transform_is_fit_then_transform_and_a_frame_without_rows_keeps_no_column():
    frame = _preprocessing_frames()
    together = bench.Preprocessor()
    expected = bench.Preprocessor().fit(frame)
    assert np.array_equal(together.fit_transform(frame), expected.transform(frame), equal_nan=True)
    assert together.feature_names_ == expected.feature_names_ and together.summary() == expected.summary()
    empty = bench.Preprocessor().fit(frame.iloc[:0])
    assert empty.feature_names_ == [] and empty.transform(frame).shape == (len(frame), 0)


def test_prepare_split_encodes_the_training_fold_once(monkeypatch):
    encoded = []
    encode = bench.Preprocessor._encode

    def counting(self, frame):
        encoded.append(len(frame))
        return encode(self, frame)

    monkeypatch.setattr(bench.Preprocessor, '_encode', counting)
    data = _tiny_task(bench.get_task('diabetes'))
    prepared = bench.prepare_split(data, 0, 0)
    train, test = data.split(0, 0)
    assert encoded == [len(train), len(test)]
    assert prepared['X_train'].shape[0] == len(train) and prepared['X_test'].shape[0] == len(test)


# ------------------------------------------------------------------------------------ where a child looks for a unit

def _finish(grid, unit_key, status='ok'):
    unit = bench.Unit(*unit_key, 0, 0)
    unit.path(grid.output_dir).parent.mkdir(parents=True, exist_ok=True)
    unit.path(grid.output_dir).write_text(json.dumps(dict(status=status)))


def _watching_has_result(monkeypatch):
    """The units a child looks at, in order (a unit it claims is looked at again once claimed: not counted twice)."""
    looked = []
    real = bench.has_result

    def has_result(unit, output_dir, retry_failed=False):
        if not looked or looked[-1] != (unit.task, unit.method):
            looked.append((unit.task, unit.method))
        return real(unit, output_dir, retry_failed)

    monkeypatch.setattr(bench, 'has_result', has_result)
    return looked


def test_the_order_of_the_listed_units_does_not_depend_on_where_a_child_starts(capsys):
    grid = ['--tasks', 'diabetes', 'credit-g', '--methods', 'sklearn-tree', 'sklearn-logreg', '--equal-time', '1',
            '--list-units']
    assert bench.main(grid) == 0
    listed = capsys.readouterr().out.splitlines()
    assert listed == [f'{task} {method} r0f0' for task, method in UNITS]
    assert bench.main(grid + ['--start-at', '3']) == 0
    assert capsys.readouterr().out.splitlines() == listed
    with pytest.raises(SystemExit):
        bench.main(grid + ['--start-at', '-1'])


def test_a_child_looks_from_where_it_is_told_and_names_the_units_by_their_place_in_the_grid(monkeypatch, tmp_path,
                                                                                            capsys):
    grid = Grid(monkeypatch, tmp_path)
    looked = _watching_has_result(monkeypatch)
    for key in UNITS[:2]:
        _finish(grid, key)
    assert bench.main(grid.argv(['--max-units', '1', '--start-at', '2'])) == 0
    assert looked == [UNITS[2]] and grid.runs == [UNITS[2]]  # not a look at the units before it
    assert capsys.readouterr().out.startswith('[3/4] credit-g sklearn-tree')
    looked.clear()
    assert bench.main(grid.argv(['--max-units', '1'])) == 0
    assert looked == [UNITS[0], UNITS[1], UNITS[2], UNITS[3]] and grid.runs[-1] == UNITS[3]


def test_a_child_that_finds_nothing_from_its_place_looks_from_the_first_unit_for_what_a_dead_worker_left(
        monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path)
    looked = _watching_has_result(monkeypatch)
    for key in (UNITS[0], UNITS[2], UNITS[3]):
        _finish(grid, key)
    left = bench.Unit(*UNITS[1], 0, 0).claim_path(tmp_path)  # a worker died holding the second unit
    left.parent.mkdir(parents=True, exist_ok=True)
    left.write_text(json.dumps(dict(host=platform.node(), pid=1, utc='x')))
    assert bench.main(grid.argv(['--max-units', '1', '--start-at', '2'])) == 0
    assert looked == [UNITS[2], UNITS[3], UNITS[0], UNITS[1]] and grid.runs == [UNITS[1]]
    assert grid.leftovers() == []
    looked.clear()  # and nothing is left: exit with NOTHING_LEFT only after both looks
    assert bench.main(grid.argv(['--max-units', '1', '--start-at', '3'])) == bench.NOTHING_LEFT
    assert looked == [UNITS[3], UNITS[0], UNITS[1], UNITS[2], UNITS[3]]


def test_the_parent_passes_on_the_place_where_its_last_unit_was_found(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path, {UNITS[1]: ['kill', 'ok']})
    assert _isolated(grid) == 0
    places = [command[command.index('--start-at') + 1] if '--start-at' in command else None
              for command in grid.commands]
    # nothing before the first unit; then each child starts at the unit its parent's last one took,
    # the killed unit's retry included (it is found again, from the place it was left at)
    assert grid.runs == [UNITS[0], UNITS[1], UNITS[1], UNITS[2], UNITS[3]]
    assert places == [None, '0', '1', '1', '2', '3']


def test_two_workers_sharing_a_grid_run_every_unit_exactly_once(monkeypatch, tmp_path):
    grid = Grid(monkeypatch, tmp_path)
    second = []

    def other_worker(unit):  # while this worker's child holds the second unit, another worker takes the grid
        if unit == bench.Unit(*UNITS[1], 0, 0) and not second:
            second.append(_isolated(grid))

    grid.hook = other_worker
    assert _isolated(grid) == 0
    assert second == [0] and sorted(grid.runs) == sorted(UNITS) and len(grid.runs) == len(UNITS)
    assert grid.runs == [UNITS[0], UNITS[1], UNITS[2], UNITS[3]]  # the second worker ran the units after the second
    assert all(result['status'] == 'ok' for result in grid.results().values()) and len(grid.results()) == 4
    assert grid.leftovers() == []
