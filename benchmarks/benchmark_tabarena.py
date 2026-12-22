"""Measure Ex-Fuzzy and interpretable baselines on the TabArena classification tasks.

The question is what a model you can read costs. TabArena's published leaderboard
gives the state of the art on these tasks, but it records no model size, so the
interpretable baselines are rerun here, on TabArena's own splits and with its
metric, with the size of every fitted model next to its score.

Two benchmarks of the TabArena code base can be run (``--benchmark``):
``tabarena-v0.1`` (the default, ``tabarena_tasks.py``: 38 tasks, data and splits
from OpenML) and ``beyondarena`` (``beyondarena_tasks.py``: 98 tasks, data and
official splits from the Hugging Face dataset ``TabArena/BeyondArena``, pinned to a
revision and checked against the file hashes in ``beyondarena_tasks.csv``). Their
results go to separate folders, ``benchmarks/results/tabarena/`` and
``benchmarks/results/beyondarena/``.

The unit of work is one ``(task, method, repeat, fold)``. Each unit writes one JSON
file under ``benchmarks/results/tabarena/<task>/`` and a unit that already has a
file is skipped, so a run can be stopped, resumed and spread over several
processes (``--tasks``, ``--methods``, ``--shard i/n``). One line starting with
``[k/N]`` is printed per finished unit. Aggregate with
``benchmarks/aggregate_tabarena.py``.

Protocol of TabArena-v0.1 (see ``tabarena_tasks.py`` for the sources): the 38
classification tasks of OpenML suite 457; the stratified 3-fold cross-validation
that each OpenML task defines, 10 repeats under 2,500 rows and 3 above
(``--protocol full``), or the first split of every task (``--protocol lite``, the
default, which is TabArena-Lite). BeyondArena: the splits its curators publish per
dataset, IID, temporal or grouped, with ``lite`` (the first split), ``core2k`` (the
splits of its leaderboard) and ``full``. Both use ROC AUC on binary tasks and
log-loss on multiclass ones; accuracy, balanced accuracy, log-loss and ROC AUC are
recorded for every unit.

Preprocessing is the same for every method and is fitted on the training fold
only (:class:`Preprocessor`): numeric columns take the training median where a
value is missing, plus a 0/1 indicator column when the training fold has missing
values in that column; categorical columns become the integer codes of their
levels, in the order the dataset declares them, with one extra code shared by
missing values and levels the training fold never saw; dates and times become
seconds since 1970 and are then numeric columns; columns that are constant in the
training fold are dropped. Text columns (9 BeyondArena datasets) are read as
categorical columns like any other string: no method here reads text. Every method receives that one numeric matrix
and nothing else: no categorical mask is passed on, so the Ex-Fuzzy learners
decide by their own defaults which columns to treat as categorical, as in the
KEEL benchmark. Logistic regression standardizes inside its own pipeline.

Nothing is tuned per task. The Ex-Fuzzy learners use the configurations and
budgets of ``benchmark_keel.py``, imported from it; the baselines use their
library defaults, except the size-capped decision trees, whose cap is the point,
and RuleFit, which predicts with its rules alone (``include_linear=False``) so
that it is a rule model. Explainable Boosting Machine, RuleFit, FIGS,
hierarchical shrinkage trees, boosted rules and RIPPER need optional packages
(``interpret``, ``imodels``, ``wittgenstein``) and are skipped with a message
when those are missing.

Every model with a rule form (``ex_fuzzy.rule_import.as_rule_classifier``,
binary-only learners through their one-vs-rest combination) also gets the
evaluation protocol's ``rule_report`` on its training and test folds, the
evidence of each rule (``rule_evidence``: naive on the training fold, valid on
the test fold), and its rule form stored under ``<task>/rules/``: see
:func:`attach_interpretability_report`.

Null draws (``--null-draws B``): every unit is also run B times on shuffled
training labels, with everything else unchanged, the learner's seed included;
they go to ``<task>/null/`` and are never aggregated as scores. They calibrate
the rules' training evidence for the search that chose them
(``ex_fuzzy.rule_protocol.calibrated_p_values``). Shuffling assumes exchangeable
rows, so tasks whose split is temporal or grouped get none.

Equal-time protocol (``--equal-time T``, see ``equal_time.py``): every learner of
:data:`EQUAL_TIME_REGISTRY` (one per family, its size a searched setting; no black
boxes) gets T charged seconds per split, the time of its fits and of scoring a
validation part, on one thread. The training fold is split 80/20 once and nothing
is refit. One-shot learners search at random, the default first, until T has passed
and at least ``--min-configs`` (26) configurations are done, or ``--max-configs``
(200), or the hard cap (``--hard-cap``, 4 T); a single fit longer than T is cut. A
learner that stops itself (EBM, Mine+Search) is told the time left less a reserve of
5% of T, so that a fit started within T returns within it; the one configuration
this shortens is fitted again under its own limit for the TabArena column. The
genetic learner spends T on one search whose incumbents give every shorter budget,
then tunes the default and 25 random configurations at its stated budget. A result
holds the whole trajectory (every configuration's time, validation and test scores
and size), the model chosen within T at the top level (or the class frequencies when
nothing finished: ``used_fallback``), the choices at shorter budgets and among the
first 26 configurations (the TabArena column), and reports and rule forms of those.
Results go to ``benchmarks/results/<benchmark>-equal-time/``. The inner split
follows the task's regime as TabArena's holdout does: stratified on IID tasks, the
latest fifth in time on temporal ones, group-disjoint on grouped ones. Run several workers
with ``--claim`` on one output directory, so that every unit runs once and the
load stays the same to the end: T holds only on the machine and at the load it
was set at. Give each worker ``--isolate``, so that every unit runs in a fresh
process: a process that has run one unit can run the next more slowly (the genetic
learner ran 1.13-1.16x slower on heloc after a Bioresponse search in the same
process, with nothing else running), and every result records how many units its
process ran before it (``units_before_in_process``).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import sys
import threading
import time
import traceback
from typing import Callable
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The checkout this file belongs to is what is measured, whatever ex_fuzzy is installed, as in the tests.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import benchmark_keel as keel  # noqa: E402
import equal_time as et  # noqa: E402
import beyondarena_tasks  # noqa: E402
from beyondarena_tasks import BeyondArenaTask  # noqa: E402
import tabarena_tasks  # noqa: E402
from tabarena_tasks import FOLDS, PROTOCOLS, TASKS, TabArenaTask, get_task  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
#: The task table of each benchmark: a module with TASKS, get_task, PROTOCOLS, SOURCE and RETRIEVED.
BENCHMARKS = {'tabarena-v0.1': tabarena_tasks, 'beyondarena': beyondarena_tasks}
DEFAULT_BENCHMARK = 'tabarena-v0.1'
#: The split source each benchmark publishes: results on it can be set next to its leaderboard split by split.
OFFICIAL_SPLITS = {'tabarena-v0.1': 'openml', 'beyondarena': 'beyondarena'}
DEFAULT_OUTPUTS = {'tabarena-v0.1': ROOT / 'benchmarks' / 'results' / 'tabarena',
                   'beyondarena': ROOT / 'benchmarks' / 'results' / 'beyondarena'}
DEFAULT_OUTPUT = DEFAULT_OUTPUTS[DEFAULT_BENCHMARK]
#: Results of the equal-time protocol (``--equal-time``) go to their own folders.
EQUAL_TIME_OUTPUTS = {'tabarena-v0.1': ROOT / 'benchmarks' / 'results' / 'tabarena-equal-time',
                      'beyondarena': ROOT / 'benchmarks' / 'results' / 'beyondarena-equal-time'}
#: Default hard cap of an equal-time search, in budgets: it stops there with whatever it has done.
HARD_CAP_BUDGETS = 4
#: Exit code of a run with ``--max-units`` that found no unit left to run.
NOTHING_LEFT = 3
ALL_PROTOCOLS = tuple(dict.fromkeys(name for module in BENCHMARKS.values() for name in module.PROTOCOLS))

#: Leaf counts of the size-capped decision trees.
TREE_SIZES = (4, 8, 16, 32)
#: Leaves of the tree inside imodels' HSTreeClassifier: its default.
HSTREE_LEAVES = 20
#: Genetic search budget of ``--smoke``. It only proves that the harness runs:
#: results made with it are marked and the aggregation leaves them out.
SMOKE_GA_SEARCH = dict(n_gen=5, pop_size=20, patience=5, min_delta=1e-4)
SIZE_KEYS = ('n_rules', 'n_conditions', 'mean_rule_length', 'n_features_used')
#: Largest firing matrix (training samples x rules) the interpretability report
#: computes, 256 MB of float64; a larger model is reported on a subsample.
REPORT_MAX_ENTRIES = 2 ** 25
#: Fewest training samples a subsampled report uses; a model with more rules
#: than ``REPORT_MAX_ENTRIES`` allows for them gets no report.
REPORT_MIN_SAMPLES = 500
#: Most rules the report lists one by one; a larger model keeps the summary.
REPORT_MAX_RULE_ROWS = 1000
#: Most samples of a fold that the rule evidence (``ex_fuzzy.rule_protocol.rule_evidence``) reads. A larger
#: fold is read on a seeded subsample of this size that depends on the fold and the seed only, never on the
#: model, so a fit and its refits on shuffled labels are tested on the same samples.
EVIDENCE_MAX_SAMPLES = 50_000
#: Permutations of the Monte Carlo test of fuzzy rules in the rule evidence.
EVIDENCE_PERMUTATIONS = 1999
#: Split regimes on which labels may be shuffled: rows are exchangeable only when the split is IID. The
#: temporal and grouped BeyondArena tasks get no null draws.
NULL_REGIMES = ('iid',)
SPLIT_SOURCES = ('openml', 'beyondarena', 'local')


# --------------------------------------------------------------------------- tasks

def benchmark_tasks(benchmark: str):
    """The task table of a benchmark."""
    try:
        return BENCHMARKS[benchmark]
    except KeyError:
        raise ValueError(f'Unknown benchmark {benchmark!r}; use one of {list(BENCHMARKS)}.') from None


@dataclass
class TaskData:
    """One task in memory: raw columns, labels as ``0..k-1`` and its splits."""

    task: TabArenaTask
    X: 'pd.DataFrame'  # noqa: F821
    y: np.ndarray
    class_names: list
    #: ``(repeat, fold) -> (train indices, test indices)``.
    split: Callable[[int, int], tuple]
    splits_source: str
    #: Every row's group on a grouped task (its group column(s), which are not features), else None.
    groups: np.ndarray | None = None


def local_split(y: np.ndarray, repeat: int, fold: int, seed: int = 0) -> tuple:
    """A seeded stratified 3-fold split that stands in for the OpenML one.

    It is not TabArena's split: a result made with it cannot be set next to the
    leaderboard split by split, only as a task mean under the same scheme.
    """
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed + repeat)
    return list(splitter.split(np.zeros(len(y)), y))[fold]


def load_task(task, splits: str | None = None, cache_dir: str | None = None) -> TaskData:
    """Download (or read from the cache) one task.

    Args:
        task: the task to load, of TabArena-v0.1 or of BeyondArena.
        splits: TabArena-v0.1: ``'openml'`` (the default) for the task's own splits,
            the ones TabArena uses, or ``'local'`` for :func:`local_split`.
            BeyondArena: only its published splits, ``'beyondarena'``.
        cache_dir: OpenML's cache directory (OpenML's default, ``~/.openml``, when
            None) or the folder of the BeyondArena files (:func:`beyondarena_cache`).
            It must stay outside the repository.
    """
    if isinstance(task, BeyondArenaTask):
        if splits not in (None, 'beyondarena'):
            raise ValueError(f'BeyondArena is run on its published splits only, not {splits!r}: they are '
                             'temporal or grouped on some datasets, which a shuffled split would break.')
        return load_beyondarena_task(task, cache_dir)
    splits = splits or 'openml'
    if splits == 'beyondarena':
        raise ValueError('The BeyondArena splits belong to the BeyondArena tasks (--benchmark beyondarena).')
    try:
        import openml
    except ImportError as error:
        raise ImportError('The TabArena tasks are read through OpenML: pip install openml') from error
    if splits not in SPLIT_SOURCES:
        raise ValueError(f'Unknown split source {splits!r}; use one of {list(SPLIT_SOURCES)}.')
    cache_dir = cache_dir or os.environ.get('EX_FUZZY_OPENML_CACHE')
    if cache_dir:
        openml.config.set_root_cache_directory(str(Path(cache_dir).expanduser()))

    openml_task = openml.tasks.get_task(task.task_id, download_splits=False)
    frame, target, _, _ = openml_task.get_dataset().get_data(target=openml_task.target_name,
                                                             dataset_format='dataframe')
    class_names = sorted(target.dropna().unique().tolist(), key=str)
    lookup = {label: index for index, label in enumerate(class_names)}
    y = np.array([lookup[label] for label in target.tolist()], dtype=int)
    if frame.shape != (task.n_rows, task.n_features) or len(class_names) != task.n_classes:
        raise ValueError(f'{task.name}: OpenML returned {frame.shape[0]} rows, {frame.shape[1]} features and '
                         f'{len(class_names)} classes; tabarena_tasks.py records {task.n_rows}, '
                         f'{task.n_features} and {task.n_classes}.')

    if splits == 'local':
        def split(repeat: int, fold: int) -> tuple:
            return local_split(y, repeat, fold)
    else:
        def split(repeat: int, fold: int) -> tuple:
            try:
                return openml_task.get_train_test_split_indices(fold=fold, repeat=repeat)
            except Exception as error:
                raise RuntimeError(
                    f'Could not get the OpenML splits of task {task.task_id} ({task.name}): '
                    f'{type(error).__name__}: {error}. They are what makes a result comparable with '
                    'TabArena split by split, so nothing replaces them silently; retry later, or pass '
                    '--splits local to run on seeded local splits that are marked as such.') from error
    return TaskData(task, frame.reset_index(drop=True), y, [str(name) for name in class_names], split, splits)


def beyondarena_cache(cache_dir: str | None = None) -> Path:
    """Where the BeyondArena files are kept: ``cache_dir``, ``EX_FUZZY_BEYONDARENA_CACHE`` or
    ``~/.cache/ex_fuzzy/beyondarena``, in a folder named after the pinned revision."""
    root = cache_dir or os.environ.get('EX_FUZZY_BEYONDARENA_CACHE') or Path.home() / '.cache' / 'ex_fuzzy' / 'beyondarena'
    return Path(root).expanduser() / beyondarena_tasks.HF_REVISION[:12]


def _file_digest(path: Path, kind: str) -> str:
    """``'sha256'``: the hash Hugging Face keeps for a large file; ``'git'``: the git blob id of a small one."""
    import hashlib

    digest = hashlib.sha256() if kind == 'sha256' else hashlib.sha1(b'blob %d\0' % path.stat().st_size)
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_beyondarena_files(task: BeyondArenaTask, cache_dir: str | None = None) -> Path:
    """The folder of one dataset's files, downloaded once at the pinned revision.

    A file is kept only when its hash is the one in the task table, so a file in the
    cache is the published one; a download that does not match raises.
    """
    import urllib.request

    folder = beyondarena_cache(cache_dir) / task.path
    expected = {beyondarena_tasks.TABLE_FILE: ('sha256', task.table_sha256),
                beyondarena_tasks.DTYPES_FILE: ('git', task.dtypes_oid),
                beyondarena_tasks.TASK_FILE: ('git', task.task_oid),
                beyondarena_tasks.SPLITS_FILE: ('git', task.splits_oid)}
    for name, (kind, digest) in expected.items():
        target = folder / name
        if target.exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        url = (f'https://huggingface.co/datasets/{beyondarena_tasks.HF_REPO}/resolve/'
               f'{beyondarena_tasks.HF_REVISION}/{task.path}/{name}')
        staging = target.with_name(f'.{name}.{os.getpid()}')
        request = urllib.request.Request(url, headers={'User-Agent': 'ex-fuzzy-benchmark'})
        try:
            with urllib.request.urlopen(request, timeout=300) as response, open(staging, 'wb') as handle:
                for block in iter(lambda: response.read(1 << 20), b''):
                    handle.write(block)
            found = _file_digest(staging, kind)
            if found != digest:
                raise ValueError(f'{task.name}: {name} from {url} has hash {found}, the task table expects '
                                 f'{digest}.')
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
    return folder


def load_beyondarena_task(task: BeyondArenaTask, cache_dir: str | None = None) -> TaskData:
    """One BeyondArena dataset with its published splits.

    The features are every column but the target and the group column(s); the
    labels are the target's values, sorted by their text, as ``0..k-1``.
    """
    import pandas as pd

    folder = fetch_beyondarena_files(task, cache_dir)
    frame = pd.read_parquet(folder / beyondarena_tasks.TABLE_FILE)
    declared = json.loads((folder / beyondarena_tasks.TASK_FILE).read_text())
    group_on = declared.get('group_on') or []
    group_on = (group_on,) if isinstance(group_on, str) else tuple(group_on)
    if declared['target_column_name'] != task.target or group_on != task.group_on:
        raise ValueError(f'{task.name}: the task file declares target {declared["target_column_name"]!r} and '
                         f'groups {group_on}; beyondarena_tasks.csv records {task.target!r} and {task.group_on}.')
    target = frame[task.target]
    if target.isna().any():
        raise ValueError(f'{task.name}: {int(target.isna().sum())} rows have no label.')
    class_names = sorted(target.unique().tolist(), key=str)
    lookup = {label: index for index, label in enumerate(class_names)}
    y = np.array([lookup[label] for label in target.tolist()], dtype=int)
    X = frame.drop(columns=[task.target, *task.group_on]).reset_index(drop=True)
    groups = None
    if task.group_on:
        values = frame[list(task.group_on)]
        if values.isna().any().any():
            raise ValueError(f'{task.name}: rows without a group in {task.group_on}.')
        groups = values.astype(str).agg('_'.join, axis=1).to_numpy()
    if task.time_on and task.time_on not in X.columns:
        raise ValueError(f'{task.name}: the time column {task.time_on!r} is not among the features.')
    if X.shape != (task.n_rows, task.n_features) or len(class_names) != task.n_classes:
        raise ValueError(f'{task.name}: the table has {X.shape[0]} rows, {X.shape[1]} features and '
                         f'{len(class_names)} classes; beyondarena_tasks.csv records {task.n_rows}, '
                         f'{task.n_features} and {task.n_classes}.')
    published = json.loads((folder / beyondarena_tasks.SPLITS_FILE).read_text())['splits']
    indices = {(int(repeat), int(fold)): (np.asarray(pair[0], dtype=np.int64), np.asarray(pair[1], dtype=np.int64))
               for repeat, folds in published.items() for fold, pair in folds.items()}
    del published
    if len(indices) != task.n_repeats * task.n_folds:
        raise ValueError(f'{task.name}: {len(indices)} published splits, not {task.n_repeats} x {task.n_folds}.')

    def split(repeat: int, fold: int) -> tuple:
        try:
            return indices[repeat, fold]
        except KeyError:
            raise ValueError(f'{task.name} has no split r{repeat}f{fold}.') from None

    return TaskData(task, X, y, [str(name) for name in class_names], split, 'beyondarena', groups=groups)


# ------------------------------------------------------------------- preprocessing

def _is_numeric(column) -> bool:
    import pandas as pd

    dtype = column.dtype
    return (pd.api.types.is_datetime64_any_dtype(dtype)
            or (pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)))


def _numeric_values(column) -> np.ndarray:
    """A numeric column as floats with NaN where missing; dates and times as seconds since 1970."""
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        if getattr(column.dt, 'tz', None) is not None:
            column = column.dt.tz_convert('UTC').dt.tz_localize(None)
        stamps = column.to_numpy(dtype='datetime64[ns]')
        values = stamps.astype('datetime64[ns]').astype(np.int64).astype(float) / 1e9
        values[np.isnat(stamps)] = np.nan
        return values
    return column.to_numpy(dtype=float, na_value=np.nan)


def _level_codes(column, levels: list) -> np.ndarray:
    """The code of each value of a categorical column: its level's position in ``levels``, and ``len(levels)``
    for a missing value or a level not in ``levels``.

    The Python dictionary lookup (which is how a level matches a value: 1, 1.0 and True are one level) is done
    once for each distinct value of the column, not for each row. ``pd.factorize`` finds the distinct values with
    the same hash and equality, and gives every missing value (NaN, None, NA, NaT) the code -1, which indexes
    the last entry of the table.
    """
    import pandas as pd

    positions = {level: float(index) for index, level in enumerate(levels)}
    other = float(len(levels))
    rows, distinct = pd.factorize(column.astype(object).to_numpy())
    table = np.array([positions.get(value, other) for value in distinct.tolist()] + [other], dtype=float)
    return table[rows]


class Preprocessor:
    """The one preprocessing every method shares, fitted on a training fold.

    Numeric columns: missing values take the training median; a column with
    missing values in the training fold also gets a ``<name>__missing`` 0/1 column.
    Dates and times are numeric columns of seconds since 1970 (UTC when the column
    has a time zone), so a later test date stays later than the training ones.
    Other columns (categories, strings, booleans): integer codes of the levels
    seen in the training fold, in the declared order of a pandas categorical and
    in sorted order otherwise; missing values and unseen levels share one extra
    code after the last level. Columns constant in the training fold are dropped.
    """

    def fit(self, frame) -> 'Preprocessor':
        self._fit(frame)
        return self

    def fit_transform(self, frame) -> np.ndarray:
        """``fit(frame).transform(frame)``, encoding the frame once."""
        return self._fit(frame)[:, self.keep_]

    def _fit(self, frame) -> np.ndarray:
        """Fit on ``frame``; the encoded matrix of all its columns, before the constant ones are dropped."""
        import pandas as pd

        self.columns_ = []
        for name in frame.columns:
            column = frame[name]
            if _is_numeric(column):
                values = _numeric_values(column)
                present = values[~np.isnan(values)]
                median = float(np.median(present)) if present.size else 0.0
                self.columns_.append(dict(name=str(name), source=name, kind='numeric', median=median,
                                          indicator=bool(np.isnan(values).any()),
                                          datetime=bool(pd.api.types.is_datetime64_any_dtype(column.dtype))))
            else:
                if isinstance(column.dtype, pd.CategoricalDtype):
                    seen = set(column.dropna().unique().tolist())
                    levels = [level for level in column.cat.categories.tolist() if level in seen]
                else:
                    levels = sorted(column.dropna().unique().tolist(), key=str)
                self.columns_.append(dict(name=str(name), source=name, kind='categorical', levels=levels))
        matrix, names, categorical = self._encode(frame)
        # min != max is "more than one distinct value", as the sorting np.unique counted them (-0.0 and 0.0 are
        # one value in both). A NaN can only come from the median of a column holding both infinities: such a
        # column has two distinct values, and NaN != NaN keeps it, as it is kept there.
        keep = (matrix.min(axis=0) != matrix.max(axis=0)) if len(matrix) else np.zeros(matrix.shape[1], dtype=bool)
        self.keep_ = keep
        self.feature_names_ = [name for name, kept in zip(names, keep) if kept]
        self.categorical_ = np.array([flag for flag, kept in zip(categorical, keep) if kept], dtype=bool)
        self.dropped_constant_ = [name for name, kept in zip(names, keep) if not kept]
        return matrix

    def _encode(self, frame) -> tuple:
        blocks, names, categorical = [], [], []
        for spec in self.columns_:
            column = frame[spec['source']]
            if spec['kind'] == 'numeric':
                values = _numeric_values(column)
                missing = np.isnan(values)
                blocks.append(np.where(missing, spec['median'], values))
                names.append(spec['name'])
                categorical.append(False)
                if spec['indicator']:
                    blocks.append(missing.astype(float))
                    names.append(f'{spec["name"]}__missing')
                    categorical.append(True)
            else:
                blocks.append(_level_codes(column, spec['levels']))
                names.append(spec['name'])
                categorical.append(True)
        matrix = np.column_stack(blocks) if blocks else np.zeros((len(frame), 0))
        return matrix, names, categorical

    def transform(self, frame) -> np.ndarray:
        return self._encode(frame)[0][:, self.keep_]

    def summary(self) -> dict:
        return dict(n_columns_in=len(self.columns_), n_features_out=len(self.feature_names_),
                    n_categorical=int(sum(spec['kind'] == 'categorical' for spec in self.columns_)),
                    n_missing_indicators=int(sum(spec.get('indicator', False) for spec in self.columns_)),
                    n_datetime=int(sum(spec.get('datetime', False) for spec in self.columns_)),
                    dropped_constant=list(self.dropped_constant_))


# ----------------------------------------------------------------------- model size

def no_rule_form(reason: str, **extra) -> dict:
    """The size record of a model that is not a set of rules: nulls and why."""
    return dict({key: None for key in SIZE_KEYS}, source=None, reason=reason, extra=extra)


def _size(n_rules: int, n_conditions: int, n_features_used: int, source: str, **extra) -> dict:
    return dict(n_rules=int(n_rules), n_conditions=int(n_conditions),
                mean_rule_length=float(n_conditions / n_rules) if n_rules else 0.0,
                n_features_used=int(n_features_used), source=source, reason=None, extra=extra)


def _tree_views(model) -> list:
    """``(is_leaf, left, right, feature, threshold)`` arrays of every tree of a scikit-learn tree model."""
    def of_tree(tree) -> tuple:
        return (tree.children_left == tree.children_right, tree.children_left, tree.children_right,
                tree.feature, tree.threshold)

    if hasattr(model, 'tree_'):
        return [of_tree(model.tree_)]
    if hasattr(model, '_predictors'):  # HistGradientBoosting: one predictor per class per iteration.
        return [(predictor.nodes['is_leaf'].astype(bool), predictor.nodes['left'], predictor.nodes['right'],
                 predictor.nodes['feature_idx'], predictor.nodes['num_threshold'])
                for iteration in model._predictors for predictor in iteration]
    return [of_tree(tree.tree_) for tree in np.asarray(model.estimators_, dtype=object).ravel()]


def count_leaf_paths(model) -> dict:
    """Size of a tree model as rules, with the definitions of ``ex_fuzzy.rule_import``.

    A rule is a leaf, read as the interval that its root path leaves to each
    feature it tests, so a path that splits twice on one feature has one
    condition on it. In an ensemble, leaves with the same intervals are one rule
    and a tree without a split adds none (it is part of the bias). The plain sum
    of leaf depths, which is what the KEEL benchmark calls conditions, is kept as
    ``n_conditions_path``.
    """
    views = _tree_views(model)
    merge = len(views) > 1
    seen, used = set(), set()
    n_rules = n_conditions = n_leaves = depth_total = 0
    for is_leaf, left, right, feature, threshold in views:
        stack = [(0, {}, 0)]
        while stack:
            node, bounds, depth = stack.pop()
            if is_leaf[node]:
                n_leaves += 1
                depth_total += depth
                if not bounds:
                    continue
                if merge:
                    key = tuple(sorted(bounds.items()))
                    if key in seen:
                        continue
                    seen.add(key)
                n_rules += 1
                n_conditions += len(bounds)
                used.update(bounds)
                continue
            index, cut = int(feature[node]), float(threshold[node])
            low, high = bounds.get(index, (-np.inf, np.inf))
            stack.append((int(right[node]), {**bounds, index: (max(low, cut), high)}, depth + 1))
            stack.append((int(left[node]), {**bounds, index: (low, min(high, cut))}, depth + 1))
    return _size(n_rules, n_conditions, len(used), 'leaf-path count', n_trees=len(views), n_leaves=n_leaves,
                 n_conditions_path=depth_total)


def size_tree_model(model) -> dict:
    """A scikit-learn tree, forest or gradient boosting model as rules, by :func:`count_leaf_paths`.

    It gives the same numbers as ``as_rule_classifier(model).complexity()``
    (the tests check it) about ten times faster, without building the rule
    base, and it also reads HistGradientBoosting, which ``rule_import`` does not.
    """
    return count_leaf_paths(model)


def size_genetic(model) -> dict:
    from ex_fuzzy.rule_import import as_rule_classifier

    return dict(as_rule_classifier(model).complexity(), source='rule_import', reason=None, extra={})


def size_association(model) -> dict:
    """Mine+Search, counted on its exact rule form (``FuzzyRulesClassifier.to_rule_classifier``)."""
    from ex_fuzzy.rule_import import as_rule_classifier

    return dict(as_rule_classifier(model).complexity(), source='rule_import', reason=None, extra={})


def size_ferl(model) -> dict:
    """FERL counted on its exact rule form (``FERL.to_rule_classifier``), as trees are.

    Soft inference votes with every node but the root, so every such node is a
    rule, and the tests of one feature along a path are one condition, as a
    tree's are. The KEEL counter's leaves and path tests go in ``extra``.
    """
    from ex_fuzzy.rule_import import as_rule_classifier

    counted = keel._size_exfuzzy_ferl(model)
    return dict(as_rule_classifier(model).complexity(), source='rule_import', reason=None,
                extra=dict(leaves=counted['rules'], path_tests=counted['conditions']))


def size_deep_ferl(model) -> dict:
    """DeepFERL counted on its exact rule form (``DeepFERL.to_rule_classifier``): a rule per leaf, the
    tests of one feature along its path one condition. The KEEL counter's path tests go in ``extra``."""
    from ex_fuzzy.rule_import import as_rule_classifier

    counted = keel._size_deep_ferl(model)
    return dict(as_rule_classifier(model).complexity(), source='rule_import', reason=None,
                extra=dict(leaves=counted['rules'], path_tests=counted['conditions']))


def size_logreg(model) -> dict:
    linear = model[-1]
    return no_rule_form('a linear model: one weight per feature and class, no rules',
                        n_parameters=int(linear.coef_.size + linear.intercept_.size),
                        n_features_used=int(np.any(linear.coef_ != 0, axis=0).sum()))


def size_ebm(model) -> dict:
    return no_rule_form('an additive model of shape functions, one per feature or pair of features, not rules',
                        n_terms=int(len(model.term_features_)),
                        n_features_used=int(len({index for term in model.term_features_ for index in term})))


def size_imported(model) -> dict:
    """A model with an exact rule form (``as_rule_classifier``), counted on it.

    For the one-vs-rest learners these are the rules of all the binary models
    (a RuleFit rule with weight 0 is not a rule of the model; RIPPER's default
    rule has no conditions and is the fallback, not a rule).
    """
    from ex_fuzzy.rule_import import as_rule_classifier

    extra = {'n_binary_models': len(model.models_)} if isinstance(model, OneVsRestRules) else {}
    return dict(as_rule_classifier(model).complexity(), source='rule_import', reason=None, extra=extra)


# -------------------------------------------------------------------------- methods

def ruleset_probabilities(model, X) -> np.ndarray:
    """``predict_proba`` of a fitted wittgenstein RIPPER or IREP model: the library's numbers, found faster.

    The library gives a row the mean of the smoothed class frequencies of the rules that cover it (its
    ``weighted_avg_freqs`` of the rules' ``smoothed_class_freqs_``, each a pair summing to 1), and a row no rule
    covers the smoothed frequencies of the training rows no rule covered. It finds each row's covering rules by
    slicing the data once per row and rule: 3.6 s for heloc's 3,487 test rows and 12 rules, against 0.02 s for
    its ``predict``, and charged to RIPPER when it scores its validation part. Here each rule covers all rows
    in one vectorised comparison, and the library's own averaging runs once for each distinct set of covering
    rules, so every number is the library's to the bit (``tests/test_tabarena_benchmark.py``). Like the
    library's, it leaves ``classes_`` as ``['not <pos_class>', <pos_class>]``.
    """
    from wittgenstein import preprocess
    from wittgenstein.check import _check_is_model_fit
    from wittgenstein.utils import weighted_avg_freqs

    _check_is_model_fit(model)
    preprocess._upgrade_bin_transformer_ifdepr(model)
    X_df = preprocess.preprocess_prediction_data(dict(
        X=X, class_feat=model.class_feat, pos_class=model.pos_class, bin_transformer_=model.bin_transformer_,
        user_requested_feature_names=None, selected_features_=model.selected_features_,
        trainset_features_=model.trainset_features_, verbosity=model.verbosity))
    model.classes_ = np.array([f'not {model.pos_class}', model.pos_class])
    rules = model.ruleset_.rules
    uncovered = weighted_avg_freqs([model.ruleset_.smoothed_uncovered_class_freqs_])
    probabilities = np.empty((len(X_df), uncovered.shape[0]))
    if not rules:
        probabilities[:] = uncovered
        return probabilities
    covers = np.ones((len(X_df), len(rules)), dtype=bool)
    for position, rule in enumerate(rules):
        for condition in rule.conds:  # a rule covers the rows equal to every condition's value (Cond.covers)
            covers[:, position] &= (X_df[condition.feature] == condition.val).to_numpy()
    patterns, inverse = np.unique(covers, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for which, pattern in enumerate(patterns):
        probabilities[inverse == which] = (
            weighted_avg_freqs([rules[position].smoothed_class_freqs_ for position in np.flatnonzero(pattern)])
            if pattern.any() else uncovered)
    return probabilities


def _binary_probabilities(model, X) -> np.ndarray:
    if type(model).__module__.split('.')[0] == 'wittgenstein' and hasattr(model, 'ruleset_'):
        return ruleset_probabilities(model, X)
    return np.asarray(model.predict_proba(X), dtype=float)


class OneVsRestRules:
    """Binary-only rule learners (RuleFit, RIPPER) on any number of classes.

    A binary task fits one model for class 1. A multiclass task fits one model
    per class against the rest, and the class probabilities are the positive
    probabilities of those models divided by their sum. A wittgenstein model's
    probabilities are its own, computed by :func:`ruleset_probabilities`.
    """

    def __init__(self, make_binary: Callable, fit_kwargs: dict | None = None):
        self.make_binary = make_binary
        self.fit_kwargs = fit_kwargs or {}

    def fit(self, X, y) -> 'OneVsRestRules':
        self.classes_ = np.unique(y)
        positives = self.classes_[1:] if len(self.classes_) == 2 else self.classes_
        self.models_ = []
        for label in positives:
            model = self.make_binary()
            with warnings.catch_warnings():
                # RuleFit's inner linear fits warn hundreds of times per model (a deprecated
                # scikit-learn argument, convergence), which would bury the progress lines.
                warnings.simplefilter('ignore')
                model.fit(X, (y == label).astype(int), **self.fit_kwargs)
            self.models_.append(model)
        return self

    def predict_proba(self, X) -> np.ndarray:
        positive = np.column_stack([_binary_probabilities(model, X)[:, 1] for model in self.models_])
        if positive.shape[1] == 1:
            return np.column_stack([1.0 - positive[:, 0], positive[:, 0]])
        totals = positive.sum(axis=1, keepdims=True)
        return np.divide(positive, totals, out=np.full_like(positive, 1.0 / positive.shape[1]),
                         where=totals > 0)

    def predict(self, X) -> np.ndarray:
        return self.labels(self.predict_proba(X))

    def labels(self, proba: np.ndarray) -> np.ndarray:
        """The labels :meth:`predict` gives for these :meth:`predict_proba` rows."""
        return self.classes_[np.argmax(proba, axis=1)]

    def to_rule_classifier(self):
        """The exact rule form (``ex_fuzzy.rule_import.one_vs_rest_classifier``): the
        binary model itself for two classes, otherwise one binary member per class
        combined as ``predict_proba`` combines them."""
        from ex_fuzzy.rule_import import as_rule_classifier, one_vs_rest_classifier

        return one_vs_rest_classifier([as_rule_classifier(model) for model in self.models_], self.classes_)


@dataclass(frozen=True)
class Method:
    """One entry of the registry.

    Attributes:
        name: identifier used in file names and on the command line.
        label: display name.
        family: ``'exfuzzy'``, ``'interpretable'`` or ``'black-box'``.
        build: ``(seed, n_classes, y_train, smoke) -> (estimator, fit keyword arguments)``.
        size: fitted estimator -> size record (see :data:`SIZE_KEYS`).
        configuration: the settings a reader needs to reproduce the method.
        requires: optional package the method needs; it is skipped when missing.
    """

    name: str
    label: str
    family: str
    build: Callable
    size: Callable
    configuration: dict
    requires: str | None = None

    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None


def _keel_builder(method: str) -> Callable:
    """The estimator of the KEEL benchmark, with only the genetic search budget cut for ``--smoke``."""
    def build(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
        model, fit_kwargs, _ = keel.build_method(method, seed, n_classes, y_train)
        if smoke and method == 'exfuzzy-ga':
            fit_kwargs = dict(fit_kwargs, **SMOKE_GA_SEARCH)
        return model, fit_kwargs
    return build


def _tree_builder(max_leaf_nodes: int | None) -> Callable:
    def build(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes, random_state=seed), {}
    return build


def _build_forest(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(random_state=seed, n_jobs=1), {}


def _build_ebm(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(random_state=seed, n_jobs=1), {}


def _build_rulefit(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    from imodels import RuleFitClassifier
    return OneVsRestRules(lambda: RuleFitClassifier(include_linear=False, random_state=seed)), {}


def _build_figs(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    from imodels import FIGSClassifier
    return FIGSClassifier(random_state=seed), {}


def _hstree_class():
    """imodels' HSTreeClassifier, refused before version 3: those return HSTree's shrunk leaf values from
    predict_proba unnormalized under scikit-learn >= 1.3 (rows do not sum to 1), which would corrupt the log
    loss."""
    version = importlib.metadata.version('imodels')
    if int(version.split('.')[0]) < 3:
        raise RuntimeError(f'HSTreeClassifier needs imodels >= 3 for probabilities; this is imodels {version}.')
    from imodels import HSTreeClassifier
    return HSTreeClassifier


def _build_hstree(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    # max_leaf_nodes is the library's default (20), given so that HSTree passes random_state on to the tree it
    # wraps: it does only then, and an unseeded tree breaks ties between equal splits at random.
    return _hstree_class()(max_leaf_nodes=HSTREE_LEAVES, random_state=seed), {}


def _build_boosted_rules(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    from imodels import BoostedRulesClassifier
    return BoostedRulesClassifier(random_state=seed), {}


def _build_ripper(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    from wittgenstein import RIPPER
    return OneVsRestRules(lambda: RIPPER(random_state=seed), fit_kwargs=dict(pos_class=1)), {}


def _registry() -> dict:
    methods = []
    exfuzzy_sizes = {'exfuzzy-ga': size_genetic, 'exfuzzy-frc-additive': size_association,
                     'exfuzzy-frc-sufficient': size_association, 'exfuzzy-ferl-compact': size_ferl,
                     'exfuzzy-ferl-medium': size_ferl, 'exfuzzy-ferl-deep': size_deep_ferl}
    for name, size in exfuzzy_sizes.items():
        methods.append(Method(name, keel.LABELS[name], 'exfuzzy', _keel_builder(name), size,
                              keel.method_configuration(name)))
    for leaves in TREE_SIZES:
        methods.append(Method(f'sklearn-tree-{leaves}', f'Decision tree, {leaves} leaves', 'interpretable',
                              _tree_builder(leaves), size_tree_model,
                              dict(estimator='DecisionTreeClassifier', max_leaf_nodes=leaves)))
    methods += [
        Method('sklearn-tree', 'Decision tree, unbounded', 'interpretable', _tree_builder(None),
               size_tree_model, dict(estimator='DecisionTreeClassifier', library_defaults=True)),
        Method('sklearn-logreg', keel.LABELS['sklearn-logreg'], 'interpretable',
               _keel_builder('sklearn-logreg'), size_logreg, keel.method_configuration('sklearn-logreg')),
        Method('interpret-ebm', 'Explainable Boosting Machine', 'interpretable', _build_ebm, size_ebm,
               dict(estimator='interpret.glassbox.ExplainableBoostingClassifier', n_jobs=1,
                    library_defaults=True), requires='interpret'),
        Method('imodels-rulefit', 'RuleFit', 'interpretable', _build_rulefit, size_imported,
               dict(estimator='imodels.RuleFitClassifier', include_linear=False, library_defaults=True,
                    multiclass='one model per class against the rest'), requires='imodels'),
        Method('imodels-figs', 'FIGS', 'interpretable', _build_figs, size_imported,
               dict(estimator='imodels.FIGSClassifier', library_defaults=True), requires='imodels'),
        Method('imodels-hstree', 'Hierarchical shrinkage tree', 'interpretable', _build_hstree, size_imported,
               dict(estimator='imodels.HSTreeClassifier', library_defaults=True, max_leaf_nodes=HSTREE_LEAVES,
                    imodels='>=3'),
               requires='imodels'),
        Method('imodels-boosted-rules', 'Boosted rules', 'interpretable', _build_boosted_rules, size_imported,
               dict(estimator='imodels.BoostedRulesClassifier', library_defaults=True), requires='imodels'),
        Method('wittgenstein-ripper', 'RIPPER', 'interpretable', _build_ripper, size_imported,
               dict(estimator='wittgenstein.RIPPER', library_defaults=True,
                    multiclass='one model per class against the rest'), requires='wittgenstein'),
        Method('sklearn-forest', keel.LABELS['sklearn-forest'], 'black-box', _build_forest, size_tree_model,
               dict(estimator='RandomForestClassifier', n_jobs=1, library_defaults=True)),
        Method('sklearn-hgb', keel.LABELS['sklearn-hgb'], 'black-box', _keel_builder('sklearn-hgb'),
               size_tree_model, dict(estimator='HistGradientBoostingClassifier', library_defaults=True,
                                     early_stopping='off only where a class has a single training member')),
    ]
    return {method.name: method for method in methods}


#: The registry, in table order: Ex-Fuzzy first, then the interpretable baselines, then the black boxes.
#: Add a method by adding a :class:`Method` in :func:`_registry`.
REGISTRY = _registry()
METHODS = tuple(REGISTRY)
LABELS = {name: method.label for name, method in REGISTRY.items()}


def method_configuration(method: str, smoke: bool = False) -> dict:
    configuration = dict(REGISTRY[method].configuration)
    if smoke and method == 'exfuzzy-ga':
        configuration.update(SMOKE_GA_SEARCH)
    return configuration


# --------------------------------------------------------------- equal-time learners

@dataclass(frozen=True)
class SearchedLearner:
    """A learner of the equal-time protocol (``--equal-time``; the protocol is in ``equal_time.py``).

    Attributes:
        name, label, family: as for :class:`Method`.
        build: ``(config, seed, n_classes, y_train, time_limit, anytime) -> (estimator, fit keyword
            arguments)``. ``time_limit`` is not None only for learners that stop themselves
            (``stops_itself``); ``anytime`` asks an anytime learner for its single search that fills the budget.
        size: fitted estimator -> size record (see :data:`SIZE_KEYS`).
        default: configuration 0, the learner's default.
        space: the settings drawn for configurations 1, 2, ... (``equal_time.Int``, ``Real``, ``Choice``).
        source: where the default and the space come from.
        requires: optional package the learner needs; it is skipped when missing.
        stops_itself: the learner takes ``time_limit`` and returns a valid model when it runs out.
        anytime: one search with early stopping off fills the budget, and the solutions it held at every
            earlier generation give every shorter budget (the genetic learner).
        tuning: an anytime learner also runs the tuning phase, the default and 25 random configurations at
            its stated budget, for the TabArena column. One-shot learners get that column from their search.
    """

    name: str
    label: str
    family: str
    build: Callable
    size: Callable
    default: dict
    space: dict
    source: str
    requires: str | None = None
    stops_itself: bool = False
    anytime: bool = False
    tuning: bool = True

    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None

    def describe(self) -> dict:
        return dict(default=dict(self.default), space=et.describe_space(self.space), source=self.source,
                    stops_itself=self.stops_itself, anytime=self.anytime, tuning=self.tuning)


#: Generations of the anytime genetic search: more than any budget allows, so the time limit stops it.
GA_ANYTIME_GENERATIONS = 10 ** 9


def _ga_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
    """The genetic learner of the KEEL benchmark with these settings. Anytime: a search with early stopping
    off that the time limit ends, keeping every incumbent; otherwise the KEEL search budget (generations,
    patience) with the configuration's population, cut by the time limit if it gets there."""
    from ex_fuzzy.evolutionary_fit import BaseFuzzyRulesClassifier
    import ex_fuzzy.fuzzy_sets as fs

    model = BaseFuzzyRulesClassifier(fuzzy_type=fs.FUZZY_SETS.t1, nRules=int(config['nRules']),
                                     nAnts=int(config['nAnts']),
                                     n_linguistic_variables=int(config['n_linguistic_variables']))
    if anytime:
        search = dict(n_gen=GA_ANYTIME_GENERATIONS, patience=None, record_incumbents=True)
    else:
        search = {key: keel.GA_SEARCH[key] for key in ('n_gen', 'patience', 'min_delta')}
    return model, dict(search, pop_size=int(config['pop_size']), random_state=seed, time_limit=time_limit)


def _frc_build(rule_mode: str) -> Callable:
    def build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
        from ex_fuzzy.classifiers import FuzzyRulesClassifier
        return FuzzyRulesClassifier(random_state=seed, rule_mode=rule_mode, **config), dict(time_limit=time_limit)
    return build


#: FERL's ``split`` setting: how a split is placed and what chooses it. Learned splits are scored by the CCI only.
FERL_SPLITS = {'fixed/cci': dict(split_mode='fixed', target_metric='cci'),
               'learned/cci': dict(split_mode='learned', target_metric='cci'),
               'fixed/gini': dict(split_mode='fixed', target_metric='purity')}


def _ferl_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
    from ex_fuzzy.ferl import FERL
    settings = dict(config)
    patience = int(settings.pop('patience'))
    settings.update(FERL_SPLITS[settings.pop('split')])
    return FERL(random_state=seed, **settings), dict(patience=patience)


def _deep_ferl_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None,
                     anytime: bool = False) -> tuple:
    from ex_fuzzy.ferl_deep import DeepFERL
    return DeepFERL(random_state=seed, **config), {}


def _tree_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(random_state=seed, **config), {}


def _logreg_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None,
                  anytime: bool = False) -> tuple:
    """Standardized logistic regression; ``penalty`` 'l1' (saga) or 'l2' (lbfgs). scikit-learn 1.8 replaced
    ``penalty`` by ``l1_ratio``; older versions take ``penalty``."""
    import inspect
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    l1 = config['penalty'] == 'l1'
    settings = dict(C=float(config['C']), solver='saga' if l1 else 'lbfgs', max_iter=1000)
    if inspect.signature(LogisticRegression).parameters['penalty'].default == 'deprecated':
        settings['l1_ratio'] = 1.0 if l1 else 0.0
    else:
        settings['penalty'] = config['penalty']
    return make_pipeline(StandardScaler(), LogisticRegression(**settings)), {}


class EbmTimeLimit:
    """Stops EBM's boosting once ``seconds`` have passed since it was made, right before the fit.

    As AutoGluon's EbmCallback, except that its clock starts with the fit, not at the first boosting step: the
    binning is inside the limit, so that a fit told the time left (``equal_time.time_limit``) returns in it.
    ``stopped`` says whether it stopped the boosting.
    """

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.end = time.monotonic() + seconds
        self.stopped = False

    def __call__(self, *args, **kwargs) -> bool:
        if time.monotonic() > self.end:
            self.stopped = True
        return self.stopped


class _LocalSharedMemory:
    """What interpret's EBM asks of a ``SharedMemoryManager`` when it has a callback: one block for the flag
    that stops the other bags. A manager is a server process, and starting one re-imports the main script
    (about a second, charged to every fit); the block needs no server."""

    def __enter__(self):
        self.blocks = []
        return self

    def SharedMemory(self, size: int):
        from multiprocessing import shared_memory
        block = shared_memory.SharedMemory(create=True, size=size)
        self.blocks.append(block)
        return block

    def __exit__(self, *exc_info):
        for block in self.blocks:
            block.close()
            block.unlink()
        return False


def _ebm_without_manager() -> None:
    """Give interpret's EBM the stop flag without a manager process (see :class:`_LocalSharedMemory`)."""
    from interpret.glassbox._ebm import _ebm
    if not hasattr(_ebm, 'SharedMemoryManager'):
        raise RuntimeError('interpret no longer starts a SharedMemoryManager for its callback: check how it '
                           'stops the bags before timing EBM.')
    _ebm.SharedMemoryManager = _LocalSharedMemory


def _ebm_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
    from interpret.glassbox import ExplainableBoostingClassifier
    # As TabArena runs it: AutoGluon's wrapper sets outer_bags=1 and n_jobs=1, its own bagging standing in for
    # interpret's, and stops the boosting at the time limit (autogluon tabular/models/ebm/ebm_model.py at fa30f56).
    callback = None
    if time_limit is not None:
        _ebm_without_manager()
        callback = EbmTimeLimit(time_limit)
    return ExplainableBoostingClassifier(random_state=seed, n_jobs=1, outer_bags=1, callback=callback, **config), {}


def _rulefit_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None,
                   anytime: bool = False) -> tuple:
    from imodels import RuleFitClassifier
    return OneVsRestRules(lambda: RuleFitClassifier(include_linear=False, random_state=seed, **config)), {}


def _figs_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
    from imodels import FIGSClassifier
    return FIGSClassifier(random_state=seed, **config), {}


def _hstree_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None,
                  anytime: bool = False) -> tuple:
    # max_leaf_nodes is always given, so that HSTree seeds the tree it wraps (see _build_hstree).
    return _hstree_class()(max_leaf_nodes=int(config['max_leaf_nodes']), reg_param=float(config['reg_param']),
                           random_state=seed), {}


def _boosted_rules_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None,
                         anytime: bool = False) -> tuple:
    from imodels import BoostedRulesClassifier
    from sklearn.tree import DecisionTreeClassifier
    return BoostedRulesClassifier(estimator=DecisionTreeClassifier(max_depth=int(config['max_depth'])),
                                  n_estimators=int(config['n_estimators']),
                                  learning_rate=float(config['learning_rate']), random_state=seed), {}


def _ripper_build(config: dict, seed: int, n_classes: int, y_train, time_limit=None,
                  anytime: bool = False) -> tuple:
    from wittgenstein import RIPPER
    return OneVsRestRules(lambda: RIPPER(random_state=seed, **config), fit_kwargs=dict(pos_class=1)), {}


#: TabArena's EBM search space (``tabarena/models/ebm/hpo.py`` at commit 54351ca of
#: github.com/autogluon/tabarena), without ``missing``, ``min_cat_samples`` and ``cat_smooth``: the harness's
#: preprocessing leaves no missing values and passes every column as numeric.
EBM_SPACE = dict(
    max_leaves=et.Int(2, 3), smoothing_rounds=et.Int(0, 1000), learning_rate=et.Real(0.0025, 0.2, log=True),
    interactions=et.Choice((0, '0.5x', '1x', '1.5x', '2x', '2.5x', '3x', '3.5x', '4x', '4.5x', '5x', '6x', '7x',
                            '8x', '9x', '10x', '15x', '20x', '25x')),
    interaction_smoothing_rounds=et.Int(0, 200), min_hessian=et.Real(1e-10, 1e-2, log=True),
    min_samples_leaf=et.Int(2, 20), gain_scale=et.Real(0.5, 5.0, log=True))


def _equal_time_registry() -> dict:
    """The learners of the equal-time protocol: one per family, size a searched setting (decided 2026-12-11).
    The black boxes are left out: TabArena's published tuned results are the reference."""
    own = 'Ex-Fuzzy: ranges around the library defaults, chosen for this benchmark'
    near = 'ranges around the library defaults, chosen for this benchmark'
    ga = dict(nRules=et.Int(10, 60, log=True), nAnts=et.Int(2, 6), n_linguistic_variables=et.Int(2, 5),
              pop_size=et.Choice((30, 50, 100)))
    ga_default = dict(nRules=keel.GA_MODEL['nRules'], nAnts=keel.GA_MODEL['nAnts'], n_linguistic_variables=3)
    frc = dict(max_features=et.Int(4, 16), nAnts=et.Int(1, 4), n_linguistic_variables=et.Choice(('auto', 2, 3, 4, 5)),
               min_support=et.Real(0.01, 0.2, log=True), min_confidence=et.Real(0.3, 0.9),
               candidates_per_class=et.Int(20, 200, log=True), rule_penalty=et.Real(1e-4, 1e-2, log=True))
    learners = [
        SearchedLearner('exfuzzy-ga', keel.LABELS['exfuzzy-ga'], 'exfuzzy', _ga_build, size_genetic,
                        dict(ga_default, pop_size=30), ga,
                        own + '; default = the library\'s (population 30), the structure of the KEEL benchmark; '
                        'tuning phase at the KEEL search budget (100 generations, patience 25)',
                        stops_itself=True, anytime=True),
        SearchedLearner('exfuzzy-ga-pop100', 'Genetic Search Rules, population 100', 'exfuzzy', _ga_build,
                        size_genetic, dict(ga_default, pop_size=100), ga,
                        own + '; pilot only: the anytime search with the KEEL population, against population 30',
                        stops_itself=True, anytime=True, tuning=False),
    ]
    for name, mode in keel.FRC_RULE_MODES.items():
        learners.append(SearchedLearner(name, keel.LABELS[name], 'exfuzzy', _frc_build(mode), size_association,
                                        dict(keel.FRC_CONFIG), frc,
                                        own + '; default = the KEEL benchmark\'s configuration', stops_itself=True))
    learners += [
        SearchedLearner('exfuzzy-ferl', 'FERL', 'exfuzzy', _ferl_build, size_ferl,
                        dict(max_rules=15, max_depth=5, split='fixed/cci', n_partitions=3, min_improvement=0.01,
                             patience=3),
                        dict(max_rules=et.Int(5, 150, log=True), max_depth=et.Int(2, 12),
                             split=et.Choice(tuple(FERL_SPLITS)), n_partitions=et.Int(2, 5),
                             min_improvement=et.Choice((0.0, 0.001, 0.01)), patience=et.Int(1, 16, log=True)),
                        own + '; spans the compact and medium operating points of the fuzzy_greedy_tree paper '
                        '(FERL_PRESETS of benchmark_keel.py), plus its Gini criterion (FERL_SPLITS)'),
        SearchedLearner('exfuzzy-ferl-deep', keel.LABELS['exfuzzy-ferl-deep'], 'exfuzzy', _deep_ferl_build,
                        size_deep_ferl, dict(max_depth=12, min_leaf_w=2.0, n_boot=25, criterion='gini'),
                        dict(max_depth=et.Int(3, 16), min_leaf_w=et.Real(1.0, 32.0, log=True),
                             n_boot=et.Choice((10, 25, 50)), criterion=et.Choice(('gini', 'cci'))), own),
        SearchedLearner('sklearn-tree', 'Decision tree', 'interpretable', _tree_build, size_tree_model,
                        dict(max_leaf_nodes=None, min_samples_leaf=1, criterion='gini'),
                        dict(max_leaf_nodes=et.Int(2, 128, log=True), min_samples_leaf=et.Int(1, 64, log=True),
                             criterion=et.Choice(('gini', 'entropy'))),
                        'scikit-learn; default unbounded; ' + near + ', covering the stated protocol\'s caps '
                        f'{TREE_SIZES}'),
        SearchedLearner('sklearn-logreg', keel.LABELS['sklearn-logreg'], 'interpretable', _logreg_build,
                        size_logreg, dict(C=1.0, penalty='l2'),
                        dict(C=et.Real(0.1, 1e3, log=True), penalty=et.Choice(('l2', 'l1'))),
                        "TabArena's linear model space (tabarena/models/lr/hpo.py at 54351ca) without AutoGluon's "
                        'preprocessing options; standardized as in the stated protocol'),
        SearchedLearner('interpret-ebm', 'Explainable Boosting Machine', 'interpretable', _ebm_build, size_ebm,
                        {}, EBM_SPACE, "default = interpret's with one outer bag and boosting stopped at the "
                        "time limit, as AutoGluon's wrapper runs it in TabArena; space = TabArena's (see EBM_SPACE)",
                        requires='interpret', stops_itself=True),
        SearchedLearner('imodels-rulefit', 'RuleFit', 'interpretable', _rulefit_build, size_imported,
                        dict(max_rules=30, tree_size=4, n_estimators=100, memory_par=0.01),
                        dict(max_rules=et.Int(5, 100, log=True), tree_size=et.Int(2, 8),
                             n_estimators=et.Choice((50, 100, 200)), memory_par=et.Real(0.001, 0.1, log=True)),
                        'imodels, rules only (include_linear=False), one model per class; ' + near,
                        requires='imodels'),
        SearchedLearner('imodels-figs', 'FIGS', 'interpretable', _figs_build, size_imported,
                        dict(max_rules=12, max_trees=None, min_impurity_decrease=0.0),
                        dict(max_rules=et.Int(2, 50, log=True), max_trees=et.Choice((None, 1, 2, 4, 8)),
                             min_impurity_decrease=et.Choice((0.0, 1e-4, 1e-3, 1e-2))),
                        'imodels; ' + near, requires='imodels'),
        SearchedLearner('imodels-hstree', 'Hierarchical shrinkage tree', 'interpretable', _hstree_build,
                        size_imported, dict(max_leaf_nodes=HSTREE_LEAVES, reg_param=1.0),
                        dict(max_leaf_nodes=et.Int(2, 64, log=True), reg_param=et.Real(0.1, 100.0, log=True)),
                        'imodels >= 3; leaves as in the HS paper (2 to 32) and beyond; ' + near,
                        requires='imodels'),
        SearchedLearner('imodels-boosted-rules', 'Boosted rules', 'interpretable', _boosted_rules_build,
                        size_imported, dict(n_estimators=15, learning_rate=1.0, max_depth=1),
                        dict(n_estimators=et.Int(2, 64, log=True), learning_rate=et.Real(0.05, 1.0, log=True),
                             max_depth=et.Choice((1, 2, 3))),
                        'imodels; ' + near, requires='imodels'),
        SearchedLearner('wittgenstein-ripper', 'RIPPER', 'interpretable', _ripper_build, size_imported,
                        dict(k=2, prune_size=0.33, dl_allowance=64, n_discretize_bins=10, max_rules=None),
                        dict(k=et.Int(1, 3), prune_size=et.Real(0.2, 0.5), dl_allowance=et.Choice((32, 64, 128)),
                             n_discretize_bins=et.Int(5, 20), max_rules=et.Choice((None, 5, 10, 20, 40))),
                        'wittgenstein, one model per class; ' + near, requires='wittgenstein'),
    ]
    # The standard references and FRRnew's rule learners, through FRRnew's adapters (external_learners.py).
    import external_learners
    learners += external_learners.learners(SearchedLearner)
    return {learner.name: learner for learner in learners}


#: The equal-time learners, in table order. ``exfuzzy-ga-pop100`` is for the pilot only.
EQUAL_TIME_REGISTRY = _equal_time_registry()
EQUAL_TIME_METHODS = tuple(EQUAL_TIME_REGISTRY)


# -------------------------------------------------------------------------- metrics

def class_probabilities(model, X, n_classes: int, raw: np.ndarray | None = None) -> np.ndarray:
    """``predict_proba`` as ``(n_samples, n_classes)`` rows that add up to 1 (``raw``: the model's
    ``predict_proba(X)``, when it is already at hand).

    Columns are placed by the estimator's ``classes_`` (labels are ``0..k-1``
    here), so a class the training fold lacked gets probability 0. A model
    without ``predict_proba`` gets 0/1 probabilities from its labels, and a row
    without any mass, or with a non-finite value, becomes uniform.
    """
    if raw is not None or hasattr(model, 'predict_proba'):
        raw = np.asarray(model.predict_proba(X) if raw is None else raw, dtype=float)
        classes = getattr(model, 'classes_', None)
        columns = np.arange(raw.shape[1]) if classes is None or len(classes) != raw.shape[1] \
            else np.asarray(classes).astype(int)
    else:
        labels = np.asarray(model.predict(X)).astype(int)
        raw = np.zeros((len(labels), n_classes))
        known = (labels >= 0) & (labels < n_classes)
        raw[np.flatnonzero(known), labels[known]] = 1.0
        columns = np.arange(n_classes)
    if raw.shape[1] > n_classes or columns.min() < 0 or columns.max() >= n_classes:
        raise ValueError(f'predict_proba has columns for classes {columns.tolist()}; the task has {n_classes}.')
    proba = np.zeros((raw.shape[0], n_classes))
    proba[:, columns] = raw
    proba = np.clip(np.where(np.isfinite(proba), proba, 0.0), 0.0, None)
    totals = proba.sum(axis=1, keepdims=True)
    return np.divide(proba, totals, out=np.full_like(proba, 1.0 / n_classes), where=totals > 0)


def labels_and_probabilities(model, X, n_classes: int) -> tuple:
    """``predict(X)`` and :func:`class_probabilities` of ``X``. A :class:`OneVsRestRules` predicts the argmax
    of its ``predict_proba``, so both come from one pass of it, not two."""
    if isinstance(model, OneVsRestRules):
        raw = model.predict_proba(X)
        return model.labels(raw), class_probabilities(model, X, n_classes, raw=raw)
    return np.asarray(model.predict(X)), class_probabilities(model, X, n_classes)


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, predicted: np.ndarray, problem_type: str) -> dict:
    """Every recorded score of one unit.

    ``metric`` is TabArena's for the problem type, ``metric_value`` its value and
    ``metric_error`` the number its tables hold, where lower is better:
    ``1 - ROC AUC`` (binary) or the log-loss (multiclass). Multiclass ROC AUC is
    one-vs-rest, macro averaged. ROC AUC is null when the test fold lacks a class.
    A prediction of -1 (an Ex-Fuzzy abstention) is an error and is counted.
    """
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    n_classes = proba.shape[1]
    labels = np.arange(n_classes)
    y_true, predicted = np.asarray(y_true).astype(int), np.asarray(predicted).astype(int)
    recalls = [float(np.mean(predicted[y_true == label] == label)) for label in labels if np.any(y_true == label)]
    out = dict(accuracy=float(accuracy_score(y_true, predicted)),
               # Mean recall over the classes of the test fold, which is what scikit-learn's
               # balanced_accuracy_score returns; computed here so an abstention raises no warning.
               balanced_accuracy=float(np.mean(recalls)),
               log_loss=float(log_loss(y_true, proba, labels=labels)),
               unclassified=int(np.sum(predicted < 0)))
    if len(np.unique(y_true)) < n_classes:
        out['roc_auc'] = None
    elif n_classes == 2:
        out['roc_auc'] = float(roc_auc_score(y_true, proba[:, 1]))
    else:
        out['roc_auc'] = float(roc_auc_score(y_true, proba, multi_class='ovr', average='macro', labels=labels))
    if problem_type == 'binary':
        out.update(metric='roc_auc', metric_value=out['roc_auc'],
                   metric_error=None if out['roc_auc'] is None else 1.0 - out['roc_auc'])
    else:
        out.update(metric='log_loss', metric_value=out['log_loss'], metric_error=out['log_loss'])
    return out


# ---------------------------------------------------------------------------- units

@dataclass(frozen=True)
class Unit:
    """One fit: a method on one split of one task."""

    task: str
    method: str
    repeat: int
    fold: int
    benchmark: str = DEFAULT_BENCHMARK
    #: 0 for the real labels; ``b >= 1`` for the ``b``-th refit on shuffled training labels (a null draw).
    draw: int = 0

    @property
    def split_name(self) -> str:
        return f'r{self.repeat}f{self.fold}'

    @property
    def stem(self) -> str:
        return f'{self.method}__{self.split_name}' + (f'__d{self.draw}' if self.draw else '')

    @property
    def split_index(self) -> int:
        """TabArena's number for the split, the ``fold`` column of its per-split results."""
        return benchmark_tasks(self.benchmark).get_task(self.task).split_index(self.repeat, self.fold)

    def path(self, output_dir: Path) -> Path:
        """The result: ``<task>/<method>__<split>.json``, or ``<task>/null/<method>__<split>__d<draw>.json`` for
        a null draw, a folder the aggregation of scores never reads."""
        folder = Path(output_dir) / self.task
        return (folder / 'null' if self.draw else folder) / f'{self.stem}.json'

    def rule_form_path(self, output_dir: Path, tag: str | None = None) -> Path:
        """The fitted model's rule form (``ex_fuzzy.rule_import.save_rule_classifier``, gzipped):
        ``<task>/rules/<method>__<split>[__d<draw>].json.gz``. An equal-time unit keeps several, one per
        chosen entry of its trajectory, told apart by ``tag`` (``__<tag>`` before the extension)."""
        return Path(output_dir) / self.task / 'rules' / (f'{self.stem}__{tag}.json.gz' if tag else f'{self.stem}.json.gz')

    def trajectory_path(self, output_dir: Path) -> Path:
        """An equal-time unit's entries, one JSON line each as they finish, beside its result: what is left
        of a unit whose process died. Removed once the result is written."""
        path = self.path(output_dir)
        return path.with_name(f'.{path.stem}.trajectory.jsonl')

    def claim_path(self, output_dir: Path) -> Path:
        """The file by which one of several workers sharing ``output_dir`` takes the unit (``--claim``)."""
        path = self.path(output_dir)
        return path.with_name(f'.{path.stem}.claim')


def enumerate_units(tasks: list, methods: list, protocol: str = 'lite', benchmark: str = DEFAULT_BENCHMARK,
                    draws=(0,), max_splits: int | None = None) -> list:
    """The grid in a fixed order: task, repeat, fold, method, draw. A split's methods are neighbours, so its data
    is prepared once. Null draws (``draw >= 1``) are left out on tasks whose split regime is not in
    :data:`NULL_REGIMES`. ``max_splits`` keeps each task's first splits of the protocol (a pilot's)."""
    table = benchmark_tasks(benchmark)
    units = []
    for name in tasks:
        task = table.get_task(name)
        allowed = [draw for draw in draws if draw == 0 or getattr(task, 'regime', 'iid') in NULL_REGIMES]
        units += [Unit(name, method, repeat, fold, benchmark, draw)
                  for repeat, fold in task.splits(protocol)[:max_splits] for method in methods
                  for draw in allowed]
    return units


def shuffle_seed(base_seed: int, split_index: int, draw: int) -> int:
    """Seed of the shuffled training labels of a null draw, from the run's base seed, the split and the draw."""
    return int(np.random.SeedSequence([int(base_seed), int(split_index), int(draw)]).generate_state(1)[0])


def parse_shard(text: str) -> tuple:
    match = re.fullmatch(r'(\d+)/(\d+)', text or '')
    if not match or not 1 <= int(match.group(1)) <= int(match.group(2)):
        raise ValueError(f'--shard takes i/n with 1 <= i <= n, got {text!r}.')
    return int(match.group(1)), int(match.group(2))


def shard_units(units: list, index: int, count: int) -> list:
    """Every ``count``-th unit starting at the ``index``-th (1-based): the shards split the grid without overlap."""
    return units[index - 1::count]


def has_result(unit: Unit, output_dir: Path, retry_failed: bool = False) -> bool:
    """Whether the unit is done. A failed result counts as done unless ``retry_failed``."""
    path = unit.path(output_dir)
    if not path.exists():
        return False
    if not retry_failed:
        return True
    try:
        return json.loads(path.read_text()).get('status') == 'ok'
    except json.JSONDecodeError:
        return False


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, TypeError, ValueError):
        return True  # another user's process, or a claim this host cannot read: leave it alone
    return True


#: A takeover lock older than this (seconds) was left by a worker that died holding it: a takeover takes microseconds.
TAKEOVER_LOCK_STALE_SECONDS = 60.0
#: Times a unit whose process ended without a result is run again before it is recorded as failed.
UNIT_RETRIES = 1
#: Processes in a row that end without a result (of any unit) after which an isolated worker stops.
DEAD_PROCESSES_IN_A_ROW = 3


def _dead(holder: dict) -> bool:
    """Whether a claim was left by a process of this host that has died."""
    return holder.get('host') == platform.node() and not _alive(holder.get('pid'))


def _takeable(holder: dict) -> bool:
    """Whether a claim can be taken over: its process has died, and no living parent is still to settle it.

    The process of an isolated worker records its parent (``parent``): when it dies, the parent runs the unit once
    more or records it as failed (:func:`settle_unit`), and marks a claim it leaves for the retry ``settled``.
    Until then another worker leaves the claim alone, so that every death of the unit is counted. A claim with no
    parent, or whose parent has died too, is taken over as soon as its process is dead.
    """
    if not _dead(holder):
        return False
    parent = holder.get('parent')
    return parent is None or bool(holder.get('settled')) or not _alive(parent)


def _lock_takeover(claim: Path) -> Path | None:
    """The exclusive lock on changing a claim that is held (``<claim>.takeover``), or None when another worker
    holds it. A lock older than :data:`TAKEOVER_LOCK_STALE_SECONDS` is removed, for the next attempt."""
    lock = claim.with_name(f'{claim.name}.takeover')
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        try:
            if time.time() - lock.stat().st_mtime > TAKEOVER_LOCK_STALE_SECONDS:
                lock.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        return None
    return lock


def _replace_claim(claim: Path, holder: dict) -> None:
    """Put ``holder`` in place of the claim at once: there is no moment at which the claim is absent."""
    staging = claim.with_name(f'{claim.name}.new-{os.getpid()}')
    try:
        staging.write_text(json.dumps(holder))
        os.replace(staging, claim)
    finally:
        staging.unlink(missing_ok=True)


def _claim_holder(attempts: int = 0, parent: int | None = None) -> dict:
    holder = dict(host=platform.node(), pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat())
    if parent is not None:
        holder['parent'] = parent
    return dict(holder, attempts=attempts) if attempts else holder


def claim_unit(unit: Unit, output_dir: Path, parent: int | None = None) -> bool:
    """Take the unit for this process, so that workers sharing ``output_dir`` run each unit once.

    A claim is a file created exclusively. A claim left by a process of this host that has died is taken over
    under an exclusive lock, with the holder read again under it and the new claim put in place at once; a
    worker that does not get the lock leaves the unit alone. A claim of another host is never touched, nor one
    whose living parent has still to settle it (:func:`_takeable`). The number of times a process died holding the
    unit (``attempts``) is carried over to the new claim. ``parent`` is the process id of the isolated worker that
    started this process, if any.
    """
    path = unit.claim_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            holder = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):  # being written by its claimant, or just released
            return False
        if not _takeable(holder):
            return False
        lock = _lock_takeover(path)
        if lock is None:
            return False
        try:
            try:
                holder = json.loads(path.read_text())  # another worker may have taken it over meanwhile
            except (OSError, json.JSONDecodeError):
                return False
            if not _takeable(holder):
                return False
            _replace_claim(path, _claim_holder(holder.get('attempts', 0), parent))
            return True
        finally:
            lock.unlink(missing_ok=True)
    with os.fdopen(descriptor, 'w') as handle:
        json.dump(_claim_holder(parent=parent), handle)
    return True


def write_result(record: dict, path: Path) -> None:
    """Through a temporary file, so a reader or a parallel process never sees half a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f'.{path.name}.{os.getpid()}')
    staging.write_text(json.dumps(record, indent=2, default=str) + '\n')
    staging.replace(path)


def announce_unit(path: Path, unit: Unit, index: int, output_dir: Path, claimed: bool,
                  header: dict | None = None) -> None:
    """Tell the parent of an isolated worker (``--unit-file``) which unit this process took: its place in the grid
    (``index``, where the parent's next process starts looking, ``--start-at``), where its result, claim and
    trajectory are, and what the result was before (to tell a result written since from an old one).
    ``header`` is the record's fields as far as they are known, for a result the parent has to write."""
    result = unit.path(output_dir)
    try:
        before = result.stat().st_mtime_ns
    except FileNotFoundError:
        before = None
    info = dict(pid=os.getpid(), host=platform.node(), index=index, task=unit.task, method=unit.method,
                split=unit.split_name,
                draw=unit.draw, result=str(result), result_mtime_ns=before,
                trajectory=str(unit.trajectory_path(output_dir)),
                claim=str(unit.claim_path(output_dir)) if claimed else None, header=header)
    staging = path.with_name(f'{path.name}.{os.getpid()}')
    staging.write_text(json.dumps(info, default=str))
    staging.replace(path)


def _has_new_result(info: dict) -> bool:
    try:
        return Path(info['result']).stat().st_mtime_ns != info['result_mtime_ns']
    except FileNotFoundError:
        return False


def _write_failed_result(info: dict, code: int, seconds: float) -> None:
    """The result of a unit whose process ended without one: failed, with its exit code and the entries its
    trajectory file kept, as the failure of a unit that raised."""
    record = dict(info.get('header') or dict(task=info['task'], method=info['method'], split=info['split'],
                                             null_draw=info['draw']))
    how = f'killed by signal {-code}' if code < 0 else f'exit code {code}'
    record.update(status='failed', error=f'UnitProcessDied: the unit process ended ({how}) without writing a '
                                         f'result', process_seconds=seconds)
    partial = Path(info['trajectory'])
    if partial.exists():
        entries = []
        for line in partial.read_text().splitlines():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:  # the line the process died in
                pass
        record['trajectory_partial'] = entries
    write_result(record, Path(info['result']))
    partial.unlink(missing_ok=True)


def settle_unit(info: dict, code: int, seconds: float, attempts: dict) -> str:
    """What the parent of an isolated worker does about the unit its child (``code``) took and left without
    a result: ``'done'`` (the result is there; its claim, if left, is removed), ``'retry'`` (the first time:
    counted in the claim, or in ``attempts`` without one; the next child runs it again), ``'failed'`` (the
    second time: the failed result is written and the claim removed), or ``'left'`` (another worker holds the
    claim now, or the lock on it: not this worker's unit any more)."""
    if not info.get('claim'):
        if _has_new_result(info):
            return 'done'
        attempts[info['result']] = tries = attempts.get(info['result'], 0) + 1
        if tries <= UNIT_RETRIES:
            return 'retry'
        _write_failed_result(info, code, seconds)
        return 'failed'
    claim = Path(info['claim'])
    lock = _lock_takeover(claim)
    if lock is None:
        return 'left'
    try:
        try:
            holder = json.loads(claim.read_text())
        except (OSError, json.JSONDecodeError):
            holder = None
        if holder is None or (holder.get('pid'), holder.get('host')) != (info['pid'], info['host']):
            return 'done' if _has_new_result(info) else 'left'
        if _has_new_result(info):
            claim.unlink(missing_ok=True)
            return 'done'
        tries = holder.get('attempts', 0) + 1
        if tries <= UNIT_RETRIES:
            _replace_claim(claim, dict(holder, attempts=tries, settled=True))
            return 'retry'
        _write_failed_result(info, code, seconds)
        claim.unlink(missing_ok=True)
        return 'failed'
    finally:
        lock.unlink(missing_ok=True)


# ---------------------------------------------------------------------- measurement

def _evidence_rows(n_samples: int, seed: int, stream: int) -> np.ndarray | None:
    """Rows of a fold that the rule evidence reads: all of them, or a seeded subsample of
    ``EVIDENCE_MAX_SAMPLES`` that depends on the fold size and the seed only (None means all)."""
    if n_samples <= EVIDENCE_MAX_SAMPLES:
        return None
    return np.sort(np.random.default_rng([int(seed), stream]).choice(n_samples, size=EVIDENCE_MAX_SAMPLES,
                                                                      replace=False))


def _report_rows(n_samples: int, n_rules: int) -> int:
    """Samples a report can read: all, or as many as ``REPORT_MAX_ENTRIES`` firing degrees allow."""
    return n_samples if n_rules * n_samples <= REPORT_MAX_ENTRIES else REPORT_MAX_ENTRIES // max(n_rules, 1)


def _store_rule_form(info: dict, rule_model, path: Path, X_check: np.ndarray) -> None:
    """Write the rule form, gzipped, through a temporary file; reload it and check its predictions."""
    import gzip
    from ex_fuzzy.rule_import import load_rule_classifier, save_rule_classifier

    try:
        text = save_rule_classifier(rule_model)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f'.{path.name}.{os.getpid()}')
        with gzip.open(staging, 'wt', encoding='utf-8') as handle:
            handle.write(text)
        staging.replace(path)
        reloaded = load_rule_classifier(text)
        agreement = float(np.mean(np.asarray(reloaded.predict(X_check)) == np.asarray(rule_model.predict(X_check))))
        info['rule_form'] = dict(file=f'{path.parent.name}/{path.name}', bytes=int(path.stat().st_size),
                                 reload_agreement=agreement)
    except Exception as error:  # The unit stands without its stored rule form.
        info['rule_form'] = None
        info['rule_form_reason'] = f'rule form not stored: {type(error).__name__}: {error}'


def attach_interpretability_report(record: dict, model, X_train: np.ndarray, y_train: np.ndarray,
                                   feature_names: list, seed: int = 0, X_test: np.ndarray = None,
                                   y_test: np.ndarray = None, rule_form_path: Path = None) -> None:
    """Attach what is known about how readable the fitted model is.

    This is the one place where a per-model interpretability report enters a
    result. ``record['interpretability']`` holds ``complexity`` (the size record)
    and ``report``: ``ex_fuzzy.rule_protocol.rule_report`` of the model's rule
    form on the training fold, or None with ``reason`` when the model has no rule
    form or is too large. Alongside it:

    - ``report_samples`` and ``subsampled``: the report reads at most
      ``REPORT_MAX_ENTRIES`` firing degrees, so a model with many rules is
      reported on a seeded random subsample of the training fold, of at least
      ``REPORT_MIN_SAMPLES`` samples; a model too large for that gets none.
    - ``per_rule``: whether the rules are listed one by one (at most
      ``REPORT_MAX_RULE_ROWS`` of them).
    - ``rule_form_agreement``: the share of those samples on which the rule form
      predicts what the model predicts, 1 for an exact import.
    - ``report_seconds``.

    With the test fold (``X_test``, ``y_test``):

    - ``report_test``, ``report_test_samples``, ``report_test_subsampled``: the
      same report on the test fold, where coverage, support and confidence of the
      rules are measured on data the model did not see.
    - ``evidence``: ``ex_fuzzy.rule_protocol.rule_evidence`` of the rules on
      ``train`` (the naive p-values: the rules were chosen on these samples;
      their ``max_z`` is what null draws are compared with) and on ``test`` (valid
      p-values: is each rule's region enriched in its class on new data?), each on
      at most ``EVIDENCE_MAX_SAMPLES`` samples (``evidence_samples``) chosen from
      the fold size and the seed only, so null draws read the same samples. The
      list of rules is kept when ``per_rule``. ``evidence_seconds``; a failure
      leaves ``evidence`` None and says why in ``evidence_reason``.

    A model over the report limit gets neither report nor evidence (``reason``
    says why): for a null draw that is a missing draw, not a draw without rules
    (whose ``max_z`` is None).

    With ``rule_form_path``, the rule form is written there (gzipped JSON of
    ``ex_fuzzy.rule_import.save_rule_classifier``), so stability across splits and
    null calibration can be computed later without refitting: ``rule_form`` holds
    its ``file`` (relative to the task folder), ``bytes`` and ``reload_agreement``
    (the reloaded form's predictions against the rule form's on the report
    samples, 1 when nothing was lost), or is None with ``rule_form_reason``.

    A report that fails does not fail the unit: its error is kept in ``reason``.
    """
    from ex_fuzzy.rule_import import as_rule_classifier
    from ex_fuzzy.rule_protocol import rule_evidence, rule_report

    info = dict(complexity=record['size'], report=None, reason=None)
    record['interpretability'] = info
    n_rules = record['size'].get('n_rules')
    if n_rules is None:
        info['reason'] = record['size'].get('reason') or 'no rule form'
        return
    n_samples = len(y_train)
    rows = _report_rows(n_samples, n_rules)
    if rows < min(REPORT_MIN_SAMPLES, n_samples):
        info['reason'] = (f'{n_rules} rules: a report on {REPORT_MIN_SAMPLES} samples would exceed '
                          f'{REPORT_MAX_ENTRIES} firing degrees')
        return
    start = time.perf_counter()
    try:
        rule_model = as_rule_classifier(model)
    except TypeError as error:  # counted as rules by its own counter, but with no rule base to evaluate
        info['reason'] = f'no rule form: {error}'
        return
    try:
        if rows < n_samples:
            chosen = np.sort(np.random.default_rng(seed).choice(n_samples, size=rows, replace=False))
            X_report, y_report = X_train[chosen], y_train[chosen]
        else:
            X_report, y_report = X_train, y_train
        per_rule = n_rules <= REPORT_MAX_RULE_ROWS
        info['report'] = rule_report(rule_model, X_report, y_report, per_rule=per_rule)
        agreement = np.mean(np.asarray(rule_model.predict(X_report)) == np.asarray(model.predict(X_report)))
        info.update(report_samples=int(len(y_report)), subsampled=bool(rows < n_samples), per_rule=per_rule,
                    rule_form_agreement=float(agreement))
    except Exception as error:  # The unit's metrics stand without the report.
        info.update(report=None, reason=f'report failed: {type(error).__name__}: {error}')
    info['report_seconds'] = time.perf_counter() - start

    if X_test is not None and info['report'] is not None:
        try:
            test_rows = _report_rows(len(y_test), n_rules)
            if test_rows < len(y_test):
                chosen = np.sort(np.random.default_rng(seed + 1).choice(len(y_test), size=test_rows, replace=False))
                X_seen, y_seen = X_test[chosen], y_test[chosen]
            else:
                X_seen, y_seen = X_test, y_test
            info.update(report_test=rule_report(rule_model, X_seen, y_seen, per_rule=info['per_rule']),
                        report_test_samples=int(len(y_seen)), report_test_subsampled=bool(test_rows < len(y_test)),
                        report_test_reason=None)
        except Exception as error:
            info.update(report_test=None, report_test_reason=f'report failed: {type(error).__name__}: {error}')

    if X_test is not None and info['report'] is not None:
        start = time.perf_counter()
        try:
            evidence, samples = {}, {}
            for name, X_fold, y_fold, stream in (('train', X_train, y_train, 1), ('test', X_test, y_test, 2)):
                chosen = _evidence_rows(len(y_fold), seed, stream)
                if chosen is not None:
                    X_fold, y_fold = X_fold[chosen], y_fold[chosen]
                result = rule_evidence(rule_model, X_fold, y_fold, n_permutations=EVIDENCE_PERMUTATIONS,
                                       random_state=[int(seed), stream])
                if not info['per_rule']:
                    result.pop('rules')
                evidence[name], samples[name] = result, int(len(y_fold))
            info.update(evidence=evidence, evidence_samples=samples, evidence_reason=None)
        except Exception as error:
            info.update(evidence=None, evidence_reason=f'evidence failed: {type(error).__name__}: {error}')
        info['evidence_seconds'] = time.perf_counter() - start
    if rule_form_path is not None and info['report'] is not None:
        _store_rule_form(info, rule_model, Path(rule_form_path), X_report)


class UnitTimeout(Exception):
    """A unit ran past ``--unit-timeout``."""


class _Deadline:
    """Raise :class:`UnitTimeout` in the main thread after ``seconds`` (POSIX only; 0 or None disables)."""

    def __init__(self, seconds: float | None):
        self.active = bool(seconds) and hasattr(signal, 'SIGALRM') \
            and threading.current_thread() is threading.main_thread()
        self.seconds = seconds

    def __enter__(self) -> '_Deadline':
        if self.active:
            def expire(signum, frame):
                raise UnitTimeout(f'no result after {self.seconds:.0f} s')
            self.previous = signal.signal(signal.SIGALRM, expire)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *exc) -> None:
        if self.active:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.previous)


def run_unit(unit: Unit, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
             n_classes: int, problem_type: str, feature_names: list, seed: int = 0, smoke: bool = False,
             labels_seed: int = None, rule_form_path: Path = None) -> dict:
    """Fit one method on one prepared split and measure it.

    A null draw (``unit.draw >= 1``) runs exactly the same way on training labels shuffled with
    ``labels_seed``: the fit, the scores on the (real) test fold and the reports. Its training evidence is
    then measured on the shuffled labels the learner saw.
    """
    method = REGISTRY[unit.method]
    if unit.draw:
        if labels_seed is None:
            raise ValueError('A null draw needs the seed of its shuffled labels.')
        from ex_fuzzy.rule_protocol import permuted_labels
        y_train = permuted_labels(y_train, labels_seed)
    model, fit_kwargs = method.build(seed, n_classes, y_train, smoke)
    # Learners that ignore their own random_state somewhere (imodels' FIGS on more than two classes) draw from
    # NumPy's global generator: seeding it makes every unit reproducible.
    np.random.seed(int(seed) % 2 ** 32)
    start = time.perf_counter()
    model.fit(X_train, y_train, **fit_kwargs)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predicted, proba = labels_and_probabilities(model, X_test, n_classes)
    predict_seconds = time.perf_counter() - start
    record = compute_metrics(y_test, proba, predicted, problem_type)
    record.update(fit_seconds=fit_seconds, predict_seconds=predict_seconds, size=method.size(model))
    attach_interpretability_report(record, model, X_train, y_train, feature_names, seed=seed, X_test=X_test,
                                   y_test=y_test, rule_form_path=rule_form_path)
    return record


def prior_metrics(y_fit: np.ndarray, y_test: np.ndarray, n_classes: int, problem_type: str) -> dict:
    """Test scores of the class frequencies of the data fitted on: what an equal-time run returns when no
    configuration finished within its budget (the declared fallback)."""
    counts = np.bincount(np.asarray(y_fit, dtype=int), minlength=n_classes).astype(float)
    prior = counts / counts.sum()
    return compute_metrics(y_test, np.tile(prior, (len(y_test), 1)),
                           np.full(len(y_test), int(np.argmax(prior))), problem_type)


def _thinned(values, limit: int = 5000) -> list:
    """At most ``limit`` evenly spaced values, the last always kept: the per-generation log of a long search."""
    values = np.asarray(values)
    if len(values) > limit:
        values = values[np.unique(np.r_[np.linspace(0, len(values) - 1, limit - 1).astype(int), len(values) - 1])]
    return values.tolist()


def _store_selected_rule_form(model, size: dict, path: Path, X_check: np.ndarray) -> dict:
    """Store a chosen model's rule form without the report (the models of the shorter budgets)."""
    from ex_fuzzy.rule_import import as_rule_classifier

    if size.get('n_rules') is None:
        return dict(rule_form=None, rule_form_reason=size.get('reason') or 'no rule form')
    try:
        rule_model = as_rule_classifier(model)
    except TypeError as error:
        return dict(rule_form=None, rule_form_reason=f'no rule form: {error}')
    info = {}
    _store_rule_form(info, rule_model, path, X_check[:max(_report_rows(len(X_check), size['n_rules']), 1)])
    return info


def run_equal_time_unit(unit: Unit, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                        y_test: np.ndarray, n_classes: int, problem_type: str, feature_names: list, seed: int,
                        budget: float, hard_cap: float, min_configs: int = et.MIN_CONFIGS,
                        max_configs: int = et.MAX_CONFIGS, labels_seed: int = None,
                        output_dir: Path = None, structure: dict | None = None) -> dict:
    """Run one learner of :data:`EQUAL_TIME_REGISTRY` on one prepared split under the equal-time protocol.

    The training fold is split 80/20 (``equal_time.inner_split``), following the task's regime as
    ``structure`` (:func:`inner_structure`) gives it: stratified, forward in time, or group-disjoint; the
    result keeps how (``inner_split``). A one-shot learner runs a random search
    (``equal_time.random_search``), told the time left if it stops itself (``equal_time.time_limit``); an
    anytime learner one search that fills ``budget``
    (``equal_time.anytime_entries``) and, with ``tuning``, the tuning phase of ``min_configs``
    configurations. Every entry of the trajectory holds its configuration, its charged times (``finished``
    is when its model was available), its validation score, its test scores and its size.

    The result has the scores of the model chosen within ``budget`` at the top level, as a stated unit has,
    or the class frequencies' (``fallback``) when no model finished in time, and:

    - ``selections``: positions in ``trajectory`` of the model chosen within each budget of
      ``equal_time.budget_grid`` (``budgets``), within the whole budget (``at_budget``) and among the first
      ``min_configs`` configurations (``tuned``, the TabArena column);
    - ``reports``: :func:`attach_interpretability_report` of the models at the budget and tuned, measured on
      the 80% they were fitted on and on the test fold, each storing its rule form;
    - ``rule_forms``: the stored rule forms of the models of the shorter budgets.

    A null draw (``unit.draw >= 1``) runs the same way on training labels shuffled with ``labels_seed``.
    """
    learner = EQUAL_TIME_REGISTRY[unit.method]
    if unit.draw:
        if labels_seed is None:
            raise ValueError('A null draw needs the seed of its shuffled labels.')
        from ex_fuzzy.rule_protocol import permuted_labels
        y_train = permuted_labels(y_train, labels_seed)
    fit_rows, validation_rows, split_info = et.inner_split(y_train, seed, **(structure or {}))
    X_fit, y_fit = X_train[fit_rows], y_train[fit_rows]
    X_validation, y_validation = X_train[validation_rows], y_train[validation_rows]

    def configurations(index: int) -> dict:
        return et.configuration(learner.name, index, learner.default, learner.space)

    def fit(config: dict, time_limit: float | None = None, anytime: bool = False):
        if time_limit is None and learner.stops_itself:
            time_limit = budget  # the anytime search and its tuning phase
        model, fit_kwargs = learner.build(config, seed, n_classes, y_fit, time_limit, anytime)
        np.random.seed(int(seed) % 2 ** 32)  # as in run_unit: FIGS draws from NumPy's global generator
        model.fit(X_fit, y_fit, **fit_kwargs)
        return model

    def validate(model) -> dict:
        proba = class_probabilities(model, X_validation, n_classes)
        scores = compute_metrics(y_validation, proba, np.argmax(proba, axis=1), problem_type)
        metric = scores['metric'] if scores['metric_error'] is not None else 'log_loss'  # ROC AUC needs both classes
        error = scores['metric_error'] if scores['metric_error'] is not None else scores['log_loss']
        return dict(selection_error=float(error) if np.isfinite(error) else math.inf, selection_metric=metric,
                    validation={key: scores[key] for key in ('metric_error', 'log_loss', 'accuracy', 'roc_auc')})

    def measure(model) -> dict:
        start = time.perf_counter()
        predicted, proba = labels_and_probabilities(model, X_test, n_classes)
        test = compute_metrics(y_test, proba, predicted, problem_type)
        predict_seconds = time.perf_counter() - start
        try:
            size = learner.size(model)
        except Exception as error:  # the scores stand; the model just has no size to be matched on
            size = no_rule_form(f'size failed: {type(error).__name__}: {error}')
        return dict(test=test, predict_seconds=predict_seconds, size=size)

    partial = unit.trajectory_path(output_dir) if output_dir is not None else None
    if partial is not None:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text('')

    def keep(entry: dict) -> None:
        if partial is not None:
            with partial.open('a') as handle:
                handle.write(json.dumps(entry, default=str) + '\n')

    record = dict(protocol=dict(name='equal-time', budget_seconds=float(budget), hard_cap_seconds=float(hard_cap),
                                min_configs=int(min_configs), max_configs=int(max_configs),
                                validation_share=et.VALIDATION_SHARE, budget_fractions=list(et.BUDGET_FRACTIONS),
                                space_seed=et.SPACE_SEED, reserve_share=et.RESERVE_SHARE,
                                min_time_left=et.MIN_TIME_LEFT,
                                time_limits='a one-shot learner that stops itself is told the time left less the '
                                            'reserve (reserve_share of T), or its own limit (T less the reserve) '
                                            'with less than min_time_left seconds left; the configuration the '
                                            'time left shortened is fitted again under its own limit for the '
                                            'TabArena column (phase own_limit)',
                                clock='wall seconds of fitting and validation scoring; loading the learner\'s '
                                      'libraries, test scoring, sizing and reports are not charged'),
                  learner=learner.describe(), n_fit=int(len(fit_rows)), n_validation=int(len(validation_rows)),
                  inner_split=split_info)
    # Load the learner's libraries before any clock starts: in a fresh process (--isolate) their import, about a
    # second for interpret, would be charged to the first fit.
    learner.build(configurations(0), seed, n_classes, y_fit, budget if learner.stops_itself else None, False)
    if learner.anytime:
        config = configurations(0)
        wall, cpu = time.perf_counter(), time.process_time()
        # The learner stops itself at the budget; the cutoff only guards against a generation that never ends.
        with et.Cutoff(et.cut_seconds(budget, True) + hard_cap):
            model = fit(config, anytime=True)
        record['anytime'] = dict(wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu,
                                 generations=int(model.n_generations_run_),
                                 stopped_by_time=bool(model.stopped_by_time_),
                                 search_log={key: _thinned(values) for key, values in model.search_log_.items()})
        search = et.anytime_entries(model, config, validate, measure)
        for entry in search.entries:
            keep(entry)
        entries, models = list(search.entries), dict(search.models)
        record['search'] = dict(stopped=search.stopped, charged_seconds=search.charged)
        if learner.tuning:
            tuning = et.random_search('tuning', configurations, fit, validate, measure, budget=0.0,
                                      cut=et.cut_seconds(budget, learner.stops_itself), min_configs=min_configs,
                                      max_configs=min_configs, hard_cap=hard_cap, on_entry=keep)
            offset = len(entries)
            entries += tuning.entries
            models.update({offset + position: model for position, model in tuning.models.items()})
            record['tuning'] = dict(stopped=tuning.stopped, charged_seconds=tuning.charged)
        tuned_phase = 'tuning' if learner.tuning else None
    else:
        search = et.random_search('search', configurations, fit, validate, measure, budget=budget,
                                  cut=et.cut_seconds(budget, learner.stops_itself), min_configs=min_configs,
                                  max_configs=max_configs, hard_cap=hard_cap, on_entry=keep,
                                  time_limits=(lambda start: et.time_limit(budget, start))
                                  if learner.stops_itself else None)
        entries, models = search.entries, search.models
        record['search'] = dict(stopped=search.stopped, charged_seconds=search.charged,
                                own_limit_seconds=search.own_limit_seconds)
        tuned_phase = 'search'

    budgets = {format(value, '.6g'): et.best_within(entries, value) for value in et.budget_grid(budget)}
    chosen = et.best_within(entries, budget)
    tuned = et.best_of_first(entries, min_configs, tuned_phase) if tuned_phase else None
    record.update(trajectory=entries, selections=dict(budgets=budgets, at_budget=chosen, tuned=tuned),
                  fallback=prior_metrics(y_fit, y_test, n_classes, problem_type))
    record['n_entries'] = {status: sum(entry['status'] == status for entry in entries)
                           for status in ('ok', 'cut', 'failed')}
    if chosen is not None:
        record.update(entries[chosen]['test'], size=entries[chosen]['size'], selected=entries[chosen]['config'],
                      used_fallback=False)
    else:
        record.update(record['fallback'], size=no_rule_form('no configuration finished within the budget'),
                      selected=None, used_fallback=True)

    def tag(position: int) -> str:
        return f"{entries[position]['phase'][0]}{entries[position]['index']}"

    reports, rule_forms = {}, {}
    for position in sorted({position for position in (chosen, tuned) if position is not None}):
        holder = dict(size=entries[position]['size'])
        attach_interpretability_report(holder, models[position], X_fit, y_fit, feature_names, seed=seed,
                                       X_test=X_test, y_test=y_test,
                                       rule_form_path=None if output_dir is None else
                                       unit.rule_form_path(output_dir, tag(position)))
        reports[str(position)] = holder['interpretability']
    for position in sorted({position for position in budgets.values() if position is not None} - {chosen, tuned}):
        rule_forms[str(position)] = (dict(rule_form=None, rule_form_reason='no output folder') if output_dir is None
                                     else _store_selected_rule_form(models[position], entries[position]['size'],
                                                                    unit.rule_form_path(output_dir, tag(position)),
                                                                    X_fit))
    record.update(reports=reports, rule_forms=rule_forms,
                  interpretability=reports.get(str(chosen)) if chosen is not None else None,
                  # Every fit of the unit: the anytime search (incumbents finalized) and each configuration.
                  fit_seconds=float(record.get('anytime', {}).get('wall_seconds', 0.0)
                                    + sum(entry.get('fit_seconds', 0.0) for entry in entries)),
                  predict_seconds=entries[chosen]['predict_seconds'] if chosen is not None else None)
    return record


def environment() -> dict:
    packages = {}
    for name in ('numpy', 'scikit-learn', 'pandas', 'pymoo', 'ex_fuzzy', 'openml', 'interpret-core', 'imodels',
                 'wittgenstein'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(keel.environment(), packages=packages)


def inner_structure(data: TaskData, train: np.ndarray) -> dict:
    """How the equal-time protocol divides a training fold: the keyword arguments of
    ``equal_time.inner_split`` for the task's regime (none for IID, the default)."""
    task = data.task
    regime = getattr(task, 'regime', 'iid')
    if regime == 'temporal':
        return dict(time=_numeric_values(data.X[task.time_on].iloc[train]))
    if regime == 'grouped':
        if data.groups is None:
            raise ValueError(f'{task.name} is grouped, but its data has no groups.')
        return dict(groups=data.groups[train], group_labels=task.group_labels, stratify=bool(task.stratify_on))
    return {}


def prepare_split(data: TaskData, repeat: int, fold: int, structure: bool = False) -> dict:
    """The arrays of one split, preprocessed with statistics of its training fold only; with ``structure``,
    also how its training fold divides for the equal-time protocol (:func:`inner_structure`)."""
    train, test = data.split(repeat, fold)
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    preprocessor = Preprocessor()
    return dict(X_train=preprocessor.fit_transform(data.X.iloc[train]), y_train=data.y[train],
                X_test=preprocessor.transform(data.X.iloc[test]), y_test=data.y[test],
                feature_names=preprocessor.feature_names_, preprocessing=preprocessor.summary(),
                n_train=int(len(train)), n_test=int(len(test)),
                structure=inner_structure(data, train) if structure else None)


def _selected(values: list | None, known: tuple, what: str, parser) -> list:
    if not values:
        return list(known)
    unknown = [value for value in values if value not in known]
    if unknown:
        parser.error(f'Unknown {what}: {", ".join(unknown)}. Known: {", ".join(known)}')
    return [value for value in known if value in values]  # the registry's order, without duplicates


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--benchmark', choices=tuple(BENCHMARKS), default=DEFAULT_BENCHMARK,
                        help='"tabarena-v0.1": 38 tasks from OpenML (default). "beyondarena": 98 tasks with '
                             'their official splits from Hugging Face.')
    parser.add_argument('--tasks', nargs='*', default=None, help="Task names; all the benchmark's by default.")
    parser.add_argument('--methods', nargs='*', default=None, help='Method names; the whole registry by default.')
    parser.add_argument('--protocol', choices=ALL_PROTOCOLS, default='lite',
                        help='"lite": the first split of every task (default). "full": every split the '
                             'benchmark runs. "core2k" (BeyondArena only): the splits of its leaderboard.')
    parser.add_argument('--largest-first', action='store_true',
                        help='Run the tasks with the most cells (rows times features) first, so that the end of a '
                             'grid shared by claiming workers is made of short units.')
    parser.add_argument('--max-splits', type=int, default=None, metavar='K',
                        help="Only each task's first K splits of the protocol (with --protocol full: the folds of "
                             'the first repeat first), for pilots.')
    parser.add_argument('--shard', default=None, metavar='i/n',
                        help='Run only the i-th of n interleaved slices of the selected grid.')
    parser.add_argument('--splits', choices=SPLIT_SOURCES, default=None,
                        help='The official splits of the benchmark by default: "openml" for TabArena-v0.1, '
                             '"beyondarena" for BeyondArena. "local" (TabArena-v0.1 only): seeded stratified '
                             'splits, marked as such in every result.')
    parser.add_argument('--seed', type=int, default=0,
                        help='Base seed; a unit is seeded with seed + its split number (n_folds * repeat + fold).')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Default: benchmarks/results/tabarena or benchmarks/results/beyondarena.')
    parser.add_argument('--cache-dir', default=None,
                        help='Data cache: OpenML\'s for TabArena-v0.1 (default: EX_FUZZY_OPENML_CACHE, then '
                             '~/.openml); the BeyondArena files (default: EX_FUZZY_BEYONDARENA_CACHE, then '
                             '~/.cache/ex_fuzzy/beyondarena).')
    parser.add_argument('--null-draws', type=int, default=0, metavar='B',
                        help='Also run every unit B times on shuffled training labels (null draws, written under '
                             '<task>/null/), on IID tasks only. 19 is the fewest that can give p < 0.05.')
    parser.add_argument('--null-only', action='store_true',
                        help='Run only the null draws of the selected grid (the real units are left alone).')
    parser.add_argument('--unit-timeout', type=float, default=None, metavar='SECONDS',
                        help='Record a unit as failed when it runs longer than this.')
    parser.add_argument('--equal-time', type=float, default=None, metavar='SECONDS',
                        help='Run the equal-time protocol (equal_time.py) with a budget of this many charged '
                             'seconds per learner and split, on its own learners (--list-methods --equal-time T) '
                             'and into its own folder.')
    parser.add_argument('--hard-cap', type=float, default=None, metavar='SECONDS',
                        help=f'With --equal-time: charged seconds after which a search stops whatever it has done '
                             f'(default {HARD_CAP_BUDGETS} budgets).')
    parser.add_argument('--min-configs', type=int, default=et.MIN_CONFIGS,
                        help='With --equal-time: configurations a search runs before the budget can stop it, and '
                             'the size of the tuned (TabArena) column (default: the default and 25 random ones).')
    parser.add_argument('--max-configs', type=int, default=et.MAX_CONFIGS,
                        help='With --equal-time: configurations after which a search stops (default 200, TabArena\'s).')
    parser.add_argument('--threads', type=int, default=1,
                        help='With --equal-time: BLAS and OpenMP threads of the process (default 1, so that parallel '
                             'runs do not compete inside one learner).')
    parser.add_argument('--smoke', action='store_true',
                        help='Cut the genetic search to a token budget to test the harness. '
                             'Results are marked and are not aggregated.')
    parser.add_argument('--force', action='store_true', help='Recompute units that already have a result.')
    parser.add_argument('--claim', action='store_true',
                        help='Share the grid with other workers on the same output directory: each unit is '
                             'claimed before it runs, so every worker keeps busy until the grid is done. Start as '
                             'many processes with --claim as should run at once.')
    parser.add_argument('--isolate', action='store_true',
                        help='Run every unit in a fresh Python process, one after another (this process only '
                             'starts them, each with --max-units 1). A process that has run one unit can run the '
                             'next more slowly, so timed runs isolate their units.')
    parser.add_argument('--max-units', type=int, default=None, metavar='N',
                        help='Stop after running N units, with no line for the units skipped; exit with 3 when no '
                             'unit was left to run.')
    parser.add_argument('--retry-failed', action='store_true', help='Recompute units whose result is a failure.')
    parser.add_argument('--start-at', type=int, default=0, metavar='K',
                        help='Look for a unit to run from the K-th of the selected grid on (0-based), and from the first '
                             'one when there is none from there: --isolate gives each process the place where the '
                             'last one found its unit, so that the finished units before it are not looked at again.')
    parser.add_argument('--unit-file', type=Path, default=None, help=argparse.SUPPRESS)  # --isolate's channel
    parser.add_argument('--list-tasks', action='store_true', help='Print the task table and exit.')
    parser.add_argument('--list-methods', action='store_true', help='Print the methods and exit.')
    parser.add_argument('--list-units', action='store_true',
                        help='Print the selected "<task> <method> <split>[ d<draw>]" grid and exit.')
    options = parser.parse_args(argv)
    if options.null_draws < 0 or (options.null_only and options.null_draws < 1):
        parser.error('--null-draws takes a number of draws >= 0, and --null-only needs at least one.')
    equal_time = options.equal_time is not None
    if equal_time:
        if not options.equal_time > 0:
            parser.error(f'--equal-time takes a positive number of seconds, not {options.equal_time}.')
        if options.unit_timeout:
            parser.error('--unit-timeout does not combine with --equal-time, whose searches have their own hard cap '
                         '(--hard-cap) and cut single fits at the budget.')
        if options.smoke:
            parser.error('--smoke cuts the stated budget; for a quick equal-time run give a small --equal-time.')
        options.hard_cap = options.hard_cap or HARD_CAP_BUDGETS * options.equal_time
        if options.hard_cap < options.equal_time:
            parser.error(f'--hard-cap ({options.hard_cap}) is below the budget ({options.equal_time}).')
        if not 1 <= options.min_configs <= options.max_configs:
            parser.error('--min-configs and --max-configs need 1 <= min <= max.')
        if options.threads < 1:
            parser.error('--threads takes at least 1.')
    elif options.hard_cap is not None:
        parser.error('--hard-cap belongs to --equal-time.')
    registry = EQUAL_TIME_REGISTRY if equal_time else REGISTRY
    table = benchmark_tasks(options.benchmark)
    if options.protocol not in table.PROTOCOLS:
        parser.error(f'{options.benchmark} has the protocols {", ".join(table.PROTOCOLS)}, not {options.protocol!r}.')
    official = OFFICIAL_SPLITS[options.benchmark]
    options.splits = options.splits or official
    if options.splits not in (official, 'local') or (options.splits == 'local' and options.benchmark != 'tabarena-v0.1'):
        parser.error(f'{options.benchmark} runs on {official!r} splits' +
                     (' or "local" ones' if options.benchmark == 'tabarena-v0.1' else '') +
                     f', not {options.splits!r}.')
    options.output_dir = options.output_dir or (EQUAL_TIME_OUTPUTS if equal_time else DEFAULT_OUTPUTS)[options.benchmark]

    if options.list_tasks:
        for task in table.TASKS:
            if isinstance(task, BeyondArenaTask):
                print(f'{task.name} regime={task.regime} rows={task.n_rows} features={task.n_features} '
                      f'classes={task.n_classes} metric={task.metric} splits_core2k={task.core2k} '
                      f'splits_full={len(task.splits("full"))} text_columns={task.n_text_columns} '
                      f'MB={task.table_bytes / 1e6:.1f}')
            else:
                print(f'{task.name} task={task.task_id} rows={task.n_rows} features={task.n_features} '
                      f'classes={task.n_classes} metric={task.metric} splits_full={len(task.splits("full"))}')
        return 0
    if options.list_methods:
        for method in registry.values():
            state = 'available' if method.available() else f'MISSING package {method.requires}'
            print(f'{method.name} [{method.family}] {method.label}: {state}')
            if equal_time:
                print(f'    default {json.dumps(method.default)}; searched: {", ".join(method.space)}; '
                      f'{method.source}')
        return 0

    tasks = _selected(options.tasks, tuple(task.name for task in table.TASKS), 'task(s)', parser)
    methods = _selected(options.methods, tuple(registry), 'method(s)', parser)
    for name in [name for name in methods if not registry[name].available()]:
        print(f'Skipping {name}: the optional package {registry[name].requires!r} is not installed '
              f'(pip install {registry[name].requires}).', flush=True)
        methods.remove(name)
    draws = tuple(range(0 if not options.null_only else 1, options.null_draws + 1))
    if options.largest_first:
        tasks = sorted(tasks, key=lambda name: (-table.get_task(name).n_rows * table.get_task(name).n_features,
                                                name))
    if options.max_splits is not None and options.max_splits < 1:
        parser.error('--max-splits must be at least 1')
    if options.start_at < 0:
        parser.error('--start-at takes a place in the grid, 0 or more.')
    if options.max_units is not None and (options.max_units < 1 or options.isolate):
        parser.error('--max-units takes at least 1, and --isolate sets it for the processes it starts.')
    units = enumerate_units(tasks, methods, options.protocol, options.benchmark, draws=draws,
                            max_splits=options.max_splits)
    if options.null_draws:
        excluded = [name for name in tasks if getattr(table.get_task(name), 'regime', 'iid') not in NULL_REGIMES]
        if excluded:
            print(f'No null draws on {len(excluded)} task(s) whose split is not IID: {", ".join(excluded)}',
                  flush=True)
    if options.shard:
        try:
            units = shard_units(units, *parse_shard(options.shard))
        except ValueError as error:
            parser.error(str(error))
    if options.list_units:
        for unit in units:
            print(f'{unit.task} {unit.method} {unit.split_name}' + (f' d{unit.draw}' if unit.draw else ''))
        return 0

    if options.isolate:
        return run_isolated(argv)

    system = environment()
    total, failures, ran = len(units), 0, 0
    data, prepared, prepared_key = None, None, None

    def skipped(line: str) -> None:  # a process started for one unit would list every unit before it
        if options.max_units is None:
            print(line, flush=True)

    def scanned():  # (position, unit) from --start-at on and, when none of those was run, once all of them
        for first in dict.fromkeys((options.start_at, 0)):
            for index in range(first, total):
                yield index + 1, units[index]
            if ran:
                return

    for position, unit in scanned():
        if options.max_units is not None and ran >= options.max_units:
            break
        head = f'[{position}/{total}] {unit.task} {unit.method} {unit.split_name}' + (
            f' null d{unit.draw}' if unit.draw else '')
        if not options.force and has_result(unit, options.output_dir, options.retry_failed):
            skipped(f'{head} skipped: result exists')
            continue
        if options.claim:
            if not claim_unit(unit, options.output_dir, parent=os.getppid() if options.unit_file else None):
                skipped(f'{head} skipped: claimed by another worker')
                continue
            if not options.force and has_result(unit, options.output_dir, options.retry_failed):
                unit.claim_path(options.output_dir).unlink(missing_ok=True)  # finished while this one looked
                skipped(f'{head} skipped: result exists')
                continue
        if options.unit_file:
            announce_unit(options.unit_file, unit, position - 1, options.output_dir, options.claim)
        task = table.get_task(unit.task)
        try:  # Data that cannot be had stops the run: it is not a result of any method.
            if data is None or data.task.name != unit.task:
                data, prepared_key = load_task(task, options.splits, options.cache_dir), None
            if prepared_key != (unit.task, unit.repeat, unit.fold):
                prepared = prepare_split(data, unit.repeat, unit.fold, structure=equal_time)
                prepared_key = (unit.task, unit.repeat, unit.fold)
        except Exception as error:
            if options.claim:
                unit.claim_path(options.output_dir).unlink(missing_ok=True)
            print(f'{head} STOPPED, no data: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
            return 2

        method = registry[unit.method]
        split_index = task.split_index(unit.repeat, unit.fold)
        record = dict(benchmark=options.benchmark, task=task.name,
                      tabarena_task_name=getattr(task, 'tabarena_name', task.name),
                      split_regime=getattr(task, 'regime', 'iid'), task_id=task.task_id,
                      dataset_id=task.dataset_id, method=unit.method,
                      method_label=method.label, family=method.family, repeat=unit.repeat, fold=unit.fold,
                      tabarena_split_index=split_index, problem_type=task.problem_type,
                      n_samples=task.n_rows, n_features=task.n_features, n_classes=task.n_classes,
                      splits_source=data.splits_source,
                      budget='equal-time' if equal_time else 'smoke' if options.smoke else 'stated',
                      seed=options.seed + split_index, null_draw=unit.draw,
                      labels='shuffled' if unit.draw else 'real',
                      labels_seed=shuffle_seed(options.seed, split_index, unit.draw) if unit.draw else None,
                      configuration=method.describe() if equal_time else method_configuration(unit.method,
                                                                                              options.smoke),
                      preprocessing=prepared['preprocessing'], n_train=prepared['n_train'],
                      n_test=prepared['n_test'], created_utc=datetime.now(timezone.utc).isoformat(),
                      environment=system, units_before_in_process=ran)
        if options.unit_file:
            announce_unit(options.unit_file, unit, position - 1, options.output_dir, options.claim, header=record)
        started = time.perf_counter()
        try:
            if equal_time:
                from threadpoolctl import threadpool_limits
                record['threads'] = options.threads
                record['load_average'] = dict(start=list(os.getloadavg()))
                with threadpool_limits(limits=options.threads):
                    record.update(run_equal_time_unit(
                        unit, prepared['X_train'], prepared['y_train'], prepared['X_test'], prepared['y_test'],
                        task.n_classes, task.problem_type, prepared['feature_names'], seed=record['seed'],
                        budget=options.equal_time, hard_cap=options.hard_cap, min_configs=options.min_configs,
                        max_configs=options.max_configs, labels_seed=record['labels_seed'],
                        output_dir=options.output_dir, structure=prepared['structure']))
            else:
                with _Deadline(options.unit_timeout):
                    record.update(run_unit(unit, prepared['X_train'], prepared['y_train'], prepared['X_test'],
                                           prepared['y_test'], task.n_classes, task.problem_type,
                                           prepared['feature_names'], seed=record['seed'], smoke=options.smoke,
                                           labels_seed=record['labels_seed'],
                                           rule_form_path=unit.rule_form_path(options.output_dir)))
            record['status'] = 'ok'
        except (Exception, et.FitCut) as error:  # A failed unit must stay visible, not vanish.
            record.update(status='failed', error=f'{type(error).__name__}: {error}',
                          traceback=traceback.format_exc())
            failures += 1
            partial = unit.trajectory_path(options.output_dir)
            if equal_time and partial.exists():  # what the search did before it failed
                record['trajectory_partial'] = [json.loads(line) for line in partial.read_text().splitlines()
                                                if line.strip()]
        record['total_seconds'] = time.perf_counter() - started
        if 'load_average' in record:  # how busy the machine was: a budget in seconds holds at one load
            record['load_average']['end'] = list(os.getloadavg())
        write_result(record, unit.path(options.output_dir))
        ran += 1
        if equal_time:
            unit.trajectory_path(options.output_dir).unlink(missing_ok=True)
        if options.claim:
            unit.claim_path(options.output_dir).unlink(missing_ok=True)
        if record['status'] == 'ok':
            value = record['metric_value']
            line = (f'{head} {record["metric"]}={"nan" if value is None else format(value, ".4f")} '
                    f'acc={record["accuracy"]:.4f} rules={record["size"]["n_rules"]} ')
            if equal_time:
                counts = record['n_entries']
                line += (f'entries={counts["ok"]} ok/{counts["cut"]} cut/{counts["failed"]} failed '
                         f'charged={record["search"]["charged_seconds"]:.0f}s'
                         + (' FALLBACK' if record['used_fallback'] else ''))
            else:
                line += f'fit={record["fit_seconds"]:.1f}s'
            print(line, flush=True)
        else:
            print(f'{head} FAILED after {record["total_seconds"]:.1f}s: {record["error"]}', flush=True)
    if options.max_units is not None and not ran:
        return NOTHING_LEFT
    return 1 if failures else 0


def run_isolated(argv: list, call: Callable | None = None) -> int:
    """Run the grid of ``argv`` one unit per fresh process (``--max-units 1``) until no unit is left.

    A process whose unit failed has written the failure as its result, so the next one goes on. A process that
    ends without a result (killed, out of memory, a fault in a native library, an exception outside the unit)
    tells this one which unit it took (``--unit-file``): the unit is run again once, and then recorded as failed
    (:func:`settle_unit`). The worker stops after :data:`DEAD_PROCESSES_IN_A_ROW` such processes in a row, or at
    once when the data cannot be had (exit 2). Each process looks for its unit from the place of the last one's
    (``--start-at``): the units before it were finished or held, and a process that finds none from there looks
    from the first unit on, so that a unit a dead worker left is still run.
    """
    import subprocess
    import tempfile

    call = call or subprocess.call
    child = [sys.executable, '-u', str(Path(__file__).resolve()), *[arg for arg in argv if arg != '--isolate'],
             '--max-units', '1']
    failed, dead_in_a_row, attempts, start_at = False, 0, {}, None
    with tempfile.TemporaryDirectory(prefix='isolated-') as folder:
        unit_file = Path(folder) / 'unit.json'
        while True:
            unit_file.unlink(missing_ok=True)
            started = time.perf_counter()
            place = [] if start_at is None else ['--start-at', str(start_at)]
            code = call([*child, '--unit-file', str(unit_file), *place])
            if code == NOTHING_LEFT:
                return 1 if failed else 0
            try:
                info = json.loads(unit_file.read_text())
            except (OSError, json.JSONDecodeError):  # the process ended before it took a unit
                info = None
            if info:
                start_at = info['index']  # the units before it were finished or held when it looked
            if code == 0:
                dead_in_a_row = 0
                continue
            if code == 2:
                print(f'A unit process ended with exit code {code}: this worker stops.', file=sys.stderr, flush=True)
                return code
            outcome = settle_unit(info, code, time.perf_counter() - started, attempts) if info else None
            if outcome == 'done':
                failed = failed or code == 1  # a unit that failed wrote its failure; one that died after it, not
                dead_in_a_row = 0
                continue
            failed = failed or code == 1 or outcome == 'failed'
            dead_in_a_row += 1
            unit = f"{info['task']} {info['method']} {info['split']}" if info else 'no unit'
            print(f'A unit process ended with exit code {code} without a result ({unit}: '
                  f'{outcome or "not taken"}).', file=sys.stderr, flush=True)
            if dead_in_a_row >= DEAD_PROCESSES_IN_A_ROW:
                print(f'{dead_in_a_row} unit processes in a row ended without a result: this worker stops.',
                      file=sys.stderr, flush=True)
                return code if code > 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
