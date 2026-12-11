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
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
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

    return TaskData(task, X, y, [str(name) for name in class_names], split, 'beyondarena')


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
        keep = np.array([np.unique(matrix[:, index]).size > 1 for index in range(matrix.shape[1])], dtype=bool)
        self.keep_ = keep
        self.feature_names_ = [name for name, kept in zip(names, keep) if kept]
        self.categorical_ = np.array([flag for flag, kept in zip(categorical, keep) if kept], dtype=bool)
        self.dropped_constant_ = [name for name, kept in zip(names, keep) if not kept]
        return self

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
                codes = {level: float(index) for index, level in enumerate(spec['levels'])}
                other = float(len(spec['levels']))
                blocks.append(np.array([codes.get(value, other) for value in column.astype(object).tolist()],
                                       dtype=float))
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

class OneVsRestRules:
    """Binary-only rule learners (RuleFit, RIPPER) on any number of classes.

    A binary task fits one model for class 1. A multiclass task fits one model
    per class against the rest, and the class probabilities are the positive
    probabilities of those models divided by their sum.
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
        positive = np.column_stack([np.asarray(model.predict_proba(X), dtype=float)[:, 1]
                                    for model in self.models_])
        if positive.shape[1] == 1:
            return np.column_stack([1.0 - positive[:, 0], positive[:, 0]])
        totals = positive.sum(axis=1, keepdims=True)
        return np.divide(positive, totals, out=np.full_like(positive, 1.0 / positive.shape[1]),
                         where=totals > 0)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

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


def _build_hstree(seed: int, n_classes: int, y_train, smoke: bool) -> tuple:
    # Before version 3, imodels returns HSTree's shrunk leaf values from predict_proba unnormalized under
    # scikit-learn >= 1.3 (rows do not sum to 1), which would corrupt the log loss.
    version = importlib.metadata.version('imodels')
    if int(version.split('.')[0]) < 3:
        raise RuntimeError(f'HSTreeClassifier needs imodels >= 3 for probabilities; this is imodels {version}.')
    from imodels import HSTreeClassifier
    # max_leaf_nodes is the library's default (20), given so that HSTree passes random_state on to the tree it
    # wraps: it does only then, and an unseeded tree breaks ties between equal splits at random.
    return HSTreeClassifier(max_leaf_nodes=HSTREE_LEAVES, random_state=seed), {}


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


# -------------------------------------------------------------------------- metrics

def class_probabilities(model, X, n_classes: int) -> np.ndarray:
    """``predict_proba`` as ``(n_samples, n_classes)`` rows that add up to 1.

    Columns are placed by the estimator's ``classes_`` (labels are ``0..k-1``
    here), so a class the training fold lacked gets probability 0. A model
    without ``predict_proba`` gets 0/1 probabilities from its labels, and a row
    without any mass, or with a non-finite value, becomes uniform.
    """
    if hasattr(model, 'predict_proba'):
        raw = np.asarray(model.predict_proba(X), dtype=float)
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

    def rule_form_path(self, output_dir: Path) -> Path:
        """The fitted model's rule form (``ex_fuzzy.rule_import.save_rule_classifier``, gzipped):
        ``<task>/rules/<method>__<split>[__d<draw>].json.gz``."""
        return Path(output_dir) / self.task / 'rules' / f'{self.stem}.json.gz'


def enumerate_units(tasks: list, methods: list, protocol: str = 'lite', benchmark: str = DEFAULT_BENCHMARK,
                    draws=(0,)) -> list:
    """The grid in a fixed order: task, repeat, fold, method, draw. A split's methods are neighbours, so its data
    is prepared once. Null draws (``draw >= 1``) are left out on tasks whose split regime is not in
    :data:`NULL_REGIMES`."""
    table = benchmark_tasks(benchmark)
    units = []
    for name in tasks:
        task = table.get_task(name)
        allowed = [draw for draw in draws if draw == 0 or getattr(task, 'regime', 'iid') in NULL_REGIMES]
        units += [Unit(name, method, repeat, fold, benchmark, draw)
                  for repeat, fold in task.splits(protocol) for method in methods for draw in allowed]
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


def write_result(record: dict, path: Path) -> None:
    """Through a temporary file, so a reader or a parallel process never sees half a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f'.{path.name}.{os.getpid()}')
    staging.write_text(json.dumps(record, indent=2) + '\n')
    staging.replace(path)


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
    predicted = np.asarray(model.predict(X_test))
    proba = class_probabilities(model, X_test, n_classes)
    predict_seconds = time.perf_counter() - start
    record = compute_metrics(y_test, proba, predicted, problem_type)
    record.update(fit_seconds=fit_seconds, predict_seconds=predict_seconds, size=method.size(model))
    attach_interpretability_report(record, model, X_train, y_train, feature_names, seed=seed, X_test=X_test,
                                   y_test=y_test, rule_form_path=rule_form_path)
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


def prepare_split(data: TaskData, repeat: int, fold: int) -> dict:
    """The arrays of one split, preprocessed with statistics of its training fold only."""
    train, test = data.split(repeat, fold)
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    preprocessor = Preprocessor().fit(data.X.iloc[train])
    return dict(X_train=preprocessor.transform(data.X.iloc[train]), y_train=data.y[train],
                X_test=preprocessor.transform(data.X.iloc[test]), y_test=data.y[test],
                feature_names=preprocessor.feature_names_, preprocessing=preprocessor.summary(),
                n_train=int(len(train)), n_test=int(len(test)))


def _selected(values: list | None, known: tuple, what: str, parser) -> list:
    if not values:
        return list(known)
    unknown = [value for value in values if value not in known]
    if unknown:
        parser.error(f'Unknown {what}: {", ".join(unknown)}. Known: {", ".join(known)}')
    return [value for value in known if value in values]  # the registry's order, without duplicates


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--benchmark', choices=tuple(BENCHMARKS), default=DEFAULT_BENCHMARK,
                        help='"tabarena-v0.1": 38 tasks from OpenML (default). "beyondarena": 98 tasks with '
                             'their official splits from Hugging Face.')
    parser.add_argument('--tasks', nargs='*', default=None, help="Task names; all the benchmark's by default.")
    parser.add_argument('--methods', nargs='*', default=None, help='Method names; the whole registry by default.')
    parser.add_argument('--protocol', choices=ALL_PROTOCOLS, default='lite',
                        help='"lite": the first split of every task (default). "full": every split the '
                             'benchmark runs. "core2k" (BeyondArena only): the splits of its leaderboard.')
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
    parser.add_argument('--smoke', action='store_true',
                        help='Cut the genetic search to a token budget to test the harness. '
                             'Results are marked and are not aggregated.')
    parser.add_argument('--force', action='store_true', help='Recompute units that already have a result.')
    parser.add_argument('--retry-failed', action='store_true', help='Recompute units whose result is a failure.')
    parser.add_argument('--list-tasks', action='store_true', help='Print the task table and exit.')
    parser.add_argument('--list-methods', action='store_true', help='Print the methods and exit.')
    parser.add_argument('--list-units', action='store_true',
                        help='Print the selected "<task> <method> <split>[ d<draw>]" grid and exit.')
    options = parser.parse_args(argv)
    if options.null_draws < 0 or (options.null_only and options.null_draws < 1):
        parser.error('--null-draws takes a number of draws >= 0, and --null-only needs at least one.')
    table = benchmark_tasks(options.benchmark)
    if options.protocol not in table.PROTOCOLS:
        parser.error(f'{options.benchmark} has the protocols {", ".join(table.PROTOCOLS)}, not {options.protocol!r}.')
    official = OFFICIAL_SPLITS[options.benchmark]
    options.splits = options.splits or official
    if options.splits not in (official, 'local') or (options.splits == 'local' and options.benchmark != 'tabarena-v0.1'):
        parser.error(f'{options.benchmark} runs on {official!r} splits' +
                     (' or "local" ones' if options.benchmark == 'tabarena-v0.1' else '') +
                     f', not {options.splits!r}.')
    options.output_dir = options.output_dir or DEFAULT_OUTPUTS[options.benchmark]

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
        for method in REGISTRY.values():
            state = 'available' if method.available() else f'MISSING package {method.requires}'
            print(f'{method.name} [{method.family}] {method.label}: {state}')
        return 0

    tasks = _selected(options.tasks, tuple(task.name for task in table.TASKS), 'task(s)', parser)
    methods = _selected(options.methods, METHODS, 'method(s)', parser)
    for name in [name for name in methods if not REGISTRY[name].available()]:
        print(f'Skipping {name}: the optional package {REGISTRY[name].requires!r} is not installed '
              f'(pip install {REGISTRY[name].requires}).', flush=True)
        methods.remove(name)
    draws = tuple(range(0 if not options.null_only else 1, options.null_draws + 1))
    units = enumerate_units(tasks, methods, options.protocol, options.benchmark, draws=draws)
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

    system = environment()
    total, failures = len(units), 0
    data, prepared, prepared_key = None, None, None
    for position, unit in enumerate(units, start=1):
        head = f'[{position}/{total}] {unit.task} {unit.method} {unit.split_name}' + (
            f' null d{unit.draw}' if unit.draw else '')
        if not options.force and has_result(unit, options.output_dir, options.retry_failed):
            print(f'{head} skipped: result exists', flush=True)
            continue
        task = table.get_task(unit.task)
        try:  # Data that cannot be had stops the run: it is not a result of any method.
            if data is None or data.task.name != unit.task:
                data, prepared_key = load_task(task, options.splits, options.cache_dir), None
            if prepared_key != (unit.task, unit.repeat, unit.fold):
                prepared = prepare_split(data, unit.repeat, unit.fold)
                prepared_key = (unit.task, unit.repeat, unit.fold)
        except Exception as error:
            print(f'{head} STOPPED, no data: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
            return 2

        method = REGISTRY[unit.method]
        split_index = task.split_index(unit.repeat, unit.fold)
        record = dict(benchmark=options.benchmark, task=task.name,
                      tabarena_task_name=getattr(task, 'tabarena_name', task.name),
                      split_regime=getattr(task, 'regime', 'iid'), task_id=task.task_id,
                      dataset_id=task.dataset_id, method=unit.method,
                      method_label=method.label, family=method.family, repeat=unit.repeat, fold=unit.fold,
                      tabarena_split_index=split_index, problem_type=task.problem_type,
                      n_samples=task.n_rows, n_features=task.n_features, n_classes=task.n_classes,
                      splits_source=data.splits_source, budget='smoke' if options.smoke else 'stated',
                      seed=options.seed + split_index, null_draw=unit.draw,
                      labels='shuffled' if unit.draw else 'real',
                      labels_seed=shuffle_seed(options.seed, split_index, unit.draw) if unit.draw else None,
                      configuration=method_configuration(unit.method, options.smoke),
                      preprocessing=prepared['preprocessing'], n_train=prepared['n_train'],
                      n_test=prepared['n_test'], created_utc=datetime.now(timezone.utc).isoformat(),
                      environment=system)
        started = time.perf_counter()
        try:
            with _Deadline(options.unit_timeout):
                record.update(run_unit(unit, prepared['X_train'], prepared['y_train'], prepared['X_test'],
                                       prepared['y_test'], task.n_classes, task.problem_type,
                                       prepared['feature_names'], seed=record['seed'], smoke=options.smoke,
                                       labels_seed=record['labels_seed'],
                                       rule_form_path=unit.rule_form_path(options.output_dir)))
            record['status'] = 'ok'
        except Exception as error:  # A failed unit must stay visible, not vanish.
            record.update(status='failed', error=f'{type(error).__name__}: {error}',
                          traceback=traceback.format_exc())
            failures += 1
        record['total_seconds'] = time.perf_counter() - started
        write_result(record, unit.path(options.output_dir))
        if record['status'] == 'ok':
            value = record['metric_value']
            print(f'{head} {record["metric"]}={"nan" if value is None else format(value, ".4f")} '
                  f'acc={record["accuracy"]:.4f} rules={record["size"]["n_rules"]} '
                  f'fit={record["fit_seconds"]:.1f}s', flush=True)
        else:
            print(f'{head} FAILED after {record["total_seconds"]:.1f}s: {record["error"]}', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
