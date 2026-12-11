"""The classification tasks of BeyondArena, read from ``beyondarena_tasks.csv``.

BeyondArena (Purucker et al., "Beyond IID: How General Are Tabular Foundation Models,
Really?", 2026, https://arxiv.org/abs/2606.30410) is the second benchmark of the TabArena
code base, by the same team. Its 142 datasets, 98 of them classification, are curated
with Data Foundry and published with their official outer splits on Hugging Face
(``TabArena/BeyondArena``): for every dataset a parquet table, its dtypes, the task
(target, metric, group column) and the splits as lists of row indices. Unlike the OpenML
splits of TabArena-v0.1, these can be downloaded, so results on them can be set next to
BeyondArena's per-split leaderboard results.

Sources (retrieved 2026-12-04), pinned by revision; ``make_beyondarena_tasks.py`` writes
the table from them:

- Task list, problem type, metric, rows, classes, split grid, largest training split and
  number of text columns: ``BeyondArena_tasks_metadata.csv`` in the TabArena repository,
  https://github.com/autogluon/tabarena at ``TABARENA_COMMIT``, classification rows only.
- ``core2k``: ``BeyondArena_core2k_tasks.csv`` at the same commit, the splits the
  BeyondArena leaderboard uses (the first ``core2k`` splits of each dataset, 1,446 over
  the 98 classification datasets).
- Data, target, group column, dtypes and file hashes: the Hugging Face dataset at
  ``HF_REVISION``. ``n_features`` counts every column but the target and the group
  column(s), the columns Data Foundry gives a model for these containers.

Protocols: ``lite`` is the first split of every dataset (BeyondArena-Lite), ``core2k``
the leaderboard's splits and ``full`` every split. A split is numbered
``n_folds * repeat + fold`` (``tabarena.benchmark.task.utils.get_split_idx``), the
``fold`` column of TabArena's per-split results. Splits are not always 3-fold: 12
datasets have one holdout split per repeat, and the repeats run from 1 to 20.

The split regime is ``iid``, ``temporal`` (test rows later than training rows) or
``grouped`` (no group on both sides); the splits already encode it, so the harness only
reads the indices.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path

TABARENA_COMMIT = 'cba23a74e7f15bfa93a504c539f8a4c713b03daa'
HF_REPO = 'TabArena/BeyondArena'
HF_REVISION = '2ecfe882ccfb814fc27c4de10a64ceefd5d7655c'
METADATA_PATH = 'packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv'
CORE2K_PATH = 'packages/tabarena/src/tabarena/contexts/beyondarena/data/BeyondArena_core2k_tasks.csv'
SOURCE = (f'https://github.com/autogluon/tabarena @ {TABARENA_COMMIT[:7]} (BeyondArena_tasks_metadata.csv, '
          f'BeyondArena_core2k_tasks.csv); https://huggingface.co/datasets/{HF_REPO} @ {HF_REVISION[:7]}')
RETRIEVED = '2026-12-04'
TABLE = Path(__file__).resolve().with_suffix('.csv')
#: The files of one dataset that the harness reads.
TABLE_FILE = 'dataset.parquet'
DTYPES_FILE = 'dtypes.json'
TASK_FILE = 'task_metadata.predictive-ml-task-mold-v1.json'
SPLITS_FILE = 'experiment_metadata.predictive-ml-splits-mold-v1.json'
PROTOCOLS = ('lite', 'core2k', 'full')


@dataclass(frozen=True)
class BeyondArenaTask:
    """One classification dataset of BeyondArena and its splits."""

    name: str
    #: The name in TabArena's results and in ``BeyondArena_core2k_tasks.csv``.
    tabarena_name: str
    #: The dataset's folder in the Hugging Face repository.
    path: str
    regime: str
    problem_type: str
    metric: str
    target: str
    group_on: tuple
    #: The time column of a temporal task (a feature), else ''.
    time_on: str
    #: A grouped task's ``'per_group'`` (each group has one label) or ``'per_sample'``, else ''.
    group_labels: str
    #: The column the splits are stratified on (the target), or '' when they are not.
    stratify_on: str
    n_rows: int
    n_features: int
    n_classes: int
    n_repeats: int
    n_folds: int
    #: How many of the first splits the leaderboard uses.
    core2k: int
    max_train_rows: int
    n_text_columns: int
    n_datetime_columns: int
    table_sha256: str
    table_bytes: int
    dtypes_oid: str
    task_oid: str
    splits_oid: str

    @property
    def task_id(self) -> None:
        """BeyondArena tasks have no OpenML id."""
        return None

    dataset_id = task_id

    def split_index(self, repeat: int, fold: int) -> int:
        return self.n_folds * repeat + fold

    def splits(self, protocol: str = 'full') -> list[tuple[int, int]]:
        """``(repeat, fold)`` pairs of a protocol, in split order."""
        if protocol == 'lite':
            count = 1
        elif protocol == 'core2k':
            count = self.core2k
        elif protocol == 'full':
            count = self.n_repeats * self.n_folds
        else:
            raise ValueError(f'Unknown protocol {protocol!r}; use one of {list(PROTOCOLS)}.')
        return [divmod(index, self.n_folds) for index in range(count)]


def _read(path: Path) -> tuple:
    integers = {'n_rows', 'n_features', 'n_classes', 'n_repeats', 'n_folds', 'core2k', 'max_train_rows',
                'n_text_columns', 'n_datetime_columns', 'table_bytes'}
    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))
    return tuple(BeyondArenaTask(**{key: (int(value) if key in integers else
                                          tuple(json.loads(value)) if key == 'group_on' else value)
                                    for key, value in row.items()}) for row in rows)


#: Ordered by number of rows, smallest first.
TASKS = _read(TABLE) if TABLE.exists() else ()  # empty only while make_beyondarena_tasks.py writes it
TASKS_BY_NAME = {task.name: task for task in TASKS}


def get_task(name: str) -> BeyondArenaTask:
    try:
        return TASKS_BY_NAME[name]
    except KeyError:
        raise ValueError(f'Unknown BeyondArena classification task {name!r}. '
                         f'Known: {", ".join(TASKS_BY_NAME)}') from None
