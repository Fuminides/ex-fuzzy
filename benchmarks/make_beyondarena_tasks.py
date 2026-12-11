"""Write ``beyondarena_tasks.csv``, the table of BeyondArena's classification tasks.

Maintainer script: run it only to move the table to newer sources, then update the
revisions in ``beyondarena_tasks.py``. Every source is pinned to a revision:

- ``BeyondArena_tasks_metadata.csv`` (one row per task and split) and
  ``BeyondArena_core2k_tasks.csv`` (the splits of BeyondArena's leaderboard) from the
  TabArena repository at ``TABARENA_COMMIT``;
- for every dataset, the file hashes and ``dtypes.json`` and the task file from the
  Hugging Face dataset ``TabArena/BeyondArena`` at ``HF_REVISION``.

A dataset's features are its columns except the target and the group column(s), as in
Data Foundry's ``feature_columns`` for these (format 1) containers. Nothing is guessed:
the script stops when a source disagrees with another.

    python benchmarks/make_beyondarena_tasks.py
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beyondarena_tasks import (CORE2K_PATH, HF_REPO, HF_REVISION, METADATA_PATH, TABARENA_COMMIT,  # noqa: E402
                               TABLE, TASK_FILE, DTYPES_FILE, SPLITS_FILE, TABLE_FILE)

RAW = f'https://raw.githubusercontent.com/autogluon/tabarena/{TABARENA_COMMIT}/'
REGIMES = {'random': 'iid', 'temporal': 'temporal', 'grouped': 'grouped'}
COLUMNS = ('name', 'tabarena_name', 'path', 'regime', 'problem_type', 'metric', 'target', 'group_on', 'time_on',
           'group_labels', 'stratify_on', 'n_rows',
           'n_features', 'n_classes', 'n_repeats', 'n_folds', 'core2k', 'max_train_rows', 'n_text_columns',
           'n_datetime_columns', 'table_sha256', 'table_bytes', 'dtypes_oid', 'task_oid', 'splits_oid')


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={'User-Agent': 'ex-fuzzy-benchmark'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def hf_file(path: str) -> bytes:
    return fetch(f'https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{path}')


def hf_listing(folder: str) -> dict:
    """``{file name: entry}`` of one folder of the dataset repository, with the hashes Hugging Face keeps."""
    entries = json.loads(fetch(f'https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_REVISION}/{folder}'))
    return {entry['path'].rsplit('/', 1)[-1]: entry for entry in entries if entry['type'] == 'file'}


def main() -> int:
    import pandas as pd

    metadata = pd.read_csv(io.BytesIO(fetch(RAW + METADATA_PATH)))
    core2k = pd.read_csv(io.BytesIO(fetch(RAW + CORE2K_PATH)))
    metadata = metadata[metadata['is_classification'].astype(bool)]
    rows = []
    for tabarena_name, splits in metadata.groupby('tabarena_task_name', sort=False):
        first = splits.iloc[0]
        n_repeats, n_folds = splits['repeat'].nunique(), splits['fold'].nunique()
        if len(splits) != n_repeats * n_folds:
            raise ValueError(f'{tabarena_name}: {len(splits)} splits, not a {n_repeats} x {n_folds} grid')
        chosen = sorted(core2k.loc[core2k['dataset'] == tabarena_name, 'split'].astype(int))
        if chosen != list(range(len(chosen))) or not chosen:
            raise ValueError(f'{tabarena_name}: core2k holds splits {chosen}, not the first n of the dataset')
        listing = hf_listing(first['data_foundry_uri'])
        table = listing[TABLE_FILE]
        dtypes = json.loads(hf_file(f'{first["data_foundry_uri"]}/{DTYPES_FILE}'))
        task = json.loads(hf_file(f'{first["data_foundry_uri"]}/{TASK_FILE}'))
        group_on = task.get('group_on') or []
        group_on = [group_on] if isinstance(group_on, str) else list(group_on)
        if task['target_column_name'] != first['target_name'] or task['target_column_name'] not in dtypes:
            raise ValueError(f'{tabarena_name}: the target differs between the sources')
        features = [name for name in dtypes if name != task['target_column_name'] and name not in group_on]
        regime = REGIMES[first['task_type']]
        text = {key: (str(first[key]) if pd.notna(first[key]) else '') for key in
                ('time_on', 'group_on', 'group_labels', 'stratify_on')}
        for key in ('time_on', 'group_on', 'group_labels', 'stratify_on'):
            if splits[key].astype(str).nunique(dropna=False) != 1:
                raise ValueError(f'{tabarena_name}: {key} differs between splits')
        if (regime == 'temporal') != bool(text['time_on']) or (regime == 'grouped') != bool(text['group_on']) \
                or (regime == 'grouped') != bool(text['group_labels']):
            raise ValueError(f'{tabarena_name}: the {regime} regime disagrees with time_on / group_on / group_labels')
        if text['group_on'] and [text['group_on']] != group_on:
            raise ValueError(f'{tabarena_name}: the metadata groups on {text["group_on"]}, the task file on {group_on}')
        if text['time_on'] and text['time_on'] not in features:
            raise ValueError(f'{tabarena_name}: the time column {text["time_on"]} is not a feature')
        rows.append(dict(
            name=first['dataset_name'], tabarena_name=tabarena_name, path=first['data_foundry_uri'],
            regime=regime, problem_type=first['problem_type'], metric=first['eval_metric'],
            target=task['target_column_name'], group_on=json.dumps(group_on), time_on=text['time_on'],
            group_labels=text['group_labels'], stratify_on=text['stratify_on'], n_rows=int(first['num_instances']),
            n_features=len(features), n_classes=int(first['num_classes']), n_repeats=n_repeats, n_folds=n_folds,
            core2k=len(chosen), max_train_rows=int(splits['num_instances_train'].max()),
            n_text_columns=int(first['num_text_cols']) if pd.notna(first['num_text_cols']) else 0,
            n_datetime_columns=sum(dtypes[name].startswith('datetime') for name in features),
            table_sha256=table['lfs']['oid'], table_bytes=int(table['lfs']['size']),
            dtypes_oid=listing[DTYPES_FILE]['oid'], task_oid=listing[TASK_FILE]['oid'],
            splits_oid=listing[SPLITS_FILE]['oid']))
        print(f'[{len(rows)}] {tabarena_name}: {rows[-1]["n_rows"]} rows, {len(features)} features', flush=True)
    names = [row['name'] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError('Two classification tasks share a dataset name')
    rows.sort(key=lambda row: (row['n_rows'], row['name']))
    with open(TABLE, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {len(rows)} tasks to {TABLE}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
