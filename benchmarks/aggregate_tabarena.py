"""Summarise the TabArena benchmark results into one table per method.

Reads the ``<task>/<method>__r<repeat>f<fold>.json`` files written by
``benchmark_tabarena.py`` and writes ``tabarena_interpretable.json`` (the full
aggregate, with one row per task) and ``tabarena_interpretable.md`` (the summary
and per-task tables) under ``docs/performance``.

The grid is every selected task, method and split of the protocol. A grid with
a missing or failed unit is refused; ``--allow-partial`` publishes instead the
tasks where every method has every split, and names the others. Results of a
``--smoke`` run are never aggregated, and results on local splits are refused
unless ``--allow-local-splits`` is given, because they are not TabArena's splits;
the tables then say so. ``--benchmark beyondarena`` aggregates the BeyondArena
results instead (``benchmarks/results/beyondarena`` into
``docs/performance/beyondarena_interpretable.*``).

A task's score is the mean of its splits. Methods are ranked per task on
TabArena's error for the task (``1 - ROC AUC`` on binary tasks, log-loss on
multiclass ones; lower is better, ties share the mean rank) and the ranks are
averaged over the tasks. Model size is the median over the tasks of the per-task
mean; a method without a rule form has none.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_keel import rank_within  # noqa: E402
from benchmark_tabarena import (ALL_PROTOCOLS, BENCHMARKS, DEFAULT_BENCHMARK, DEFAULT_OUTPUT,  # noqa: E402
                                DEFAULT_OUTPUTS, LABELS, METHODS, OFFICIAL_SPLITS, Unit, benchmark_tasks,
                                enumerate_units)
from tabarena_tasks import PROTOCOLS, RETRIEVED, SOURCE, TASKS, get_task  # noqa: E402,F401

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DESTINATIONS = {'tabarena-v0.1': ROOT / 'docs' / 'performance' / 'tabarena_interpretable.json',
                        'beyondarena': ROOT / 'docs' / 'performance' / 'beyondarena_interpretable.json'}
DEFAULT_DESTINATION = DEFAULT_DESTINATIONS[DEFAULT_BENCHMARK]
TITLES = {'tabarena-v0.1': 'TabArena-v0.1', 'beyondarena': 'BeyondArena'}
#: Per-unit numbers averaged over the splits of a task.
SCORES = ('metric_error', 'accuracy', 'balanced_accuracy', 'log_loss', 'roc_auc', 'fit_seconds',
          'predict_seconds', 'unclassified')
SIZES = ('n_rules', 'n_conditions', 'mean_rule_length', 'n_features_used')


def read_results(directory: Path, benchmark: str = DEFAULT_BENCHMARK) -> tuple[dict, list[dict], int]:
    """``{Unit: record}`` of the successes, the failures, and how many smoke results were left out."""
    successes, failures, smoke = {}, [], 0
    for path in sorted(Path(directory).glob('*/*__r*f*.json')):
        record = json.loads(path.read_text())
        if record.get('null_draw'):  # a refit on shuffled labels is never a score (they live under <task>/null/)
            continue
        if record.get('budget') == 'equal-time':
            raise ValueError(f'{path} is a result of the equal-time protocol, which this aggregation of the stated '
                             'protocol does not read: point it at the stated results.')
        if record.get('budget') == 'smoke':
            smoke += 1
            continue
        if record.get('benchmark', DEFAULT_BENCHMARK) != benchmark:
            raise ValueError(f'{path} holds a {record.get("benchmark", DEFAULT_BENCHMARK)} result, not {benchmark}.')
        unit = Unit(record['task'], record['method'], int(record['repeat']), int(record['fold']), benchmark)
        if record.get('status') == 'ok':
            successes[unit] = record
        else:
            failures.append(dict(task=unit.task, method=unit.method, split=unit.split_name,
                                 error=record.get('error', 'unknown')))
    return successes, failures, smoke


def _mean(values: list):
    """Mean, or None when any value is undefined (a model without rules, an AUC without both classes)."""
    return None if any(value is None for value in values) else statistics.fmean(values)


def _median(values: list):
    present = [value for value in values if value is not None]
    return statistics.median(present) if present and len(present) == len(values) else None


def aggregate(successes: dict, failures: list[dict], tasks: list[str], methods: list[str],
              protocol: str, benchmark: str = DEFAULT_BENCHMARK) -> dict:
    """The report: complete tasks compared, the rest named.

    A task is complete when every method has every split of the protocol. A
    method whose units disagree on their configuration, or a grid that mixes
    split sources, is reported in ``inconsistencies``.
    """
    table = benchmark_tasks(benchmark)
    expected = enumerate_units(tasks, methods, protocol, benchmark)
    missing = [unit for unit in expected if unit not in successes]
    incomplete = sorted({unit.task for unit in missing}, key=tasks.index)
    complete = [name for name in tasks if name not in incomplete]
    used = [successes[unit] for unit in expected if unit in successes]

    inconsistencies = []
    for method in methods:
        configurations = {json.dumps(record['configuration'], sort_keys=True)
                          for record in used if record['method'] == method}
        if len(configurations) > 1:
            inconsistencies.append(f'{method}: {len(configurations)} different configurations')
    sources = sorted({record.get('splits_source', OFFICIAL_SPLITS[benchmark]) for record in used})
    if len(sources) > 1:
        inconsistencies.append(f'split sources are mixed: {", ".join(sources)}')

    rows = []
    for name in complete:
        task = table.get_task(name)
        splits = task.splits(protocol)
        row = dict(task=name, task_id=task.task_id, n_samples=task.n_rows, n_features=task.n_features,
                   n_classes=task.n_classes, problem_type=task.problem_type, metric=task.metric,
                   n_splits=len(splits), methods={})
        for method in methods:
            records = [successes[Unit(name, method, repeat, fold, benchmark)] for repeat, fold in splits]
            entry = {key: _mean([record.get(key) for record in records]) for key in SCORES}
            entry.update({key: _mean([record['size'].get(key) for record in records]) for key in SIZES})
            entry['size_reason'] = records[0]['size'].get('reason')
            row['methods'][method] = entry
        errors = {method: row['methods'][method]['metric_error'] for method in methods}
        if all(value is not None for value in errors.values()):
            for method, rank in rank_within(errors, higher_is_better=False).items():
                row['methods'][method]['rank'] = rank
        else:  # No ROC AUC on some split: the task cannot rank anyone.
            for method in methods:
                row['methods'][method]['rank'] = None
        rows.append(row)

    summary = {}
    for method in methods if rows else ():
        entries = [row['methods'][method] for row in rows]
        binary = [row['methods'][method]['roc_auc'] for row in rows if row['problem_type'] == 'binary']
        multiclass = [row['methods'][method]['log_loss'] for row in rows if row['problem_type'] == 'multiclass']
        ranks = [entry['rank'] for entry in entries if entry['rank'] is not None]
        summary[method] = dict(
            label=LABELS[method], tasks=len(rows),
            binary_tasks=len(binary), mean_roc_auc_binary=_mean(binary) if binary else None,
            multiclass_tasks=len(multiclass),
            mean_log_loss_multiclass=_mean(multiclass) if multiclass else None,
            mean_accuracy=_mean([entry['accuracy'] for entry in entries]),
            mean_balanced_accuracy=_mean([entry['balanced_accuracy'] for entry in entries]),
            mean_rank=statistics.fmean(ranks) if ranks else None, ranked_tasks=len(ranks),
            best_on=sum(1 for rank in ranks if rank == 1.0),
            median_rules=_median([entry['n_rules'] for entry in entries]),
            median_conditions=_median([entry['n_conditions'] for entry in entries]),
            median_features_used=_median([entry['n_features_used'] for entry in entries]),
            size_reason=entries[0]['size_reason'],
            median_fit_seconds=_median([entry['fit_seconds'] for entry in entries]),
            total_fit_seconds=sum(record['fit_seconds'] for record in used
                                  if record['method'] == method and record['task'] in complete))

    environments = sorted({json.dumps(record['environment'], sort_keys=True) for record in used})
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), benchmark=benchmark, protocol=protocol,
                task_source=table.SOURCE, task_list_retrieved=table.RETRIEVED,
                splits_source=sources[0] if len(sources) == 1 else sources,
                official_splits=OFFICIAL_SPLITS[benchmark],
                methods=list(methods), method_labels={method: LABELS[method] for method in methods},
                configurations={method: next((record['configuration'] for record in used
                                              if record['method'] == method), None) for method in methods},
                n_units_expected=len(expected), n_units_present=len(expected) - len(missing),
                n_tasks_compared=len(complete), tasks_compared=complete, tasks_incomplete=incomplete,
                missing_units=[dict(task=unit.task, method=unit.method, split=unit.split_name)
                               for unit in missing],
                failures=failures, inconsistencies=inconsistencies,
                environments=[json.loads(text) for text in environments],
                summary=summary, per_task=rows)


def _fmt(value, spec: str, missing: str = '—') -> str:
    return missing if value is None else format(value, spec)


def write_table(report: dict, destination: Path) -> None:
    methods = report['methods']
    benchmark = report.get('benchmark', DEFAULT_BENCHMARK)
    local = report['splits_source'] != report.get('official_splits', OFFICIAL_SPLITS[benchmark])
    lines = [f'# {TITLES[benchmark]} classification tasks: Ex-Fuzzy and interpretable baselines',
             '',
             f'Generated {report["created_utc"]} by `benchmarks/aggregate_tabarena.py` from '
             f'`{DEFAULT_OUTPUTS[benchmark].relative_to(ROOT)}/`. Protocol `{report["protocol"]}`: '
             f'{report["n_tasks_compared"]} task(s) where every method has every split, '
             f'{report["n_units_present"]}/{report["n_units_expected"]} units present. '
             'The method, the preprocessing and the size counters are described at the top of '
             '`benchmarks/benchmark_tabarena.py`; nothing is tuned per task.']
    if local:
        lines += ['', '**These results use local seeded splits, not the OpenML splits TabArena uses.** '
                      'They cannot be set next to the TabArena leaderboard split by split.']
    if report['tasks_incomplete']:
        lines += ['', f'**Partial grid**: {len(report["tasks_incomplete"])} task(s) are left out, '
                      'see the end of this file.']
    lines += ['', '## Summary', '',
              'ROC AUC is the mean over the binary tasks and log-loss the mean over the multiclass ones: '
              'each is TabArena\'s metric for that kind of task. The mean rank is on that metric, over '
              'all tasks. Rules and conditions are medians over the tasks.', '',
              '| Method | ROC AUC (binary) | Log-loss (multiclass) | Accuracy | Balanced accuracy | '
              'Mean rank | Best on | Median rules | Median conditions | Median fit (s) |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in methods:
        entry = report['summary'][method]
        lines.append(f'| {entry["label"]} | {_fmt(entry["mean_roc_auc_binary"], ".4f")} | '
                     f'{_fmt(entry["mean_log_loss_multiclass"], ".4f")} | '
                     f'{_fmt(entry["mean_accuracy"], ".4f")} | '
                     f'{_fmt(entry["mean_balanced_accuracy"], ".4f")} | {_fmt(entry["mean_rank"], ".2f")} | '
                     f'{entry["best_on"]}/{entry["ranked_tasks"]} | {_fmt(entry["median_rules"], ",.1f")} | '
                     f'{_fmt(entry["median_conditions"], ",.1f")} | '
                     f'{_fmt(entry["median_fit_seconds"], ",.2f")} |')
    ruleless = {report['summary'][m]['label']: report['summary'][m]['size_reason']
                for m in methods if report['summary'][m]['size_reason']}
    if ruleless:
        lines += ['', 'No rule count: ' + '; '.join(f'{label} ({reason})' for label, reason in ruleless.items())
                  + '.']

    header = '| Task | Rows | Features | Classes | Metric | ' + ' | '.join(LABELS[m] for m in methods) + ' |'
    rule = '| --- | ---: | ---: | ---: | --- |' + ' ---: |' * len(methods)
    lines += ['', '## Error per task', '',
              'Mean over the splits of `1 - ROC AUC` (binary) or log-loss (multiclass), the numbers '
              'TabArena\'s tables hold; lower is better and the best of each row is bold.', '', header, rule]
    for row in report['per_task']:
        values = [row['methods'][method]['metric_error'] for method in methods]
        present = [value for value in values if value is not None]
        best = min(present) if present else None
        cells = ['—' if value is None else (f'**{value:.4f}**' if value == best else f'{value:.4f}')
                 for value in values]
        lines.append(f'| {row["task"]} | {row["n_samples"]:,} | {row["n_features"]} | {row["n_classes"]} | '
                     f'{row["metric"]} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Rules per model', '', 'Mean rule count over the splits of each task.', '',
              '| Task | ' + ' | '.join(LABELS[m] for m in methods) + ' |',
              '| --- |' + ' ---: |' * len(methods)]
    for row in report['per_task']:
        cells = [_fmt(row['methods'][method]['n_rules'], ',.1f') for method in methods]
        lines.append(f'| {row["task"]} | ' + ' | '.join(cells) + ' |')

    if report['tasks_incomplete'] or report['failures'] or report['inconsistencies']:
        lines += ['', '## Not compared', '']
        for name in report['tasks_incomplete']:
            absent = sum(1 for unit in report['missing_units'] if unit['task'] == name)
            lines.append(f'- `{name}`: {absent} unit(s) missing or failed.')
        for failure in report['failures']:
            lines.append(f'- `{failure["task"]}` / `{failure["method"]}` / {failure["split"]}: '
                         f'{failure["error"]}')
        for text in report['inconsistencies']:
            lines.append(f'- Inconsistent: {text}.')
    destination.write_text('\n'.join(lines) + '\n')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--benchmark', choices=tuple(BENCHMARKS), default=DEFAULT_BENCHMARK)
    parser.add_argument('--results', type=Path, default=None,
                        help='Default: the benchmark\'s folder under benchmarks/results.')
    parser.add_argument('--output', type=Path, default=None,
                        help='Default: docs/performance/<benchmark>_interpretable.json.')
    parser.add_argument('--protocol', choices=ALL_PROTOCOLS, default='lite')
    parser.add_argument('--tasks', nargs='*', default=None, help="Tasks of the grid; all the benchmark's by default.")
    parser.add_argument('--methods', nargs='*', default=None, help='Methods of the grid; all by default.')
    parser.add_argument('--allow-partial', action='store_true',
                        help='Publish the complete tasks even when units are missing or failed.')
    parser.add_argument('--allow-local-splits', action='store_true',
                        help='Publish results made with --splits local, marked as such.')
    options = parser.parse_args(argv)
    table = benchmark_tasks(options.benchmark)
    if options.protocol not in table.PROTOCOLS:
        parser.error(f'{options.benchmark} has the protocols {", ".join(table.PROTOCOLS)}, not {options.protocol!r}.')
    options.results = options.results or DEFAULT_OUTPUTS[options.benchmark]
    options.output = options.output or DEFAULT_DESTINATIONS[options.benchmark]

    known_tasks = [task.name for task in table.TASKS]
    tasks = [name for name in known_tasks if name in options.tasks] if options.tasks else known_tasks
    methods = [name for name in METHODS if name in options.methods] if options.methods else list(METHODS)
    unknown = sorted(set(options.tasks or []) - set(known_tasks)) + sorted(set(options.methods or []) - set(METHODS))
    if unknown:
        parser.error(f'Unknown task or method: {", ".join(unknown)}')
    if not options.results.is_dir():
        parser.error(f'No results directory at {options.results}')
    try:
        successes, failures, smoke = read_results(options.results, options.benchmark)
    except ValueError as error:
        parser.error(str(error))
    if smoke:
        print(f'Left out {smoke} result(s) of a --smoke run: they are tests of the harness, not measurements.')
    if not successes:
        parser.error(f'No successful result in {options.results}')
    report = aggregate(successes, failures, tasks, methods, options.protocol, options.benchmark)

    if report['inconsistencies']:
        parser.error('Inconsistent results: ' + '; '.join(report['inconsistencies']))
    if report['splits_source'] != OFFICIAL_SPLITS[options.benchmark] and not options.allow_local_splits:
        parser.error(f'These results use local splits, not the official splits of {TITLES[options.benchmark]}. '
                     'Pass --allow-local-splits to publish them marked as such.')
    if report['missing_units'] and not options.allow_partial:
        parser.error(f'{len(report["missing_units"])} of {report["n_units_expected"]} units are missing or '
                     f'failed, in {len(report["tasks_incomplete"])} task(s): '
                     f'{", ".join(report["tasks_incomplete"])}. Finish the run, narrow --tasks / --methods, '
                     'or pass --allow-partial.')
    if not report['tasks_compared']:
        parser.error('No task has every method on every split; nothing to compare.')

    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2) + '\n')
    write_table(report, options.output.with_suffix('.md'))
    print(f'{report["n_tasks_compared"]} task(s) compared across {len(methods)} methods '
          f'({report["n_units_present"]}/{report["n_units_expected"]} units)')
    for method in methods:
        entry = report['summary'][method]
        print(f'  {entry["label"]:30s} auc={_fmt(entry["mean_roc_auc_binary"], ".4f", "-"):>6} '
              f'logloss={_fmt(entry["mean_log_loss_multiclass"], ".4f", "-"):>7} '
              f'rank={_fmt(entry["mean_rank"], ".2f", "-"):>5} '
              f'rules={_fmt(entry["median_rules"], ",.1f", "-"):>10}')
    print(f'wrote {options.output} and {options.output.with_suffix(".md")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
