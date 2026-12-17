"""Publish a finished equal-time run of the TabArena benchmark as one table per method and one per task.

Reads the ``<task>/<method>__r<repeat>f<fold>.json`` files of ``benchmark_tabarena.py --equal-time T`` and, if given,
the folder of ``equal_time_stability.py``, and writes ``tabarena_equal_time.json`` and ``.md`` under
``docs/performance``. A grid with a missing or failed unit, or with more than one budget, is refused.

Usage::

    python benchmarks/aggregate_equal_time.py RESULTS_DIR [--stability DIR] [--protocol full]

Two columns are reported. *Equal time*: the model with the best validation score among those finished within T.
*Tuned*: the best of the learner's default and 25 random configurations, whatever their time. They differ most for the
genetic learner, whose equal-time entry is one long search with its default configuration.

A task's score is the mean over its splits of TabArena's error (``1 - ROC AUC`` on binary tasks, log-loss on multiclass
ones). Methods are ranked per task on it (ties share the mean rank) and the ranks averaged over the tasks. Rules and
conditions are medians over the tasks of each task's median. The share of significant rules is the mean over the
tasks of each task's mean, on the test folds (``ex_fuzzy.rule_protocol.rule_evidence``); models too large for the test
are left out of it and counted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_keel import rank_within  # noqa: E402
from benchmark_tabarena import EQUAL_TIME_REGISTRY, enumerate_units  # noqa: E402
import tabarena_tasks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DESTINATION = ROOT / 'docs' / 'performance' / 'tabarena_equal_time.json'
#: The learners of the published grid: every one but the pilot's.
METHODS = tuple(name for name in EQUAL_TIME_REGISTRY if name != 'exfuzzy-ga-pop100')
STABILITY = ('prediction', 'spatial', 'spatial_weighted')


def unit_row(record: dict) -> dict:
    """The numbers of one unit that the tables use."""
    report = record.get('interpretability') or {}
    evidence = (report.get('evidence') or {}).get('test') or {}
    skipped = evidence.get('monte_carlo_skipped') is not None
    tuned = record['selections'].get('tuned')
    return dict(error=record['metric_error'],
                tuned_error=record['trajectory'][tuned]['test']['metric_error'] if tuned is not None else None,
                accuracy=record['accuracy'], balanced_accuracy=record['balanced_accuracy'],
                log_loss=record['log_loss'], n_rules=record['size'].get('n_rules'),
                n_conditions=record['size'].get('n_conditions'),
                significant=None if skipped else evidence.get('share_significant'),
                coverage_significant=None if skipped else evidence.get('coverage_significant'),
                evidence_skipped=skipped, fallback=bool(record.get('used_fallback')),
                hard_cap=record['search']['stopped'] == 'hard_cap', budget=record['protocol']['budget_seconds'],
                commit=record['environment']['ex_fuzzy_code'].get('commit'))


def read_grid(directory: Path, methods: tuple, protocol: str) -> dict:
    """``{(task, method): [row of each split]}``; refuses a grid that is not complete and of one budget."""
    grid, problems = {}, []
    for unit in enumerate_units([task.name for task in tabarena_tasks.TASKS], list(methods), protocol):
        path = Path(directory) / unit.task / f'{unit.method}__{unit.split_name}.json'
        if not path.exists():
            problems.append(f'{path.parent.name}/{path.name}: missing')
            continue
        record = json.loads(path.read_text())
        if record.get('budget') != 'equal-time' or record.get('null_draw') or record.get('status') != 'ok':
            problems.append(f'{path.parent.name}/{path.name}: budget {record.get("budget")}, '
                            f'status {record.get("status")}')
            continue
        grid.setdefault((unit.task, unit.method), []).append(unit_row(record))
    if problems:
        raise ValueError(f'{len(problems)} unit(s) cannot be published, first: ' + '; '.join(problems[:5]))
    budgets = {row['budget'] for rows in grid.values() for row in rows}
    if len(budgets) != 1:
        raise ValueError(f'The units have different budgets: {sorted(budgets)}.')
    return grid


def _centre(values: list, centre=statistics.fmean):
    present = [value for value in values if value is not None]
    return centre(present) if present else None


def aggregate(grid: dict, methods: tuple, stability: dict | None = None) -> dict:
    """The per-task rows and the summary of every method. ``stability``: ``{task: {method: means}}``."""
    tasks = []
    for name in dict.fromkeys(task for task, _ in grid):
        task = tabarena_tasks.get_task(name)
        entries = {}
        for method in methods:
            rows = grid[name, method]
            entries[method] = dict(
                {key: statistics.fmean(row[key] for row in rows)
                 for key in ('error', 'tuned_error', 'accuracy', 'balanced_accuracy', 'log_loss')},
                **{key: _centre([row[key] for row in rows], statistics.median) for key in ('n_rules', 'n_conditions')},
                **{key: _centre([row[key] for row in rows]) for key in ('significant', 'coverage_significant')},
                stability=((stability or {}).get(name) or {}).get(method))
        for key, rank in (('error', 'rank'), ('tuned_error', 'tuned_rank')):
            for method, value in rank_within({m: entries[m][key] for m in methods}, higher_is_better=False).items():
                entries[method][rank] = value
        tasks.append(dict(task=name, n_samples=task.n_rows, n_features=task.n_features, n_classes=task.n_classes,
                          metric=task.metric, n_splits=len(grid[name, methods[0]]), methods=entries))
    summary = {}
    for method in methods:
        entries = [(row['n_classes'] == 2, row['methods'][method]) for row in tasks]
        units = [unit for (_, name), rows in grid.items() if name == method for unit in rows]
        stable = [entry['stability'] for _, entry in entries if entry['stability']]
        summary[method] = dict(
            label=EQUAL_TIME_REGISTRY[method].label,
            mean_rank=statistics.fmean(entry['rank'] for _, entry in entries),
            tuned_mean_rank=statistics.fmean(entry['tuned_rank'] for _, entry in entries),
            best_on=sum(entry['rank'] == 1 for _, entry in entries),
            mean_roc_auc_binary=_centre([1 - entry['error'] for binary, entry in entries if binary]),
            tuned_mean_roc_auc_binary=_centre([1 - entry['tuned_error'] for binary, entry in entries if binary]),
            mean_log_loss_multiclass=_centre([entry['error'] for binary, entry in entries if not binary]),
            median_rules=_centre([entry['n_rules'] for _, entry in entries], statistics.median),
            median_conditions=_centre([entry['n_conditions'] for _, entry in entries], statistics.median),
            significant=_centre([entry['significant'] for _, entry in entries]),
            coverage_significant=_centre([entry['coverage_significant'] for _, entry in entries]),
            stability={key: statistics.fmean(means[key] for means in stable) for key in STABILITY} if stable else None,
            units=len(units), units_hard_cap=sum(unit['hard_cap'] for unit in units),
            units_fallback=sum(unit['fallback'] for unit in units),
            units_evidence_skipped=sum(unit['evidence_skipped'] for unit in units),
            units_without_rules=sum(unit['n_rules'] == 0 for unit in units))
    rows = [unit for units in grid.values() for unit in units]
    return dict(budget_seconds=rows[0]['budget'], n_tasks=len(tasks), n_units=len(rows),
                n_binary=sum(row['n_classes'] == 2 for row in tasks),
                commits=dict(Counter(row['commit'] or 'unrecorded' for row in rows).most_common()),
                methods=list(methods), summary=summary, per_task=tasks)


def read_stability(directory: Path) -> dict:
    tasks = [json.loads(path.read_text()) for path in sorted(Path(directory).glob('*.json'))
             if path.name != 'stability.json']
    return {task['task']: {method: entry['means']['all'] for method, entry in task['methods'].items()
                           if entry['pairs']} for task in tasks}


def _cell(value, spec: str) -> str:
    return '—' if value is None else format(value, spec)


def markdown(report: dict) -> str:
    summary = report['summary']
    order = sorted(report['methods'], key=lambda method: summary[method]['mean_rank'])
    lines = [
        '# TabArena at equal time: Ex-Fuzzy and interpretable baselines', '',
        f'Written by `benchmarks/aggregate_equal_time.py`: the {report["n_tasks"]} classification tasks of '
        f'TabArena-v0.1 on their OpenML splits, {report["n_units"]:,} units, {report["budget_seconds"]:.0f} s of fitting '
        'and validation per learner and split on one thread. The protocol is described in `benchmarks/equal_time.py`.',
        '', '## Performance', '',
        f'ROC AUC is the mean over the {report["n_binary"]} binary tasks and log-loss over the '
        f'{report["n_tasks"] - report["n_binary"]} multiclass ones; the rank is over all tasks. *Equal time* takes the '
        'model with the best validation score within the budget, *tuned* the best of the default and 25 random '
        'configurations, whatever their time. The genetic learner spends its equal-time budget on one search '
        'with its default configuration, while the others search configurations.', '',
        '| Method | Mean rank | Best on | ROC AUC | Log-loss | Mean rank, tuned | ROC AUC, tuned |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in order:
        row = summary[method]
        lines.append(f'| {row["label"]} | {row["mean_rank"]:.2f} | {row["best_on"]} | '
                     f'{_cell(row["mean_roc_auc_binary"], ".4f")} | {_cell(row["mean_log_loss_multiclass"], ".4f")} | '
                     f'{row["tuned_mean_rank"]:.2f} | {_cell(row["tuned_mean_roc_auc_binary"], ".4f")} |')
    ruled = [method for method in order if summary[method]['median_rules'] is not None]
    lines += [
        '', '## What there is to read', '',
        'Of the equal-time models. Rules and conditions are medians over the tasks. *Significant rules*: share of a '
        "model's rules whose region holds more of their class than chance on the test fold (permutation test, "
        'Benjamini-Hochberg at 0.05 within the model). It favours models with few, broad rules: a rule that covers few '
        'samples cannot show much. *By significant rules*: share of test samples at least one of them covers. The last '
        'three columns compare the models of different splits (`benchmarks/equal_time_stability.py`): the share of '
        'samples with the same prediction, and how much the regions of their rules agree, every rule counted once or '
        'by the samples it covers. Between splits the data, the seed and the chosen configuration all change.', '',
        '| Method | Rules | Conditions | Significant rules | By significant rules | Same prediction | Same regions | '
        'Same regions, by coverage |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in ruled:
        row, stable = summary[method], summary[method]['stability'] or {}
        lines.append(f'| {row["label"]} | {row["median_rules"]:.0f} | {row["median_conditions"]:.0f} | '
                     f'{_cell(row["significant"], ".2f")} | {_cell(row["coverage_significant"], ".2f")} | '
                     + ' | '.join(_cell(stable.get(key), '.3f') for key in STABILITY) + ' |')
    lines += ['', 'Without a rule form: ' + ', '.join(summary[m]['label'] for m in order if m not in ruled) + '.']
    notes = []
    for key, text in (('units_hard_cap', 'stopped at the hard cap before the 26 configurations were done'),
                      ('units_fallback', 'finished no model in time and predict the class frequencies'),
                      ('units_evidence_skipped', 'have too many fuzzy rules for the permutation test and are left out of '
                                                 'the significance columns'),
                      ('units_without_rules', 'chose a model without rules')):
        counts = [f'{summary[m]["label"]} {summary[m][key]}' for m in order if summary[m][key]]
        if counts:
            notes.append(f'- Units that {text}: ' + ', '.join(counts) + '.')
    lines += ['', '## Notes', ''] + notes + [
        '- Code: ' + ', '.join(f'{count:,} units at `{commit[:7]}`' for commit, count in report['commits'].items()) + '.']
    for key, title in (('error', 'Error per task'), ('n_rules', 'Rules per model')):
        shown = order if key == 'error' else ruled
        lines += ['', f'## {title}', '',
                  '`1 - ROC AUC` (binary) or log-loss (multiclass), mean over the splits; the best is bold.'
                  if key == 'error' else 'Median over the splits.', '',
                  '| Task | Rows | Features | Classes | ' + ' | '.join(summary[m]['label'] for m in shown) + ' |',
                  '| --- | ---: | ---: | ---: |' + ' ---: |' * len(shown)]
        for row in report['per_task']:
            cells = []
            for method in shown:
                value = row['methods'][method][key]
                text = _cell(value, '.4f' if key == 'error' else ',.0f')
                cells.append(f'**{text}**' if key == 'error' and row['methods'][method]['rank'] == 1 else text)
            lines.append(f'| {row["task"]} | {row["n_samples"]:,} | {row["n_features"]} | {row["n_classes"]} | '
                         + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', type=Path)
    parser.add_argument('--stability', type=Path, default=None, help='Output folder of equal_time_stability.py.')
    parser.add_argument('--protocol', choices=tabarena_tasks.PROTOCOLS, default='full')
    parser.add_argument('--output', type=Path, default=DEFAULT_DESTINATION)
    options = parser.parse_args(argv)
    grid = read_grid(options.results, METHODS, options.protocol)
    report = aggregate(grid, METHODS, read_stability(options.stability) if options.stability else None)
    report['protocol'] = options.protocol
    options.output.write_text(json.dumps(report, indent=1) + '\n')
    options.output.with_suffix('.md').write_text(markdown(report))
    print(f'{options.output} and {options.output.with_suffix(".md").name}: {report["n_units"]} units')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
