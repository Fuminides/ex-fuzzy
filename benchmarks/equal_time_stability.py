"""Stability across splits of the rule models an equal-time run chose, from their stored rule forms (no refit).

For every task and learner, the models chosen on different splits are compared in pairs: how often they predict the
same label (``prediction``), and how much the regions their rules cover agree, counting every rule once
(``spatial``) or by the samples it covers (``spatial_weighted``), as ``ex_fuzzy.rule_protocol`` defines them.

What varies between two splits is the training data, the seed and the configuration the search chose, so this is
the stability of the whole pipeline a user would run, not that of one configuration under a bootstrap
(``rule_protocol.stability_report``). Two splits of one repeat share half of their training folds and two of different
repeats about two thirds, so the pairs of each kind are also averaged apart.

Rules address features by column, and each split's preprocessing is fitted on its own training fold: it can drop other
constant columns, add other ``__missing`` columns and code categories differently. The reference samples are therefore
the same raw rows for every model, encoded for each split with that split's own preprocessing;
``rule_protocol.model_set_stability``, which takes one matrix for all the models, would compare the wrong columns.
Every model is first checked: its accuracy on its re-encoded test fold must be the one its record holds.

The rules are not compared as written: fuzzy partitions and thresholds are fitted per split, so no two models share
linguistic variables. Learners without a rule form (EBM, logistic regression) are left out.

Usage::

    python benchmarks/equal_time_stability.py RESULTS_DIR --output-dir DIR [--tasks churn heloc]

``DIR/<task>.json`` holds the per-pair values; tasks already there are skipped, and tasks whose splits are not all done
are left for a later call. ``DIR/stability.md`` and ``DIR/stability.json`` summarise every task in ``DIR``.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

#: Learners of the equal-time protocol whose models are rules.
RULE_METHODS = ('exfuzzy-ga', 'exfuzzy-frc-additive', 'exfuzzy-frc-sufficient', 'exfuzzy-ferl', 'exfuzzy-ferl-deep',
                'sklearn-tree', 'imodels-rulefit', 'imodels-figs', 'imodels-hstree', 'imodels-boosted-rules',
                'wittgenstein-ripper')
#: Repeats compared: the three every TabArena task has, so that each task weighs the same.
REPEATS = 3
#: Raw rows on which predictions and rule regions are compared.
REFERENCE_SAMPLES = 2000
MEASURES = ('prediction', 'spatial', 'spatial_weighted')


class EncodingMismatch(RuntimeError):
    """A stored model does not score on its re-encoded test fold as its record says."""


def reference_rows(n_samples: int, size: int = REFERENCE_SAMPLES, seed: int = 0) -> np.ndarray:
    """The raw rows of a task every model is compared on: all of them, or a seeded subset of ``size``."""
    if n_samples <= size:
        return np.arange(n_samples)
    return np.sort(np.random.default_rng(seed).choice(n_samples, size=size, replace=False))


def load_chosen(results: Path, task: str, method: str, repeat: int, fold: int) -> tuple:
    """The record of one unit and the rule model it chose within the whole budget."""
    from ex_fuzzy.rule_import import load_rule_classifier

    record = json.loads((results / task / f'{method}__r{repeat}f{fold}.json').read_text())
    form = (record.get('interpretability') or {}).get('rule_form')
    if not form:
        return record, None
    with gzip.open(results / task / form['file'], 'rt', encoding='utf-8') as handle:
        return record, load_rule_classifier(handle.read())


def check_encoding(record: dict, model, X_test: np.ndarray, y_test: np.ndarray) -> bool:
    """Whether the model could be checked; raises :class:`EncodingMismatch` if its test accuracy is not the
    record's. A report on a subsample of the test fold is no check."""
    info = record['interpretability']
    expected = (info.get('report_test') or {}).get('predictive', {}).get('accuracy')
    if expected is None or info.get('report_test_subsampled'):
        return False
    accuracy = float(np.mean(np.asarray(model.predict(X_test)) == y_test))
    if abs(accuracy - expected) > 1e-9:
        raise EncodingMismatch(f"{record['task']} {record['method']} r{record['repeat']}f{record['fold']}: accuracy "
                               f'{accuracy:.6f} on the re-encoded test fold, {expected:.6f} in the record.')
    return True


def compare_models(models: list, encodings: list) -> list:
    """``(i, j, prediction, spatial, spatial_weighted)`` of every pair of models; ``encodings[i]`` holds the
    reference samples in the columns of model ``i``."""
    from ex_fuzzy import rule_protocol

    predictions = [np.asarray(model.predict(X)) for model, X in zip(models, encodings)]
    regions = [rule_protocol._regions(model, X) for model, X in zip(models, encodings)]
    rows = []
    for i, j in itertools.combinations(range(len(models)), 2):
        spatial, weighted, _ = rule_protocol._match(regions[i], regions[j])
        rows.append((i, j, float(np.mean(predictions[i] == predictions[j])), spatial, weighted))
    return rows


def pair_means(pairs: list) -> dict:
    """Mean of each measure over all the pairs, and over those within and across repeats."""
    groups = dict(all=pairs, within_repeat=[pair for pair in pairs if pair['a'][0] == pair['b'][0]],
                  across_repeats=[pair for pair in pairs if pair['a'][0] != pair['b'][0]])
    return {name: {measure: statistics.fmean(pair[measure] for pair in group) if group else None
                   for measure in MEASURES} for name, group in groups.items()}


def task_stability(results: Path, task_name: str, methods: list, splits: list, size: int = REFERENCE_SAMPLES) -> dict:
    """Every method of one task: its per-pair values, their means and the rules of each model."""
    import benchmark_tabarena as harness
    import tabarena_tasks

    data = harness.load_task(tabarena_tasks.get_task(task_name))
    rows = reference_rows(len(data.y), size)
    folds = {}
    for repeat, fold in splits:
        train, test = (np.asarray(part, dtype=int) for part in data.split(repeat, fold))
        preprocessor = harness.Preprocessor().fit(data.X.iloc[train])
        folds[repeat, fold] = (preprocessor.transform(data.X.iloc[rows]), preprocessor.transform(data.X.iloc[test]),
                               data.y[test])
    out = dict(task=task_name, n_reference=int(len(rows)), splits=[list(split) for split in splits], methods={})
    for method in methods:
        start = time.perf_counter()
        models, encodings, used, n_rules, checked = [], [], [], [], 0
        for split in splits:
            record, model = load_chosen(results, task_name, method, *split)
            if model is None:
                continue
            X_reference, X_test, y_test = folds[split]
            checked += check_encoding(record, model, X_test, y_test)
            models.append(model)
            encodings.append(X_reference)
            used.append(split)
            n_rules.append(record['size']['n_rules'])
        pairs = [dict(a=list(used[i]), b=list(used[j]), prediction=prediction, spatial=spatial,
                      spatial_weighted=weighted)
                 for i, j, prediction, spatial, weighted in compare_models(models, encodings)]
        out['methods'][method] = dict(n_models=len(models), n_checked=int(checked), n_rules=n_rules,
                                      means=pair_means(pairs), pairs=pairs, seconds=time.perf_counter() - start)
    return out


def summarise(tasks: list) -> dict:
    """Per method: the mean over tasks of each task's mean over pairs, and the median number of rules."""
    summary = {}
    for method in RULE_METHODS:
        found = [task['methods'][method] for task in tasks if task['methods'].get(method, {}).get('pairs')]
        if not found:
            continue
        summary[method] = dict(
            n_tasks=len(found), median_rules=statistics.median(statistics.median(entry['n_rules']) for entry in found),
            **{group: {measure: statistics.fmean(entry['means'][group][measure] for entry in found
                                                 if entry['means'][group][measure] is not None)
                       for measure in MEASURES}
               for group in ('all', 'within_repeat', 'across_repeats')
               if any(entry['means'][group]['spatial'] is not None for entry in found)})
    return summary


def markdown(summary: dict, n_tasks: int) -> str:
    lines = [f'# Stability across splits, {n_tasks} tasks', '',
             'Means over tasks of the means over pairs of splits. Between splits the data, the seed and the chosen '
             'configuration all change.', '',
             '| Method | Tasks | Rules (median) | Same prediction | Same regions | Same regions, by coverage |',
             '|---|---|---|---|---|---|']
    for method, row in sorted(summary.items(), key=lambda item: -item[1]['all']['spatial']):
        values = row['all']
        lines.append(f"| {method} | {row['n_tasks']} | {row['median_rules']:.0f} | {values['prediction']:.3f} | "
                     f"{values['spatial']:.3f} | {values['spatial_weighted']:.3f} |")
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('results', type=Path, help='Results folder of an equal-time run.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', help='Default: every task in the results folder.')
    parser.add_argument('--methods', nargs='+', choices=RULE_METHODS, default=list(RULE_METHODS))
    parser.add_argument('--repeats', type=int, default=REPEATS)
    parser.add_argument('--reference-samples', type=int, default=REFERENCE_SAMPLES)
    options = parser.parse_args(argv)

    import tabarena_tasks

    splits = [(repeat, fold) for repeat in range(options.repeats) for fold in range(tabarena_tasks.FOLDS)]
    options.output_dir.mkdir(parents=True, exist_ok=True)
    names = options.tasks or sorted(path.name for path in options.results.iterdir() if path.is_dir())
    for position, name in enumerate(names, 1):
        path = options.output_dir / f'{name}.json'
        missing = [(method, split) for method in options.methods for split in splits
                   if not (options.results / name / f'{method}__r{split[0]}f{split[1]}.json').exists()]
        if path.exists() or missing:
            print(f'[{position}/{len(names)}] {name}: '
                  + ('already done' if path.exists() else f'{len(missing)} units missing, left for later'), flush=True)
            continue
        start = time.perf_counter()
        result = task_stability(options.results, name, options.methods, splits, options.reference_samples)
        staging = path.with_suffix('.partial')
        staging.write_text(json.dumps(result))
        staging.replace(path)
        print(f'[{position}/{len(names)}] {name}: {time.perf_counter() - start:.0f} s', flush=True)

    tasks = [json.loads(path.read_text()) for path in sorted(options.output_dir.glob('*.json'))
             if path.name != 'stability.json']
    summary = summarise(tasks)
    (options.output_dir / 'stability.json').write_text(json.dumps(summary, indent=1))
    text = markdown(summary, len(tasks))
    (options.output_dir / 'stability.md').write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
