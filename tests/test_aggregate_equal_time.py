"""The published tables of the equal-time protocol (benchmarks/aggregate_equal_time.py)."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
import aggregate_equal_time as aggregation  # noqa: E402
import tabarena_tasks  # noqa: E402

METHODS = ('exfuzzy-ga', 'sklearn-tree', 'interpret-ebm')


def _record(error, tuned, rules, **changes):
    evidence = dict(monte_carlo_skipped=None, share_significant=0.5, coverage_significant=0.8)
    return dict(dict(budget='equal-time', null_draw=0, status='ok', metric_error=error, accuracy=0.8,
                     balanced_accuracy=0.7, log_loss=0.4, size=dict(n_rules=rules, n_conditions=rules),
                     selections=dict(tuned=1), trajectory=[{}, dict(test=dict(metric_error=tuned))],
                     interpretability=dict(evidence=dict(test=evidence)) if rules is not None else dict(),
                     search=dict(stopped='budget'), protocol=dict(budget_seconds=600.0),
                     environment=dict(ex_fuzzy_code=dict(commit='abc1234'))), **changes)


def _write(folder, method_values, **changes):
    for task in tabarena_tasks.TASKS:
        (folder / task.name).mkdir(parents=True, exist_ok=True)
        for method, values in method_values.items():
            (folder / task.name / f'{method}__r0f0.json').write_text(json.dumps(_record(*values, **changes)))


VALUES = {'exfuzzy-ga': (0.3, 0.1, 6), 'sklearn-tree': (0.2, 0.2, 20), 'interpret-ebm': (0.1, 0.3, None)}


def test_the_two_columns_rank_on_their_own_error(tmp_path):
    _write(tmp_path, VALUES)
    report = aggregation.aggregate(aggregation.read_grid(tmp_path, METHODS, 'lite'), METHODS)
    summary = report['summary']
    assert [summary[m]['mean_rank'] for m in METHODS] == [3, 2, 1]
    assert [summary[m]['tuned_mean_rank'] for m in METHODS] == [1, 2, 3]
    assert summary['interpret-ebm']['best_on'] == report['n_tasks'] == 38
    assert summary['exfuzzy-ga']['mean_roc_auc_binary'] == pytest.approx(0.7)
    assert summary['interpret-ebm']['median_rules'] is None and summary['interpret-ebm']['significant'] is None
    text = aggregation.markdown(report)
    assert text.index('| Explainable') < text.index('| Decision tree') < text.index('| Genetic')
    assert 'Without a rule form: ' + summary['interpret-ebm']['label'] in text


def test_models_too_large_for_the_test_do_not_count_as_insignificant(tmp_path):
    _write(tmp_path, VALUES)
    task = tabarena_tasks.TASKS[0].name
    path = tmp_path / task / 'sklearn-tree__r0f0.json'
    record = json.loads(path.read_text())
    record['interpretability']['evidence']['test'].update(monte_carlo_skipped='too many', share_significant=0.0)
    path.write_text(json.dumps(record))
    summary = aggregation.aggregate(aggregation.read_grid(tmp_path, METHODS, 'lite'), METHODS)['summary']
    assert summary['sklearn-tree']['significant'] == pytest.approx(0.5)
    assert summary['sklearn-tree']['units_evidence_skipped'] == 1


@pytest.mark.parametrize('changes', [dict(status='failed'), dict(budget='stated'), dict(null_draw=2)])
def test_units_that_are_not_results_are_refused(tmp_path, changes):
    _write(tmp_path, VALUES)
    path = tmp_path / tabarena_tasks.TASKS[3].name / 'sklearn-tree__r0f0.json'
    path.write_text(json.dumps(_record(*VALUES['sklearn-tree'], **changes)))
    with pytest.raises(ValueError, match='1 unit'):
        aggregation.read_grid(tmp_path, METHODS, 'lite')


def test_missing_units_and_mixed_budgets_are_refused(tmp_path):
    _write(tmp_path, VALUES)
    path = tmp_path / tabarena_tasks.TASKS[0].name / 'exfuzzy-ga__r0f0.json'
    path.write_text(json.dumps(_record(*VALUES['exfuzzy-ga'], protocol=dict(budget_seconds=300.0))))
    with pytest.raises(ValueError, match='different budgets'):
        aggregation.read_grid(tmp_path, METHODS, 'lite')
    path.unlink()
    with pytest.raises(ValueError, match='missing'):
        aggregation.read_grid(tmp_path, METHODS, 'lite')
