"""The classification tasks of TabArena-v0.1, as a static table.

Source and retrieval (2026-12-02):

- Task list, target, row / feature / class counts, share of categorical features and
  the number of repeats TabArena runs: ``curated_tabarena_dataset_metadata.csv`` in the
  TabArena repository, https://github.com/autogluon/tabarena (commit 3c7aab7,
  ``packages/tabarena/src/tabarena/benchmark/task/metadata/data/``). The 13 regression
  tasks of the suite are left out; the suite has 51 tasks in all.
- The same 51 task ids are OpenML suite 457, alias ``tabarena-v0.1``
  (https://openml.org/api/v1/json/study/457). Rows, features and classes were compared
  with OpenML's data qualities for every dataset below and agree; ``n_missing_values``
  is OpenML's ``NumberOfMissingValues`` quality.
- Protocol (paper, https://arxiv.org/abs/2506.16791, section 2.3, and
  ``fetch_metadata._get_n_repeats`` in the repository): every OpenML task defines a
  stratified 3-fold cross-validation repeated 10 times. TabArena runs all 10 repeats on
  datasets with fewer than 2,500 rows and the first 3 repeats on the others.
  TabArena-Lite is repeat 0, fold 0 of every task.
- Metric: ROC AUC for binary tasks, log-loss for multiclass tasks (reported as an
  error, ``1 - AUC`` or the log-loss, in TabArena's result tables).

``n_features`` excludes the target. Nothing here needs the network: the data itself is
fetched by ``benchmark_tabarena.py`` through ``openml`` and cached outside the
repository.
"""
from __future__ import annotations

from dataclasses import dataclass

SOURCE = 'https://github.com/autogluon/tabarena @ 3c7aab7 (curated_tabarena_dataset_metadata.csv)'
RETRIEVED = '2026-12-02'
OPENML_SUITE_ID = 457
OPENML_SUITE_ALIAS = 'tabarena-v0.1'
#: Folds of every task's cross-validation.
FOLDS = 3
#: TabArena's metric per problem type; both are stored as errors (lower is better).
METRICS = {'binary': 'roc_auc', 'multiclass': 'log_loss'}
PROTOCOLS = ('lite', 'full')


@dataclass(frozen=True)
class TabArenaTask:
    """One classification task of the suite."""

    name: str
    task_id: int
    dataset_id: int
    n_rows: int
    n_features: int
    n_classes: int
    #: Repeats of the 3-fold cross-validation that TabArena runs (of the 10 OpenML defines).
    repeats: int
    pct_categorical: float
    n_missing_values: int

    @property
    def problem_type(self) -> str:
        return 'binary' if self.n_classes == 2 else 'multiclass'

    @property
    def metric(self) -> str:
        return METRICS[self.problem_type]

    def split_index(self, repeat: int, fold: int) -> int:
        """TabArena's number for a split, the ``fold`` column of its per-split results."""
        return FOLDS * repeat + fold

    def splits(self, protocol: str = 'full') -> list[tuple[int, int]]:
        """``(repeat, fold)`` pairs of a protocol: ``'lite'`` is the first split only."""
        if protocol == 'lite':
            return [(0, 0)]
        if protocol == 'full':
            return [(repeat, fold) for repeat in range(self.repeats) for fold in range(FOLDS)]
        raise ValueError(f'Unknown protocol {protocol!r}; use one of {list(PROTOCOLS)}.')


#: Ordered by number of rows, smallest first.
TASKS = (
    TabArenaTask('blood-transfusion-service-center', 363621, 46913, 748, 4, 2, 10, 20.0, 0),
    TabArenaTask('diabetes', 363629, 46921, 768, 8, 2, 10, 11.1, 0),
    TabArenaTask('anneal', 363614, 46906, 898, 38, 5, 10, 84.6, 0),
    TabArenaTask('credit-g', 363626, 46918, 1000, 20, 2, 10, 66.7, 0),
    TabArenaTask('maternal_health_risk', 363685, 46941, 1014, 6, 3, 10, 14.3, 0),
    TabArenaTask('qsar-biodeg', 363696, 46952, 1054, 41, 2, 10, 14.3, 0),
    TabArenaTask('website_phishing', 363707, 46963, 1353, 9, 3, 10, 100.0, 0),
    TabArenaTask('Fitness_Club', 363671, 46927, 1500, 6, 2, 10, 57.1, 20),
    TabArenaTask('MIC', 363711, 46980, 1699, 111, 8, 10, 84.8, 6513),
    TabArenaTask('Is-this-a-good-customer', 363682, 46938, 1723, 13, 2, 10, 64.3, 0),
    TabArenaTask('Marketing_Campaign', 363684, 46940, 2240, 25, 2, 10, 34.6, 24),
    TabArenaTask('hazelnut-spread-contaminant-detection', 363674, 46930, 2400, 30, 2, 10, 3.2, 0),
    TabArenaTask('seismic-bumps', 363700, 46956, 2584, 15, 2, 3, 25.0, 0),
    TabArenaTask('splice', 363702, 46958, 3190, 60, 3, 3, 100.0, 0),
    TabArenaTask('Bioresponse', 363620, 46912, 3751, 1776, 2, 3, 0.1, 0),
    TabArenaTask('hiva_agnostic', 363677, 46933, 3845, 1617, 3, 3, 100.0, 0),
    TabArenaTask('students_dropout_and_academic_success', 363704, 46960, 4424, 36, 3, 3, 48.6, 0),
    TabArenaTask('churn', 363623, 46915, 5000, 19, 2, 3, 25.0, 0),
    TabArenaTask('polish_companies_bankruptcy', 363694, 46950, 5910, 64, 2, 3, 1.5, 4666),
    TabArenaTask('taiwanese_bankruptcy_prediction', 363706, 46962, 6819, 94, 2, 3, 1.1, 0),
    TabArenaTask('NATICUSdroid', 363689, 46969, 7491, 86, 2, 3, 100.0, 0),
    TabArenaTask('coil2000_insurance_policies', 363624, 46916, 9822, 85, 2, 3, 4.7, 0),
    TabArenaTask('Bank_Customer_Churn', 363619, 46911, 10000, 10, 2, 3, 45.5, 0),
    TabArenaTask('heloc', 363676, 46932, 10459, 23, 2, 3, 4.2, 0),
    TabArenaTask('jm1', 363712, 46979, 10885, 21, 2, 3, 4.5, 25),
    TabArenaTask('E-CommereShippingData', 363632, 46924, 10999, 10, 2, 3, 45.5, 0),
    TabArenaTask('online_shoppers_intention', 363691, 46947, 12330, 17, 2, 3, 44.4, 0),
    TabArenaTask('in_vehicle_coupon_recommendation', 363681, 46937, 12684, 24, 2, 3, 88.0, 0),
    TabArenaTask('HR_Analytics_Job_Change_of_Data_Scientists', 363679, 46935, 19158, 12, 2, 3, 76.9, 65),
    TabArenaTask('credit_card_clients_default', 363627, 46919, 30000, 23, 2, 3, 16.7, 0),
    TabArenaTask('Amazon_employee_access', 363613, 46905, 32769, 9, 2, 3, 100.0, 0),
    TabArenaTask('bank-marketing', 363618, 46910, 45211, 13, 2, 3, 57.1, 0),
    TabArenaTask('kddcup09_appetency', 363683, 46939, 50000, 212, 2, 3, 18.3, 6727959),
    TabArenaTask('Diabetes130US', 363630, 46922, 71518, 47, 2, 3, 83.3, 137663),
    TabArenaTask('APSFailure', 363616, 46908, 76000, 170, 2, 3, 0.6, 1078695),
    TabArenaTask('SDSS17', 363699, 46955, 78053, 11, 3, 3, 25.0, 0),
    TabArenaTask('customer_satisfaction_in_airline', 363628, 46920, 129880, 21, 2, 3, 77.3, 393),
    TabArenaTask('GiveMeSomeCredit', 363673, 46929, 150000, 10, 2, 3, 9.1, 33655),
)

TASKS_BY_NAME = {task.name: task for task in TASKS}


def get_task(name: str) -> TabArenaTask:
    try:
        return TASKS_BY_NAME[name]
    except KeyError:
        raise ValueError(f'Unknown TabArena classification task {name!r}. '
                         f'Known: {", ".join(TASKS_BY_NAME)}') from None
