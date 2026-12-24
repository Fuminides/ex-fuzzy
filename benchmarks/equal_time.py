"""The equal-time protocol of the TabArena harness: every learner gets the same wall-clock budget per split.

``benchmark_tabarena.py --equal-time T`` runs it. This module holds the parts that do not depend on the
harness: search spaces and their sampling, the inner validation split, the two search loops and their
clock, and the pure functions that read a finished search back at any shorter budget, any number of
configurations or any size cap. The harness supplies the learners and the scoring.

The protocol (decided with the user on 2026-12-11):

- **Clock.** A learner is charged for fitting and for scoring the validation part, and for nothing else:
  loading its libraries, test scoring, sizing, reports and file writes are off the clock. Every
  configuration records its wall and CPU seconds, so contention between parallel runs shows in the results.
- **No refit.** The training fold is split once, 80/20, seeded by the split and following the task's
  regime as TabArena's holdout does (:func:`inner_split`): stratified on IID tasks, the latest fifth in
  time on temporal ones, group-disjoint on grouped ones. Every configuration is fitted on the 80% and
  scored on the 20% with TabArena's
  metric for the task, and the configuration chosen is reported as it is: what was validated is what is
  tested and what is read.
- **One-shot learners search at random** (:func:`random_search`). Configuration 0 is the learner's
  default; configuration ``k >= 1`` is drawn from its space by a generator seeded with the learner's name
  and ``k`` only (:func:`configuration`), so every task and split sees the same sequence, like TabArena's
  fixed set of random configurations. The search stops once its charged time has reached the budget
  ``T`` *and* at least :data:`MIN_CONFIGS` configurations are done (the default plus 25 random ones,
  TabArena-Lite's recommendation for new methods), after :data:`MAX_CONFIGS` configurations (TabArena's
  200), or when the charged time reaches the hard cap. A single fit longer than ``T`` is cut
  (:class:`Cutoff`) and recorded as such.
- **One-shot learners that stop themselves** (EBM, Mine+Search; decided with the user on 2026-12-11) are told
  the time left in the budget less a reserve for validation, as AutoGluon tells a model in TabArena
  (:func:`time_limit`), so that a fit started within ``T`` returns within it with fewer rounds. They are cut
  only after :func:`cut_seconds` with grace. The one configuration per search that the time left shortened is
  fitted again under its own limit for the TabArena column (:func:`random_search`).
- **Anytime learners** (the genetic search) spend ``T`` on one search with early stopping off. The
  solutions it would have returned at every earlier generation, finalized and timed by the learner
  (``incumbents_``), give every shorter budget exactly (:func:`anytime_entries`). Their TabArena column
  comes from a separate tuning phase: the default and 25 random configurations at their stated budget.
- **Reading back.** :func:`best_within` gives the equal-time column (the best validation score among the
  configurations finished within a budget), :func:`best_of_first` the TabArena column (the best of the
  first n configurations, whatever their time), and :func:`best_under_size` matched complexity inside a
  budget. Ties go to the configuration that finished first. A shorter budget ``T′`` read back from a run at
  ``T`` is exact, except for one-shot learners that stop themselves. For them the read-back differs from a run
  at ``T′`` in one fit, the one running at ``T′`` less its reserve: a run at ``T′`` would have shortened it,
  and the run at ``T`` let it go on. If that fit ended after ``T′``, the read-back lacks the shortened model
  (pessimistic); if it ended before, the read-back has its full model, where a run at ``T′`` would have
  had the shortened one.

Every entry of a trajectory is a plain dict, ready for JSON, with at least ``phase`` (``'search'``,
``'anytime'``, ``'tuning'`` or :data:`OWN_LIMIT`), ``index`` (its order within the phase), ``status``
(``'ok'``, ``'cut'`` or ``'failed'``), ``finished`` (charged seconds when its model was available) and, when ``ok``,
``selection_error`` (lower is better).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import signal
import threading
import time
import traceback
from typing import Callable, Iterable
import zlib

import numpy as np

#: The default plus 25 random configurations: TabArena-Lite's recommendation for new methods.
MIN_CONFIGS = 26
#: TabArena tunes 200 random configurations; a search that fast stops there.
MAX_CONFIGS = 200
#: Share of the training fold held out to choose configurations.
VALIDATION_SHARE = 0.2
#: Budgets, as shares of ``T``, at which the chosen model keeps its rule form (for stability by budget).
BUDGET_FRACTIONS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)
#: The seed of every search space: configuration ``k`` of a learner is the same on every task and split.
SPACE_SEED = 20261211
#: Stream of the inner split's generator, next to the split's seed.
INNER_SPLIT_STREAM = 7
#: A learner that stops itself at its time limit is cut only after this many times ``T`` plus
#: :data:`GRACE_SECONDS`, in case its last step overruns.
GRACE_FACTOR = 1.25
GRACE_SECONDS = 5.0
#: A one-shot learner that stops itself keeps this share of ``T`` back from its time limit, for finishing its
#: model and scoring the validation part (:func:`time_limit`). In the pilot (T = 600 s) the largest overrun of
#: EBM's own limit, binning and validation included, was 3 s; this is 30 s.
RESERVE_SHARE = 0.05
#: With less than this many seconds left in the budget, a fit is not limited to the time left (:func:`time_limit`).
MIN_TIME_LEFT = 1.0
PHASES_EQUAL_TIME = ('search', 'anytime')
#: The phase of a configuration fitted again under its own limit for the TabArena column (:func:`random_search`).
OWN_LIMIT = 'own_limit'


# ----------------------------------------------------------------------------- search spaces

@dataclass(frozen=True)
class Int:
    """An integer drawn uniformly from ``[low, high]``, or log-uniformly with ``log``."""

    low: int
    high: int
    log: bool = False

    def sample(self, rng: np.random.Generator) -> int:
        if self.log:
            value = math.floor(math.exp(rng.uniform(math.log(self.low), math.log(self.high + 1))))
        else:
            value = int(rng.integers(self.low, self.high + 1))
        return int(min(max(value, self.low), self.high))


@dataclass(frozen=True)
class Real:
    """A float drawn uniformly from ``[low, high]``, or log-uniformly with ``log``."""

    low: float
    high: float
    log: bool = False

    def sample(self, rng: np.random.Generator) -> float:
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))


@dataclass(frozen=True)
class Choice:
    """One of ``options``, each equally likely."""

    options: tuple

    def sample(self, rng: np.random.Generator):
        value = self.options[int(rng.integers(len(self.options)))]
        return value.item() if isinstance(value, np.generic) else value


def configuration(name: str, index: int, default: dict, space: dict) -> dict:
    """Configuration ``index`` of learner ``name``: its default for 0, otherwise the default with every
    setting of ``space`` drawn by a generator that depends on the name and the index only."""
    if index < 0:
        raise ValueError(f'A configuration index is >= 0, got {index}.')
    config = dict(default)
    if index == 0:
        return config
    rng = np.random.default_rng([SPACE_SEED, zlib.crc32(name.encode()), int(index)])
    for key in sorted(space):  # sorted, so that reordering the space's definition changes no configuration
        config[key] = space[key].sample(rng)
    return config


def describe_space(space: dict) -> dict:
    """The space as plain data, for the result files and ``--list-methods``."""
    out = {}
    for key, dimension in space.items():
        if isinstance(dimension, Choice):
            out[key] = dict(choice=list(dimension.options))
        else:
            out[key] = dict(kind=type(dimension).__name__.lower(), low=dimension.low, high=dimension.high,
                            log=dimension.log)
    return out


# ----------------------------------------------------------------------------- inner split

def inner_split(y: np.ndarray, seed: int, share: float = VALIDATION_SHARE, *, time=None, groups=None,
                group_labels: str | None = None, stratify: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """The rows of a training fold that fit configurations, those that score them, and how they were split.

    The split follows the task's regime, as TabArena's single holdout does
    (``tabarena.benchmark.exec_models.autogluon_utils.resolve_holdout_split`` at TabArena cba23a7), at the
    validation share of this protocol instead of one bagging fold:

    - IID (neither ``time`` nor ``groups``): stratified; every class gives ``round(share * n_c)`` of its ``n_c``
      rows to validation but always keeps one for fitting.
    - temporal (``time``, the rows' times): a forward holdout. The times are cut into ``round(1 / share)``
      contiguous intervals of about equal rows, equal times kept together (:func:`time_intervals`), and the
      latest interval is validation, so no configuration is scored on rows older than some it was fitted on.
      Not stratified.
    - grouped (``groups``, the rows' groups): group-disjoint, about ``share`` of the rows. ``group_labels``
      ``'per_group'`` (each group has one label): the groups themselves are split, stratified on their labels;
      ``'per_sample'``: one fold of a (stratified) group k-fold sized to the holdout. If the groups are too few
      to stratify on, they are split without stratification, and the result says so.

    Seeded with the split's seed only, so every learner on a split sees the same two parts. A class can be
    missing from a part of a temporal or grouped split; the result lists such classes.
    """
    if not 0 < share < 1:
        raise ValueError(f'The validation share is between 0 and 1, got {share}.')
    if time is not None and groups is not None:
        raise ValueError('A task is temporal or grouped, not both.')
    y = np.asarray(y)
    rng = np.random.default_rng([int(seed), INNER_SPLIT_STREAM])
    if time is not None:
        intervals, n_intervals = time_intervals(time, max(2, int(round(1 / share))))
        is_validation = intervals == intervals.max()
        fit, validation = np.flatnonzero(~is_validation), np.flatnonzero(is_validation)
        info = dict(kind='temporal', intervals=int(n_intervals), stratified=False)
    elif groups is not None:
        fit, validation, info = _grouped_holdout(y, np.asarray(groups), share, group_labels, stratify,
                                                 int(rng.integers(2 ** 31 - 1)))
    else:
        fit, validation = [], []
        for label in np.unique(y):
            rows = rng.permutation(np.flatnonzero(y == label))
            n_validation = min(int(round(share * len(rows))), len(rows) - 1)
            validation.append(rows[:n_validation])
            fit.append(rows[n_validation:])
        fit, validation = np.sort(np.concatenate(fit)), np.sort(np.concatenate(validation))
        info = dict(kind='iid', stratified=True)
    if len(validation) == 0 or len(fit) == 0:
        raise ValueError(f'{len(y)} training rows leave {len(fit)} to fit and {len(validation)} to validate.')
    labels = np.unique(y)
    info.update(n_fit=int(len(fit)), n_validation=int(len(validation)),
                classes_missing_from_fit=[int(c) for c in labels if not np.any(y[fit] == c)],
                classes_missing_from_validation=[int(c) for c in labels if not np.any(y[validation] == c)])
    return fit, validation, info


def time_intervals(time, goal: int) -> tuple[np.ndarray, int]:
    """Contiguous time intervals of about equal rows: TabArena's ``split_time_index_into_intervals`` with
    ``balance_on='rows'`` (``autogluon_utils.py`` at TabArena cba23a7, Apache-2.0).

    Equal times share an interval, later times never fall in an earlier one, and the intervals are cut from
    the data (not equal widths): ``goal`` of them, or as many as there are distinct times. Returns every row's
    interval (0 is the earliest) and the number of intervals.
    """
    if goal < 2:
        raise ValueError('At least 2 intervals are needed.')
    time = np.asarray(time, dtype=float)
    if np.isnan(time).any():
        raise ValueError('The time column has missing values.')
    values, inverse, counts = np.unique(time, return_inverse=True, return_counts=True)
    if len(values) < 2:
        raise ValueError('At least 2 distinct times are needed to split on time.')
    n_intervals = min(goal, len(values))
    cumulative = np.cumsum(counts)
    cuts, start = [], 0
    for interval in range(1, n_intervals):
        target = interval * cumulative[-1] / n_intervals
        candidates = np.arange(start, len(values) - (n_intervals - interval))
        cut = int(candidates[np.argmin(np.abs(cumulative[candidates] - target))])
        cuts.append(cut)
        start = cut + 1
    labels = np.full(len(values), len(cuts))
    previous = 0
    for interval, cut in enumerate(cuts):
        labels[previous:cut + 1] = interval
        previous = cut + 1
    return labels[inverse.ravel()], n_intervals


def _grouped_holdout(y, groups, share, group_labels, stratify, random_state) -> tuple:
    """TabArena's group-disjoint single split (``get_recommended_grouped_splits`` with one split, at TabArena
    cba23a7, Apache-2.0) of about ``share`` of the rows."""
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, train_test_split

    if group_labels not in ('per_group', 'per_sample'):
        raise ValueError(f"group_labels is 'per_group' or 'per_sample', got {group_labels!r}.")
    if any(group is None or (isinstance(group, float) and np.isnan(group)) for group in groups):
        raise ValueError('The group column has missing values.')
    names, first, codes = np.unique(groups, return_index=True, return_inverse=True)
    codes = codes.ravel()
    order = np.argsort(first)  # groups in order of appearance, as pandas' groupby(sort=False)
    sizes = np.bincount(codes, minlength=len(names))
    test_rows = max(1, int(round(share * len(y))))
    stratified = stratify
    if group_labels == 'per_group':
        group_label = np.array([np.unique(y[codes == g]) for g in range(len(names))], dtype=object)
        if any(len(labels) != 1 for labels in group_label):
            raise ValueError("group_labels is 'per_group', but a group has rows of more than one class.")
        group_label = np.array([labels[0] for labels in group_label])[order]
        test_groups = max(1, int(test_rows // sizes.mean()))
        try:
            _, held = train_test_split(order, test_size=test_groups, random_state=random_state,
                                       stratify=group_label if stratify else None)
        except ValueError:  # too few groups of a class to stratify on
            _, held = train_test_split(order, test_size=test_groups, random_state=random_state)
            stratified = False
        is_validation = np.isin(codes, held)
    else:
        n_splits = int(max(2, min(len(names), round(len(names) / (test_rows / sizes.mean())))))
        splitter = (StratifiedGroupKFold if stratify else GroupKFold)(n_splits=n_splits, shuffle=True,
                                                                      random_state=random_state)
        _, held = next(splitter.split(np.zeros(len(y)), y if stratify else None, groups=codes))
        is_validation = np.zeros(len(y), dtype=bool)
        is_validation[held] = True
    fit, validation = np.flatnonzero(~is_validation), np.flatnonzero(is_validation)
    info = dict(kind='grouped', group_labels=group_labels, stratified=bool(stratified),
                n_groups_fit=int(len(np.unique(codes[fit]))), n_groups_validation=int(len(np.unique(codes[validation]))))
    return fit, validation, info


# ----------------------------------------------------------------------------- cutting fits

class FitCut(BaseException):
    """A fit ran past its cutoff. A ``BaseException``, like ``KeyboardInterrupt``, so that a library's
    ``except Exception`` cannot swallow it and carry on."""


class Cutoff:
    """Raise :class:`FitCut` in the main thread after ``seconds`` (POSIX only; None disables).

    Python handles the signal between bytecodes, so a fit inside one long C call is cut only when that
    call returns: the time a cut fit really took is what the trajectory records. Refuses to start while
    another interval timer runs (the harness's ``--unit-timeout`` is not allowed with ``--equal-time``).
    """

    def __init__(self, seconds: float | None):
        self.seconds = seconds
        self.fired = False
        self.active = seconds is not None and hasattr(signal, 'SIGALRM') \
            and threading.current_thread() is threading.main_thread()

    def __enter__(self) -> 'Cutoff':
        if self.active:
            if signal.getitimer(signal.ITIMER_REAL)[0] > 0:
                raise RuntimeError('Another interval timer is running: cutoffs cannot nest.')

            def expire(signum, frame):
                self.fired = True
                raise FitCut(f'cut after {self.seconds:.1f} s')
            self.previous = signal.signal(signal.SIGALRM, expire)
            signal.setitimer(signal.ITIMER_REAL, max(float(self.seconds), 1e-3))
        return self

    def __exit__(self, *exc) -> None:
        if self.active:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.previous)


def cut_seconds(budget: float, stops_itself: bool) -> float:
    """When a fit is cut: at the budget, or with some grace for a learner given a time limit (at most the
    budget), whatever that limit is."""
    return budget * GRACE_FACTOR + GRACE_SECONDS if stops_itself else budget


def time_limit(budget: float, start: float) -> tuple[float, bool]:
    """The time limit of a fit, by a one-shot learner that stops itself, that starts ``start`` charged seconds
    into a search with budget ``T``; and whether it is the time left.

    A configuration's own limit is ``T`` less the reserve (:data:`RESERVE_SHARE`), so that a fit started at 0
    returns within ``T``, validation included. A fit that starts later within the budget is told the time left,
    less the reserve, as AutoGluon tells a model the time left (TabArena's EBM). It then returns within ``T``
    with fewer rounds, where its own limit would have taken it past ``T``. With less than
    :data:`MIN_TIME_LEFT` seconds left, the fit gets its own limit: it can no longer count within ``T``,
    only in the TabArena column.
    """
    reserve = budget * RESERVE_SHARE
    own, left = budget - reserve, budget - start - reserve
    if MIN_TIME_LEFT <= left < own:
        return left, True
    return own, False


# ----------------------------------------------------------------------------- searches

def stop_reason(n_done: int, charged: float, budget: float, min_configs: int, max_configs: int,
                hard_cap: float) -> str | None:
    """Why a search stops before its next configuration, or None to go on."""
    if n_done >= max_configs:
        return 'max_configs'
    if charged >= hard_cap:
        return 'hard_cap'
    if charged >= budget and n_done >= min_configs:
        return 'budget'
    return None


@dataclass
class Search:
    """A finished search: its entries, the models that can still be chosen (by position in ``entries``),
    why it stopped, its charged seconds, and those of fitting a configuration again under its own limit."""

    entries: list
    models: dict
    stopped: str
    charged: float
    own_limit_seconds: float = 0.0


def _attempt(entry: dict, call: Callable[[], object], cut: float | None,
             validate: Callable[[object], dict]) -> object:
    """Fit (``call``) under the cutoff and validate, timing both into ``entry``; the model, or None."""
    wall, cpu = time.perf_counter(), time.process_time()
    model, fitted = None, None
    cutoff = Cutoff(cut)
    try:
        with cutoff:
            model = call()
        fitted = time.perf_counter()
        entry.update(validate(model))
    except FitCut as error:
        entry.update(status='cut', error=str(error))
    except KeyboardInterrupt:
        # CatBoost turns the exception raised by the cutoff's signal handler into a KeyboardInterrupt.
        if not cutoff.fired:
            raise
        entry.update(status='cut', error=f'cut after {cut:.1f} s (reported by the library as KeyboardInterrupt)')
    except Exception as error:  # a configuration that fails is a result, not the end of the search
        entry.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    now = time.perf_counter()
    entry['fit_seconds'] = (fitted if fitted is not None else now) - wall
    entry['validation_seconds'] = now - fitted if fitted is not None else 0.0
    entry['cpu_seconds'] = time.process_time() - cpu
    return model if entry['status'] == 'ok' else None


def _measured(entry: dict, model, measure: Callable[[object], dict]) -> None:
    if entry['status'] == 'ok':
        try:
            entry.update(measure(model))
        except Exception as error:  # no test scores: the model cannot be reported, so it cannot be chosen
            entry.update(status='failed', error=f'measuring failed: {type(error).__name__}: {error}',
                         traceback=traceback.format_exc())


def random_search(phase: str, configurations: Callable[[int], dict], fit: Callable[..., object],
                  validate: Callable[[object], dict], measure: Callable[[object], dict], *, budget: float,
                  cut: float | None, min_configs: int = MIN_CONFIGS, max_configs: int = MAX_CONFIGS,
                  hard_cap: float = math.inf, on_entry: Callable[[dict], None] | None = None,
                  time_limits: Callable[[float], tuple[float, bool]] | None = None) -> Search:
    """Try configurations 0, 1, 2, ... until :func:`stop_reason` says stop.

    Args:
        phase: ``'search'`` (a one-shot learner's search, both columns) or ``'tuning'``.
        configurations: ``k -> configuration``.
        fit: ``configuration -> fitted model``, or ``(configuration, time limit) -> fitted model`` with
            ``time_limits``; charged, and cut after ``cut`` seconds.
        validate: ``model -> dict`` with ``selection_error`` (lower is better); charged.
        measure: ``model -> dict`` (test scores, size, ...) stored in the entry; not charged.
        budget, min_configs, max_configs, hard_cap: the stop rule, in charged seconds.
        on_entry: called with every entry as soon as it exists (to append it to a file).
        time_limits: for a learner that stops itself, ``charged seconds -> (time limit, whether it is the time
            left)`` (:func:`time_limit`). Each entry then keeps its ``time_limit`` and ``time_left``, and
            ``shortened`` when it ran to a limit that was the time left: that model is what the run within the
            budget returns, but it is not the configuration under its own limit, which the TabArena column needs.
            So a shortened configuration among the first ``min_configs`` is fitted again after the search under
            its own limit (``time_limits(math.inf)``), as an entry of phase :data:`OWN_LIMIT` with
            ``own_limit_of``, the position of the shortened one, which gets ``own_limit_at`` (in the result;
            ``on_entry`` saw it before). A shortened fit ends after ``T`` less the reserve, so the next one gets
            its own limit: there is at most one per search. Its cost is ``own_limit_seconds``, outside the hard cap.

    Returns:
        The :class:`Search`. Its ``models`` are those that were the best on validation when they finished, among
        all configurations or among the first ``min_configs`` that :func:`best_of_first` reads, and the one
        fitted again: the only ones :func:`best_within` and :func:`best_of_first` can return.
    """
    entries, models, charged, best, best_first = [], {}, 0.0, math.inf, math.inf
    index = 0
    while True:
        stopped = stop_reason(index, charged, budget, min_configs, max_configs, hard_cap)
        if stopped is not None:
            break
        config = configurations(index)
        entry = dict(phase=phase, index=index, config=config, start=charged, status='ok', error=None)
        if time_limits is None:
            model = _attempt(entry, lambda: fit(config), cut, validate)
        else:
            limit, time_left = time_limits(charged)
            entry.update(time_limit=float(limit), time_left=bool(time_left))
            model = _attempt(entry, lambda: fit(config, limit), cut, validate)
            entry['shortened'] = bool(time_left and entry['fit_seconds'] >= limit)
        charged += entry['fit_seconds'] + entry['validation_seconds']
        entry['finished'] = charged
        _measured(entry, model, measure)
        if entry['status'] == 'ok':
            kept = entry['selection_error'] < best
            best = min(best, entry['selection_error'])
            if index < min_configs and not entry.get('shortened') and entry['selection_error'] < best_first:
                best_first, kept = entry['selection_error'], True
            if kept:
                models[len(entries)] = model
        entries.append(entry)
        if on_entry is not None:
            on_entry(entry)
        index += 1
    own_limit_seconds = 0.0
    # A shortened fit that was cut or failed would have been under its own limit too: only a model is fitted again.
    for position in [position for position, entry in enumerate(entries)
                     if entry.get('shortened') and entry['status'] == 'ok' and entry['index'] < min_configs]:
        shortened = entries[position]
        limit = time_limits(math.inf)[0]
        entry = dict(phase=OWN_LIMIT, index=shortened['index'], config=shortened['config'],
                     start=charged + own_limit_seconds, status='ok', error=None, time_limit=float(limit),
                     time_left=False, shortened=False, own_limit_of=position)
        model = _attempt(entry, lambda: fit(shortened['config'], limit), cut, validate)
        own_limit_seconds += entry['fit_seconds'] + entry['validation_seconds']
        entry['finished'] = charged + own_limit_seconds
        _measured(entry, model, measure)
        shortened['own_limit_at'] = len(entries)
        if entry['status'] == 'ok':
            models[len(entries)] = model
        entries.append(entry)
        if on_entry is not None:
            on_entry(entry)
    return Search(entries, models, stopped, charged, own_limit_seconds)


def anytime_entries(model, config: dict, validate: Callable[[object], dict],
                    measure: Callable[[object], dict]) -> Search:
    """The entries of one anytime search (a genetic learner fitted with ``record_incumbents=True``).

    Each incumbent is the model a search stopped at its generation would have returned. The learner
    finalizes them after the search; a run that had to deliver each as soon as it was found would have
    finalized and validated every earlier one too. So an incumbent counts as finished at the end of its
    generation (``seconds``, from the start of ``fit``) plus the finalization (``finalize_seconds``) and
    validation time of itself and of every incumbent before it: conservative, and in the order of the
    search. The last incumbent is the fitted model itself.
    """
    entries, models, extra = [], {}, 0.0
    for index, incumbent in enumerate(model.incumbents_):
        candidate = incumbent['model'] if incumbent['model'] is not None else model
        entry = dict(phase='anytime', index=index, config=config, status='ok', error=None,
                     generation=int(incumbent['generation']), search_seconds=float(incumbent['seconds']),
                     finalize_seconds=float(incumbent['finalize_seconds']),
                     training_performance=float(incumbent['performance']))
        validated = time.perf_counter()
        entry.update(validate(candidate))
        entry['validation_seconds'] = time.perf_counter() - validated
        extra += entry['finalize_seconds'] + entry['validation_seconds']
        entry['finished'] = entry['search_seconds'] + extra
        entry.update(measure(candidate))
        models[index] = candidate
        entries.append(entry)
    # The whole search (to the end of its last generation), with every incumbent's finalization and validation.
    log = getattr(model, 'search_log_', None)
    searched = float(log['seconds'][-1]) if log is not None and len(log['seconds']) else 0.0
    charged = max(searched + extra, max((entry['finished'] for entry in entries), default=0.0))
    return Search(entries, models, 'budget' if getattr(model, 'stopped_by_time_', False) else 'converged',
                  charged)


# ----------------------------------------------------------------------------- reading back

def _usable(entries: list, phases: Iterable[str]) -> list:
    phases = tuple(phases)
    return [(position, entry) for position, entry in enumerate(entries)
            if entry['phase'] in phases and entry['status'] == 'ok']


def _first_best(candidates: list) -> int | None:
    """The position with the lowest ``selection_error``; ties to the earliest finished, then the first."""
    if not candidates:
        return None
    return min(candidates, key=lambda pair: (pair[1]['selection_error'], pair[1]['finished'], pair[0]))[0]


def best_within(entries: list, budget: float, phases: Iterable[str] = PHASES_EQUAL_TIME) -> int | None:
    """Position of the model an equal-time run with this budget returns, or None if none had finished."""
    return _first_best([(position, entry) for position, entry in _usable(entries, phases)
                        if entry['finished'] <= budget])


def best_of_first(entries: list, n: int, phase: str) -> int | None:
    """Position of the best of the first ``n`` configurations of a phase, whatever their time. A configuration
    that the time left shortened is read from its fit under its own limit (:func:`random_search`), if any."""
    return _first_best([(position, entry) for position, entry in _usable(entries, (phase, OWN_LIMIT))
                        if entry['index'] < n and not entry.get('shortened')
                        and (entry['phase'] == phase or entries[entry['own_limit_of']]['phase'] == phase)])


def best_under_size(entries: list, budget: float, cap: float, key: str = 'n_rules',
                    phases: Iterable[str] = PHASES_EQUAL_TIME) -> int | None:
    """Like :func:`best_within`, among models whose size ``key`` is at most ``cap`` (models without a
    size are left out)."""
    return _first_best([(position, entry) for position, entry in _usable(entries, phases)
                        if entry['finished'] <= budget and (entry.get('size') or {}).get(key) is not None
                        and entry['size'][key] <= cap])


def budget_grid(budget: float, fractions: Iterable[float] = BUDGET_FRACTIONS) -> list:
    """The budgets at which the chosen models keep their rule forms."""
    return [budget * fraction for fraction in fractions]
