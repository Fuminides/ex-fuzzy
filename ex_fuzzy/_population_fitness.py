"""
Exact population scoring for small fixed-partition T1 problems.

The scalar array evaluator remains the oracle and handles every unsupported
case. This module only adds a population axis around the same chromosome
decode, firing, dominance, pruning and MCC operations. Reductions keep each
rule's sample or feature axis contiguous so NumPy uses the scalar evaluator's
summation order.
"""
from typing import Optional

import numpy as np

from . import rules
from ._fitness import _FiringCache, _LabelDomain, _macro_f1, _penalized_objective, remap_terms


_GATHER_BUDGET = 32 * 1024 * 1024


def chunk_size(n_samples: int, n_rules: int, n_features: int,
               gather_budget: int = _GATHER_BUDGET) -> int:
    """
    Candidates whose gathered intermediates fit ``gather_budget`` at once.

    Every quantity here is computed per candidate along the population axis,
    with no reduction across candidates, so splitting a population into chunks
    of this size cannot change any score.  Zero means a single candidate
    already exceeds the budget and this route has nothing to offer.
    """
    bytes_per_candidate = 8 * n_samples * n_rules * n_features
    if bytes_per_candidate <= 0:
        return 0
    return int(gather_budget // bytes_per_candidate)


def supports_shape(population: int, n_samples: int, n_rules: int,
                   n_features: int,
                   gather_budget: int = _GATHER_BUDGET) -> bool:
    """Whether one ``score_population`` call may score this many candidates."""
    return (population >= 2 and n_samples > 0
            and population <= chunk_size(n_samples, n_rules, n_features,
                                         gather_budget))


#: From this many rules a candidate's repeated rules are found with a set of keys; below it the pairwise comparison
#: of the whole population at once is cheaper (both give the same rules, see ``_drop_repeated_rules``).
_DICTIONARY_RULES = 5


def _drop_repeated_rules_pairwise(active: np.ndarray, consequents: np.ndarray, effective: np.ndarray) -> None:
    """:func:`_drop_repeated_rules` by comparing each rule with every earlier active one, all candidates at once."""
    for source in range(1, effective.shape[1]):
        same = np.all(effective[:, :source] == effective[:, source, None], axis=2)
        duplicate = (active[:, :source]
                     & (consequents[:, :source] == consequents[:, source, None])
                     & same)
        active[:, source] &= ~np.any(duplicate, axis=1)


def _drop_repeated_rules(active: np.ndarray, consequents: np.ndarray, effective: np.ndarray) -> None:
    """
    Deactivate, in each candidate, every active rule that repeats an earlier active one (same consequent, same
    conditions), keeping the first occurrence in its place.

    A rule is a duplicate exactly when an earlier active rule has its consequent and its row, and the first of the
    equal rules is itself active (a rule is only dropped for an earlier one), so one pass over the active rules in
    order with the set of keys seen so far gives the rules the pairwise comparison against the earlier kept rules
    gives. A key is the bytes of the consequent followed by the row.
    """
    population, n_rules, n_features = effective.shape
    keys = np.empty((population, n_rules, n_features + 1), dtype=np.int64)
    keys[:, :, 0] = consequents
    keys[:, :, 1:] = effective
    buffer, step = keys.tobytes(), 8 * (n_features + 1)
    candidates, sources = np.nonzero(active)
    previous, seen = -1, set()
    for candidate, source in zip(candidates.tolist(), sources.tolist()):
        if candidate != previous:
            previous, seen = candidate, set()
        offset = (candidate * n_rules + source) * step
        key = buffer[offset:offset + step]
        if key in seen:
            active[candidate, source] = False
        else:
            seen.add(key)


def _decode_population(genes: np.ndarray, n_rules: int, n_ants: int,
                       n_features: int, n_classes: int,
                       term_counts: np.ndarray, fourth_pointer: int):
    """Decode and pad effective rules in class-major order."""
    if (genes.ndim != 2 or genes.dtype.kind not in 'biu'
            or genes.shape[1] != fourth_pointer + n_rules
            or term_counts.shape != (n_features,)):
        return None
    population = len(genes)
    features = genes[:, :n_rules * n_ants].reshape(population, n_rules, n_ants)
    terms = genes[:, n_rules * n_ants:2 * n_rules * n_ants].reshape(
        population, n_rules, n_ants)
    consequents = genes[:, fourth_pointer:fourth_pointer + n_rules]
    if (np.any(consequents < -1) or np.any(consequents >= n_classes)
            or np.any(features < 0) or np.any(features >= n_features)
            or np.any(terms < -1)):
        return None

    max_terms = int(term_counts.max())
    effective = np.full((population, n_rules, n_features), -1, dtype=np.int64)
    batch_rows = np.arange(population)[:, None]
    rule_rows = np.arange(n_rules)[None, :]
    for slot in range(n_ants):
        selected_features = features[:, :, slot]
        selected_terms = remap_terms(
            terms[:, :, slot], term_counts[selected_features], max_terms)
        effective[batch_rows, rule_rows, selected_features] = selected_terms

    active = (consequents != -1) & np.any(effective != -1, axis=2)
    if n_rules < _DICTIONARY_RULES:
        _drop_repeated_rules_pairwise(active, consequents, effective)
    else:
        _drop_repeated_rules(active, consequents, effective)

    key = np.where(active, consequents, n_classes)
    order = np.argsort(key, axis=1, kind='stable')
    effective = np.take_along_axis(effective, order[:, :, None], axis=1)
    consequents = np.take_along_axis(consequents, order, axis=1)
    active = np.take_along_axis(active, order, axis=1)
    return effective, consequents, active


def _firing_population(antecedents: np.ndarray, active: np.ndarray,
                       packed: tuple, n_samples: int,
                       cache: Optional[_FiringCache]) -> Optional[np.ndarray]:
    """Gather each distinct effective rule once and scatter it to candidates."""
    population, n_rules, n_features = antecedents.shape
    inverse = np.full(population * n_rules, -1, dtype=np.intp)
    unique_rows, unique_keys, positions = [], [], {}
    flat_rows = antecedents.reshape(-1, n_features)
    for position in np.flatnonzero(active.reshape(-1)):
        row = flat_rows[position]
        key = row.tobytes()
        index = positions.get(key)
        if index is None:
            index = len(unique_rows)
            positions[key] = index
            unique_rows.append(row)
            unique_keys.append(key)
        inverse[position] = index

    if not unique_rows:
        return np.zeros((population, n_samples, n_rules))
    unique_rows = np.asarray(unique_rows)
    columns = [cache.get(key) if cache is not None else None for key in unique_keys]
    missing = [index for index, column in enumerate(columns) if column is None]
    if missing:
        computed = rules._gather_firing_from_arrays(
            unique_rows[missing], None, n_samples, (), packed)
        if computed is None:
            return None
        for slot, index in enumerate(missing):
            column = np.ascontiguousarray(computed[:, slot])
            columns[index] = column
            if cache is not None:
                cache.put(unique_keys[index], column)
    unique_firing = np.column_stack(columns)
    unique_firing = np.column_stack((unique_firing, np.zeros(n_samples)))
    inverse[inverse < 0] = len(columns)
    firing = unique_firing[:, inverse].reshape(
        n_samples, population, n_rules).transpose(1, 0, 2)
    return np.ascontiguousarray(firing)


def _dominance_population(firing: np.ndarray, y: np.ndarray,
                          consequents: np.ndarray, active: np.ndarray,
                          n_classes: int) -> np.ndarray:
    """Exact T1 dominance with candidates and rules batched together."""
    table = np.ascontiguousarray(firing.transpose(0, 2, 1))
    denominator = np.sum(table, axis=2)
    scores = np.zeros(consequents.shape)
    for consequent in range(n_classes):
        selected_rules = active & (consequents == consequent)
        if not np.any(selected_rules):
            continue
        rows = table[selected_rules]
        match = y == consequent
        support = np.mean(rows * match, axis=1)
        numerator = np.sum(np.ascontiguousarray(rows[:, match]), axis=1)
        divisor = denominator[selected_rules]
        confidence = np.divide(numerator, divisor, out=np.zeros(len(rows)),
                               where=divisor != 0)
        scores[selected_rules] = support * confidence
    return scores


def _winner_counts(winners: np.ndarray, selected: np.ndarray,
                   n_rules: int) -> np.ndarray:
    population = len(winners)
    offsets = np.arange(population)[:, None] * n_rules
    encoded = (offsets + winners)[selected]
    return np.bincount(encoded, minlength=population * n_rules).reshape(
        population, n_rules)


def _class_counts_population(prediction: np.ndarray, domain: _LabelDomain) -> tuple:
    """Per-candidate true positives and predictions per class, and the class sizes."""
    population, _ = prediction.shape
    size = domain.size
    shifted = prediction + 1
    offsets = np.arange(population)[:, None] * size
    hits = (offsets + domain.shifted_y[None, :])[shifted == domain.shifted_y[None, :]]
    true_positive = np.bincount(hits, minlength=population * size).reshape(population, size)
    predicted = np.bincount((offsets + shifted).reshape(-1),
                            minlength=population * size).reshape(population, size)
    return true_positive[:, 1:], predicted[:, 1:], domain.class_sizes


def score_population(genes: np.ndarray, packed: tuple, y: np.ndarray,
                     n_rules: int, n_ants: int, n_features: int,
                     n_classes: int, term_counts: np.ndarray,
                     fourth_pointer: int, ds_mode: int, allow_unknown: bool,
                     tolerance: float, alpha: float, beta: float,
                     labels: _LabelDomain,
                     firing_cache: Optional[_FiringCache] = None,
                     gather_budget: int = _GATHER_BUDGET, *,
                     max_conditions: int) -> Optional[np.ndarray]:
    """Return exact built-in scores, or None when this narrow route declines."""
    genes = np.asarray(genes)
    population = len(genes)
    n_samples = len(y)
    if (not supports_shape(population, n_samples, n_rules, n_features,
                           gather_budget)
            or ds_mode not in (0, 1) or labels is None or packed is None):
        return None
    decoded = _decode_population(
        genes, n_rules, n_ants, n_features, n_classes, term_counts,
        fourth_pointer)
    if decoded is None:
        return None
    antecedents, consequents, active = decoded
    firing = _firing_population(
        antecedents, active, packed, n_samples, firing_cache)
    if firing is None:
        return None

    scores = _dominance_population(firing, y, consequents, active, n_classes)
    association = firing if ds_mode == 1 else firing * scores[:, None, :]
    association = np.where(active[:, None, :], association, -np.inf)
    winners = np.argmax(association, axis=2)
    maxima = np.max(association, axis=2)
    has_rules = np.any(active, axis=1)
    eligible = (maxima != 0.0) & has_rules[:, None]
    predicted = np.take_along_axis(consequents, winners, axis=1)
    correct = (predicted == y[None, :]) & eligible
    wins = _winner_counts(winners, eligible, n_rules)
    correct_wins = _winner_counts(winners, correct, n_rules)
    accuracy = np.divide(correct_wins, wins, out=np.zeros_like(scores),
                         where=wins != 0)
    keep = active & ~(scores < tolerance) & (accuracy != 0.0)

    order = np.argsort(~keep, axis=1, kind='stable')
    firing = np.take_along_axis(firing, order[:, None, :], axis=2)
    antecedents = np.take_along_axis(antecedents, order[:, :, None], axis=1)
    consequents = np.take_along_axis(consequents, order, axis=1)
    survivor_count = np.sum(keep, axis=1)
    active = np.arange(n_rules)[None, :] < survivor_count[:, None]

    scores = _dominance_population(firing, y, consequents, active, n_classes)
    association = firing if ds_mode == 1 else firing * scores[:, None, :]
    association = np.where(active[:, None, :], association, -np.inf)
    winners = np.argmax(association, axis=2)
    prediction = np.take_along_axis(consequents, winners, axis=1)
    prediction[np.max(association, axis=2) == 0.0] = -1 if allow_unknown else labels.majority
    primary = _macro_f1(*_class_counts_population(prediction, labels))
    primary[survivor_count == 0] = 0.0
    class_ids = np.arange(n_classes)
    covered = np.count_nonzero(np.any(
        active[:, :, None] & (consequents[:, :, None] == class_ids), axis=1), axis=1)
    conditions = np.sum(np.where(active, np.count_nonzero(antecedents != -1, axis=2), 0), axis=1)
    return _penalized_objective(primary, covered, conditions, n_classes,
                                max_conditions, alpha, beta)


class _RouteProbe:
    """
    Fit-local choice between scalar and batched population evaluation.

    Both routes compute the same objective bit for bit, so which one runs is
    purely a speed question and can be answered from the fit's own candidates.
    Each probing generation runs entirely on one route and records its cost per
    candidate, so probing duplicates no work: the fit pays only the difference
    between the routes on the generations that used the slower one.

    Measuring whole generations matters.  Batching amortizes a fixed per-call
    cost over the population, so timing it on a partial population understates
    it badly -- on a 400-sample fit a half population measured 1.14x where the
    full population reaches 1.40x.

    The first generation is a warm-up and is not recorded.  It is unlike every
    later one: it scores the whole initial population rather than the offspring
    that survive the fitness cache, and it pays the fit-local caches' first
    touch.  Measured on one 2,400-sample fit, the scalar route cost 1,625 us per
    candidate in that generation against 1,208 us in a later one, which is
    enough to misread a route boundary.  The warm-up runs on the scalar route
    because its worst case is a modest loss on small data, where fits are short
    anyway, while the batched route's worst case falls on large data where the
    same ratio costs far more wall clock.

    The remaining order is counterbalanced (scalar, batch, batch, scalar)
    because the firing cache keeps warming up, which would otherwise flatter
    whichever route happens to run later.
    """

    SCALAR = 0
    BATCH = 1

    #: Unrecorded generations run before measuring, to settle cache warm-up.
    WARMUP = (SCALAR,)

    #: Counterbalanced probing order; a symmetric sequence cancels warm-up drift.
    ORDER = (SCALAR, BATCH, BATCH, SCALAR)

    #: Ratio beyond which a matched pair already decides, skipping the rest.
    DECISIVE = 1.25

    def __init__(self, minimum_candidates: int = 4):
        self._minimum_candidates = minimum_candidates
        self._generation = 0
        self._seconds = [0.0, 0.0]
        self._candidates = [0, 0]
        self.decision: Optional[int] = None

    def route(self, population: int) -> Optional[int]:
        """Route to run this generation, or None once probing is over."""
        if (self.decision is not None
                or self._generation >= len(self.WARMUP) + len(self.ORDER)
                or population < self._minimum_candidates):
            return None
        if self._generation < len(self.WARMUP):
            return self.WARMUP[self._generation]
        return self.ORDER[self._generation - len(self.WARMUP)]

    def record(self, route: int, seconds: float, candidates: int) -> None:
        """
        Record one probing generation and settle when the timings decide.

        A lopsided matched pair settles immediately: averaging further pairs
        cannot plausibly reverse it, and every extra probing generation risks
        running the slower route again.  Close results use the whole budget,
        where the additional pair genuinely reduces noise.
        """
        warming = self._generation < len(self.WARMUP)
        self._generation += 1
        if warming or self.decision is not None:
            return
        self._seconds[route] += seconds
        self._candidates[route] += candidates
        measured = self._generation - len(self.WARMUP)
        exhausted = measured >= len(self.ORDER)
        costs = self.costs()
        if costs is None:
            if exhausted:
                self.decision = self.BATCH
            return
        scalar_cost, batch_cost = costs
        # Only settle early on a completed, order-balanced pair.
        decisive = (scalar_cost > batch_cost * self.DECISIVE
                    or batch_cost > scalar_cost * self.DECISIVE)
        if exhausted or (measured % 2 == 0 and decisive):
            self.decision = self.BATCH if batch_cost < scalar_cost else self.SCALAR

    def costs(self):
        """Per-candidate seconds for each route, or None while one is unmeasured."""
        scalar, batch = self._candidates
        if scalar == 0 or batch == 0:
            return None
        return (self._seconds[self.SCALAR] / scalar,
                self._seconds[self.BATCH] / batch)

    def measured(self) -> dict:
        """Per-candidate seconds observed for each route, for diagnostics."""
        costs = self.costs()
        return {
            'scalar_candidates': self._candidates[self.SCALAR],
            'batch_candidates': self._candidates[self.BATCH],
            'scalar_seconds_per_candidate': costs[0] if costs else None,
            'batch_seconds_per_candidate': costs[1] if costs else None,
            'probing_generations': self._generation,
            'decision': self.decision,
        }
