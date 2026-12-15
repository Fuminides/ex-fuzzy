"""
Private fitness evaluation for decoded T1/T2 classification rule bases.

Decoding remains in FitRuleBase: this module never interprets chromosomes or
caches chromosome-dependent memberships, apart from the one term-gene mapping
every decoder shares (``remap_term``). The full evaluator is the oracle.
"""
import numpy as np
from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterator, Optional

from . import rules, eval_rules

#: Default weight of the compactness penalty: the share of the possible antecedent
#: conditions a rule base uses (``alpha`` of ``reparametrize_loss``).
DEFAULT_COMPACTNESS_WEIGHT = 0.03
#: Default weight of the class-coverage penalty: the share of classes left
#: without rules (``beta`` of ``reparametrize_loss``).
DEFAULT_COVERAGE_WEIGHT = 0.05


def remap_term(gene: int, n_terms: int, max_terms: int) -> int:
    """
    Term index a term gene selects in a variable with ``n_terms`` terms.

    A term gene is bounded by the largest partition (``max_terms``) because it
    does not know which variable its slot will hold. A value ``g`` in
    ``0..max_terms - 1`` selects term ``(g * n_terms) // max_terms``: the map is
    order preserving (neighbouring genes select equal or adjacent terms), reaches
    every term, gives each term ``floor`` or ``ceil`` of ``max_terms / n_terms``
    gene values, and is the identity when ``n_terms == max_terms``. Negative
    genes ("don't care") are returned unchanged. A gene above ``max_terms - 1``
    (never drawn within the bounds) selects the last term.
    """
    if gene < 0:
        return gene
    return min((gene * n_terms) // max_terms, n_terms - 1)


def remap_terms(genes: np.ndarray, n_terms: np.ndarray, max_terms: int) -> np.ndarray:
    """Array form of :func:`remap_term`; ``n_terms`` broadcasts against ``genes``."""
    mapped = np.minimum((genes * n_terms) // max_terms, n_terms - 1)
    return np.where(genes < 0, genes, mapped)


def term_gene(term: int, n_terms: int, max_terms: int) -> int:
    """Smallest gene that :func:`remap_term` decodes to ``term`` (``-1`` stays ``-1``)."""
    if term < 0:
        return term
    return -((-term * max_terms) // n_terms)


class _FitnessCache:
    """Bounded exact-genotype memoization for one immutable fit context."""

    def __init__(self, capacity: int = 256, max_key_bytes: int = 1024 * 1024) -> None:
        self.capacity = capacity
        self.max_key_bytes = max_key_bytes
        self.entries = OrderedDict()
        self.key_bytes = 0

    def key(self, gene: np.ndarray) -> Optional[bytes]:
        values = np.asarray(gene)
        if values.dtype.kind not in 'biuf' or values.ndim != 1:
            return None
        if values.nbytes > self.max_key_bytes:
            return None
        return values.dtype.str.encode() + b':' + values.tobytes()

    def get(self, key: Optional[bytes]) -> Optional[float]:
        if key is None or key not in self.entries:
            return None
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key: Optional[bytes], value: float) -> None:
        if key is None or len(key) > self.max_key_bytes:
            return
        if key in self.entries:
            self.entries.move_to_end(key)
            self.entries[key] = value
            return
        self.entries[key] = value
        self.key_bytes += len(key)
        while len(self.entries) > self.capacity or self.key_bytes > self.max_key_bytes:
            removed, _ = self.entries.popitem(last=False)
            self.key_bytes -= len(removed)

    def clear(self) -> None:
        """Forget every entry, measured on training data that has changed."""
        self.entries.clear()
        self.key_bytes = 0


class _ClassMaskCache:
    """Bounded, evaluation-local cache of consequent-match masks."""

    def __init__(self, y: np.ndarray, max_bytes: int = 1024 * 1024) -> None:
        self.y = y
        self.max_bytes = max_bytes
        self.entries = {}
        self.bytes = 0

    def get(self, consequent) -> np.ndarray:
        mask = self.entries.get(consequent)
        if mask is not None:
            return mask
        mask = self.y == consequent
        if mask.nbytes <= self.max_bytes - self.bytes:
            self.entries[consequent] = mask
            self.bytes += mask.nbytes
        return mask


class _ClassRows:
    """
    Fit-lifetime label constants of one problem: for each class, the mask ``y == k`` over the samples and the
    indexes of its samples. Built lazily and kept read-only; ``y`` must not change while it is in use (a problem
    that changes its rows makes a new one).
    """

    def __init__(self, y: np.ndarray) -> None:
        self.y = np.asarray(y)
        self.masks = {}
        self.indexes = {}

    def mask(self, consequent) -> np.ndarray:
        mask = self.masks.get(consequent)
        if mask is None:
            mask = self.masks[consequent] = self.y == consequent
            mask.flags.writeable = False
        return mask

    def index(self, consequent) -> np.ndarray:
        index = self.indexes.get(consequent)
        if index is None:
            index = self.indexes[consequent] = np.flatnonzero(self.mask(consequent))
            index.flags.writeable = False
        return index


class _FiringCache:
    """
    Bounded fit-local cache of one rule's firing column.

    A rule's firing strengths depend only on its effective antecedents and on
    the antecedent memberships, so the entries stay valid exactly as long as the
    memberships do: fixed partitions only.  With optimized partitions the same
    antecedent indexes denote different fuzzy sets on every candidate, and reuse
    is measurably wrong, so callers must not install this cache there.

    ``max_bytes`` bounds the retained firing columns alone.  It is not a bound
    on process memory, dictionary overhead or the caller's own arrays.
    """

    def __init__(self, max_bytes: int = 8 * 1024 * 1024) -> None:
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, key: bytes) -> Optional[np.ndarray]:
        column = self.entries.get(key)
        if column is not None:
            self.entries.move_to_end(key)
        return column

    def put(self, key: bytes, column: np.ndarray) -> None:
        if column.nbytes > self.max_bytes:
            return
        # Rules of different classes can share antecedents, so the same key can
        # be stored twice within one candidate: drop the old size first.
        replaced = self.entries.pop(key, None)
        if replaced is not None:
            self.bytes -= replaced.nbytes
        self.entries[key] = column
        self.bytes += column.nbytes
        while self.bytes > self.max_bytes:
            _, removed = self.entries.popitem(last=False)
            self.bytes -= removed.nbytes

    def clear(self) -> None:
        """Forget every column, computed on training data that has changed."""
        self.entries.clear()
        self.bytes = 0


class _RuleRowCache(_FiringCache):
    """
    Fit-local cache of the firing rows of the rule-major route under optimised partitions.

    A row is the firing strength of one rule over the samples. It is keyed on the rule's conditions together with
    the partition genes of exactly the features it reads (see ``_array_fitness.rule_row_keys``), which determine
    every factor of its product, so two candidates that share a rule and those partitions share the row. Rows are
    stored read-only and only ever copied out. The budget grows with the number of samples (a row is
    ``8 * n_samples`` bytes) up to ``max_bytes``; the cache belongs to one set of rows, so ``fit_to`` empties it
    when the number of rows changes.
    """

    #: Rows held when the byte limit does not bind, and the limit that bounds them on long data.
    capacity_rows = 1024
    max_bytes_limit = 128 * 2 ** 20

    def __init__(self) -> None:
        super().__init__(0)
        self.n_samples = None
        self.hits = self.lookups = 0

    def fit_to(self, n_samples: int) -> None:
        """Make the cache hold rows of ``n_samples`` samples: a different length empties it and re-sizes it."""
        if n_samples != self.n_samples:
            self.clear()
            self.n_samples = n_samples
            self.max_bytes = min(self.capacity_rows * 8 * n_samples, self.max_bytes_limit)

    def get(self, key) -> Optional[np.ndarray]:
        row = super().get(key)
        self.lookups += 1
        if row is not None:
            self.hits += 1
        return row


#: Populations of genotypes the fitness cache holds when the fit's size is known.
_FITNESS_CACHE_POPULATIONS = 4


def _genotype_cache(problem, population: Optional[int]) -> _FitnessCache:
    """A genotype cache sized for ``population`` candidates (see :func:`_fitness_cache_scope`)."""
    capacity, key_bytes = 256, 1024 * 1024
    if population is not None:
        capacity = max(capacity, _FITNESS_CACHE_POPULATIONS * int(population))
        n_var = getattr(problem, 'n_var', None)
        if n_var:
            key_bytes = max(key_bytes, capacity * (8 * int(n_var) + 8))
    return _FitnessCache(capacity, key_bytes)


@contextmanager
def _runner_cache_scope(problem, enabled: bool, population: Optional[int] = None) -> Iterator[None]:
    """
    A genotype cache for a search whose candidates are scored by an elementwise runner (a thread pool).

    Only ``problem._runner_cache`` is installed, which the problem reads on the main thread to hand the runner the
    genotypes it has not scored; none of the other fit-local caches (``_fitness_cache``, the firing and row
    caches), which the workers would share and mutate. Released on return or exception, like the other scope.
    """
    if not enabled:
        yield
        return
    problem._runner_cache = _genotype_cache(problem, population)
    try:
        yield
    finally:
        del problem._runner_cache


#: Chromosomes the genotype memo of a mixture search remembers, and the bytes its keys may hold.
_MIXTURE_GENOTYPES = 20000
_MIXTURE_GENOTYPE_BYTES = 64 * 1024 * 1024


@contextmanager
def _mixture_genotype_scope(problem, enabled: bool) -> Iterator[None]:
    """
    A fit-local memo from a chromosome's bytes to the memo key of the rule base it decodes to (``mixture_search``).

    ``problem._mixture_genotypes`` is read by the problem on the main thread before it decodes a candidate; it
    holds keys of the rule-level memo of the objective, never scores, so what the search returns is what that memo
    returns. Dropped on return or exception.
    """
    if not enabled:
        yield
        return
    problem._mixture_genotypes = _FitnessCache(_MIXTURE_GENOTYPES, _MIXTURE_GENOTYPE_BYTES)
    try:
        yield
    finally:
        del problem._mixture_genotypes


@contextmanager
def _fitness_cache_scope(problem, enabled: bool,
                         population: Optional[int] = None) -> Iterator[None]:
    """
    Discard all memoized fitness on optimizer return or exception.

    ``population`` sizes the genotype cache to span several generations: the
    default 256 entries hold less than one large EvoX population. The key
    payload limit grows with it, so retained keys stay proportional to the
    chromosomes the optimizer itself keeps.
    """
    if not enabled:
        yield
        return
    problem._fitness_cache = _genotype_cache(problem, population)
    # Firing reuse needs memberships that do not change between candidates.
    fixed_partitions = getattr(problem, 'lvs', None) is not None
    if fixed_partitions:
        problem._firing_cache = _FiringCache()
    else:
        # Optimised partitions: the rows are keyed on the genes of the partitions they read, so they stay valid
        # across candidates. Sized on first use, when the rows are known.
        problem._rule_rows = _RuleRowCache()
    # Populated on first use by the population evaluator, which owns the class.
    # Creating the slot here keeps the route choice fit-local, like the caches.
    problem._route_probe = None
    # Likewise the exact device objective and its verification state, which
    # also releases the device copies of the training data with the fit.
    problem._torch_route = None
    try:
        yield
    finally:
        del problem._fitness_cache
        del problem._route_probe
        del problem._torch_route
        if fixed_partitions:
            del problem._firing_cache
        else:
            del problem._rule_rows


def _dominance_reference(firing: np.ndarray, y: np.ndarray, consequents: np.ndarray,
                        mask_cache: Optional[_ClassMaskCache] = None) -> np.ndarray:
    """
    Match evalRuleBase's support/confidence reductions, including T2 pooling.

    Retained as the parity oracle for the grouped implementation below and as
    the benchmark's ``--legacy-dominance`` path.
    """
    scores = np.empty(len(consequents))
    for index, consequent in enumerate(consequents):
        values = firing[:, index]
        match = mask_cache.get(consequent) if mask_cache is not None else y == consequent
        if firing.ndim == 3:
            support = np.mean([
                np.mean(values[:, 0] * match),
                np.mean(values[:, 1] * match),
            ])
        else:
            support = np.mean(values * match)
        denominator = np.sum(values)
        confidence = np.sum(values[match]) / denominator if denominator != 0 else 0.0
        scores[index] = support * confidence
    return scores


def _dominance(firing: np.ndarray, y: np.ndarray, consequents: np.ndarray,
               mask_cache: Optional[_ClassMaskCache] = None, *, rule_major: bool = False,
               class_rows: Optional[_ClassRows] = None) -> np.ndarray:
    """
    Grouped equivalent of :func:`_dominance_reference`.

    Rules that share a consequent are reduced together, but every reduced axis
    is made contiguous first so NumPy applies the same pairwise summation as
    the per-rule reference.  The T2 denominator is the one reduction whose
    reference operand is a strided ``(samples, 2)`` view; no vectorised form
    of it reproduced that summation order, so it keeps its per-rule call.

    With ``rule_major`` a Type-1 ``firing`` is already the C-contiguous ``(rules, samples)`` table the reductions
    run on, so the transposed copy is skipped. With ``class_rows`` (``y``'s constants, from
    :class:`_ClassRows`) the masks and sample indexes of the classes are not rebuilt, and a class's firing values
    are taken with ``np.take``: the same values, in the same order, in a contiguous array, so every row sums as
    before. The layout is a flag, never inferred, because a square table is ambiguous.
    """
    n_rules = len(consequents)
    scores = np.empty(n_rules)
    if n_rules == 0:
        return scores
    interval = firing.ndim == 3
    if interval:
        lower = np.ascontiguousarray(firing[:, :, 0].T)
        upper = np.ascontiguousarray(firing[:, :, 1].T)
        denominator = np.fromiter(
            (np.sum(firing[:, index]) for index in range(n_rules)),
            dtype=np.float64, count=n_rules)
    else:
        table = firing if rule_major else np.ascontiguousarray(firing.T)
        denominator = np.sum(table, axis=1)
    consequents = np.asarray(consequents)
    # Rules arrive grouped by consequent, so each group is a contiguous run and
    # can be sliced as a view. Runs are handled independently, so a consequent
    # that appears in several runs, or in no particular order, stays correct.
    for start, stop in _consequent_runs(consequents):
        rows = slice(start, stop)
        width = stop - start
        consequent = consequents[start]
        if class_rows is not None:
            match = class_rows.mask(consequent)
        else:
            match = mask_cache.get(consequent) if mask_cache is not None else y == consequent
        if interval:
            support = (np.mean(lower[rows] * match, axis=1)
                       + np.mean(upper[rows] * match, axis=1)) / 2
            # Select samples first: the pooled copy then covers only this
            # class's samples and rules instead of the whole firing array.
            selected = np.ascontiguousarray(
                np.moveaxis(firing[match][:, rows], 1, 0))
            numerator = np.sum(selected.reshape(width, -1), axis=1)
        else:
            support = np.mean(table[rows] * match, axis=1)
            if class_rows is not None:
                numerator = np.sum(np.take(table[rows], class_rows.index(consequent), axis=1), axis=1)
            else:
                numerator = np.sum(np.ascontiguousarray(table[rows][:, match]), axis=1)
        divisor = denominator[rows]
        confidence = np.divide(numerator, divisor, out=np.zeros(width),
                               where=divisor != 0)
        scores[rows] = support * confidence
    return scores


def _consequent_runs(consequents: np.ndarray) -> Iterator[tuple]:
    """Yield the (start, stop) bounds of each maximal equal-consequent run."""
    start = 0
    for index in range(1, len(consequents)):
        if consequents[index] != consequents[index - 1]:
            yield start, index
            start = index
    yield start, len(consequents)


def _association(firing: np.ndarray, scores: np.ndarray,
                 weights: np.ndarray, ds_mode: int) -> np.ndarray:
    if ds_mode == 1:
        result = firing
    else:
        multiplier = scores if ds_mode == 0 else weights
        if firing.ndim == 3:
            multiplier = multiplier[None, :, None]
        result = firing * multiplier
    return np.mean(result, axis=2) if firing.ndim == 3 else result


class _LabelDomain:
    """
    Immutable label layout for one problem's integer training labels.

    Classes are the consequent indexes ``0 .. n_classes - 1``; a candidate can
    also predict the unknown ``-1``.  Shifting every label by one gives each
    class and the unknown a counting slot, the unknown at index 0, so per-class
    counts need no sorting.  Created once per problem; ``y`` must not change
    while it is in use, exactly like the precomputed memberships.
    """

    __slots__ = ('size', 'shifted_y', 'class_sizes', 'majority')

    def __init__(self, y: np.ndarray, n_classes: int) -> None:
        self.size = n_classes + 1  # one slot per class, plus unknown at index 0
        self.shifted_y = np.asarray(y) + 1
        self.class_sizes = np.bincount(self.shifted_y, minlength=self.size)[1:]
        self.majority = int(np.argmax(self.class_sizes))  # what _majority_class returns

    @classmethod
    def build(cls, y: np.ndarray, n_classes: int) -> Optional['_LabelDomain']:
        """Return None for labels the counting layout cannot represent."""
        values = np.asarray(y)
        if values.dtype.kind not in 'biu' or values.size == 0:
            return None
        if values.min() < -1 or values.max() >= n_classes:
            return None
        return cls(values, n_classes)


def _majority_class(y: np.ndarray, n_classes: int) -> int:
    """
    The most frequent class among ``0 .. n_classes - 1``, the first on ties.

    A sample that fires no rule (every association degree is 0) is won by no
    rule; with ``allow_unknown=False`` it is predicted as this class, the
    training base rate's mode, and otherwise as the unknown ``-1``.
    """
    return int(np.argmax([np.count_nonzero(y == k) for k in range(n_classes)]))


def _class_priors(y: np.ndarray, n_classes: int) -> np.ndarray:
    """
    The share of each class ``0 .. n_classes - 1`` in ``y``, uniform if none occurs.

    Stored as ``MasterRuleBase.class_priors``; its argmax is :func:`_majority_class`.
    """
    counts = np.array([np.count_nonzero(y == k) for k in range(n_classes)], dtype=float)
    total = counts.sum()
    return counts / total if total else np.full(n_classes, 1.0 / n_classes)


def _class_counts(y: np.ndarray, prediction: np.ndarray, n_classes: int) -> tuple:
    """
    Per-class true positives, predictions and samples, as exact integers.

    Classes are the consequent indexes ``0 .. n_classes - 1``.  An unknown
    prediction (-1) counts for no class, so it is a miss for its sample's class.
    """
    domain = _LabelDomain.build(y, n_classes)
    if domain is not None:
        return _class_counts_encoded(prediction, domain)
    classes = range(n_classes)
    predicted = np.array([np.count_nonzero(prediction == k) for k in classes])
    actual = np.array([np.count_nonzero(y == k) for k in classes])
    true_positive = np.array([np.count_nonzero((prediction == k) & (y == k)) for k in classes])
    return true_positive, predicted, actual


def _class_counts_encoded(prediction: np.ndarray, domain: _LabelDomain) -> tuple:
    """:func:`_class_counts` for labels with a counting layout."""
    shifted = prediction + 1
    hits = domain.shifted_y[shifted == domain.shifted_y]
    true_positive = np.bincount(hits, minlength=domain.size)[1:]
    predicted = np.bincount(shifted, minlength=domain.size)[1:]
    return true_positive, predicted, domain.class_sizes


def _macro_f1(true_positive, predicted, actual) -> np.ndarray:
    """
    Macro F1 from per-class counts shaped ``(..., classes)``.

    A class's F1 is ``2 TP / (predicted + actual)``, and 0 when the class is
    neither present nor predicted.  The classes are added one at a time, left
    to right, so the result does not depend on the array layout: every
    evaluator, scalar or batched, rounds the same way.
    """
    true_positive = np.asarray(true_positive)
    predicted, actual = np.asarray(predicted), np.asarray(actual)
    n_classes = true_positive.shape[-1]
    total = np.zeros(true_positive.shape[:-1])
    for klass in range(n_classes):
        denominator = predicted[..., klass] + actual[..., klass]
        total = total + np.divide(2 * true_positive[..., klass], denominator,
                                  out=np.zeros(total.shape), where=denominator != 0)
    return total / n_classes


def _penalized_objective(primary, covered, conditions, n_classes: int,
                         max_conditions: int, alpha: float, beta: float,
                         pareto: bool = False):
    """
    Subtract the class-coverage and compactness penalties from ``primary``.

    ``covered`` counts the classes that keep at least one rule and
    ``conditions`` the antecedent conditions of the kept rules; ``beta``
    weighs the share of classes without rules and ``alpha`` the share of
    ``max_conditions`` used.  With ``pareto`` the two parts are returned
    separately, ``(quality, compactness)`` with ``quality`` the primary score
    (macro F1) less the coverage penalty, and ``alpha`` is unused: the Pareto
    search minimizes the share of conditions as its own objective.
    Works on scalars and arrays alike.  Every evaluator finishes here, so all
    of them round the same way.
    """
    quality = primary - beta * ((n_classes - covered) / n_classes)
    compactness = conditions / max_conditions
    if pareto:
        return quality, compactness
    return quality - alpha * compactness


def _decoded_conditions(antecedents) -> int:
    """
    The conditions of decoded rules: the codes other than -1 of a dense antecedent matrix, or the stored
    conditions of ``rules._ConditionRows`` (``rule_format='sparse'``).
    """
    if isinstance(antecedents, rules._ConditionRows):
        return antecedents.n_conditions()
    return np.count_nonzero(antecedents != -1)


def _as_score(value):
    """A scalar objective as a float, or the Pareto pair as two floats."""
    return tuple(float(part) for part in value) if isinstance(value, tuple) else float(value)


def score_rulebase(rulebase, X: np.ndarray, y: np.ndarray, tolerance: float,
                   alpha: float, beta: float, precomputed_truth=None, *,
                   max_conditions: int, pareto: bool = False):
    """
    Compute the standard objective with one firing-strength evaluation.

    The objective is the macro F1 of the pruned rule base on the training data,
    minus the penalties of :func:`_penalized_objective`; ``y`` holds consequent
    indexes.  With ``pareto`` it returns ``(accuracy, compactness)`` instead.
    Pruning uses winners *before* removal. Final predictions select winners
    among surviving rules, preserving class/rule order and first-index ties.
    A sample that fires no rule counts towards no rule's accuracy and is
    predicted as :func:`_majority_class`, or as -1 with ``allow_unknown``.
    """
    n_classes = len(rulebase.get_rulebases())
    all_rules = rulebase.get_rules()
    if not all_rules:
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta,
                                              pareto))
    if precomputed_truth is None:
        precomputed_truth = rules.compute_antecedents_memberships(rulebase.antecedents, X)
    firing = rulebase.compute_firing_strengths(X, precomputed_truth=precomputed_truth)
    y = np.asarray(y)
    consequents = np.asarray(rulebase.get_consequents(), dtype=int)
    weights = rulebase.get_weights() if rulebase.ds_mode == 2 else np.ones(len(all_rules))
    mask_cache = _ClassMaskCache(y)
    scores = _dominance(firing, y, consequents, mask_cache)
    association = _association(firing, scores, weights, rulebase.ds_mode)
    winners = np.argmax(association, axis=1)
    eligible = np.max(association, axis=1) != 0.0
    correct = (consequents[winners] == y) & eligible
    correct_wins = np.bincount(winners[correct], minlength=len(all_rules))
    wins = np.bincount(winners[eligible], minlength=len(all_rules))

    # Keep the reference's strict '< tolerance' and zero-accuracy removal.
    for index, rule in enumerate(all_rules):
        rule.score = scores[index]
        rule.accuracy = correct_wins[index] / wins[index] if wins[index] else 0.0
    rulebase.purge_rules(tolerance)
    survivors = rulebase.get_rules()
    if not survivors:
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta,
                                              pareto))
    retained = {id(rule) for rule in survivors}
    keep = np.asarray([id(rule) in retained for rule in all_rules])
    # Match the contiguous layout of a fresh reference firing calculation.
    firing = np.ascontiguousarray(firing[:, keep])
    consequents = consequents[keep]
    scores = _dominance(firing, y, consequents, mask_cache)
    for rule, score in zip(survivors, scores):
        rule.score = score
    association = _association(firing, scores, weights[keep], rulebase.ds_mode)
    prediction = consequents[np.argmax(association, axis=1)]
    prediction[np.max(association, axis=1) == 0.0] = (-1 if rulebase.allow_unknown
                                                      else _majority_class(y, n_classes))
    primary = _macro_f1(*_class_counts(y, prediction, n_classes))
    covered = np.count_nonzero(np.bincount(consequents, minlength=n_classes))
    conditions = sum(rules.rule_length(rule) for rule in survivors)
    return _as_score(_penalized_objective(primary, covered, conditions, n_classes,
                                          max_conditions, alpha, beta, pareto))


def score_rulebase_objects(rulebase, X: np.ndarray, y: np.ndarray, tolerance: float,
                           alpha: float, beta: float, precomputed_truth=None, *,
                           max_conditions: int, pareto: bool = False):
    """
    The objective of :func:`score_rulebase` through ``evalRuleBase``.

    For rule bases ``score_rulebase`` does not reproduce, such as general
    Type-2 ones, and for labels that are not consequent indexes.
    """
    n_classes = len(rulebase.get_rulebases())
    if not rulebase.get_rules():
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta,
                                              pareto))
    if precomputed_truth is None:
        precomputed_truth = rules.compute_antecedents_memberships(rulebase.antecedents, X)
    evaluator = eval_rules.evalRuleBase(rulebase, X, y, precomputed_truth=precomputed_truth)
    evaluator.add_full_evaluation()
    rulebase.purge_rules(tolerance)
    survivors = rulebase.get_rules()
    if not survivors:
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta,
                                              pareto))
    evaluator.add_rule_weights()
    # The samples no rule fires on fall back to the base rates of y, as in score_rulebase.
    rulebase.class_priors = _class_priors(np.asarray(y), n_classes)
    prediction = np.asarray(rulebase.winning_rule_predict(X, precomputed_truth=precomputed_truth))
    primary = _macro_f1(*_class_counts(np.asarray(y), prediction, n_classes))
    covered = sum(1 for rule_base in rulebase.get_rulebases() if len(rule_base) > 0)
    conditions = sum(rules.rule_length(rule) for rule in survivors)
    return _as_score(_penalized_objective(primary, covered, conditions, n_classes,
                                          max_conditions, alpha, beta, pareto))
