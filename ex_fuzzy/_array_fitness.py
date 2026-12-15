"""
Object-free evaluation of the built-in T1/T2 classification objective.

This is the A04/A08/A09 path: it decodes a chromosome straight into integer
antecedent/consequent/weight arrays and scores it without building any
``RuleSimple``, ``RuleBase`` or ``MasterRuleBase`` object.  Fuzzy variables are
still decoded by ``FitRuleBase._decode_antecedents`` so partition normalization
keeps exactly one implementation.

``FitRuleBase._construct_ruleBase`` plus ``_fitness.score_rulebase`` remains the
oracle *and* the fallback: every function here returns ``None`` (or the caller
refuses the candidate) as soon as an input leaves the narrow supported case, so
custom losses, modifiers, GT2 and custom t-norms keep their
previous behavior.
"""
import numpy as np
from typing import Callable, Optional

from . import rules
from .fuzzy_sets import trapezoidal_membership
from ._fitness import (_ClassMaskCache, _ClassRows, _FiringCache, _LabelDomain, _as_score, _association,
                       _class_counts, _class_counts_encoded, _decoded_conditions, _dominance, _macro_f1,
                       _majority_class, _penalized_objective, remap_terms)

class _DecodedCandidate:
    """
    Effective phenotype of one chromosome, in class-major rule order.

    ``antecedents`` is a dense ``(rules, features)`` matrix of condition codes, or ``rules._ConditionRows`` when
    the rules are decoded sparse.
    """

    __slots__ = ('antecedents', 'consequents', 'weights')

    def __init__(self, antecedents: np.ndarray, consequents: np.ndarray,
                 weights: np.ndarray) -> None:
        self.antecedents = antecedents
        self.consequents = consequents
        self.weights = weights


def decode_rule_arrays(x: np.ndarray, n_rules: int, n_ants: int, n_features: int,
                       n_classes: int, term_counts: np.ndarray, ds_mode: int,
                       fourth_pointer: int, sparse: bool = False) -> Optional[_DecodedCandidate]:
    """
    Decode the rule slices of a chromosome exactly as ``_construct_ruleBase``.

    With ``sparse`` the antecedents are ``rules._ConditionRows``, which hold each rule's conditions only, so no
    array grows with rules x features; the rules, their order and the scores are the same.

    Returns None when a consequent leaves the decoder's valid range, so the
    object decoder runs and raises its own assertion.
    """
    features = x[:n_rules * n_ants].reshape(n_rules, n_ants)
    terms = x[n_rules * n_ants:2 * n_rules * n_ants].reshape(n_rules, n_ants)
    consequents = x[fourth_pointer:fourth_pointer + n_rules]
    if np.any(consequents >= n_classes):
        return None
    if np.any(features < 0) or np.any(features >= n_features):
        return None
    if ds_mode == 2:
        raw_weights = x[fourth_pointer + n_rules:fourth_pointer + 2 * n_rules] / 100
    else:
        raw_weights = None

    clipped = remap_terms(terms, term_counts[features], int(term_counts.max()))
    if sparse:
        return _decode_condition_rows(features, clipped, consequents, raw_weights, n_features, n_classes,
                                      ds_mode)
    effective = np.full((n_rules, n_features), -1, dtype=np.int64)
    # The reference writes slots left to right, so a feature selected twice in
    # one rule keeps its last slot.  Advanced assignment has the same rule.
    rows = np.repeat(np.arange(n_rules), n_ants)
    effective[rows, features.reshape(-1)] = clipped.reshape(-1)
    active = (consequents != -1) & np.any(effective != -1, axis=1)

    order, kept_consequents, kept_weights = [], [], []
    for klass in range(n_classes):
        seen = {}
        for source in np.flatnonzero(active & (consequents == klass)):
            row = effective[source]
            # A rule is identified by its antecedents (the consequent is the
            # class here), as ``RuleSimple`` equality and hashing define it.
            # The first occurrence keeps its weight: raw bytes key the same
            # equivalence classes as the tuple, for less work per rule.
            key = row.tobytes()
            weight = float(raw_weights[source]) if ds_mode == 2 else 1.0
            if seen.setdefault(key, source) != source:
                continue
            order.append(source)
            kept_consequents.append(klass)
            kept_weights.append(weight)
    if not order:
        return _DecodedCandidate(np.empty((0, n_features), dtype=np.int64),
                                 np.empty(0, dtype=int), np.empty(0))
    selected = np.asarray(order)
    return _DecodedCandidate(effective[selected],
                             np.asarray(kept_consequents, dtype=int),
                             np.asarray(kept_weights, dtype=float))


def _decode_condition_rows(features: np.ndarray, codes: np.ndarray, consequents: np.ndarray,
                           raw_weights: Optional[np.ndarray], n_features: int, n_classes: int,
                           ds_mode: int) -> Optional[_DecodedCandidate]:
    """
    The sparse branch of :func:`decode_rule_arrays`: the same rules, as ``rules._ConditionRows``.

    The dense decoder writes the slots of a rule left to right, so a feature chosen twice keeps its last slot,
    and a slot whose term is -1 leaves (or makes) its feature a don't-care. Sorting the slots of each rule by
    feature, stably, and keeping the last slot of every feature reproduces that; the slots with -1 are then
    dropped. Returns None for terms below -1, which only genes outside the bounds give.
    """
    if np.min(codes, initial=0) < -1:
        return None
    n_rules, n_slots = features.shape
    rule = np.arange(n_rules)[:, None]
    order = np.argsort(features, axis=1, kind='stable')
    features = features[rule, order]
    codes = codes[rule, order]
    kept = codes != -1
    kept[:, :-1] &= features[:, :-1] != features[:, 1:]
    # Kept slots first, in feature order; -1 in both arrays after them.
    count = kept.sum(axis=1)
    packing = np.argsort(~kept, axis=1, kind='stable')
    packed = np.arange(n_slots) < count[:, None]
    features = np.where(packed, features[rule, packing], -1).astype(np.int64, copy=False)
    codes = np.where(packed, codes[rule, packing], -1).astype(np.int64, copy=False)
    width = max(int(count.max(initial=0)), 1)
    rows = rules._ConditionRows(np.ascontiguousarray(features[:, :width]),
                                np.ascontiguousarray(codes[:, :width]), n_features)
    # A rule with a consequent of 0..n_classes - 1 and a condition. Grouped by class (the rules of a class in their
    # order, the classes in increasing order: a stable sort of the classes), the first of the rules that have the
    # same conditions is kept: a rule is its conditions, as in the dense rows.
    sources = np.flatnonzero((consequents >= 0) & (consequents < n_classes) & (count > 0))
    sources = sources[np.argsort(consequents[sources], kind='stable')]
    pairs = np.concatenate((rows.features, rows.codes), axis=1)[sources]
    seen, selected = set(), []
    for source, klass, pair in zip(sources.tolist(), consequents[sources].tolist(), pairs):
        mark = (klass, pair.tobytes())
        if mark not in seen:
            seen.add(mark)
            selected.append(source)
    if not selected:
        return _DecodedCandidate(rows[np.empty(0, dtype=np.intp)], np.empty(0, dtype=int), np.empty(0))
    selected = np.asarray(selected)
    weights = np.asarray(raw_weights[selected], dtype=float) if ds_mode == 2 else np.ones(len(selected))
    return _DecodedCandidate(rows[selected], consequents[selected].astype(int), weights)


def firing_strengths(antecedents: np.ndarray, truth, n_samples: int, interval: bool,
                     cache: Optional[_FiringCache] = None,
                     packed: Optional[tuple] = None) -> Optional[np.ndarray]:
    """
    Firing strengths for decoded antecedents, matching the object path.

    T2 reuses the shared gathered kernel.  T1 repeats the reference's per-rule
    ``np.prod`` over the full feature axis, including don't-care ones, so the
    reduction order and rounding are unchanged.

    With a ``cache`` the already known rules are copied instead of recomputed and
    only the remaining ones are gathered.  A rule's column does not depend on
    which other rules share its gather, so cached and freshly computed columns
    are identical values.
    """
    tail = (2,) if interval else ()
    if cache is not None:
        return _cached_firing(antecedents, truth, n_samples, tail, cache, packed)
    if isinstance(antecedents, rules._ConditionRows):
        return rules._gather_firing_from_arrays(antecedents, truth, n_samples, tail, packed)
    n_rules, n_features = antecedents.shape
    gathered = rules._gather_firing_from_arrays(antecedents, truth, n_samples, tail,
                                                packed)
    if gathered is not None or interval or truth is None:
        return gathered
    if not n_features:
        return None
    lengths = np.asarray([len(feature) for feature in truth])
    if len(truth) != n_features or np.any(antecedents >= lengths):
        return None
    result = np.empty((n_samples, n_rules))
    scratch = np.empty((n_samples, n_features))
    for index in range(n_rules):
        row = antecedents[index]
        used = 0
        for feature in range(n_features):
            term = row[feature]
            if term >= 0:
                values = truth[feature]
                if not isinstance(values, (list, tuple, np.ndarray)):
                    return None
                scratch[:, feature] = values[term]
                used += 1
            else:
                scratch[:, feature] = 1.0
        if used == 0:
            scratch[:, n_features - 1] = 0.0
        result[:, index] = np.prod(scratch, axis=1)
    return result


def _cached_firing(antecedents: np.ndarray, truth, n_samples: int, tail: tuple,
                   cache: _FiringCache,
                   packed: Optional[tuple] = None) -> Optional[np.ndarray]:
    """Assemble firing columns, gathering only the rules the cache is missing."""
    if isinstance(antecedents, rules._ConditionRows):
        keys = antecedents.row_keys()
    else:
        keys = [row.tobytes() for row in antecedents]
    columns = [cache.get(key) for key in keys]
    missing = [index for index, column in enumerate(columns) if column is None]
    if missing:
        computed = rules._gather_firing_from_arrays(
            antecedents[missing], truth, n_samples, tail, packed)
        if computed is None:
            return None
        for slot, index in enumerate(missing):
            column = np.ascontiguousarray(computed[:, slot])
            columns[index] = column
            cache.put(keys[index], column)
    result = np.empty((n_samples, len(columns)) + tail)
    for index, column in enumerate(columns):
        result[:, index] = column
    return result


def score_candidate(decoded: _DecodedCandidate, truth, X: np.ndarray, y: np.ndarray,
                    n_classes: int, ds_mode: int, allow_unknown: bool,
                    tolerance: float, alpha: float, beta: float,
                    interval: bool, labels: Optional[_LabelDomain] = None,
                    firing_cache: Optional[_FiringCache] = None,
                    packed: Optional[tuple] = None, *,
                    max_conditions: int, pareto: bool = False):
    """
    Objective value for a decoded candidate, or None if unsupported.

    With ``pareto`` it returns ``(quality, compactness)``, as
    ``_fitness.score_rulebase`` does.

    Mirrors ``_fitness.score_rulebase`` step by step, including pruning on the
    pre-removal winners. For Type-1 the survivors keep the scores and association
    columns of the first pass (every sum of the dominance is per rule, so a second
    pass would repeat them bit for bit) and only the winners among them are
    recomputed, when a rule was pruned; Type-2 runs the second pass, whose pooled
    denominator is laid out per rule.
    """
    n_rules = len(decoded.consequents)
    if n_rules == 0:
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta,
                                              pareto))
    firing = firing_strengths(decoded.antecedents, truth, len(X), interval,
                              firing_cache, packed)
    if firing is None:
        return None
    return score_firing(decoded, firing, y, n_classes, ds_mode, allow_unknown, tolerance, alpha, beta, interval,
                        labels, max_conditions=max_conditions, pareto=pareto)


class _ConditionCounts:
    """
    The conditions of each rule of a candidate whose rules are columns of a pool's firing table: what
    ``_DecodedCandidate.antecedents`` gives the objective when the antecedents themselves are not at hand.
    """

    __slots__ = ('counts',)

    def __init__(self, counts: np.ndarray) -> None:
        self.counts = counts

    def __getitem__(self, keep: np.ndarray) -> '_ConditionCounts':
        return _ConditionCounts(self.counts[keep])

    def n_conditions(self) -> int:
        return int(self.counts.sum())


def score_firing(decoded: _DecodedCandidate, firing: np.ndarray, y: np.ndarray,
                 n_classes: int, ds_mode: int, allow_unknown: bool,
                 tolerance: float, alpha: float, beta: float,
                 interval: bool, labels: Optional[_LabelDomain] = None, *,
                 max_conditions: int, pareto: bool = False,
                 record: Optional[dict] = None):
    """
    The part of :func:`score_candidate` after the firing strengths: ``firing`` is the ``(samples, rules)``
    table (``(samples, rules, 2)`` for ``interval``) of the candidate's rules in class-major order, a contiguous
    array of its own, as ``_fitness.score_rulebase`` reads it. ``decoded.antecedents`` may be
    :class:`_ConditionCounts`.
    ``record``, a dict, receives what the rule base route leaves on the rules it scores: the scores and the
    accuracies of the first pass, the rules kept, and (interval) the scores of the second pass.
    """
    n_rules = len(decoded.consequents)
    # score_rulebase normalizes the labels here: a pandas Series would broadcast
    # against the grouped (rules, samples) reductions instead of masking them.
    y = np.asarray(y)
    consequents = decoded.consequents
    weights = decoded.weights if ds_mode == 2 else np.ones(n_rules)
    mask_cache = _ClassMaskCache(y)
    scores = _dominance(firing, y, consequents, mask_cache)
    association = _association(firing, scores, weights, ds_mode)
    winners = np.argmax(association, axis=1)
    best = np.max(association, axis=1)
    eligible = best != 0.0
    correct = (consequents[winners] == y) & eligible
    correct_wins = np.bincount(winners[correct], minlength=n_rules)
    wins = np.bincount(winners[eligible], minlength=n_rules)
    accuracy = np.divide(correct_wins, wins, out=np.zeros(n_rules),
                         where=wins != 0)
    if record is not None:
        record.update(scores=scores, accuracy=accuracy, wins=wins)
    # prune_bad_rules drops 'score < tolerance or accuracy == 0.0'.  A NaN score
    # is retained because 'NaN < tolerance' is False.
    keep = ~(scores < tolerance) & (accuracy != 0.0)
    if record is not None:
        record['keep'] = keep
    if not keep.any():
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta,
                                              pareto))
    consequents = consequents[keep]
    if interval:
        firing = np.ascontiguousarray(firing[:, keep])
        scores = _dominance(firing, y, consequents, mask_cache)
        if record is not None:
            record['final'] = scores
        association = _association(firing, scores, weights[keep], ds_mode)
        winners = np.argmax(association, axis=1)
        best = np.max(association, axis=1)
    elif not keep.all():
        # Type-1: every sum of the dominance is per rule, so a survivor keeps its score, and its association
        # column is the same product (a column of the first pass); only the winners among the survivors are new.
        association = association[:, keep]
        winners = np.argmax(association, axis=1)
        best = np.max(association, axis=1)
    prediction = consequents[winners]
    prediction[best == 0.0] = _uncovered_class(y, n_classes, labels, allow_unknown)
    return _objective(prediction, consequents, decoded.antecedents[keep], y, n_classes, labels, max_conditions,
                      alpha, beta, pareto)


def _uncovered_class(y: np.ndarray, n_classes: int, labels: Optional[_LabelDomain], allow_unknown: bool) -> int:
    """The class predicted for a sample no rule fires on."""
    if allow_unknown:
        return -1
    return _majority_class(y, n_classes) if labels is None else labels.majority


def _objective(prediction: np.ndarray, consequents: np.ndarray, antecedents, y: np.ndarray, n_classes: int,
               labels: Optional[_LabelDomain], max_conditions: int, alpha: float, beta: float, pareto: bool):
    """The penalised macro F1 of the predictions of the surviving rules."""
    counts = (_class_counts(y, prediction, n_classes) if labels is None
              else _class_counts_encoded(prediction, labels))
    covered = np.count_nonzero(np.bincount(consequents, minlength=n_classes))
    conditions = (antecedents.n_conditions() if isinstance(antecedents, _ConditionCounts)
                  else _decoded_conditions(antecedents))
    return _as_score(_penalized_objective(_macro_f1(*counts), covered, conditions, n_classes,
                                          max_conditions, alpha, beta, pareto))


def rule_row_keys(rows: rules._ConditionRows, partition_key: Callable[[int], bytes]) -> list:
    """
    One hashable key per rule of ``rows`` that determines the rule's firing row, whatever the other rules say.

    The row is the product of the membership rows of the rule's conditions, in the order of ``rows``; a membership
    row is fixed by the feature, the term code and the genes of the feature's partition (the data and the
    normalisation domain belong to the fit). ``partition_key(feature)`` returns those genes as bytes (empty for a
    feature whose partition no gene changes). The key holds the conditions without the padding of ``rows``, so a
    rule has the same key beside any other rules.
    """
    keys, genes = [], {}
    for rule_features, rule_codes in zip(rows.features.tolist(), rows.codes.tolist()):
        key = []
        for feature, code in zip(rule_features, rule_codes):
            if feature < 0:
                break
            part = genes.get(feature)
            if part is None:
                part = genes[feature] = partition_key(feature)
            key += (feature, code, part)
        keys.append(tuple(key))
    return keys


def cached_rule_major_firing(rows: rules._ConditionRows, keys: list, cache: _FiringCache,
                             make_term_row: Callable[[np.ndarray], Callable], n_samples: int) -> np.ndarray:
    """
    :func:`rules._rule_major_firing` taking the rows ``cache`` holds under ``keys`` (see :func:`rule_row_keys`) and
    computing the others.

    ``make_term_row(used)`` returns the ``term_row`` of ``rules._rule_major_firing`` for the features in the boolean
    mask ``used``, those some missing rule reads (it is not called when nothing is missing). A computed row is the
    product ``_rule_major_firing`` forms, in the table itself, and a copy of it goes to the cache, read-only; a
    cached row is copied into the table, so no stored row is ever written to and the table is the one
    ``_rule_major_firing`` returns, bit for bit.
    """
    table = np.empty((len(keys), n_samples))
    missing = []
    for index, key in enumerate(keys):
        row = cache.get(key)
        if row is None:
            missing.append(index)
        else:
            table[index] = row
    if not missing:
        return table
    features, codes = rows.features.tolist(), rows.codes.tolist()
    used = np.zeros(rows.n_features, dtype=bool)
    for index in missing:
        for feature in features[index]:
            if feature < 0:
                break
            used[feature] = True
    term_row = make_term_row(used)
    terms = {}
    for index in missing:
        row = table[index]
        first = True
        for feature, code in zip(features[index], codes[index]):
            if feature < 0:
                break
            values = terms.get((feature, code))
            if values is None:
                values = terms[(feature, code)] = term_row(feature, code)
            if first:
                np.copyto(row, values)
                first = False
            else:
                np.multiply(row, values, out=row)
        if first:
            row[:] = 0.
        stored = row.copy()
        stored.flags.writeable = False
        cache.put(keys[index], stored)
    return table


def score_candidate_rule_major(decoded: _DecodedCandidate, table: Optional[np.ndarray], y: np.ndarray,
                               class_rows: _ClassRows, n_classes: int, ds_mode: int, allow_unknown: bool,
                               tolerance: float, alpha: float, beta: float,
                               labels: Optional[_LabelDomain] = None, *, max_conditions: int,
                               pareto: bool = False,
                               record: Optional[dict] = None):
    """
    :func:`score_candidate` for a Type-1 candidate of condition rows, on a rule-major firing table.

    ``table`` is the candidate's ``(rules, samples)`` firing table, as ``rules._rule_major_firing`` or
    :func:`cached_rule_major_firing` build it (it may be None for a candidate without rules). The firing, the
    dominance, the association and the winners are ``(rules, samples)`` tables and reductions that read each row as
    the sample-major code reads the same values, so every sum, product and maximum is that of
    :func:`score_candidate`, bit for bit; the winner's value is read where it is, instead of in a second maximum.
    """
    n_rules = len(decoded.consequents)
    if n_rules == 0:
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta, pareto))
    y = np.asarray(y)
    n_samples = table.shape[1]
    consequents = decoded.consequents
    weights = decoded.weights if ds_mode == 2 else np.ones(n_rules)
    scores = _dominance(table, y, consequents, rule_major=True, class_rows=class_rows)
    if ds_mode == 1:
        association = table
    else:
        association = table * (scores if ds_mode == 0 else weights)[:, None]
    samples = np.arange(n_samples)
    winners = np.argmax(association, axis=0)
    best = association[winners, samples]
    eligible = best != 0.0
    correct = (consequents[winners] == y) & eligible
    correct_wins = np.bincount(winners[correct], minlength=n_rules)
    wins = np.bincount(winners[eligible], minlength=n_rules)
    accuracy = np.divide(correct_wins, wins, out=np.zeros(n_rules), where=wins != 0)
    if record is not None:
        record.update(scores=scores, accuracy=accuracy, wins=wins)
    # A NaN score is retained because 'NaN < tolerance' is False, as in score_candidate.
    keep = ~(scores < tolerance) & (accuracy != 0.0)
    if record is not None:
        record['keep'] = keep
    if not keep.any():
        return _as_score(_penalized_objective(0.0, 0, 0, n_classes, max_conditions, alpha, beta, pareto))
    consequents = consequents[keep]
    if not keep.all():
        association = association[keep]
        winners = np.argmax(association, axis=0)
        best = association[winners, samples]
    prediction = consequents[winners]
    prediction[best == 0.0] = _uncovered_class(y, n_classes, labels, allow_unknown)
    return _objective(prediction, consequents, decoded.antecedents[keep], y, n_classes, labels, max_conditions,
                      alpha, beta, pareto)


class _FitConstants:
    """
    What the rule-major evaluation of one problem reads that no chromosome changes, kept for the problem's rows:
    the numeric columns clipped to the normalisation domain (the clip :meth:`fuzzyVariable._term_memberships`
    applies to every decoded variable, whose domain is that of the problem), the crisp memberships of the
    categorical variables, and the class masks and indexes of the labels.

    Everything is built the first time a candidate reads it, kept read-only, and held up to ``max_bytes`` (a
    column that does not fit is rebuilt per candidate, to the same values). It belongs to one ``X`` and one ``y``:
    the problem makes a new one whenever it changes its rows.
    """

    __slots__ = ('X', 'y', 'minimum', 'maximum', 'categorical', 'categorical_variables', 'max_bytes', 'bytes',
                 'columns', 'fixed', 'class_rows')

    def __init__(self, X: np.ndarray, y: np.ndarray, minimum: np.ndarray, maximum: np.ndarray,
                 categorical: Optional[np.ndarray], categorical_variables: dict,
                 max_bytes: int = 128 * 2 ** 20) -> None:
        self.X, self.y = X, y
        self.minimum, self.maximum = minimum, maximum
        self.categorical = categorical
        self.categorical_variables = categorical_variables
        self.max_bytes, self.bytes = max_bytes, 0
        self.columns, self.fixed = {}, {}
        self.class_rows = _ClassRows(y)

    def is_categorical(self, feature: int) -> bool:
        return self.categorical is not None and bool(self.categorical[feature])

    def term_row(self, variables: list, feature: int, code: int) -> np.ndarray:
        """The membership row of condition ``code`` of ``feature``, on all the samples, read-only."""
        if self.is_categorical(feature):
            return self.categorical_row(feature, code)
        return variables[feature].linguistic_variables[code].membership(self.column(feature))

    def categorical_row(self, feature: int, code: int) -> np.ndarray:
        """The crisp membership row of category ``code`` of a categorical ``feature``, read-only."""
        rows = self.fixed.get(feature)
        if rows is None:
            rows = self.categorical_variables[feature].compute_memberships(self.X[:, feature])
            rows.flags.writeable = False
            if self.bytes + rows.nbytes <= self.max_bytes:
                self.fixed[feature] = rows
                self.bytes += rows.nbytes
        return rows[code]

    def column(self, feature: int) -> np.ndarray:
        """A numeric column clipped to the normalisation domain, contiguous and read-only."""
        column = self.columns.get(feature)
        if column is None:
            column = np.ascontiguousarray(np.clip(self.X[:, feature], self.minimum[feature], self.maximum[feature]))
            column.flags.writeable = False
            if self.bytes + column.nbytes <= self.max_bytes:
                self.columns[feature] = column
                self.bytes += column.nbytes
        return column

    def parameter_row(self, parameters: list, feature: int, code: int) -> np.ndarray:
        """
        The membership row of term ``code`` of a numeric ``feature`` whose trapezoids are ``parameters`` (the
        ``[a, b, c, d]`` lists of ``FitRuleBase._normalized_t1_parameters``): what ``FS.membership`` of that term
        computes on the clipped column.
        """
        return trapezoidal_membership(self.column(feature), parameters[code])


class GeneKeys:
    """
    The partition genes of a chromosome as bytes, one feature at a time, kept for the candidate:
    ``keys(feature)`` is the bytes of the feature's genes, or ``b''`` for a feature whose partition no gene changes
    (``slices[feature]`` is None, a categorical feature).
    """

    __slots__ = ('x', 'slices', 'keys')

    def __init__(self, x: np.ndarray, slices: list) -> None:
        self.x, self.slices, self.keys = x, slices, {}

    def __call__(self, feature: int) -> bytes:
        key = self.keys.get(feature)
        if key is None:
            window = self.slices[feature]
            key = self.keys[feature] = b'' if window is None else self.x[window[0]:window[1]].tobytes()
        return key
