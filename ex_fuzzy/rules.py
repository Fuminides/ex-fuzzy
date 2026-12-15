"""
Fuzzy Rules and Inference Engine for Ex-Fuzzy Library

This module contains the core classes and functions for fuzzy rule definition, management,
and inference. It implements a complete fuzzy inference system supporting Type-1, Type-2,
and General Type-2 fuzzy sets with various t-norm operations and defuzzification methods.

Main Components:
    - Rule classes: RuleSimple for individual rule representation  
    - RuleBase classes: RuleBaseT1, RuleBaseT2, RuleBaseGT2 for rule collections
    - MasterRuleBase: Container for multiple rule bases (multi-class problems)
    - Inference engines: Support for Mamdani and Takagi-Sugeno inference
    - Defuzzification: Centroid, height, and other defuzzification methods
    - T-norm operations: Product, minimum, and other aggregation functions

The module supports complex fuzzy reasoning workflows including rule firing strength
computation, aggregation across multiple rules, and final defuzzification to crisp outputs.
It also includes support for rule modifiers (e.g., "very", "somewhat") and dominance scores
for rule quality assessment.
"""
import abc
import bisect
from collections import namedtuple
from collections.abc import Mapping
import itertools
import numbers
import copy
import warnings
from contextlib import contextmanager
from typing import Callable, Optional

import numpy as np
from . import fuzzy_sets as fs
from . import centroid

modifiers_names = {0.5: 'Somewhat', 1.0: '', 1.3: 'A little', 1.7: 'Slightly', 2.0: 'Very', 3.0: 'Extremely', 4.0: 'Very very'}

#: Names of the inference weighting modes and their integer codes.
DS_MODES = {'dominance': 0, 'unweighted': 1, 'optimized': 2}


def resolve_ds_mode(ds_mode) -> int:
    """
    Returns the integer code of an inference weighting mode given by code or name.

    0 or 'dominance' weights each rule by its dominance score, 1 or 'unweighted' uses the
    firing strengths alone, and 2 or 'optimized' uses the weights found by the genetic search.

    Args:
        ds_mode: 0, 1, 2 or one of 'dominance', 'unweighted', 'optimized'.

    Returns:
        the integer code.

    Raises:
        ValueError: for any other value.
    """
    options = f"{list(DS_MODES)} or 0, 1, 2"
    if isinstance(ds_mode, str):
        try:
            return DS_MODES[ds_mode.lower()]
        except KeyError:
            raise ValueError(f'Unknown ds_mode {ds_mode!r}; use one of {options}.') from None
    if isinstance(ds_mode, (bool, np.bool_)) or ds_mode not in (0, 1, 2):
        raise ValueError(f'Unknown ds_mode {ds_mode!r}; use one of {options}.')
    return int(ds_mode)


#: How a rule stores its antecedents. ``'dense'`` (:class:`RuleSimple`) keeps one code per input feature,
#: -1 for the features the rule does not use; ``'sparse'`` (:class:`SparseRule`) keeps only the
#: ``(feature, code)`` pairs it uses. Both predict the same. ``'auto'`` picks sparse when the dense rules would
#: take more than :data:`DENSE_RULES_MAX_BYTES` (see :func:`resolve_rule_format`).
RULE_FORMATS = ('auto', 'dense', 'sparse')

#: With ``rule_format='auto'``, rules are stored sparse when their dense form would take more than this many
#: bytes (:func:`dense_rules_nbytes`). Read at each call, so assigning ``rules.DENSE_RULES_MAX_BYTES`` changes
#: it. The default, 16 MiB, is about two million rule x feature slots (e.g. 1,000 rules over 2,000 features),
#: the size above which the benchmark harness stopped importing tree models. A genetic rule base (150 rules
#: over 100 features: 0.13 MB) stays far below it, so native models keep the dense form. Above it the dense
#: form costs about twice its slots, since an additive import also keeps the dense identity of every rule
#: (``rule_keys_``): 4,127 rules over 2,000 features retained 131 MB dense and 5 MB sparse.
DENSE_RULES_MAX_BYTES = 16 * 2 ** 20

#: Inference evaluates the memberships and firing strengths of a rule base in blocks of samples whose
#: memberships and firing take about this many bytes (one block when they fit). Every sample is computed
#: alone, so the blocks change memory, not results.
FIRING_BLOCK_BYTES = 64 * 2 ** 20

# Largest gathered-membership scratch of the vectorised sparse firing, per block of samples.
_GATHER_BLOCK_BYTES = 16 * 2 ** 20


def _block_bounds(n_samples: int, rows: int) -> list:
    """``(start, stop)`` of consecutive blocks of about ``rows`` samples. No block holds a single sample unless
    there is only one: general Type-2 memberships of a single sample lose their sample axis."""
    bounds = list(range(0, n_samples, max(int(rows), 2))) + [n_samples]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] == 1:
        del bounds[-2]
    return list(zip(bounds[:-1], bounds[1:]))


def dense_rules_nbytes(n_rules: int, n_features: int) -> int:
    """
    Memory that ``n_rules`` dense rules over ``n_features`` features take for their antecedents: one Python list
    per rule, with an 8-byte slot per feature and a 56-byte header. The codes are small integers that Python
    shares, so they add nothing.
    """
    return int(n_rules) * (56 + 8 * int(n_features))


def resolve_rule_format(rule_format: str, n_rules: int, n_features: int) -> str:
    """
    The rule format to use, ``'dense'`` or ``'sparse'``, for ``n_rules`` rules over ``n_features`` features.

    ``'dense'`` and ``'sparse'`` are returned as they are. ``'auto'`` is ``'sparse'`` when
    :func:`dense_rules_nbytes` exceeds :data:`DENSE_RULES_MAX_BYTES`, and ``'dense'`` otherwise.

    Raises:
        ValueError: for a format not in :data:`RULE_FORMATS`.
    """
    if rule_format not in RULE_FORMATS:
        raise ValueError(f'Unknown rule_format {rule_format!r}; use one of {list(RULE_FORMATS)}.')
    if rule_format != 'auto':
        return rule_format
    return 'sparse' if dense_rules_nbytes(n_rules, n_features) > DENSE_RULES_MAX_BYTES else 'dense'


ExplainedPrediction = namedtuple('ExplainedPrediction',
                                 ['prediction', 'winning_rule', 'association_degree', 'confidence_interval'])
ExplainedPrediction.__doc__ = """The result of explainable_predict, one entry per sample.

prediction is the predicted class (or -1 / 'Unknown'), winning_rule the index of the rule that
decided it (-1 when no rule fired), association_degree its association degree as a column, and
confidence_interval the rule's bootstrap confidence interval scaled by that degree.
"""

def _gather_rule_firing(rule_bases: list, X: np.ndarray, truth) -> Optional[np.ndarray]:
    """
    Fire built-in unmodified T2 antecedents with the product: the entry guards of the former gather over the
    full feature axis, now answered by :func:`_slot_firing` (a don't-care contributed an explicit 1.0, which
    changes no bit of the left-to-right product of the conditions).

    Return None for unsupported cases so their original inference path runs.
    All scratch arrays belong to this call; memberships are read-only.
    """
    if truth is None or not rule_bases or len(X) == 0:
        return None
    base_type = type(rule_bases[0])
    # T1 experiments did not improve fit time consistently.
    if base_type is not RuleBaseT2:
        return None
    if any(type(base) is not base_type or base.tnorm is not np.prod
           or 'compute_rule_antecedent_memberships' in vars(base)
           for base in rule_bases):
        return None
    all_rules = [rule for base in rule_bases for rule in base.rules]
    if not all_rules or any(getattr(rule, 'modifiers', None) is not None for rule in all_rules):
        return None
    if any(isinstance(rule, SparseRule) for rule in all_rules):
        return None  # The gather needs the dense matrix; sparse rules have their own vectorised firing.
    features = len(truth)
    if not features or any(len(rule.antecedents) != features for rule in all_rules):
        return None
    antecedents = np.asarray([rule.antecedents for rule in all_rules])
    if antecedents.dtype.kind not in 'biu' or antecedents.ndim != 2:
        return None  # codes of another kind (floats, strings) go to the rule loop, which raises what it raises
    if antecedents.dtype.kind == 'b':
        antecedents = antecedents.astype(np.intp)
    # The conditions as the integer matrix holds them (a bool or numpy int code is the integer it converts to).
    items = [(np.flatnonzero(row >= 0).tolist(), row[row >= 0].tolist()) for row in antecedents]
    return _slot_firing(rule_bases, truth, len(X), items)


#: Samples per block of :func:`_slot_firing`: the accumulator and the rows it reads stay in cache.
_SLOT_BLOCK = 8192


def _slot_firing(rule_bases: list, truth, n_samples: int, items: Optional[list] = None) -> Optional[np.ndarray]:
    """
    Firing strengths ``(n_samples, n_rules) + tail`` of Type-1 or interval Type-2 rule bases under the product or the
    minimum: one slot-product kernel for every rule format, or None for what it does not cover (the caller then
    runs the per-base firing, which raises what it raises).

    A rule's firing is its first condition's membership row multiplied (``np.multiply``, or ``np.minimum``) by
    the rows of its other conditions, left to right in increasing feature order, in blocks of samples. That is
    the order of ``np.prod`` / ``np.min`` over the conditions of the rule loop, and of ``reduceat`` in the sparse
    firing; a don't-care contributes the identity 1.0 of the product, which changes no bit, and the minimum is
    order-safe. A rule without conditions fires 0. The memberships are read only, and only for the terms some
    rule uses; the result is the C-contiguous array that concatenating the per-base results gives.

    Not covered: rules with modifiers, other t-norms, subclasses of the two rule bases (or a replaced
    ``compute_rule_antecedent_memberships``), general Type-2, no samples, no rules, memberships that are not a
    list, tuple or array of arrays of ``n_samples`` (x tail) numbers per used term, and codes without a term.
    ``items`` gives the ``(features, codes)`` of every rule of every base, in order, when the caller has them (they
    are otherwise those of ``_rule_items``).
    """
    if truth is None or not rule_bases or not n_samples:
        return None
    base_type = type(rule_bases[0])
    if base_type is RuleBaseT1:
        tail = ()
    elif base_type is RuleBaseT2:
        tail = (2,)
    else:
        return None
    n_features = len(truth)
    shape = (n_samples,) + tail
    rows_of_rule, operations, rows = [], [], {}
    for base in rule_bases:
        if (type(base) is not base_type or 'compute_rule_antecedent_memberships' in vars(base)
                or type(base).compute_rule_antecedent_memberships is not RuleBase.compute_rule_antecedent_memberships):
            return None
        if base.tnorm is np.prod:
            operation = np.multiply
        elif base.tnorm is np.min:
            operation = np.minimum
        else:
            return None
        for rule in base.rules:
            if getattr(rule, 'modifiers', None) is not None:
                return None
            features, codes = _rule_items(rule) if items is None else items[len(rows_of_rule)]
            rule_rows = []
            for feature, code in zip(features, codes):
                if type(feature) is not int or type(code) is not int:
                    if (not isinstance(feature, (int, np.integer)) or not isinstance(code, (int, np.integer))
                            or isinstance(feature, bool) or isinstance(code, bool)):
                        return None
                    feature, code = int(feature), int(code)
                key = (feature, code)
                row = rows.get(key)
                if row is None:
                    if not 0 <= feature < n_features:
                        return None
                    terms = truth[feature]
                    if not isinstance(terms, (list, tuple, np.ndarray)) or code >= len(terms):
                        return None
                    row = terms[code]
                    if type(row) is not np.ndarray or row.shape != shape or row.dtype.kind not in 'biuf':
                        return None
                    if row.dtype != np.float64:  # as the scratch of the rule loop held it
                        row = row.astype(np.float64)
                    rows[key] = row
                rule_rows.append(row)
            rows_of_rule.append(rule_rows)
            operations.append(operation)
    if not rows_of_rule:
        return None
    result = np.empty((n_samples, len(rows_of_rule)) + tail)
    block = min(_SLOT_BLOCK, n_samples)
    accumulator = np.empty((block,) + tail) if any(len(rule_rows) > 1 for rule_rows in rows_of_rule) else None
    for start in range(0, n_samples, block):
        stop = min(start + block, n_samples)
        acc = accumulator[:stop - start] if accumulator is not None else None
        for column, (rule_rows, operation) in enumerate(zip(rows_of_rule, operations)):
            if not rule_rows:
                result[start:stop, column] = 0.0
            elif len(rule_rows) == 1:
                result[start:stop, column] = rule_rows[0][start:stop]
            else:
                operation(rule_rows[0][start:stop], rule_rows[1][start:stop], out=acc)
                for row in rule_rows[2:]:
                    operation(acc, row[start:stop], out=acc)
                result[start:stop, column] = acc
    return result


def pack_membership_table(truth, n_samples: int, tail: tuple = (2,),
                          max_bytes: int = 8 * 1024 * 1024) -> Optional[tuple]:
    """
    Pack per-feature memberships into one gather table, or None.

    Returns ``(table, offsets, lengths)`` where ``table`` holds every term of
    every feature followed by a trailing column of ones for don't-cares.  Only
    worth building when the memberships are fixed for the whole fit; ``None`` is
    returned for unsupported containers or when the table exceeds ``max_bytes``.
    """
    terms, offsets = [], []
    for feature in truth:
        if not isinstance(feature, (list, tuple, np.ndarray)):
            return None
        offsets.append(len(terms))
        for values in feature:
            if not isinstance(values, np.ndarray) or values.shape != (n_samples,) + tail:
                return None
            if values.dtype.kind not in 'biuf':
                return None
            terms.append(values)
    if not terms:
        return None
    table = np.empty((n_samples, len(terms) + 1) + tail)
    if table.nbytes > max_bytes:
        return None
    for index, values in enumerate(terms):
        table[:, index] = values
    table[:, -1] = 1.
    table.flags.writeable = False
    lengths = np.asarray([len(feature) for feature in truth])
    return table, np.asarray(offsets), lengths


def pack_membership_table_from_variables(antecedents: list, X: np.ndarray, tail: tuple,
                                         max_bytes: int = 8 * 1024 * 1024) -> Optional[tuple]:
    """
    Evaluate memberships straight into a gather table, or return None.

    Same values as ``compute_antecedents_memberships`` followed by
    ``pack_membership_table``, including the per-variable domain clipping, but
    without the intermediate per-feature arrays and their extra copy.  Any fuzzy
    set works: only the packing changes, not the membership functions.
    """
    sets = [variable.linguistic_variables for variable in antecedents]
    # A variable with ordinal or compound conditions has more columns than terms: the conditions after the terms.
    extended = [fs.has_extra_conditions(variable) for variable in antecedents]
    widths = [fs.condition_count(variable) for variable in antecedents]
    total = sum(widths)
    if not total or len(sets) != X.shape[1]:
        return None
    table = np.empty((X.shape[0], total + 1) + tail)
    if table.nbytes > max_bytes:
        return None
    offsets, index = [], 0
    for feature, group in enumerate(sets):
        offsets.append(index)
        first = index
        column = X[:, feature]
        domain = getattr(group[0], 'domain', None)
        if domain is not None:  # fuzzyVariable.compute_memberships clips the same way
            column = np.clip(column, domain[0], domain[1])
        for fuzzy_set in group:
            values = fuzzy_set.membership(column)
            if not isinstance(values, np.ndarray) or values.shape != (X.shape[0],) + tail:
                return None
            table[:, index] = values
            index += 1
        if extended[feature]:
            terms = np.moveaxis(table[:, first:index], 1, 0)
            table[:, first:first + widths[feature]] = np.moveaxis(antecedents[feature].condition_memberships(terms), 0, 1)
            index = first + widths[feature]
    table[:, -1] = 1.
    table.flags.writeable = False
    return table, np.asarray(offsets), np.asarray(widths)


def _gather_firing_from_arrays(antecedents: np.ndarray, truth, n_samples: int,
                               tail: tuple = (2,),
                               packed: Optional[tuple] = None) -> Optional[np.ndarray]:
    """
    Gathered product firing for an already decoded antecedent matrix.

    ``tail`` is the trailing membership shape: ``(2,)`` for T2 intervals and
    ``()`` for T1.  Shared by :func:`_gather_rule_firing` and the object-free
    evaluation path so both produce identical arrays.  The reduction still runs
    over the full feature axis, so don't-cares contribute an explicit one and
    completely disabled rules stay zero.  Returns None for unsupported inputs.
    """
    if isinstance(antecedents, _ConditionRows):
        return _gather_firing_from_conditions(antecedents, truth, n_samples, tail, packed)
    if antecedents.dtype.kind not in 'biu' or antecedents.ndim != 2:
        return None
    n_rules, features = antecedents.shape
    if not n_rules or not features:
        return None
    if packed is not None:
        return _gather_from_packed(antecedents, packed, n_samples, tail)
    if features != len(truth):
        return None
    terms = []
    offsets = []
    for feature in truth:
        if not isinstance(feature, (list, tuple, np.ndarray)):
            return None
        offsets.append(len(terms))
        for values in feature:
            if not isinstance(values, np.ndarray) or values.shape != (n_samples,) + tail:
                return None
            if values.dtype.kind not in 'biuf':
                return None
            terms.append(values)
    if not terms:
        return None
    lengths = np.asarray([len(feature) for feature in truth])
    if np.any(antecedents >= lengths):
        return None
    indexes = np.where(antecedents >= 0, antecedents + offsets, len(terms))
    disabled = np.all(antecedents < 0, axis=1)
    result = np.empty((n_samples, n_rules) + tail)
    # Bound table + gathered scratch to about 1 MiB (at least one sample).
    rule_chunk = min(n_rules, 16)
    tail_size = int(np.prod(tail, dtype=int))
    bytes_per_sample = 8 * tail_size * (len(terms) + 1 + rule_chunk * features)
    sample_chunk = max(1, min(n_samples, 1024 * 1024 // bytes_per_sample))
    for start in range(0, n_samples, sample_chunk):
        stop = min(start + sample_chunk, n_samples)
        table = np.empty((stop - start, len(terms) + 1) + tail)
        for index, values in enumerate(terms):
            table[:, index] = values[start:stop]
        table[:, -1] = 1.
        for first in range(0, n_rules, rule_chunk):
            last = first + rule_chunk
            gathered = np.take(table, indexes[first:last], axis=1)
            result[start:stop, first:last] = np.prod(gathered, axis=2)
            # axis=2 is the feature axis for both tails, so the reduction and
            # its rounding match the per-rule reference in either case.
            del gathered
        del table
    result[:, disabled] = 0.
    return result


def _gather_from_packed(antecedents: np.ndarray, packed: tuple, n_samples: int,
                        tail: tuple) -> Optional[np.ndarray]:
    """
    Gather from an already packed table; the reduction is unchanged.

    Only the table build is skipped, so each rule's product still runs over the
    full feature axis and does not depend on any chunking.
    """
    table, offsets, lengths = packed
    if antecedents.shape[1] != len(lengths) or np.any(antecedents >= lengths):
        return None
    indexes = np.where(antecedents >= 0, antecedents + offsets, table.shape[1] - 1)
    result = np.empty((n_samples, len(antecedents)) + tail)
    rule_chunk = min(len(antecedents), 16)
    for first in range(0, len(antecedents), rule_chunk):
        last = first + rule_chunk
        gathered = np.take(table, indexes[first:last], axis=1)
        result[:, first:last] = np.prod(gathered, axis=2)
        del gathered
    result[:, np.all(antecedents < 0, axis=1)] = 0.
    return result


class _ConditionRows:
    """
    Decoded rules held as their conditions only: the sparse counterpart of the dense ``(n_rules, n_features)``
    antecedent matrix of the genetic search's array evaluation (``rule_format='sparse'``).

    ``features`` and ``codes`` have shape ``(n_rules, width)``. Each row lists the features of its rule in
    increasing order with their condition codes, followed by -1 in both arrays where the rule has fewer than
    ``width`` conditions, so a rule has exactly one row whatever order its genes came in. Indexing selects rules,
    as it does on the dense matrix.
    """

    __slots__ = ('features', 'codes', 'n_features')

    def __init__(self, features: np.ndarray, codes: np.ndarray, n_features: int) -> None:
        self.features = features
        self.codes = codes
        self.n_features = int(n_features)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index) -> '_ConditionRows':
        return _ConditionRows(self.features[index], self.codes[index], self.n_features)

    def n_conditions(self) -> int:
        """The number of conditions of all the rules."""
        return int(np.count_nonzero(self.features >= 0))

    def row_keys(self) -> list:
        """One bytes key per rule, equal for two rules exactly when they have the same conditions."""
        pairs = np.ascontiguousarray(np.concatenate((self.features, self.codes), axis=1), dtype=np.int64)
        return [b'c' + row.tobytes() for row in pairs]


#: Largest gathered-membership scratch of :func:`_gather_firing_from_conditions` at a time.
_CONDITION_GATHER_BYTES = 4 * 2 ** 20


def _gather_firing_from_conditions(rows: _ConditionRows, truth, n_samples: int, tail: tuple,
                                   packed: Optional[tuple]) -> Optional[np.ndarray]:
    """
    :func:`_gather_firing_from_arrays` for rules given as :class:`_ConditionRows`, with the same values bit for bit.

    Each rule's memberships are gathered for its conditions only, in increasing feature order, with ones for the
    padding at the end of its row, and multiplied left to right: the product the dense gather computes with ones
    for the don't-cares. Time and memory grow with the conditions, not with rules x features. A rule without
    conditions fires 0. Without a packed table the memberships of the used features alone are packed, a block
    of samples at a time. Returns None for unsupported inputs, as the dense gather does.
    """
    features, codes = rows.features, rows.codes
    if features.dtype.kind not in 'biu' or codes.dtype.kind not in 'biu' or features.ndim != 2:
        return None
    n_rules, width = features.shape
    if not n_rules or not width or not rows.n_features:
        return None
    valid = features >= 0
    tail_size = int(np.prod(tail, dtype=int))
    if packed is not None:
        table, offsets, lengths = packed
        if len(lengths) != rows.n_features:
            return None
        safe = np.where(valid, features, 0)
        if np.any(valid & ((codes < 0) | (codes >= lengths[safe]))):
            return None
        indexes = np.where(valid, offsets[safe] + codes, table.shape[1] - 1)
        tables = [(0, n_samples, table)]
    else:
        if truth is None or len(truth) != rows.n_features:
            return None
        used = np.unique(features[valid])
        terms, starts = [], np.zeros(rows.n_features, dtype=np.intp)
        widths = np.zeros(rows.n_features, dtype=np.intp)
        for feature in used.tolist():
            values = truth[feature]
            if not isinstance(values, (list, tuple, np.ndarray)):
                return None
            starts[feature], widths[feature] = len(terms), len(values)
            for term in values:
                if (not isinstance(term, np.ndarray) or term.shape != (n_samples,) + tail
                        or term.dtype.kind not in 'biuf'):
                    return None
                terms.append(term)
        safe = np.where(valid, features, 0)
        if not terms or np.any(valid & ((codes < 0) | (codes >= widths[safe]))):
            return None
        indexes = np.where(valid, starts[safe] + codes, len(terms))
        sample_rows = max(1, min(n_samples, _CONDITION_GATHER_BYTES // (8 * tail_size * (len(terms) + 1))))

        def blocks():
            for start in range(0, n_samples, sample_rows):
                stop = min(start + sample_rows, n_samples)
                block = np.empty((stop - start, len(terms) + 1) + tail)
                for index, values in enumerate(terms):
                    block[:, index] = values[start:stop]
                block[:, -1] = 1.
                yield start, stop, block
        tables = blocks()
    result = np.empty((n_samples, n_rules) + tail)
    for start, stop, block in tables:
        rule_rows = max(1, min(n_rules, _CONDITION_GATHER_BYTES // (8 * tail_size * width * max(stop - start, 1))))
        for first in range(0, n_rules, rule_rows):
            last = min(first + rule_rows, n_rules)
            # axis=2 is the condition axis for both tails: the reduction runs left to right, as over the features.
            result[start:stop, first:last] = np.prod(np.take(block, indexes[first:last], axis=1), axis=2)
    result[:, ~valid.any(axis=1)] = 0.
    return result


def _rule_major_firing(rows: _ConditionRows, term_row: Callable, n_samples: int) -> np.ndarray:
    """
    Type-1 firing strengths of rules given as :class:`_ConditionRows`, as a C-contiguous ``(n_rules, n_samples)``
    table: row ``r`` is rule ``r``'s firing over the samples.

    The values are those of :func:`_gather_firing_from_conditions` (which returns the transpose): a rule's row is
    its first condition's membership row multiplied, left to right in the order of ``rows``, by the rows of its other
    conditions. That is the product the gather computes with ones as padding, and a factor of exactly 1.0 changes no
    bit. A rule without conditions fires 0.

    Args:
        rows: the decoded rules; every condition code must be a valid term of its feature.
        term_row: ``term_row(feature, code)`` returns the ``(n_samples,)`` membership row of that condition. It is
            called once per distinct condition of the call and its result is only read.
        n_samples: the length of every membership row.
    """
    features, codes = rows.features.tolist(), rows.codes.tolist()
    table = np.empty((len(features), n_samples))
    terms = {}
    for index, (rule_features, rule_codes) in enumerate(zip(features, codes)):
        row = table[index]
        first = True
        for feature, code in zip(rule_features, rule_codes):
            if feature < 0:
                break
            key = (feature, code)
            values = terms.get(key)
            if values is None:
                values = terms[key] = term_row(feature, code)
            if first:
                np.copyto(row, values)
                first = False
            else:
                np.multiply(row, values, out=row)
        if first:
            row[:] = 0.
    return table


def rule_length(rule) -> int:
    """
    The number of conditions of ``rule``: its antecedent codes other than -1, in either rule format. A sparse rule
    gives the count of its stored conditions without building the dense antecedents.
    """
    if isinstance(rule, SparseRule):
        return len(rule._sparse.features)
    return int(np.count_nonzero(np.asarray(rule.antecedents) != -1))


def compute_antecedents_memberships(antecedents: list[fs.fuzzyVariable], x: np.array) -> list[dict]:
    """
    Compute membership degrees for input values across all fuzzy variables.
    
    This function calculates the membership degrees of input values for each linguistic
    variable in the antecedents. It returns a structured representation that can be
    used for efficient rule evaluation and inference.
    
    Args:
        antecedents (list[fs.fuzzyVariable]): List of fuzzy variables representing
            the antecedents (input variables) of the fuzzy system
        x (np.array): Input vector with values for each antecedent variable.
            Shape should be (n_samples, n_variables) or (n_variables,) for single sample
            
    Returns:
        list[dict]: List containing membership dictionaries for each antecedent variable.
            Each dictionary maps linguistic term indices to their membership degrees.
            
    Example:
        >>> # For 2 variables with 3 linguistic terms each
        >>> antecedents = [temp_var, pressure_var]  
        >>> x = np.array([25.0, 101.3])  # temperature=25°C, pressure=101.3kPa
        >>> memberships = compute_antecedents_memberships(antecedents, x)
        >>> # memberships[0] contains temperature memberships: {0: 0.2, 1: 0.8, 2: 0.0}
        >>> # memberships[1] contains pressure memberships: {0: 0.0, 1: 0.6, 2: 0.4}
        
    Note:
        This function is typically used internally during rule evaluation but can be
        useful for debugging membership degree calculations or analyzing input fuzzification.
    """
    x = np.array(x)
    cache_antecedent_memberships = []

    for ix, antecedent in enumerate(antecedents):
        cache_antecedent_memberships.append(
            antecedent.compute_memberships(x[:, ix]))

    return cache_antecedent_memberships


def _used_antecedents_memberships(antecedents: list, x, used: np.ndarray) -> list:
    """
    The memberships of :func:`compute_antecedents_memberships` for the features in the boolean mask ``used``,
    and an empty tuple (no terms) for every other feature, which no rule reads.
    """
    if hasattr(x, 'values'):
        x = x.values
    x = np.asarray(x)
    return [antecedent.compute_memberships(x[:, ix]) if used[ix] else ()
            for ix, antecedent in enumerate(antecedents)]


def _rule_items(rule) -> tuple:
    """``(features, codes)`` of the conditions inference evaluates: the antecedents with a code >= 0."""
    if isinstance(rule, SparseRule):
        return rule.used_antecedents()
    antecedents = rule.antecedents
    features = [ix for ix, code in enumerate(antecedents) if code >= 0]
    return features, [antecedents[ix] for ix in features]


def rule_condition_arrays(rules: list) -> tuple:
    """
    The conditions of ``rules`` as compressed sparse rows: ``(indptr, features, codes)``.

    The conditions of rule ``i`` are ``features[indptr[i]:indptr[i + 1]]`` (increasing) with the condition codes
    ``codes[indptr[i]:indptr[i + 1]]``: the codes >= 0, as inference evaluates them (-1, a feature the rule does
    not use, is left out). Sparse rules give their stored conditions, so this costs the number of conditions,
    not rules x features.

    Args:
        rules: the rules, in any format (e.g. ``master_rule_base.get_rules()``).

    Returns:
        three integer arrays.
    """
    lengths = np.zeros(len(rules) + 1, dtype=np.intp)
    features, codes = [], []
    for index, rule in enumerate(rules):
        rule_features, rule_codes = _rule_items(rule)
        lengths[index + 1] = len(rule_features)
        features.append(rule_features)
        codes.append(rule_codes)
    indptr = np.cumsum(lengths)
    total = int(indptr[-1])
    return (indptr, np.fromiter(itertools.chain.from_iterable(features), dtype=np.intp, count=total),
            np.fromiter(itertools.chain.from_iterable(codes), dtype=np.intp, count=total))


def _used_feature_mask(rules: list, n_features: int) -> np.ndarray:
    """Boolean mask of the features that some rule evaluates (a condition code >= 0)."""
    used = np.zeros(n_features, dtype=bool)
    sparse = []
    for rule in rules:
        if isinstance(rule, SparseRule):
            sparse.append(rule.used_antecedents()[0])
            continue
        for ix, code in enumerate(rule.antecedents):
            if code >= 0:
                used[ix] = True
    if sparse:
        used[np.fromiter(itertools.chain.from_iterable(sparse), dtype=np.intp)] = True
    return used


def rule_format_of(rules: list) -> str:
    """``'sparse'`` if every rule is a :class:`SparseRule`, ``'dense'`` if none is (or there are no rules), and
    ``'mixed'`` otherwise."""
    sparse = [isinstance(rule, SparseRule) for rule in rules]
    if sparse and all(sparse):
        return 'sparse'
    return 'mixed' if any(sparse) else 'dense'


def _sparse_rule_plan(rules: list) -> Optional[dict]:
    """
    What the vectorised firing of ``rules`` needs from the rules alone: their conditions as compressed rows
    (:func:`rule_condition_arrays`), the features they use and where each nonempty rule starts. None unless
    every rule is a :class:`SparseRule` without modifiers.
    """
    if not rules or not all(isinstance(rule, SparseRule) and getattr(rule, 'modifiers', None) is None
                            for rule in rules):
        return None
    indptr, features, codes = rule_condition_arrays(rules)
    nonempty = np.diff(indptr) > 0
    return dict(n_rules=len(rules), indptr=indptr, features=features, codes=codes, used=np.unique(features),
                nonempty=nonempty, starts=indptr[:-1][nonempty], every_rule=bool(nonempty.all()))


def _sparse_rule_firing(plan: dict, memberships: list, n_samples: int, tail: tuple,
                        reduction) -> Optional[np.ndarray]:
    """
    Firing strengths ``(n_samples, n_rules) + tail`` of the rules of ``plan`` (:func:`_sparse_rule_plan`) under
    the product or the minimum, from their conditions alone.

    Every condition is gathered from one table of the memberships of the used features, and each rule's
    conditions are reduced with ``reduction.reduceat`` left to right in feature order, which is what ``np.prod``
    / ``np.min`` do over the full feature axis with ones for the don't-cares: the values are the same bit for
    bit. A rule without conditions fires 0. The gathered scratch is bounded by ``_GATHER_BLOCK_BYTES``.
    Returns None when the memberships are not arrays of the expected shape or a code has no membership row,
    so that the per-rule loop runs (and raises what it raises).
    """
    features, codes = plan['features'], plan['codes']
    result = np.zeros((n_samples, plan['n_rules']) + tail)
    total = len(features)
    if total == 0:
        return result
    offsets = np.zeros(len(memberships), dtype=np.intp)
    widths = np.zeros(len(memberships), dtype=np.intp)
    arrays, width = [], 0
    for feature in plan['used'].tolist():
        terms = memberships[feature]
        if not isinstance(terms, (list, tuple, np.ndarray)) or not len(terms):
            return None
        terms = np.asarray(terms)
        if terms.shape[1:] != (n_samples,) + tail or terms.dtype.kind not in 'biuf':
            return None
        offsets[feature], widths[feature] = width, len(terms)
        arrays.append(terms)
        width += len(terms)
    if np.any(codes >= widths[features]):
        return None
    table = np.empty((n_samples, width) + tail)
    position = 0
    for terms in arrays:
        table[:, position:position + len(terms)] = np.moveaxis(terms, 0, 1)
        position += len(terms)
    columns = offsets[features] + codes
    nonempty, starts = plan['nonempty'], plan['starts']
    per_sample = 8 * total * int(np.prod(tail, dtype=int))
    rows = max(1, min(n_samples, _GATHER_BLOCK_BYTES // per_sample))
    for first in range(0, n_samples, rows):
        last = min(first + rows, n_samples)
        reduced = reduction.reduceat(np.take(table[first:last], columns, axis=1), starts, axis=1)
        if plan['every_rule']:
            result[first:last] = reduced
        else:
            result[first:last, nonempty] = reduced
    return result


            
class RuleError(Exception):
    """
    Exception raised when a fuzzy rule is incorrectly defined or invalid.
    
    This exception is used throughout the rules module to indicate various
    rule-related errors such as invalid antecedent specifications, inconsistent
    membership functions, or malformed rule structures.
    
    Attributes:
        message (str): Human-readable description of the error
        
    Example:
        >>> try:
        ...     rule = RuleSimple([-1, -1, -1], 0)  # Invalid: all don't-care antecedents
        ... except RuleError as e:
        ...     print(f"Rule error: {e}")
    """

    def __init__(self, message: str) -> None:
        """
        Initialize the RuleError exception.

        Args:
            message (str): Descriptive error message explaining what went wrong
        """
        super().__init__(message)



def _myprod(x: np.array, y: np.array) -> np.array:
    """
    Proxy function to change the product operation interface
    """
    return x*y


class Rule():
    """
    Class of Rule designed to work with one single rule. It contains the whole inference functionally in itself.
    """

    def __init__(self, antecedents: list[fs.FS], consequent: fs.FS) -> None:
        """
        Creates a rule with the given antecedents and consequent.

        Args:
            antecedents: list of fuzzy sets.
            consequent: fuzzy set.
        """
        self.antecedents = antecedents
        self.consequent = consequent


    def membership(self, x: np.array, tnorm=_myprod) -> np.array:
        """
        Computes the membership of one input to the antecedents of the rule.

        Args:
            x: input to compute the membership.
            tnorm: t-norm to use in the inference process.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        for ix, antecedent in enumerate(self.antecedents):
            if ix == 0:
                res = antecedent.membership(x[:,ix])
            else:
                res = tnorm(res, antecedent.membership(x[:,ix]))

        return res


    def consequent_centroid(self) -> np.array:
        """
        Returns the centroid of the consequent using a Karnik and Mendel algorithm.
        """
        try:
            return self.centroid_consequent
        except AttributeError:
            consequent_domain = self.consequent.domain
            domain_linspace = np.arange(
                consequent_domain[0], consequent_domain[1], 0.05)
            consequent_memberships = self.consequent.membership(
                domain_linspace)

            if consequent_memberships.ndim == 1:
                self.centroid_consequent = centroid.center_of_masses(
                    domain_linspace, consequent_memberships)
            else:
                self.centroid_consequent = centroid.compute_centroid_iv(
                    domain_linspace, consequent_memberships)

            return self.centroid_consequent



#: One condition of a rule, read structurally (no text parsing).
#:
#: ``feature`` is the index of the variable, ``variable`` its name, ``operator`` one of ``'is'``, ``'at_least'``,
#: ``'at_most'`` or ``'any_of'``, ``term`` the name of the term the operator refers to, ``term_index`` its index in
#: the variable, ``terms`` the names of every term the condition covers (low to high), ``code`` the integer
#: stored in ``RuleSimple.antecedents`` and ``name`` the given name of a compound term. For ``'any_of'`` the
#: ``term`` and ``term_index`` are ``None`` (the condition is the named set ``terms``); for the other operators
#: ``name`` is ``None``.
Condition = namedtuple('Condition', ['feature', 'variable', 'operator', 'term', 'term_index', 'terms', 'code', 'name'])


def rule_conditions(rule: 'RuleSimple', antecedents: list) -> list:
    """
    The conditions of a rule as :data:`Condition` tuples, in variable order, without the don't-cares.

    A downstream tool can render ``IF x IS at least Fair`` from ``operator == 'at_least'`` and
    ``term == 'Fair'`` without parsing the printed rule. A rule over variables without ordinal conditions
    only has ``'is'`` conditions.

    Args:
        rule: the rule.
        antecedents: the fuzzy variables of its rule base (``rule_base.antecedents``).
    """
    out = []
    for feature, variable, code in _printed_conditions(rule, antecedents):
        code = int(code)
        operator, term_index = variable.condition(code)
        names = variable.linguistic_variable_names()
        covered = [names[ix] for ix in variable.condition_terms(code)]
        if operator == 'any_of':
            out.append(Condition(feature, variable.name, operator, None, None, covered, code,
                                 variable.compound[term_index][0]))
        else:
            out.append(Condition(feature, variable.name, operator, names[term_index], term_index, covered, code, None))
    return out


def _printed_conditions(rule, antecedents: list):
    """``(feature, variable, code)`` of every condition of ``rule`` (code != -1), in feature order. A sparse
    rule yields its stored conditions; a dense one is scanned over ``antecedents``, as the printing always did."""
    if isinstance(rule, SparseRule):
        for feature, code in zip(*rule.used_antecedents()):
            yield feature, antecedents[feature], code
        return
    for feature, variable in enumerate(antecedents):
        code = rule[feature]
        if code != -1:
            yield feature, variable, code


def antecedent_text(rule: 'RuleSimple', antecedents: list) -> str:
    """
    ``IF <variable> IS <term> [(MOD <hedge>)] AND ...``, or ``IF (always)`` for a rule without antecedents.

    It visits only the rule's conditions, so it costs the same for a sparse rule over thousands of features as
    for a short dense one. :func:`ex_fuzzy.rule_mixture.antecedent_text` is the same function.
    """
    parts = []
    modifiers = getattr(rule, 'modifiers', None)
    for feature, variable, code in _printed_conditions(rule, antecedents):
        part = f'{variable.name} IS {fs.condition_label(variable, code)}'
        if modifiers is not None and modifiers[feature] != 1:
            part += f' (MOD {modifiers_names.get(modifiers[feature], modifiers[feature])})'
        parts.append(part)
    return 'IF ' + (' AND '.join(parts) if parts else '(always)')


class RuleSimple():
    """
    Simplified Rule Representation for Optimized Computation.
    
    This class represents fuzzy rules in a simplified format optimized for
    computational efficiency in rule base operations. It uses integer encoding
    for antecedents and consequents to minimize memory usage and speed up
    rule evaluation processes.
    
    Attributes:
        antecedents (list[int]): Integer-encoded antecedents where:
            - -1: Variable not used in the rule
            - 0-N: Index of the linguistic variable used for the ith input
        consequent (int): Integer index of the consequent linguistic variable
        modifiers (np.array): Optional modifiers for rule adaptation
        
    Example:
        >>> # Rule: IF x1 is Low AND x2 is High THEN y is Medium
        >>> # Assuming Low=0, High=1, Medium=1
        >>> rule = RuleSimple([0, 1], consequent=1)
        >>> print(rule.antecedents)  # [0, 1]
        >>> print(rule.consequent)  # 1
        
    Note:
        This simplified representation is designed for high-performance
        rule evaluation in large rule bases where memory and speed are critical.
        It keeps one code per input feature (the ``'dense'`` rule format); a rule base
        with many rules over many features is better stored as :class:`SparseRule`
        objects (see :data:`RULE_FORMATS`).
    """

    #: How the rule stores its antecedents (see :data:`RULE_FORMATS`).
    rule_format = 'dense'

    def __init__(self, antecedents: list[int], consequent: int = 0, modifiers: np.array = None) -> None:
        """
        Creates a rule with the given antecedents and consequent.
        
        Args:
            antecedents (list[int]): List of integers indicating the linguistic 
                variable used for each input (-1 for unused variables)
            consequent (int, optional): Integer indicating the linguistic variable 
                used for the consequent. Defaults to 0.
            modifiers (np.array, optional): Array of modifier values for rule adaptation.
                Defaults to None.
                
        Example:
            >>> # Create a rule with two antecedents and one consequent
            >>> rule = RuleSimple([0, 2, -1], consequent=1)  # x1=0, x2=2, x3=unused, y=1
        """
        self.antecedents = list(map(int, antecedents))
        self.consequent = int(consequent)
        self.modifiers = modifiers

    def __getitem__(self, ix):
        """
        Returns the antecedent value for the given index.
        
        Args:
            ix (int): Index of the antecedent to return
            
        Returns:
            int: The antecedent value at the specified index
            
        Example:
            >>> rule = RuleSimple([0, 1, 2])
            >>> print(rule[1])  # 1
        """
        return self.antecedents[ix]

    def __setitem__(self, ix, value):
        """
        Sets the antecedent value for the given index.
        
        Args:
            ix (int): Index of the antecedent to set
            value (int): Value to set at the specified index
            
        Example:
            >>> rule = RuleSimple([0, 1, 2])
            >>> rule[1] = 3  # Change second antecedent to 3
        """
        self.antecedents[ix] = value

    def __str__(self):
        """
        Returns a string representation of the rule.
        
        Returns:
            str: Human-readable string representation of the rule
            
        Example:
            >>> rule = RuleSimple([0, 1], consequent=2)
            >>> print(rule)  # Rule: antecedents: [0, 1] consequent: 2
        """
        aux = 'Rule: antecedents: ' + self._antecedents_str() + ' consequent: ' + str(self.consequent)

        try:
            if self.modifiers is not None:
                aux += ' modifiers: ' + str(self.modifiers)
        except AttributeError:
            pass
        
        try:
            aux += ' score: ' + str(self.score)
        except AttributeError:
            pass

        try:
            aux += ' weight: ' + str(self.weight)
        except AttributeError:
            pass
    
        try:
            aux += ' accuracy: ' + str(self.accuracy)
        except AttributeError:
            pass

        try:
            aux += ' p-value class structure: ' + str(self.p_value_class_structure)
        except AttributeError:
            pass

        try:
            aux += ' p-value feature coalitions: ' + str(self.p_value_feature_coalitions)
        except AttributeError:
            pass

        try:
            aux += ' p-value bootstrapping membership validation: ' + str(self.boot_p_value)
        except AttributeError:
            pass

        try:
            aux += ' bootstrapping confidence conf. interval: ' + str(self.boot_confidence_interval)
        except AttributeError:
            pass

        try:
            aux += ' bootstrapping support conf. interval: ' + str(self.boot_support_interval)
        except AttributeError:
            pass
            

        return aux

    def _antecedents_str(self) -> str:
        return str(self.antecedents)

    def conditions(self, antecedents: list) -> list:
        """The rule's conditions as :data:`Condition` tuples (see :func:`rule_conditions`)."""
        return rule_conditions(self, antecedents)

    def used_antecedents(self) -> tuple:
        """
        ``(features, codes)``: the features the rule evaluates, in increasing order, and their condition codes
        (the antecedents with a code >= 0), as two sequences of ints.
        """
        return _rule_items(self)

    def as_sparse(self) -> 'SparseRule':
        """This rule as a :class:`SparseRule` with the same antecedents, consequent, modifiers and other
        attributes (scores, weights, ...)."""
        rule = SparseRule.__new__(SparseRule)
        rule.__dict__.update({name: value for name, value in self.__dict__.items() if name != 'antecedents'})
        rule.antecedents = self.antecedents
        return rule

    def as_dense(self) -> 'RuleSimple':
        """This rule in the dense format: itself."""
        return self

    def __len__(self):
        """
        Returns the number of antecedents in the rule.
        
        Returns:
            int: Number of antecedents in the rule
            
        Example:
            >>> rule = RuleSimple([0, 1, 2])
            >>> print(len(rule))  # 3
        """
        return len(self.antecedents)

    def _identity(self) -> tuple:
        """
        Returns what makes two rules equal: antecedents, consequent and modifiers.

        Scores, weights and accuracies are evaluation results, not part of the rule.
        """
        modifiers = getattr(self, 'modifiers', None)
        if modifiers is not None:
            modifiers = tuple(np.asarray(modifiers).tolist())
        return tuple(self.antecedents), self.consequent, modifiers

    def __eq__(self, other):
        """
        Returns True if the two rules are equal.

        Args:
            other (RuleSimple): Another rule to compare with

        Returns:
            bool: True if rules have identical antecedents, consequent and modifiers

        Example:
            >>> rule1 = RuleSimple([0, 1], consequent=2)
            >>> rule2 = RuleSimple([0, 1], consequent=2)
            >>> print(rule1 == rule2)  # True
        """
        if not isinstance(other, RuleSimple):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self):
        """
        Returns the hash of the rule, consistent with its equality.
        """
        return hash(self._identity())


class _SparseAntecedents:
    """
    The antecedents of a :class:`SparseRule`: ``n_features`` and the sorted ``features`` with their ``codes``.

    Immutable; a rule replaces it when it changes. As part of a rule's identity it equals the tuple of the dense
    antecedents and has the same hash, so a sparse rule and a dense one with the same conditions are equal
    (in sets, dictionaries and ``mixture.rule_keys_``). The hash builds the dense tuple once and is cached.
    """

    __slots__ = ('n_features', 'features', 'codes', '_hash')

    def __init__(self, n_features: int, features: tuple, codes: tuple) -> None:
        self.n_features = n_features
        self.features = features
        self.codes = codes
        self._hash = None

    def dense(self) -> list:
        """The dense antecedents: a code per feature, -1 where the rule has no condition."""
        out = [-1] * self.n_features
        for feature, code in zip(self.features, self.codes):
            out[feature] = code
        return out

    def __eq__(self, other):
        if isinstance(other, _SparseAntecedents):
            return (self.n_features == other.n_features and self.features == other.features
                    and self.codes == other.codes)
        if isinstance(other, tuple):
            return len(other) == self.n_features and other == tuple(self.dense())
        return NotImplemented

    def __hash__(self):
        if self._hash is None:
            self._hash = hash(tuple(self.dense()))
        return self._hash

    def __reduce__(self):
        return _SparseAntecedents, (self.n_features, self.features, self.codes)

    def __repr__(self) -> str:
        return f'_SparseAntecedents({self.n_features}, {self.features}, {self.codes})'


def _sparse_antecedents(antecedents, n_features: Optional[int]) -> _SparseAntecedents:
    """Validated sparse antecedents from a dense sequence of codes or a ``{feature: code}`` mapping."""
    if isinstance(antecedents, _SparseAntecedents):
        if n_features is not None and int(n_features) != antecedents.n_features:
            raise ValueError(f'Antecedents over {antecedents.n_features} features, not {n_features}.')
        return antecedents
    if isinstance(antecedents, Mapping):
        if n_features is None:
            raise ValueError('A rule given as {feature: code} needs n_features.')
        n_features = int(n_features)
        items = sorted((int(feature), int(code)) for feature, code in antecedents.items())
        for feature, _ in items:
            if not 0 <= feature < n_features:
                raise ValueError(f'Feature {feature} is outside 0..{n_features - 1}.')
    else:
        codes = list(map(int, antecedents))
        if n_features is not None and int(n_features) != len(codes):
            raise ValueError(f'{len(codes)} antecedents for {n_features} features.')
        n_features = len(codes)
        items = [(feature, code) for feature, code in enumerate(codes) if code != -1]
    items = [(feature, code) for feature, code in items if code != -1]
    if any(code < 0 for _, code in items):
        raise ValueError('A condition code is >= 0, or -1 for a feature the rule does not use.')
    return _SparseAntecedents(n_features, tuple(feature for feature, _ in items),
                              tuple(code for _, code in items))


class SparseRule(RuleSimple):
    """
    A rule that stores only the conditions it uses: the ``(feature, code)`` pairs, by feature (the
    ``'sparse'`` rule format of :data:`RULE_FORMATS`).

    It behaves as the :class:`RuleSimple` over ``n_features`` features with the same conditions:
    ``rule[i]`` is -1 for a feature it does not use, ``len(rule)`` is ``n_features``, and it equals (and
    hashes as) that dense rule. Inference, size counts, printing and saving read
    :meth:`used_antecedents`, so a rule costs its few conditions however many features there are.

    ``antecedents`` is the dense list, built on every access for code that reads it. Changing that list
    does not change the rule: assign ``rule[i] = code`` or ``rule.antecedents = codes`` instead.

    Example:
        >>> rule = SparseRule({2: 1, 7: 0}, consequent=1, n_features=10)
        >>> rule[2], rule[3], len(rule)
        (1, -1, 10)
        >>> rule == RuleSimple([-1, -1, 1, -1, -1, -1, -1, 0, -1, -1], consequent=1)
        True
    """

    rule_format = 'sparse'

    def __init__(self, antecedents, consequent: int = 0, modifiers: np.array = None, n_features: int = None) -> None:
        """
        Args:
            antecedents: a ``{feature: code}`` mapping (``n_features`` is then required), or a dense sequence
                with a code per feature (-1 for a feature the rule does not use).
            consequent: index of the consequent.
            modifiers: optional dense array of a modifier per feature, as in :class:`RuleSimple`.
            n_features: number of input features.

        Raises:
            ValueError: for a feature outside ``0..n_features - 1`` or a code below -1.
        """
        self._sparse = _sparse_antecedents(antecedents, n_features)
        self.consequent = int(consequent)
        self.modifiers = modifiers

    @property
    def antecedents(self) -> list:
        """The dense antecedents, computed on access (see the class description)."""
        return self._sparse.dense()

    @antecedents.setter
    def antecedents(self, value) -> None:
        self._sparse = _sparse_antecedents(value, None)

    @property
    def n_features(self) -> int:
        """Number of input features of the rule."""
        return self._sparse.n_features

    def used_antecedents(self) -> tuple:
        """``(features, codes)``: the stored conditions, as two tuples of ints in feature order."""
        return self._sparse.features, self._sparse.codes

    def __getitem__(self, ix):
        if isinstance(ix, slice):
            return self.antecedents[ix]
        ix = int(ix)
        size = self._sparse.n_features
        if ix < 0:
            ix += size
        if not 0 <= ix < size:
            raise IndexError('rule antecedent index out of range')
        features = self._sparse.features
        position = bisect.bisect_left(features, ix)
        if position < len(features) and features[position] == ix:
            return self._sparse.codes[position]
        return -1

    def __setitem__(self, ix, value) -> None:
        if isinstance(ix, slice):
            antecedents = self.antecedents
            antecedents[ix] = value
            self.antecedents = antecedents
            return
        ix = int(ix)
        size = self._sparse.n_features
        if ix < 0:
            ix += size
        if not 0 <= ix < size:
            raise IndexError('rule antecedent assignment index out of range')
        conditions = dict(zip(self._sparse.features, self._sparse.codes))
        conditions[ix] = int(value)
        self._sparse = _sparse_antecedents(conditions, size)

    def __iter__(self):
        return iter(self.antecedents)

    def __len__(self) -> int:
        return self._sparse.n_features

    def _antecedents_str(self) -> str:
        conditions = ', '.join(f'{feature}: {code}' for feature, code in zip(*self.used_antecedents()))
        return f'{{{conditions}}} of {self._sparse.n_features} features'

    def _identity(self) -> tuple:
        modifiers = getattr(self, 'modifiers', None)
        if modifiers is not None:
            modifiers = tuple(np.asarray(modifiers).tolist())
        return self._sparse, self.consequent, modifiers

    def as_sparse(self) -> 'SparseRule':
        """This rule in the sparse format: itself."""
        return self

    def as_dense(self) -> RuleSimple:
        """This rule as a :class:`RuleSimple` with the same antecedents, consequent, modifiers and other
        attributes."""
        rule = RuleSimple.__new__(RuleSimple)
        rule.__dict__.update({name: value for name, value in self.__dict__.items() if name != '_sparse'})
        rule.antecedents = self.antecedents
        return rule



class RuleBase():
    """
    Class optimized to work with multiple rules at the same time. Right now supports only one consequent. (Solution: use one rulebase per consequent to study)
    """

    def __init__(self, antecedents: list[fs.fuzzyVariable], rules: list[RuleSimple], consequent: fs.fuzzyVariable=None, tnorm=np.prod) -> None:
        """
        Creates a rulebase with the given antecedents, rules and consequent.

        Args:
            antecedents: list of fuzzy sets.
            rules: list of rules.
            consequent: fuzzy set.
            tnorm: t-norm to use in the inference process.

        Note:
            fuzzy modifiers (linguistic hedges) are given per rule in RuleSimple.modifiers. Only exponentiation is supported (x**a, being a the modifier).
        """
        rules = self.delete_rule_duplicates(rules)
        self.rules = rules
        self.antecedents = antecedents
        self.consequent = consequent
        self.tnorm = tnorm



    def get_rules(self) -> list[RuleSimple]:
        """
        Returns the list of rules in the rulebase.
        """
        return self.rules


    def add_rule(self, new_rule: RuleSimple):
        """
        Adds a new rule to the rulebase.

        Args:
            new_rule: rule to add.
        """
        self.rules.append(new_rule)


    def add_rules(self, new_rules: list[RuleSimple]):
        """
        Adds a list of new rules to the rulebase.

        Args:
            new_rules: list of rules to add.
        """
        self.rules += new_rules


    def remove_rule(self, ix: int) -> None:
        """
        Removes the rule in the given index.

        Args:
            ix: index of the rule to remove.
        """
        del self.rules[ix]


    def remove_rules(self, delete_list: list[int]) -> None:
        """
        Removes the rules in the given list of indexes.

        Args:
            delete_list: list of indexes of the rules to remove.
        """
        self.rules = [rule for ix, rule in enumerate(
            self.rules) if ix not in delete_list]


    def get_rulebase_matrix(self):
        """
        Returns a matrix with the antecedents values for each rule.
        """
        res = np.zeros((len(self.rules), len(self.antecedents)))

        for ix, rule in enumerate(self.rules):
            res[ix] = rule

        return res


    def get_scores(self):
        """
        Returns an array with the dominance score for each rule.
        (Must been already computed by an evalRule object)
        """
        res = np.zeros((len(self.rules, )))
        for ix, rule in enumerate(self.rules):
            res[ix] = rule.score

        return res
    

    def get_weights(self):
        """
        Returns an array with the weights for each rule.
        (Different from dominance scores: must been already computed by an optimization algorithm)
        """
        res = np.zeros((len(self.rules, )))
        for ix, rule in enumerate(self.rules):
            res[ix] = rule.weight

        return res


    def delete_rule_duplicates(self, list_rules:list[RuleSimple]):
        # Delete the rules that are duplicated in the rule list
        unique = {}
        for ix, rule in enumerate(list_rules):
            # Preserve the existing dict key/hash/equality semantics and first
            # occurrence ordering, while avoiding a second hash on new keys.
            unique.setdefault(rule, ix)

        new_list = [list_rules[x] for x in unique.values()]
        
        return new_list
        

    def compute_antecedents_memberships(self, x: np.array) -> list[dict]:
        """
        Returns a list of of dictionaries that contains the memberships for each x value to the ith antecedents, nth linguistic variable.
        x must be a vector (only one sample)

        Args:
            x: vector with the values of the inputs.

        Returns:
            a list with the antecedent truth values for each one. Each list is comprised of a list with n elements, where n is the number of linguistic variables in each variable.
        """
        if len(self.rules) > 0:
            cache_antecedent_memberships = []

            for ix, antecedent in enumerate(self.antecedents):
                # Check if x is pandas 
                if hasattr(x, 'values'):
                    x = x.values

                cache_antecedent_memberships.append(
                    antecedent.compute_memberships(x[:, ix]))

            return cache_antecedent_memberships

        else:
            if self.fuzzy_type() == fs.FUZZY_SETS.t1:
                return [np.zeros((x.shape[0], 1))]
            elif self.fuzzy_type() == fs.FUZZY_SETS.t2:
                return [np.zeros((x.shape[0], 1, 2))]
            elif self.fuzzy_type() == fs.FUZZY_SETS.gt2:  # pragma: no branch - fuzzy types are exhaustive
                return [np.zeros((x.shape[0], len(self.alpha_cuts), 2))]


    def _own_antecedents_memberships(self, x) -> list:
        """
        Memberships for this rule base's own firing computation: only of the features its rules use (an
        empty tuple for the others). A subclass or instance that overrides ``compute_antecedents_memberships``
        keeps its own.
        """
        if (not self.rules or 'compute_antecedents_memberships' in vars(self)
                or type(self).compute_antecedents_memberships is not RuleBase.compute_antecedents_memberships):
            return self.compute_antecedents_memberships(x)
        return _used_antecedents_memberships(self.antecedents, x,
                                             _used_feature_mask(self.rules, len(self.antecedents)))


    def _sparse_rule_plan(self) -> Optional[dict]:
        """``_sparse_rule_plan`` of the rules, computed once while ``MasterRuleBase`` fires blocks of samples."""
        scope = self.__dict__.get('_sparse_plan_scope')
        if scope:
            return scope[0]
        plan = _sparse_rule_plan(self.rules)
        if scope is not None:
            scope.append(plan)
        return plan


    def _loop_rule_firing(self, res: np.ndarray, antecedents_memberships: list) -> None:
        """Fills ``res`` (samples x rules x tail) rule by rule, visiting each rule's conditions only."""
        n_samples, tail = res.shape[0], res.shape[2:]
        items = [_rule_items(rule) for rule in self.rules]
        # Reuse one evaluation-local buffer only for known reductions. Custom
        # t-norms may retain their input, so preserve fresh arrays for them.
        reuse_buffer = (self.fuzzy_type() in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2)
                        and (self.tnorm is np.prod or self.tnorm is np.min))
        scratch = None
        if reuse_buffer and items:
            scratch = np.empty((n_samples, max(len(features) for features, _ in items)) + tail)
        for jx, (rule, (features, codes)) in enumerate(zip(self.rules, items)):
            if not len(features):
                continue  # A rule without conditions fires nowhere (res is 0).
            fuzzy_modifier = getattr(rule, 'modifiers', None)
            if reuse_buffer:
                membership = scratch[:, :len(features)]
            else:
                membership = np.zeros((n_samples, len(features)) + tail)

            for position, (ix, vl) in enumerate(zip(features, codes)):
                terms = antecedents_memberships[ix]
                membership_antecedent = (terms[vl] if isinstance(terms, (list, tuple, np.ndarray))
                                         else list(terms)[vl])
                if fuzzy_modifier is not None and fuzzy_modifier[ix] != -1:
                    membership[:, position] = membership_antecedent**fuzzy_modifier[ix]
                else:
                    membership[:, position] = membership_antecedent

            res[:, jx] = self.tnorm(membership, axis=1)


    def compute_rule_antecedent_memberships(self, x: np.array, scaled=False, antecedents_memberships:list[np.array]=None) -> np.array:
        """
        Computes the antecedent truth value of an input array.

        Return an array in shape samples x rules (x 2) (last is iv dimension)

        Args:
            x: array with the values of the inputs.
            scaled: if True, the memberships are scaled according to their sums for each sample.

        Returns:
            array with the memberships of the antecedents for each rule.

        Note:
            Only the features a rule uses are evaluated and reduced. A don't-care would contribute the
            identity 1 of the t-norm, so leaving it out gives the same firing strength; for the product
            and the minimum the same bits, since NumPy multiplies the feature axis left to right. A rule
            without conditions fires 0. Without ``antecedents_memberships``, only the features that some
            rule uses are fuzzified. Rule bases of :class:`SparseRule` objects under the product or the
            minimum, without modifiers, reduce all their rules at once (``_sparse_rule_firing``).
        """
        fuzzy_type = self.fuzzy_type()
        if fuzzy_type == fs.FUZZY_SETS.t2:
            tail = (2,)
        elif fuzzy_type == fs.FUZZY_SETS.t1:
            tail = ()
        elif fuzzy_type == fs.FUZZY_SETS.gt2:  # pragma: no branch - fuzzy types are exhaustive
            tail = (len(self.alpha_cuts), 2)
        n_samples = x.shape[0]
        res = np.zeros((n_samples, len(self.rules)) + tail)

        if antecedents_memberships is None:
            antecedents_memberships = self._own_antecedents_memberships(x)

        fired = None
        if self.rules and (self.tnorm is np.prod or self.tnorm is np.min):
            plan = self._sparse_rule_plan()
            if plan is not None:
                fired = _sparse_rule_firing(plan, antecedents_memberships, n_samples, tail,
                                            np.multiply if self.tnorm is np.prod else np.minimum)
        if fired is not None:
            res = fired
        else:
            self._loop_rule_firing(res, antecedents_memberships)

        if scaled:
            if self.fuzzy_type() == fs.FUZZY_SETS.t1:
                non_zero_rows = np.sum(res, axis=1) > 0
                res[non_zero_rows] = res[non_zero_rows] / \
                    np.sum(res[non_zero_rows], axis=1, keepdims=True)

            elif self.fuzzy_type() == fs.FUZZY_SETS.t2:
                non_zero_rows = np.sum(res[:, :, 0], axis=1) > 0
                res[non_zero_rows, :, 0] = res[non_zero_rows, :, 0] / \
                    np.sum(res[non_zero_rows, :, 0], axis=1, keepdims=True)
                non_zero_rows = np.sum(res[:, :, 1], axis=1) > 0
                res[non_zero_rows, :, 1] = res[non_zero_rows, :, 1] / \
                    np.sum(res[non_zero_rows, :, 1], axis=1, keepdims=True)
            
            elif self.fuzzy_type() == fs.FUZZY_SETS.gt2:  # pragma: no branch - fuzzy types are exhaustive

                for ix, alpha in enumerate(self.alpha_cuts):
                    relevant_res = res[:, :, ix, :]

                    non_zero_rows = np.sum(relevant_res[:, :, 0], axis=1) > 0
                    relevant_res[non_zero_rows, :, 0] = relevant_res[non_zero_rows, :, 0] / \
                        np.sum(relevant_res[non_zero_rows, :, 0], axis=1, keepdims=True)
                    non_zero_rows = np.sum(relevant_res[:, :, 1], axis=1) > 0
                    relevant_res[non_zero_rows, :, 1] = relevant_res[non_zero_rows, :, 1] / \
                        np.sum(relevant_res[non_zero_rows, :, 1], axis=1, keepdims=True)

                    res[:, :, ix, :] = relevant_res
                    
        return res


    def print_rules(self, return_rules:bool=False, bootstrap_results:bool=True) -> None:
        """
        Print the rules from the rule base.

        Args:
            return_rules: if True, the rules are returned as a string.
        """
        all_rules = ''
        for ix, rule in enumerate(self.rules):
            str_rule = generate_rule_string(rule, self.antecedents, bootstrap_results)
            
            all_rules += str_rule + '\n'

        if not return_rules:
            print(all_rules)
        else:
            return all_rules

    


    @abc.abstractmethod
    def inference(self, x: np.array) -> np.array:
        """
        Computes the fuzzy output of the fl inference system.

        Return an array in shape samples x 2 (last is iv dimension)

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the memberships of the consequents for each rule.
        """
        raise NotImplementedError


    @abc.abstractmethod
    def forward(self, x: np.array) -> np.array:
        """
        Computes the deffuzified output of the fl inference system.

        Return a vector of size (samples, )

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the deffuzified output.
        """
        raise NotImplementedError


    @abc.abstractmethod
    def fuzzy_type(self) -> fs.FUZZY_SETS:
        """
        Returns the corresponding type of the RuleBase using the enum type in the fuzzy_sets module.

        Returns:
            the type of fuzzy set used in the RuleBase.
        """
        raise NotImplementedError


    def __len__(self):
        """
        Returns the number of rules in the rule base.
        """
        return len(self.rules)


    def prune_bad_rules(self, tolerance=0.01) -> None:
        """
        Delete the rules from the rule base that do not have a dominance score superior to the threshold or have 0 accuracy in the training set.

        Args:
            tolerance: threshold for the dominance score.
        """
        delete_list = []
        try:
            for ix, rule in enumerate(self.rules):
                score = rule.score
                if (self.fuzzy_type() == fs.FUZZY_SETS.t2) or (self.fuzzy_type() == fs.FUZZY_SETS.gt2):
                    score = np.mean(score)

                if score < tolerance or getattr(rule, 'accuracy', None) == 0.0:
                    delete_list.append(ix)
                        
        except AttributeError:
            raise ValueError('Dominance scores not computed for this rulebase') from None

        self.remove_rules(delete_list)


    def scores(self) -> np.array:
        """
        Returns the dominance score for each rule.

        Returns:
            array with the dominance score for each rule.
        """
        scores = []
        for rule in self.rules:
            scores.append(rule.score)

        return np.array(scores)


    def __getitem__(self, item: int) -> RuleSimple:
        """
        Returns the corresponding rulebase.

        Args:
            item: index of the rule.

        Returns:
            the corresponding rule.
        """
        return self.rules[item]


    def __setitem__(self, key: int, value: RuleSimple) -> None:
        """
        Set the corresponding rule.

        Args:
            key: index of the rule.
            value: new rule.
        """
        self.rules[key] = value
    

    def __iter__(self):
        """
        Returns an iterator for the rule base.
        """
        return iter(self.rules)


    def __str__(self):
        """
        Returns a string with the rules in the rule base.
        """
        str_res = ''
        for rule in self.rules:
            str_res += str(rule) + '\n'
        return str_res
    

    def __eq__(self, other):
        """
        Returns True if the two rule bases are equal.
        """
        return self.rules == other.rules
    

    def __hash__(self):
        """
        Returns the hash of the rule base.
        """
        return hash(str(self))
    

    def __add__(self, other):
        """
        Adds two rule bases.
        """
        return type(self)(self.antecedents, self.rules + other.rules, self.consequent, self.tnorm)
    

    def n_linguistic_variables(self) -> int:
        """
        Returns the number of linguistic variables in the rule base.
        """
        return [len(amt) for amt in self.antecedents]


    def print_rule_bootstrap_results(self) -> None:
        """
        Prints the bootstrap results for each rule.
        """
        for ix, rule in enumerate(self.rules):
            print('Rule ' + str(ix) + ': ' + str(rule) + ' - Confidence: ' + str(rule.boot_confidence_interval) + ' - Support: ' + str(rule.boot_support_interval))


    def copy(self):
        """
        Creates a deep copy of the RuleBase.

        Returns:
            a copy of the RuleBase.
        """
        return self._copy_with_antecedents(copy.deepcopy(self.antecedents))


    def _copy_with_antecedents(self, copied_antecedents):
        """A copy of the rule base whose rules and consequent are deep copies and whose antecedents are the given
        list (``MasterRuleBase.copy`` hands one copy to every rule base that shared the original list)."""
        copied_rules = copy.deepcopy(self.rules)
        copied_consequent = copy.deepcopy(self.consequent) if self.consequent is not None else None
        
        # Create new instance based on the type
        if isinstance(self, RuleBaseT1):
            return RuleBaseT1(copied_antecedents, copied_rules, copied_consequent, self.tnorm)
        elif isinstance(self, RuleBaseT2):
            return RuleBaseT2(copied_antecedents, copied_rules, copied_consequent, self.tnorm)
        elif isinstance(self, RuleBaseGT2):
            return RuleBaseGT2(copied_antecedents, copied_rules, copied_consequent, self.tnorm)
        else:
            # Base RuleBase class
            new_rb = RuleBase.__new__(RuleBase)
            new_rb.rules = copied_rules
            new_rb.antecedents = copied_antecedents
            new_rb.consequent = copied_consequent
            new_rb.tnorm = self.tnorm
            return new_rb
   

class RuleBaseT2(RuleBase):
    """
    Class optimized to work with multiple rules at the same time. Supports only one consequent. 
    (Use one rulebase per consequent to study classification problems. Check MasterRuleBase class for more documentation)

    This class supports iv approximation for t2 fs.
    """

    def __init__(self, antecedents: list[fs.fuzzyVariable], rules: list[RuleSimple], consequent: fs.fuzzyVariable = None, tnorm=np.prod) -> None:
        """
        Constructor of the RuleBaseT2 class.

        Args:
            antecedents: list of fuzzy variables that are the antecedents of the rules.
            rules: list of rules.
            consequent: fuzzy variable that is the consequent of the rules.
            tnorm: t-norm used to compute the fuzzy output.
        """
        rules = self.delete_rule_duplicates(rules)
        self.rules = rules
        self.antecedents = antecedents
        self.consequent = consequent
        self.tnorm = tnorm

        if consequent is not None:
            self.consequent_centroids = np.zeros(
                (len(consequent.linguistic_variable_names()), 2))

            for ix, vl_consequent in enumerate(consequent.linguistic_variables):
                consequent_domain = vl_consequent.domain
                domain_linspace = np.arange(
                    consequent_domain[0], consequent_domain[1], 0.05)
                consequent_memberships = vl_consequent.membership(
                    domain_linspace)

                self.consequent_centroids[ix, :] = centroid.compute_centroid_iv(
                    domain_linspace, consequent_memberships)

            self.consequent_centroids_rules = np.zeros((len(self.rules), 2))
            # If 0, we are classifying and we do not need the consequent centroids.
            if len(self.consequent_centroids) > 0:  # pragma: no branch - fuzzy variables are non-empty
                for ix, rule in enumerate(self.rules):
                    consequent_ix = rule.consequent
                    self.consequent_centroids_rules[ix] = self.consequent_centroids[consequent_ix]


    def inference(self, x: np.array) -> np.array:
        """
        Computes the iv output of the t2 inference system.

        Return an array in shape samples x 2 (last is iv dimension)

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the memberships of the consequents for each sample.
        """
        res = np.zeros((x.shape[0], 2))

        antecedent_memberships = self.compute_rule_antecedent_memberships(x)
        for sample in range(antecedent_memberships.shape[0]):
            res[sample, :] = centroid.consequent_centroid(
                antecedent_memberships[sample], self.consequent_centroids_rules)

        return res


    def forward(self, x: np.array) -> np.array:
        """
        Computes the deffuzified output of the t2 inference system.

        Return a vector of size (samples, )

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the deffuzified output for each sample.
        """
        return np.mean(self.inference(x), axis=1)


    def fuzzy_type(self) -> fs.FUZZY_SETS:
        """
        Returns the correspoing type of the RuleBase using the enum type in the fuzzy_sets module.

        Returns:
            the corresponding fuzzy set type of the RuleBase.
        """
        return fs.FUZZY_SETS.t2


class RuleBaseGT2(RuleBase):
    """
    Class optimized to work with multiple rules at the same time. Supports only one consequent. 
    (Use one rulebase per consequent to study classification problems. Check MasterRuleBase class for more documentation)

    This class supports gt2 fs. (ONLY FOR CLASSIFICATION PROBLEMS)
    """

    def __init__(self, antecedents: list[fs.fuzzyVariable], rules: list[RuleSimple], consequent: fs.fuzzyVariable = None, tnorm=np.prod) -> None:
        """
        Constructor of the RuleBaseGT2 class.

        Args:
            antecedents: list of fuzzy variables that are the antecedents of the rules.
            rules: list of rules.
            consequent: fuzzy variable that is the consequent of the rules.
            tnorm: t-norm used to compute the fuzzy output.
        """
        rules = self.delete_rule_duplicates(rules)
        self.rules = rules
        self.antecedents = antecedents
        self.consequent = consequent
        self.tnorm = tnorm
        self.alpha_cuts = antecedents[0][0].alpha_cuts


    def inference(self, x: np.array) -> np.array:
        """
        General type 2 rule bases only support classification, so they have no fuzzy output.

        Args:
            x: array with the values of the inputs.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError('General type 2 rule bases only support classification.')


    def _alpha_reduction(self, x) -> np.array:
        """
        Computes the type reduction to reduce the alpha cuts to one value.

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the memberships of the consequents for each sample.
        """
        formtatted = np.expand_dims(np.expand_dims(np.expand_dims(
            np.array(self.alpha_cuts), axis=1), axis=0), axis=0)
        return np.sum(formtatted * x, axis=2) / np.sum(self.alpha_cuts)


    def forward(self, x: np.array) -> np.array:
        """
        General type 2 rule bases only support classification, so they have no deffuzified output.

        Args:
            x: array with the values of the inputs.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError('General type 2 rule bases only support classification.')


    def fuzzy_type(self) -> fs.FUZZY_SETS:
        """
        Returns the correspoing type of the RuleBase using the enum type in the fuzzy_sets module.

        Returns:
            the corresponding fuzzy set type of the RuleBase.
        """
        return fs.FUZZY_SETS.gt2


    def compute_rule_antecedent_memberships(self, x: np.array, scaled=True, antecedents_memberships=None) -> np.array:
        """
        Computes the membership for the antecedents performing the alpha_cut reduction.

        Args:
            x: array with the values of the inputs.
            scaled: if True, the memberships are scaled to sum 1 in each sample.
            antecedents_memberships: precomputed antecedent memberships. Not supported for GT2.

        Returns:
            array with the memberships of the antecedents for each sample.
        """
        
        rules_truth_values = super().compute_rule_antecedent_memberships(x, scaled, antecedents_memberships=antecedents_memberships)
            
        return self._alpha_reduction(rules_truth_values)


    def alpha_compute_rule_antecedent_memberships(self, x: np.array, scaled=True, antecedents_memberships=None) -> np.array:
        """
        Computes the membership for the antecedents for all the alpha cuts.

        Args:
            x: array with the values of the inputs.
            scaled: if True, the memberships are scaled to sum 1 in each sample.
            antecedents_memberships: precomputed antecedent memberships. Not supported for GT2.

        Returns:
            array with the memberships of the antecedents for each sample.
        """
        return super().compute_rule_antecedent_memberships(x, scaled)



class RuleBaseT1(RuleBase):
    """
    Class optimized to work with multiple rules at the same time. Supports only one consequent.
    (Use one rulebase per consequent to study classification problems. Check MasterRuleBase class for more documentation)

    This class supports t1 fs.
    """

    def __init__(self, antecedents: list[fs.fuzzyVariable], rules: list[RuleSimple], consequent: fs.fuzzyVariable = None, tnorm=np.prod) -> None:
        """
        Constructor of the RuleBaseT1 class.

        Args:
            antecedents: list of fuzzy variables that are the antecedents of the rules.
            rules: list of rules.
            consequent: fuzzy variable that is the consequent of the rules. ONLY on regression problems.
            tnorm: t-norm used to compute the fuzzy output.
        """
        rules = self.delete_rule_duplicates(rules)
        self.rules = rules
        self.antecedents = antecedents
        self.consequent = consequent
        self.tnorm = tnorm

        if consequent is not None:
            self.consequent_centroids = np.zeros(
                (len(consequent.linguistic_variable_names()), ))

            for ix, vl_consequent in enumerate(consequent.linguistic_variables):
                consequent_domain = vl_consequent.domain
                domain_linspace = np.arange(
                    consequent_domain[0], consequent_domain[1], 0.05)
                consequent_memberships = vl_consequent.membership(
                    domain_linspace)

                self.consequent_centroids[ix] = centroid.center_of_masses(
                    domain_linspace, consequent_memberships)

            self.consequent_centroids_rules = np.zeros((len(self.rules), ))
            for ix, rule in enumerate(self.rules):
                consequent_ix = rule.consequent
                self.consequent_centroids_rules[ix] = self.consequent_centroids[consequent_ix]


    def inference(self, x: np.array) -> np.array:
        """
        Computes the output of the t1 inference system.

        Return an array in shape samples.

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the output of the inference system for each sample.
        """
        antecedent_memberships = self.compute_rule_antecedent_memberships(x)

        # One matrix-vector product for every sample. It equals the per-sample
        # centroid up to floating-point rounding (about 1e-12 relative).
        return (antecedent_memberships @ self.consequent_centroids_rules
                / np.sum(antecedent_memberships, axis=1))

    def forward(self, x: np.array) -> np.array:
        """
        Same as inference() in the t1 case.

        Return a vector of size (samples, )

        Args:
            x: array with the values of the inputs.

        Returns:
            array with the deffuzified output for each sample.
        """
        return self.inference(x)


    def fuzzy_type(self) -> fs.FUZZY_SETS:
        """
        Returns the correspoing type of the RuleBase using the enum type in the fuzzy_sets module.

        Returns:
            the corresponding fuzzy set type of the RuleBase.
        """
        return fs.FUZZY_SETS.t1



class MasterRuleBase():
    """
    This Class encompasses a list of rule bases where each one corresponds to a different class.

    Attributes:
        pruning_tolerance: the dominance-score threshold of the last purge_rules call, which is the one that
            produced the rules kept by a fitted model. None if the rule base was never purged (or was pickled
            before the attribute existed).
        class_priors: the share of each consequent in the training data, which a sample that fires no rule falls
            back to: with allow_unknown=False it is predicted as the most frequent class (the first on ties).
            The genetic classifier sets it; None (a rule base built by hand, or pickled before the attribute
            existed) counts every class as equally frequent, so such samples get consequent 0.
        proba_weights: ``(share_weight, strength_weight)``, which turn the class beliefs of the rules into
            probabilities, ``softmax(share_weight * share + strength_weight * beliefs)`` (see
            ``ex_fuzzy._proba``). The genetic classifier fits them after the search; None (a rule base built
            by hand, or fitted before the attribute existed) divides the beliefs by their sum instead.
    """

    pruning_tolerance = None
    class_priors = None
    proba_weights = None

    def __init__(self, rule_base: list[RuleBase], consequent_names: list[str]=None, ds_mode: int = 0, allow_unknown:bool=False) -> None:
        """
        Constructor of the MasterRuleBase class.

        Args:
            rule_base: list of rule bases.
            consequent_names: names of the consequents, one per rule base. Defaults to their indexes.
            ds_mode: inference weighting mode (see resolve_ds_mode).
            allow_unknown: what a sample that fires no rule is predicted as. If True, -1 ('Unknown'); if False
                (default), the most frequent training class (see class_priors). Either way its winning rule
                is -1 and its association degree 0.
        """
        if len(rule_base) == 0:
            raise RuleError('No rule bases given!')
        
        self.rule_bases = rule_base
        self.antecedents = rule_base[0].antecedents

        if consequent_names is None:
            self.consequent_names = [ix for ix in range(len(self.rule_bases))]
        else:
            self.consequent_names = consequent_names
        self.ds_mode = resolve_ds_mode(ds_mode)
        self.allow_unknown = allow_unknown


    def rename_cons(self, consequent_names: list[str]) -> None:
        """
        Renames the consequents of the rule base.
        """
        self.consequent_names = consequent_names


    def add_rule(self, rule: RuleSimple, consequent: int) -> None:
        """
        Adds a rule to the rule base of the given consequent.

        Args:
            rule: rule to add.
            consequent: index of the rule base to add the rule.
        """
        self.rule_bases[consequent].add_rule(rule)

    
    def remove_rule(self, consequent: int, ix: int) -> None:
        """
        Remove a rule from the rule base of the given consequent.

        Args:
            consequent: index of the rule base to remove the rule from.
            ix: index of the rule to remove.
        """
        self.rule_bases[consequent].remove_rule(ix)
    

    def get_consequents(self) -> list[int]:
        """
        Returns a list with the consequents of each rule base.

        Returns:
            list with the consequents of each rule base.
        """
        return sum([[ix]*len(x) for ix, x in enumerate(self.rule_bases)], [])


    def get_consequents_names(self) -> list[str]:
        """
        Returns a list with the names of the consequents.

        Returns:
            list with the names of the consequents.
        """
        return self.consequent_names
    

    def get_rulebase_matrix(self) -> list[np.array]:
        """
        Returns a list with the rulebases for each antecedent in matrix format.

        Returns:
            list with the rulebases for each antecedent in matrix format.
        """
        return [x.get_rulebase_matrix() for x in self.rule_bases]


    def get_scores(self) -> np.array:
        """
        Returns the dominance score for each rule in all the rulebases.

        Returns:
            array with the dominance score for each rule in all the rulebases.
        """
        res = []
        for rb in self.rule_bases:
            res.append(rb.scores())

        res = [x for x in res if len(x) > 0]

        if len(res) == 0:
            return np.array([])
        return np.concatenate(res, axis=0)


    def get_weights(self) -> np.array:
        """
        Returns the weights for each rule in all the rulebases.

        Returns:
            array with the weights for each rule in all the rulebases.
        """
        res = []
        for rb in self.rule_bases:
            res.append(rb.get_weights())

        res = [x for x in res if len(x) > 0]
        
        try:
            return np.concatenate(res, axis=0)
        except ValueError:
            return np.array([])


    @contextmanager
    def _firing_cache_scope(self):
        """
        Reuse firing strengths while an internal evaluation is immutable.

        Final model evaluation asks for the same firing matrix repeatedly while
        computing support, confidence, rule accuracy, and global metrics.  Keep
        only the most recent matrix; pruning changes the ordered rule identities
        and therefore invalidates it.  The scope is private because callers may
        otherwise mutate data or rule antecedents between inference calls.

        Entering the scope again while it is active shares the outer cache, so
        an evaluation composed of scoped steps still computes the firing once.
        """
        if hasattr(self, '_scoped_firing_cache'):
            yield
            return
        self._scoped_firing_cache = None
        try:
            yield
        finally:
            del self._scoped_firing_cache


    def _shared_antecedent_memberships(self, X) -> Optional[list]:
        """
        Antecedent memberships of ``X`` computed once for every rule base.

        Returns None when a rule base has its own antecedents or membership
        computation, so that such rule bases keep evaluating them themselves.
        The values are exactly those each rule base would compute on its own.
        Only the features some rule uses are evaluated; the others get an empty
        tuple, which no rule reads.
        """
        used = self._shared_used_features()
        if used is None:
            return None
        return _used_antecedents_memberships(self.antecedents, X, used)


    def _shared_used_features(self) -> Optional[np.ndarray]:
        """Mask of the features some rule uses, or None when the memberships cannot be shared (see
        ``_shared_antecedent_memberships``)."""
        if not any(base.rules for base in self.rule_bases):
            return None
        for base in self.rule_bases:
            if base.antecedents is not self.antecedents:
                return None
            if (type(base).compute_antecedents_memberships
                    is not RuleBase.compute_antecedents_memberships):
                return None
        return _used_feature_mask(self.get_rules(), len(self.antecedents))


    def _block_rows(self, used: np.ndarray) -> int:
        """Samples per block whose memberships and firing take about ``FIRING_BLOCK_BYTES``."""
        fuzzy_type = self.fuzzy_type()
        if fuzzy_type == fs.FUZZY_SETS.t1:
            tail = 1
        elif fuzzy_type == fs.FUZZY_SETS.t2:
            tail = 2
        else:
            tail = 2 * len(self.rule_bases[0].alpha_cuts)
        terms = sum(fs.condition_count(self.antecedents[ix]) for ix in np.flatnonzero(used))
        all_rules = self.get_rules()
        if rule_format_of(all_rules) == 'sparse':
            terms *= 2  # the sparse firing packs the memberships into one table
        # The memberships, each rule base's firing and their concatenation.
        per_sample = 8 * tail * (terms + 2 * len(all_rules))
        # At least two samples: general Type-2 memberships of a single sample lose their sample axis.
        return max(2, FIRING_BLOCK_BYTES // max(per_sample, 1))


    def compute_firing_strengths(self, X, precomputed_truth=None) -> np.array:
        """
        Computes the firing strength of each rule for each sample.

        Without ``precomputed_truth``, the memberships are evaluated once for all the rule bases, and only
        for the features some rule uses. When they and the firing strengths would take more than
        :data:`FIRING_BLOCK_BYTES`, the samples are processed in blocks; every sample is computed alone, so
        the result is the same.

        Args:
            X: array with the values of the inputs.
            precomputed_truth: if not None, the antecedent memberships are already computed. (Used for sped up in genetic algorithms)

        Returns:
            array with the firing strength of each rule for each sample.
        """
        cache_active = hasattr(self, '_scoped_firing_cache')
        if cache_active:
            rule_ids = tuple(id(rule) for rule in self.get_rules())
            cached = self._scoped_firing_cache
            if (cached is not None and cached[0] is X
                    and cached[1] is precomputed_truth
                    and cached[2] == rule_ids):
                return cached[3]

        # Without precomputed memberships, evaluate the antecedents once for
        # all the rule bases instead of once per rule base.
        truth = precomputed_truth
        result = None
        if truth is None:
            used = self._shared_used_features()
            if used is not None:
                rows = self._block_rows(used)
                if rows < X.shape[0]:
                    result = self._blocked_firing(X, used, rows)
                else:
                    truth = _used_antecedents_memberships(self.antecedents, X, used)
        if result is None:
            result = self._firing_from_truth(X, truth)

        if cache_active:
            self._scoped_firing_cache = (
                X, precomputed_truth, rule_ids, result)
        return result


    def _blocked_firing(self, X, used: np.ndarray, rows: int) -> np.ndarray:
        """``_firing_from_truth`` over blocks of ``rows`` samples, each with its own memberships."""
        values = np.asarray(X.values if hasattr(X, 'values') else X)
        n_samples = values.shape[0]
        result = None
        # The rules do not change between blocks: each base plans its sparse firing once.
        for base in self.rule_bases:
            base._sparse_plan_scope = []
        try:
            for start, stop in _block_bounds(n_samples, rows):
                block = values[start:stop]
                part = self._firing_from_truth(block, _used_antecedents_memberships(self.antecedents, block, used))
                if result is None:
                    result = np.empty((n_samples,) + part.shape[1:], dtype=part.dtype)
                result[start:stop] = part
        finally:
            for base in self.rule_bases:
                base.__dict__.pop('_sparse_plan_scope', None)
        return result


    def _firing_from_truth(self, X, truth) -> np.ndarray:
        """Firing strengths of every rule base on ``X``, given its memberships (None: each base computes its own)."""
        gathered = _gather_rule_firing(self.rule_bases, X, truth)
        if gathered is None:
            gathered = _slot_firing(self.rule_bases, truth, X.shape[0])
        if gathered is not None:
            result = gathered
        else:
            aux = []
            for ix in range(len(self.rule_bases)):
                aux.append(self[ix].compute_rule_antecedent_memberships(
                    X, antecedents_memberships=truth))

            # Filter out empty arrays
            aux = [x for x in aux if x.size > 0]

            # Handle case where all rule bases are empty
            if len(aux) == 0:
                result = np.zeros((X.shape[0], 0))
            else:
                # Firing strengths shape: samples x rules (x 2) (last is iv dimension) or (x alpha_cuts x 2) for gt2
                result = np.concatenate(aux, axis=1)
        return result


    def compute_firing_strenghts(self, *args, **kwargs) -> np.array:
        """
        Deprecated misspelling of compute_firing_strengths.
        """
        warnings.warn('compute_firing_strenghts is deprecated; use compute_firing_strengths.',
                      DeprecationWarning, stacklevel=2)
        return self.compute_firing_strengths(*args, **kwargs)


    def _winning_rules(self, X: np.array, precomputed_truth=None) -> np.array:
        """
        Returns the index of the winning rule of each sample, -1 where no rule fires (every association
        degree is 0), and the winner's association degree.
        """
        # One firing computation serves both the winners and their strengths.
        firing_strengths = self.compute_firing_strengths(X, precomputed_truth=precomputed_truth)
        association_degrees = self.compute_association_degrees(
            X, precomputed_truth, firing_strengths=firing_strengths)

        # Handle empty rule base case
        if association_degrees.shape[1] == 0:
            winning_rules = np.full(X.shape[0], -1)
            winning_association_degrees = np.zeros(X.shape[0])
            return winning_rules, winning_association_degrees

        winning_rules = np.argmax(association_degrees, axis=1)
        # The winner's association degree (firing x score or weight), not the largest firing.
        winning_association_degrees = np.max(association_degrees, axis=1)

        # No rule wins a sample that fires none; allow_unknown decides its prediction.
        winning_rules[winning_association_degrees == 0.0] = -1

        return winning_rules, winning_association_degrees


    def _uncovered_consequent(self) -> int:
        """
        The consequent predicted for a sample that fires no rule when allow_unknown is False: the most
        frequent class of class_priors, the first on ties, and consequent 0 without priors.
        """
        if self.class_priors is None:
            return 0
        return int(np.argmax(self.class_priors))


    def compute_association_degrees(self, X, precomputed_truth=None, firing_strengths=None) -> np.array:
        """
        Returns the association degree of each rule for each sample. Takes into account dominance scores if already computed.

        Args:
            X: array with the values of the inputs.
            precomputed_truth: if not None, the antecedent memberships are already computed.
            firing_strengths: if not None, the firing strengths of the rules for X, already computed.

        Returns:
            array with the association degree of each rule for each sample.
        """
        if firing_strengths is None:
            firing_strengths = self.compute_firing_strengths(X, precomputed_truth=precomputed_truth)

        # Handle empty rule base case
        if firing_strengths.shape[1] == 0:
            return np.zeros((X.shape[0], 0))

        if self.ds_mode == 0:
            rulesw = self.get_scores()
            if firing_strengths.ndim == 3 and len(rulesw.shape) == 1:
                rulesw = rulesw[None, :, None]
                
            association_degrees = rulesw * firing_strengths
        elif self.ds_mode == 1:
            association_degrees = firing_strengths
        elif self.ds_mode == 2:  # pragma: no branch - supported modes are 0, 1, and 2
            rulesw = self.get_weights()
            # Interval firing strengths (T2, and GT2 after its alpha reduction).
            if firing_strengths.ndim == 3:
                rulesw = rulesw[None, :, None]
            
            association_degrees = rulesw * firing_strengths

        if (self[0].fuzzy_type() == fs.FUZZY_SETS.t2) or (self[0].fuzzy_type() == fs.FUZZY_SETS.gt2):
            association_degrees = np.mean(association_degrees, axis=2)
        return association_degrees
    
    
    def winning_rule_predict(self, X: np.array, precomputed_truth=None, out_class_names=False) -> np.array:
        """
        Returns the winning rule for each sample. Takes into account dominance scores if already computed.

        Args:
            X: array with the values of the inputs.
            precomputed_truth: if not None, the antecedent memberships are already computed. (Used for sped up in genetic algorithms)

        Returns:
            array with the consequent of the winning rule for each sample. A sample that fires no rule (every
            sample, if there are no rules) gets -1 ('Unknown') if allow_unknown is True, and the most frequent
            training class (see class_priors) otherwise.
        """
        if len(self.get_rules()) == 0:
            return self._winning_consequents(np.full(X.shape[0], -1), out_class_names)

        winning_rules, _winning_association_degrees = self._winning_rules(X, precomputed_truth=precomputed_truth)

        return self._winning_consequents(winning_rules, out_class_names)


    def _winning_consequents(self, winning_rules: np.array, out_class_names: bool) -> np.array:
        """
        Maps winning rule indexes to their consequents. -1 (no rule fired) maps to -1 or 'Unknown' if
        allow_unknown is True, and to the most frequent training class otherwise.

        Args:
            winning_rules: array with the index of the winning rule for each sample.
            out_class_names: if True, the output will be the class names instead of the class index.

        Returns:
            array with the consequent of the winning rule for each sample.
        """
        winning_rules = np.asarray(winning_rules)
        uncovered = -1 if self.allow_unknown else self._uncovered_consequent()
        if out_class_names:
            consequents = sum([[self.consequent_names[ix]]*len(self[ix].rules)
                          for ix in range(len(self.rule_bases))], [])  # The sum is for flatenning the list
            # The trailing entry is what a -1 winner selects.
            table = np.empty(len(consequents) + 1, dtype=object)
            table[:-1] = consequents
            table[-1] = 'Unknown' if uncovered == -1 else self.consequent_names[uncovered]
            return np.array(table[winning_rules].tolist())

        table = np.append(np.asarray(self.get_consequents(), dtype=int), uncovered)
        return table[winning_rules]


    def explainable_predict(self, X: np.array, out_class_names=False, precomputed_truth=None) -> np.array:
        """
        Returns the predicted class for each sample.

        Args:
            X: array with the values of the inputs.
            out_class_names: if True, the output will be the class names instead of the class index.

        Returns:
            an ExplainedPrediction named tuple: predictions, winning rules, association degrees and confidence intervals.
            The association degree is a (n_samples, 1) column holding the winning rule's association degree, as
            returned by compute_association_degrees (firing strength times the rule's score or weight, depending on
            ds_mode), and 0 where no rule fires. It is a degree of rule match, not a probability.
            A sample that fires no rule has winning rule -1 and is predicted as winning_rule_predict says.
        """
        if len(self.get_rules()) == 0:
            n_samples = X.shape[0]
            no_winner = np.full(n_samples, -1)
            return ExplainedPrediction(self._winning_consequents(no_winner, out_class_names), no_winner,
                                       np.zeros((n_samples, 1)), np.zeros((n_samples, 1)))

        winning_rules, winning_association_degrees = self._winning_rules(X, precomputed_truth=precomputed_truth)
        try:
            confidence_intervals = np.array([rule.boot_confidence_interval for rule in self.get_rules()])
            # A -1 winner selects the last rule's interval, as list indexing did.
            winning_rule_confidence_intervals = confidence_intervals[winning_rules]
        except AttributeError:
            winning_rule_confidence_intervals = np.ones((X.shape[0], 1))

        res = self._winning_consequents(winning_rules, out_class_names)

        if len(winning_association_degrees.shape) == 1:
            winning_association_degrees = winning_association_degrees[:, None]

        return ExplainedPrediction(res, winning_rules, winning_association_degrees,
                                   np.array(winning_rule_confidence_intervals) * winning_association_degrees)



    def add_rule_base(self, rule_base: RuleBase) -> None:
        """
        Adds a rule base to the list of rule bases.

        Args:
            rule_base: rule base to add.
        """
        self.rule_bases.append(rule_base)

        if len(self.rule_bases) != len(self.consequent_names):
            # We did not give proper names to the consequents
            self.consequent_names = [ix for ix in range(len(self.rule_bases))]


    def print_rules(self, return_rules=False, bootstrap_results=True) -> None:
        """
        Print all the rules for all the consequents.

        Args:
            return_rules: if True, the rules are returned as a string instead of printed.
            bootstrap_results: if True, the bootstrap validation results of each rule are included.
        """
        res = ''
         
        for ix, ruleBase in enumerate(self.rule_bases):    
            res += 'Rules for consequent: ' + str(self.consequent_names[ix]) + '\n'
            res += '----------------\n'
            res += ruleBase.print_rules(return_rules=True, bootstrap_results=bootstrap_results) + '\n'
        
        
        if return_rules:
            return res
        else:
            print(res)
    

    def print_rule_bootstrap_results(self) -> None:
        """
        Prints the bootstrap results for each rule.
        """
        for ix, ruleBase in enumerate(self.rule_bases):
            print('Rules for consequent: ' + str(self.consequent_names[ix]))
            ruleBase.print_rule_bootstrap_results()


    def get_rules(self) -> list[RuleSimple]:
        """
        Returns a list with all the rules.

        Returns:
            list with all the rules.
        """
        return [rule for ruleBase in self.rule_bases for rule in ruleBase.rules]


    @property
    def rule_format(self) -> str:
        """How the rules store their antecedents: ``'dense'``, ``'sparse'`` or ``'mixed'`` (see
        :func:`rule_format_of` and :data:`RULE_FORMATS`)."""
        return rule_format_of(self.get_rules())


    def set_rule_format(self, rule_format: str) -> str:
        """
        Converts every rule to ``rule_format``, in place, keeping its scores, weights and other attributes.

        The rules stay equal to what they were (a sparse rule equals the dense one with the same
        conditions), so predictions, ``rule_keys`` and fitted mixtures are unaffected.

        Args:
            rule_format: ``'dense'``, ``'sparse'`` or ``'auto'`` (:func:`resolve_rule_format` for the number
                of rules and of features).

        Returns:
            the format used, ``'dense'`` or ``'sparse'``.
        """
        chosen = resolve_rule_format(rule_format, len(self.get_rules()), len(self.antecedents))
        for base in self.rule_bases:
            base.rules = [rule.as_sparse() if chosen == 'sparse' else rule.as_dense() for rule in base.rules]
        return chosen


    def fuzzy_type(self) -> fs.FUZZY_SETS:
        """
        Returns the correspoing type of the RuleBase using the enum type in the fuzzy_sets module.

        Returns:
            the corresponding fuzzy set type of the RuleBase.
        """
        return self.rule_bases[0].fuzzy_type()


    def purge_rules(self, tolerance=0.001) -> None:
        """
        Delete the roles with a dominance score lower than the tolerance.

        The tolerance is kept in ``pruning_tolerance``, so a stored rule base says which one produced it.

        Args:
            tolerance: tolerance to delete the rules.
        """
        for ruleBase in self.rule_bases:
            ruleBase.prune_bad_rules(tolerance)
        self.pruning_tolerance = tolerance


    def __getitem__(self, item) -> RuleBase:
        """
        Returns the corresponding rulebase.

        Args:
            item: index of the rulebase.

        Returns:
            the corresponding rulebase.
        """
        return self.rule_bases[item]


    def __len__(self) -> int:
        """
        Returns the number of rule bases.
        """
        return len(self.rule_bases)


    def __str__(self) -> str:
        """
        Returns a string with the rules for each consequent.
        """
        return self.print_rules(return_rules=True, bootstrap_results=False)
    

    def __eq__(self, __value: object) -> bool:
        """
        Returns True if the two rule bases are equal.

        Args:
            __value: object to compare.

        Returns:
            True if the two rule bases are equal.
        """
        if not isinstance(__value, MasterRuleBase):
            return False
        else:
            return self.rule_bases == __value.rule_bases
        
    
    def __call__(self, X: np.array) -> np.array:
        """
        Gives the prediction for each sample (same as winning_rule_predict)

        Args:
            X: array of dims: samples x features.

        Returns:
            vector of predictions, size: samples,
        """
        aux = self.winning_rule_predict(X)
         
        # Convert the predictions to the names of the consequents
        #return np.array(self.consequent_names)[aux]
        return aux
    

    def predict(self, X: np.array) -> np.array:
        """
        Gives the prediction for each sample (same as winning_rule_predict)

        Args:
            X: array of dims: samples x features.

        Returns:
            vector of predictions, size: samples,
        """
        return self(X)
        

    def get_rulebases(self) -> list[RuleBase]:
        """
        Returns a list with all the rules.

        Returns:
            list
        """
        return self.rule_bases


    def n_linguistic_variables(self) -> list[int]:
        """
        Returns the number of linguistic variables in the rule base.
        """
        return [len(amt) for amt in self.antecedents]
    

    def get_antecedents(self) -> list[fs.fuzzyVariable]:
        """
        Returns the antecedents of the rule base.
        """
        return self.antecedents
    
    # Add to MasterRuleBase class
    def copy(self, deep=True):
        """
        Creates a copy of the MasterRuleBase.

        Args:
            deep: if True, creates a deep copy. If False, creates a shallow copy.

        Returns:
            a copy of the MasterRuleBase.
        """
        if deep:
            # Deep copy all rule bases and other attributes
            # Rule bases that shared their antecedents list keep sharing one copy of it: inference fuzzifies once
            # for all of them only while they hold the same list (``_shared_used_features``).
            copied_antecedents = {}
            copied_rule_bases = []
            for rb in self.rule_bases:
                if type(rb).copy is not RuleBase.copy:
                    copied_rule_bases.append(rb.copy())
                    continue
                key = id(rb.antecedents)
                if key not in copied_antecedents:
                    copied_antecedents[key] = copy.deepcopy(rb.antecedents)
                copied_rule_bases.append(rb._copy_with_antecedents(copied_antecedents[key]))
            copied_consequent_names = copy.deepcopy(self.consequent_names)
        else:
            # Shallow copy - copy the list but not the rule bases themselves
            copied_rule_bases = self.rule_bases.copy()
            copied_consequent_names = self.consequent_names.copy()
        
        # Create new MasterRuleBase instance
        new_master_rb = MasterRuleBase(
            copied_rule_bases, 
            copied_consequent_names, 
            self.ds_mode, 
            self.allow_unknown
        )
        new_master_rb.pruning_tolerance = self.pruning_tolerance
        new_master_rb.class_priors = copy.deepcopy(self.class_priors)
        new_master_rb.proba_weights = self.proba_weights

        return new_master_rb


def construct_rule_base(rule_matrix: np.array, nclasses:int, consequents: np.array, antecedents: list[fs.fuzzyVariable], rule_weights: np.array, class_names: list=None) -> MasterRuleBase:
    """
    Constructs a rule base from a matrix of rules.

    Args:
        rule_matrix: matrix with the rules.
        consequents: array with the consequents per rule.
        antecedents: list of fuzzy variables.
        class_names: list with the names of the classes.
    """
    rule_lists = {ix:[] for ix in range(nclasses)}
    fs_studied = antecedents[0].fuzzy_type()
    for ix, consequent in enumerate(consequents):
        if not np.equal(rule_matrix[ix], -1).all():
            rule_object = RuleSimple(rule_matrix[ix])
            rule_object.score = rule_weights[ix]
            rule_lists[consequent].append(rule_object)

    for ix, consequent in enumerate(np.unique(consequents)):
        if fs_studied == fs.FUZZY_SETS.t1:
            rule_base = RuleBaseT1(antecedents, rule_lists[ix])
        elif fs_studied == fs.FUZZY_SETS.t2:
            rule_base = RuleBaseT2(antecedents, rule_lists[ix])
        elif fs_studied == fs.FUZZY_SETS.gt2:  # pragma: no branch - fuzzy types are exhaustive
            rule_base = RuleBaseGT2(antecedents, rule_lists[ix])
        
        if ix == 0:
            res = MasterRuleBase([rule_base], np.unique(consequents))
        else:
            res.add_rule_base(rule_base)

    if class_names is not None:
        res.rename_cons(class_names)

    return res


def list_rules_to_matrix(rule_list: list[RuleSimple]) -> np.array:
    """
    Returns a matrix out of the rule list.

    Args:
        rule_list: list of rules.

    Returns:
        matrix with the antecedents of the rules.
    """
    if len(rule_list) == 0:
        raise ValueError('No rules to list!')

    res = np.zeros((len(rule_list), len(rule_list[0].antecedents)))
    for ix, rule in enumerate(rule_list):
        res[ix, :] = rule.antecedents

    return res


def generate_rule_string(rule: RuleSimple, antecedents: list, bootstrap_results: bool=True) -> str:
    """
    Generates a string with the rule.

    The text is ``IF <variable> IS <label> [(MOD <hedge>)] AND ... WITH DS <score>, ACC <accuracy>, WGHT <weight>``.
    A condition of a variable with ordinal conditions reads ``IS at least <label>`` or ``IS at most <label>``,
    and a compound term ``IS <given name>``.
    The WITH clause lists the statistics the rule has and is omitted when it has none, in which
    case a rule with a consequent prints ``THEN consequent vl is <consequent>`` instead.

    Args:
        rule: rule to generate the string.
        antecedents: list of fuzzy variables.
        bootstrap_results: if True, the permutation and bootstrap validation results of the rule are included.
    """
    def format_p_value(p_value):
        if p_value < 0.001:
            return '***'
        elif p_value < 0.01:
            return '**' 
        elif p_value < 0.05:
            return '*'
        else:
            return 'ns'
        
    initiated = False
    str_rule = 'IF '
    for jx, antecedent, code in _printed_conditions(rule, antecedents):
        if not initiated:
            initiated = True
        else:
            str_rule += ' AND '

        str_rule += str(antecedent.name) + ' IS ' + str(fs.condition_label(antecedent, code))

        try:
            relevant_modifier = rule.modifiers[jx]
            if relevant_modifier != 1:
                if relevant_modifier in modifiers_names.keys():
                    str_mod = modifiers_names[relevant_modifier]
                else:
                    str_mod = str(relevant_modifier)

                str_rule += ' (MOD ' + str_mod + ')'
        except AttributeError:
            pass
        except TypeError:
            pass


    # The WITH clause lists the statistics the rule has; each one is optional.
    stats = []
    try:
        score = rule.score if antecedents[0].fuzzy_type() == fs.FUZZY_SETS.t1 else np.mean(rule.score)
        stats.append('DS ' + str(score))
    except AttributeError:
        pass
    for label, attribute in (('ACC', 'accuracy'), ('WGHT', 'weight')):
        try:
            stats.append(label + ' ' + str(getattr(rule, attribute)))
        except AttributeError:
            pass
    if stats:
        str_rule += ' WITH ' + ', '.join(stats)
    else:
        try:
            str_rule += ' THEN consequent vl is ' + str(rule.consequent)
        except AttributeError:
            pass

    if bootstrap_results:
        try:
            p_value_class_structure = rule.p_value_class_structure
            p_value_feature_coalition = rule.p_value_feature_coalitions


            pvc = format_p_value(p_value_class_structure)
            pvf = format_p_value(p_value_feature_coalition)

            str_rule += ' (p-value Permutation Class Structure: ' + pvc + ', Feature Coalition: ' + pvf 
            p_value_bootstrap = rule.boot_p_value

            pbs = format_p_value(p_value_bootstrap)
            str_rule += ' Membership Validation: ' + pbs
            str_rule += ')'

            str_rule += ' Confidence Interval: ' + str(rule.boot_confidence_interval)
            str_rule += ' Support Interval: ' + str(rule.boot_support_interval)
        except AttributeError:
            pass
    return str_rule
