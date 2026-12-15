"""
Fast evolutionary learning for Type-1 fuzzy regression rule bases.

This module learns zero-order Takagi-Sugeno rules with scalar consequents.  A
prediction is the firing-strength-weighted average of those consequents.  The
linguistic variables are fixed during optimization, which lets the optimizer
precompute all memberships and score chromosomes without constructing Python
rule objects in every fitness evaluation.

The vectorized fitness path and the decoded :class:`RuleBaseT1Regression`
intentionally use the same chromosome semantics.  In particular, duplicate
rules are retained because repeated rules change their relative weight in a
weighted-average rule base.
"""

from collections import OrderedDict
from contextlib import contextmanager
from itertools import chain
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from . import fuzzy_sets as fs
from . import rules
from . import evolutionary_backends as ev_backends
from ._problem import Problem


def _as_2d_float_array(X, *, expected_features: Optional[int] = None) -> np.ndarray:
    """Validate and return a finite two-dimensional floating-point array."""
    if isinstance(X, pd.DataFrame):
        X = X.values
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array of shape (samples, features).")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must contain at least one sample and one feature.")
    if expected_features is not None and X.shape[1] != expected_features:
        raise ValueError(
            f"X has {X.shape[1]} features, but the fitted regressor expects "
            f"{expected_features}."
        )
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite numeric values.")
    return X


def _as_1d_float_array(y, *, expected_samples: Optional[int] = None) -> np.ndarray:
    """Validate and return a finite one-dimensional floating-point target."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional target array.")
    if y.size == 0:
        raise ValueError("y must contain at least one target value.")
    if expected_samples is not None and y.shape[0] != expected_samples:
        raise ValueError(
            f"X and y have inconsistent sample counts: {expected_samples} and {y.shape[0]}."
        )
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite numeric values.")
    return y


def _apply_rule_mode(firing: np.ndarray, rule_mode: str, tolerance: float) -> np.ndarray:
    """
    Return the firing strengths that the selected rule mode lets through.

    ``additive`` keeps every rule.  ``sufficient`` keeps only each sample's
    strongest rule, and only when it clears ``tolerance``; a sample whose best
    rule is too weak ends up with no firing at all and falls back to the mean.
    """
    if rule_mode == "additive":
        return firing
    if firing.shape[1] == 0:
        return firing
    strongest = firing.argmax(axis=1)
    rows = np.arange(firing.shape[0])
    peak = firing[rows, strongest]
    fires = peak > tolerance
    winner = np.zeros_like(firing)
    winner[rows[fires], strongest[fires]] = peak[fires]
    return winner


def _validate_rule_mode(rule_mode: str, tolerance: float) -> None:
    """Validate the rule-firing mode and its tolerance."""
    if rule_mode not in ("additive", "sufficient"):
        raise ValueError("rule_mode must be either 'additive' or 'sufficient'.")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative.")


def _validate_unique_antecedents(unique_antecedents) -> bool:
    """Return ``unique_antecedents`` if it is a bool."""
    if not isinstance(unique_antecedents, (bool, np.bool_)):
        raise ValueError("unique_antecedents must be True or False.")
    return bool(unique_antecedents)


def _slot_conditions(
    chosen_features: np.ndarray, chosen_terms: np.ndarray, valid: np.ndarray, n_features: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Each rule's conditions from its antecedent slots, as :meth:`FitRuleBaseRegression._rule_term_matrix` writes them.

    The slots of a rule are written left to right and only valid ones (a term of the chosen feature) are
    written, so a feature chosen in several valid slots keeps the last one and an invalid slot changes nothing.
    Moving the invalid slots past every feature, sorting the slots of each rule by feature (stably) and keeping
    the last slot of each feature reproduces that. Returns ``(features, codes)`` of shape ``(rules, width)``: each
    row lists its rule's features in increasing order with their terms, then -1 in both arrays (the layout of
    ``rules._ConditionRows``), so two rules with the same conditions have equal rows.
    """
    features = np.where(valid, chosen_features, n_features)
    order = np.argsort(features, axis=-1, kind="stable")
    features = np.take_along_axis(features, order, axis=-1)
    codes = np.take_along_axis(chosen_terms, order, axis=-1)
    kept = features < n_features
    kept[..., :-1] &= features[..., :-1] != features[..., 1:]
    # Kept slots first, still in feature order; -1 after them.
    packing = np.argsort(~kept, axis=-1, kind="stable")
    kept = np.take_along_axis(kept, packing, axis=-1)
    features = np.where(kept, np.take_along_axis(features, packing, axis=-1), -1)
    codes = np.where(kept, np.take_along_axis(codes, packing, axis=-1), -1)
    width = max(int(kept.sum(axis=-1).max(initial=0)), 1)
    return (np.ascontiguousarray(features[..., :width], dtype=np.int64),
            np.ascontiguousarray(codes[..., :width], dtype=np.int64))


#: Largest rows x rows x columns that :func:`_repeated_rows` compares pairwise.
_PAIRWISE_ROW_ELEMENTS = 2 ** 14


def _repeated_rows(rows: np.ndarray) -> np.ndarray:
    """
    Which rows of a 2-D integer array equal an earlier row.

    A stable sort of the rows finds them in time and memory proportional to the array, where comparing every
    pair of rows takes rows x rows x columns; only small arrays, for which that is quicker, compare the pairs.
    """
    if rows.shape[0] ** 2 * rows.shape[1] <= _PAIRWISE_ROW_ELEMENTS:
        same = np.all(rows[:, None, :] == rows[None, :, :], axis=2)
        return np.tril(same, -1).any(axis=1)
    repeated = np.ones(rows.shape[0], dtype=bool)
    if rows.shape[0]:
        # return_index sorts stably, so each group of equal rows gives its first occurrence.
        _, first = np.unique(rows, axis=0, return_index=True)
        repeated[first] = False
    return repeated


def _repeated_rules_per_candidate(
    features: np.ndarray, codes: np.ndarray, stride: int, n_features: int
) -> np.ndarray:
    """
    Which rules of each candidate repeat an earlier rule of the same candidate.

    ``features`` and ``codes`` are the ``(candidates, rules, width)`` conditions of :func:`_slot_conditions`
    (-1 in both for an empty slot; a code is below ``stride``).  Each rule becomes one integer, its slots read
    as the digits of a number: digit 0 for an empty slot, else ``feature * stride + code + 1``, so two rules are
    equal exactly when their integers are.  A stable sort of the integers of each candidate then marks every
    rule that equals the one before it in sorted order, which is a rule that repeats an earlier one.  When the
    integers could overflow, each candidate is compared row by row with :func:`_repeated_rows`.
    """
    n_candidates, n_rules, width = features.shape
    radix = n_features * stride + 1
    if radix ** width >= 2 ** 62:
        repeated = np.zeros((n_candidates, n_rules), dtype=bool)
        for ix in range(n_candidates):
            repeated[ix] = _repeated_rows(np.concatenate((features[ix], codes[ix]), axis=1))
        return repeated
    digits = np.where(features >= 0, features * stride + codes + 1, 0)
    powers = radix ** np.arange(width - 1, -1, -1, dtype=np.int64)
    keys = digits @ powers
    order = np.argsort(keys, axis=1, kind="stable")
    in_order = np.take_along_axis(keys, order, axis=1)
    repeated = np.zeros(keys.shape, dtype=bool)
    np.put_along_axis(repeated, order[:, 1:], in_order[:, 1:] == in_order[:, :-1], axis=1)
    return repeated


def _conditions_of(rule) -> tuple:
    """``(features, terms)`` of the conditions of a rule (the codes >= 0, by feature) in either rule format."""
    if isinstance(rule, rules.SparseRule):
        return rule.used_antecedents()
    antecedents = np.asarray(rule.antecedents)
    features = np.flatnonzero(antecedents >= 0)
    return features, antecedents[features]


def _validate_linguistic_variables(
    linguistic_variables: list[fs.fuzzyVariable], n_features: int
) -> None:
    """Validate fixed Type-1 linguistic variables used by the fast scorer."""
    if n_features <= 0:
        raise ValueError("At least one linguistic variable is required.")
    if linguistic_variables is None or len(linguistic_variables) != n_features:
        actual = 0 if linguistic_variables is None else len(linguistic_variables)
        raise ValueError(
            f"Expected one linguistic variable per feature ({n_features}); got {actual}."
        )
    for ix, variable in enumerate(linguistic_variables):
        if len(variable.linguistic_variable_names()) == 0:
            raise ValueError(f"Linguistic variable {ix} contains no fuzzy sets.")
        if variable.fuzzy_type() != fs.FUZZY_SETS.t1:
            raise ValueError("Fast fuzzy regression currently supports only Type-1 fuzzy sets.")


class _RegressionRuleBase:
    """
    Antecedent machinery shared by the scalar and Mamdani regression bases.

    Subclasses supply the consequent representation and :meth:`inference`.
    The rules may be dense (``rules.RuleSimple``) or sparse (``rules.SparseRule``): validation, firing and
    printing visit only a sparse rule's conditions, and prediction fuzzifies only the inputs some rule reads.
    """

    def __init__(
        self,
        antecedents: list[fs.fuzzyVariable],
        rule_list: list[rules.RuleSimple],
        y_mean: Optional[float] = None,
        rule_mode: str = "additive",
        tolerance: float = 0.0,
        tnorm=np.prod,
    ) -> None:
        """Store the antecedents and validate every rule against them."""
        _validate_linguistic_variables(antecedents, len(antecedents))
        _validate_rule_mode(rule_mode, tolerance)
        self.antecedents = antecedents
        self.rules = list(rule_list)
        self.y_mean = y_mean
        self.rule_mode = rule_mode
        self.tolerance = float(tolerance)
        self.tnorm = tnorm

        n_features = len(self.antecedents)
        counts = [fs.condition_count(variable) for variable in self.antecedents]
        for ix, rule in enumerate(self.rules):
            sparse = isinstance(rule, rules.SparseRule)
            # A sparse rule is as long as its dense form; its codes are already known to be >= 0.
            length = len(rule) if sparse else len(rule.antecedents)
            if length != n_features:
                raise ValueError(
                    f"Rule {ix} has {length} antecedents; expected {n_features}."
                )
            terms = zip(*rule.used_antecedents()) if sparse else enumerate(rule.antecedents)
            for feature, term in terms:
                if term < -1 or term >= counts[feature]:
                    raise ValueError(f"Rule {ix} contains invalid term index {term} for feature {feature}.")

    @property
    def rule_format(self) -> str:
        """How the rules store their antecedents: ``'dense'``, ``'sparse'`` or ``'mixed'`` (``rules.rule_format_of``)."""
        return rules.rule_format_of(self.rules)

    def set_rule_format(self, rule_format: str) -> str:
        """
        Convert every rule to ``rule_format`` in place (``'dense'``, ``'sparse'`` or ``'auto'``, as
        ``rules.resolve_rule_format`` decides for these rules and inputs) and return the format used.

        The rules stay equal to what they were, so the predictions do not change.
        """
        chosen = rules.resolve_rule_format(rule_format, len(self.rules), len(self.antecedents))
        self.rules = [rule.as_sparse() if chosen == "sparse" else rule.as_dense() for rule in self.rules]
        return chosen

    def fuzzy_type(self) -> fs.FUZZY_SETS:
        """Return the fuzzy-set type used by this rule base."""
        return fs.FUZZY_SETS.t1

    def get_rules(self) -> list[rules.RuleSimple]:
        """Return the rules in chromosome order, including duplicates."""
        return self.rules

    def compute_antecedents_memberships(self, X) -> list[np.ndarray]:
        """Compute every input membership once for the supplied samples."""
        X = _as_2d_float_array(X, expected_features=len(self.antecedents))
        return [variable.compute_memberships(X[:, ix]) for ix, variable in enumerate(self.antecedents)]

    def compute_rule_antecedent_memberships(
        self, X, cached: Optional[list[np.ndarray]] = None
    ) -> np.ndarray:
        """Return the firing strength of each rule for each sample."""
        X = _as_2d_float_array(X, expected_features=len(self.antecedents))
        return self._rule_firing(X, cached)

    def _rule_firing(self, X: np.ndarray, cached: Optional[list[np.ndarray]] = None) -> np.ndarray:
        """:meth:`compute_rule_antecedent_memberships` for an ``X`` that :func:`_as_2d_float_array` accepted."""
        conditions = [_conditions_of(rule) for rule in self.rules]
        own_memberships = cached is None
        if own_memberships:
            # Only the inputs some rule reads: a rule base over thousands of inputs uses few of them.
            used = np.zeros(len(self.antecedents), dtype=bool)
            for features, _ in conditions:
                used[np.asarray(features, dtype=np.intp)] = True
            cached = rules._used_antecedents_memberships(self.antecedents, X, used)
        if len(cached) != len(self.antecedents):
            raise ValueError("cached memberships must contain one entry per feature.")

        # Memberships the caller supplied, a t-norm other than np.prod and modifiers keep the loop below.
        if own_memberships and self._multiplies_plainly(conditions):
            return self._gathered_firing(X.shape[0], conditions, cached)
        firing = np.zeros((X.shape[0], len(self.rules)), dtype=float)
        for rule_ix, (rule, (active, terms)) in enumerate(zip(self.rules, conditions)):
            if len(active) == 0:
                continue
            membership = np.ones((X.shape[0], len(active)), dtype=float)
            modifiers = getattr(rule, "modifiers", None)
            for column, (feature, term) in enumerate(zip(active, terms)):
                values = np.asarray(cached[feature][term], dtype=float)
                if modifiers is not None and modifiers[feature] not in (-1, 1):
                    values = values ** modifiers[feature]
                membership[:, column] = values
            firing[:, rule_ix] = self.tnorm(membership, axis=1)
        return firing

    def _multiplies_plainly(self, conditions: list) -> bool:
        """Whether every rule's firing is the plain product (``np.prod``) of the memberships of its conditions."""
        if self.tnorm is not np.prod:
            return False
        for rule, (features, _) in zip(self.rules, conditions):
            modifiers = getattr(rule, "modifiers", None)
            # The loop raises a membership to a modifier unless it is -1 or 1.
            if modifiers is not None and any(modifiers[feature] not in (-1, 1) for feature in features):
                return False
        return True

    def _gathered_firing(self, n_samples: int, conditions: list, cached: list) -> np.ndarray:
        """
        The firing of :meth:`_rule_firing`'s loop for plainly multiplied rules, gathered from a table.

        The memberships the conditions read go into a ``(conditions, samples)`` table once; the ``slot``-th
        condition of every rule that has one is then one row copy per rule.  A rule's slots are multiplied in the
        order of its conditions, left to right, which is the order ``np.prod`` multiplies the columns of the loop's
        row (the product has no pairwise form), so each firing is the same float.  The rules are taken by
        decreasing number of conditions so that every slot multiplies a prefix of them, and a rule without
        conditions keeps the zero of the loop.  The result is the loop's C-ordered ``(samples, rules)`` array.
        """
        counts = np.fromiter((len(features) for features, _ in conditions), dtype=np.intp, count=len(conditions))
        firing = np.zeros((n_samples, len(conditions)), dtype=float)
        n_with_conditions = np.count_nonzero(counts)
        if n_with_conditions == 0:
            return firing
        total = int(counts.sum())
        flat_features = np.fromiter(
            chain.from_iterable(features for features, _ in conditions), dtype=np.intp, count=total
        )
        flat_terms = np.fromiter(chain.from_iterable(terms for _, terms in conditions), dtype=np.intp, count=total)
        stride = int(flat_terms.max()) + 1
        distinct, row_of = np.unique(flat_features * stride + flat_terms, return_inverse=True)
        table = np.empty((len(distinct), n_samples), dtype=float)
        for row, key in enumerate(distinct.tolist()):
            feature, term = divmod(key, stride)
            table[row] = cached[feature][term]

        order = np.argsort(-counts, kind="stable")[:n_with_conditions]
        sorted_counts = counts[order]
        starts = (np.cumsum(counts) - counts)[order]
        product = None
        for slot in range(int(sorted_counts[0])):
            reached = np.count_nonzero(sorted_counts > slot)
            rows = np.take(table, row_of[starts[:reached] + slot], axis=0)
            if product is None:
                product = rows
            else:
                product[:reached] *= rows
        firing[:, order] = product.T
        return firing

    def _antecedent_string(self, rule: rules.RuleSimple) -> str:
        """Render the IF part of a rule."""
        features, terms = _conditions_of(rule)
        return " AND ".join(
            f"{self.antecedents[feature].name} IS {fs.condition_label(self.antecedents[feature], term)}"
            for feature, term in zip(features, terms)
        )

    def predict(self, X) -> np.ndarray:
        """Alias for :meth:`inference`."""
        return self.inference(X)

    def __len__(self) -> int:
        return len(self.rules)

    def __getitem__(self, ix: int) -> rules.RuleSimple:
        return self.rules[ix]

    def __iter__(self):
        return iter(self.rules)


class RuleBaseT1Regression(_RegressionRuleBase):
    """
    Type-1 fuzzy rule base with scalar consequents.

    Predictions use zero-order Takagi-Sugeno (height) inference.  Samples for
    which no rule fires fall back to the training-target mean.
    """

    def __init__(
        self,
        antecedents: list[fs.fuzzyVariable],
        rule_list: list[rules.RuleSimple],
        scalar_consequents: np.ndarray,
        y_mean: Optional[float] = None,
        rule_mode: str = "additive",
        tolerance: float = 0.0,
        tnorm=np.prod,
    ) -> None:
        """Create a scalar-consequent Type-1 regression rule base."""
        scalar_consequents = np.asarray(scalar_consequents, dtype=float)
        if scalar_consequents.ndim != 1:
            raise ValueError("scalar_consequents must be a one-dimensional array.")
        if len(rule_list) != scalar_consequents.shape[0]:
            raise ValueError("rule_list and scalar_consequents must have the same length.")
        if not np.all(np.isfinite(scalar_consequents)):
            raise ValueError("scalar_consequents must contain only finite values.")

        super().__init__(
            antecedents, rule_list, y_mean=y_mean,
            rule_mode=rule_mode, tolerance=tolerance, tnorm=tnorm,
        )
        self.scalar_consequents = scalar_consequents.copy()
        for ix, rule in enumerate(self.rules):
            rule.consequent = float(self.scalar_consequents[ix])

    def inference(self, X, cached: Optional[list[np.ndarray]] = None) -> np.ndarray:
        """Predict continuous outputs with weighted-average inference."""
        X = _as_2d_float_array(X, expected_features=len(self.antecedents))
        return self._infer(X, cached)

    def _infer(self, X: np.ndarray, cached: Optional[list[np.ndarray]] = None) -> np.ndarray:
        """:meth:`inference` for an ``X`` that :func:`_as_2d_float_array` accepted."""
        fallback = 0.0 if self.y_mean is None else float(self.y_mean)
        if len(self.rules) == 0:
            return np.full(X.shape[0], fallback, dtype=float)

        firing = _apply_rule_mode(self._rule_firing(X, cached), self.rule_mode, self.tolerance)
        denominator = np.sum(firing, axis=1)
        prediction = np.full(X.shape[0], fallback, dtype=float)
        covered = denominator > 1e-10
        prediction[covered] = (
            firing[covered] @ self.scalar_consequents
        ) / denominator[covered]
        # A weighted average cannot leave the consequent range; clipping to it
        # removes float division noise so a constant target stays bit-exact.
        if np.any(covered):
            prediction[covered] = np.clip(
                prediction[covered],
                self.scalar_consequents.min(),
                self.scalar_consequents.max(),
            )
        return prediction

    def print_rules(self, return_rules: bool = False):
        """Print or return human-readable scalar-consequent rules."""
        output = ""
        for rule_ix, rule in enumerate(self.rules, start=1):
            output += (
                f"Rule {rule_ix}: IF {self._antecedent_string(rule)} "
                f"THEN output = {float(rule.consequent):.4f}\n"
            )
        if return_rules:
            return output
        print(output)
        return None


class RuleBaseT1MamdaniRegression(_RegressionRuleBase):
    """
    Type-1 fuzzy rule base whose consequents are output fuzzy sets.

    Each rule names one output set.  Inference clips every consequent by its
    rule's firing strength (min), aggregates the clipped sets with max, and
    defuzzifies the result by taking its centroid over a discretized universe.
    Samples for which nothing fires fall back to the training-target mean.
    """

    def __init__(
        self,
        antecedents: list[fs.fuzzyVariable],
        rule_list: list[rules.RuleSimple],
        output_sets: list[fs.FS],
        y_mean: Optional[float] = None,
        universe: Optional[np.ndarray] = None,
        n_universe_points: int = 101,
        rule_mode: str = "additive",
        tolerance: float = 0.0,
        tnorm=np.prod,
    ) -> None:
        """Create a Mamdani regression rule base over the given output sets."""
        if len(output_sets) == 0:
            raise ValueError("At least one output fuzzy set is required.")
        super().__init__(
            antecedents, rule_list, y_mean=y_mean,
            rule_mode=rule_mode, tolerance=tolerance, tnorm=tnorm,
        )

        for ix, rule in enumerate(self.rules):
            if not 0 <= int(rule.consequent) < len(output_sets):
                raise ValueError(
                    f"Rule {ix} names output set {rule.consequent}, which does not exist."
                )
        self.output_sets = list(output_sets)

        if universe is None:
            if n_universe_points < 2:
                raise ValueError("n_universe_points must be at least two.")
            bounds = np.concatenate([np.asarray(o.membership_parameters, dtype=float)
                                     for o in self.output_sets])
            low, high = float(np.min(bounds)), float(np.max(bounds))
            universe = (
                np.array([low]) if high <= low
                else np.linspace(low, high, int(n_universe_points))
            )
        self.universe = np.asarray(universe, dtype=float)
        # Every consequent curve is fixed, so evaluate the universe only once.
        self._output_curves = np.vstack(
            [np.asarray(o.membership(self.universe), dtype=float) for o in self.output_sets]
        )

    def inference(self, X, cached: Optional[list[np.ndarray]] = None) -> np.ndarray:
        """Predict continuous outputs with max-min Mamdani inference."""
        X = _as_2d_float_array(X, expected_features=len(self.antecedents))
        return self._infer(X, cached)

    def _infer(self, X: np.ndarray, cached: Optional[list[np.ndarray]] = None) -> np.ndarray:
        """:meth:`inference` for an ``X`` that :func:`_as_2d_float_array` accepted."""
        fallback = 0.0 if self.y_mean is None else float(self.y_mean)
        if len(self.rules) == 0:
            return np.full(X.shape[0], fallback, dtype=float)

        firing = _apply_rule_mode(self._rule_firing(X, cached), self.rule_mode, self.tolerance)
        consequent_ix = np.array([int(rule.consequent) for rule in self.rules], dtype=int)
        return _mamdani_defuzzify(
            firing, consequent_ix, self._output_curves, self.universe, fallback
        )

    def print_rules(self, return_rules: bool = False):
        """Print or return human-readable linguistic-consequent rules."""
        output = ""
        for rule_ix, rule in enumerate(self.rules, start=1):
            output += (
                f"Rule {rule_ix}: IF {self._antecedent_string(rule)} "
                f"THEN output IS {self.output_sets[int(rule.consequent)].name}\n"
            )
        if return_rules:
            return output
        print(output)
        return None


def _mamdani_defuzzify(
    firing: np.ndarray,
    consequent_ix: np.ndarray,
    output_curves: np.ndarray,
    universe: np.ndarray,
    fallback: float,
) -> np.ndarray:
    """
    Aggregate clipped consequents with max and return their centroids.

    ``min`` distributes over ``max``, so rules sharing an output set are first
    collapsed to that set's strongest firing.  The clipped sets are then
    folded into a running maximum, one ``(samples, universe)`` array at a time,
    which keeps the memory proportional to the samples and the universe and
    independent of the number of output sets and rules.
    """
    n_samples = firing.shape[0]

    # Running maximum over the output sets that some rule names. A set no rule names clips its curve to
    # min(curve, 0) = 0, which never raises a maximum of non-negative values, so it is left out; max and min
    # are exact in any order, and ``aggregated`` is the same C-ordered (samples, universe) array as before.
    aggregated = None
    for set_ix in range(output_curves.shape[0]):
        members = consequent_ix == set_ix
        if not np.any(members):
            continue
        clipped = np.minimum(output_curves[set_ix][None, :], firing[:, members].max(axis=1)[:, None])
        if aggregated is None:
            aggregated = clipped
        else:
            np.maximum(aggregated, clipped, out=aggregated)
    if aggregated is None:
        aggregated = np.zeros((n_samples, output_curves.shape[1]), dtype=float)
    mass = aggregated.sum(axis=1)
    prediction = np.full(n_samples, fallback, dtype=float)
    covered = mass > 1e-10
    prediction[covered] = (aggregated[covered] @ universe) / mass[covered]
    return prediction


class _GenotypeMemo:
    """
    Bounded memory of the objective of chromosomes already scored in one fit.

    The key is the bytes of the rounded genes, which is all the objective reads of a chromosome, and the value
    is its objective value; the least recently used entries leave first.  It lives only inside
    :meth:`FitRuleBaseRegression._memo_scope`.
    """

    __slots__ = ("capacity", "entries")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.entries = OrderedDict()

    def get(self, key: bytes) -> Optional[float]:
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key: bytes, value: float) -> None:
        self.entries[key] = value
        self.entries.move_to_end(key)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)


class _DecodedPopulation:
    """A population decoded for the objective (see :meth:`FitRuleBaseRegression._decode`)."""

    __slots__ = ("rounded", "table_rows", "widths", "active", "consequents", "consequent_ix")


class FitRuleBaseRegression(Problem):
    """
    Optimizer-independent problem for fast optimization of a fixed Type-1 partition.

    The integer chromosome always starts with ``nRules * nAnts`` feature
    indices followed by ``nRules * nAnts`` term indices (``-1`` means don't
    care).  The consequent genes depend on ``consequent_type``:

    ``crisp``
        ``nRules`` scalar consequents encoded into the target range.
    ``fuzzy``
        ``nRules`` output-set indices, then ``4 * n_output_lvs`` trapezoid
        breakpoints.  Each set's four breakpoints are sorted on decoding, so
        every chromosome yields a valid trapezoid.

    With ``unique_antecedents`` a rule whose antecedents repeat those of an
    earlier rule is dropped on decoding, so the search, the objective and the
    fitted rule base all see each antecedent set once (the first occurrence
    keeps its consequent).  Off by default, which leaves every objective value
    unchanged.

    With ``ordinal_conditions`` the term genes also select ``at least t_j`` and
    ``at most t_j`` conditions (``j = 1 .. n - 2`` of a variable with ``n``
    terms), coded after the terms (see :func:`fuzzy_sets.ordinal_alphabet_size`),
    over copies of the given variables.  ``ordinal_conditions`` may also be a
    collection of features (names or indexes) to give them to those only, and
    ``compound_terms`` maps a feature to ``[(name, [terms])...]``, named
    conditions whose membership is the bounded sum of the listed terms, coded
    after the ordinal ones.  Off by default, which changes nothing.

    ``rule_format`` is ``'dense'``, ``'sparse'`` or ``'auto'`` (``rules.resolve_rule_format`` for ``nRules``
    rules over the inputs), kept resolved in ``rule_format``.  It sets the rules of the fitted rule base
    (``rules.RuleSimple`` or ``rules.SparseRule``) and how the PyTorch population objective holds them.  The
    NumPy objective decodes each rule into its conditions, at most ``nAnts``, in either format, and gives
    the same values either way.  The PyTorch objective
    holds ``(population, rules, features)`` term matrices in the dense format and only the conditions in the
    sparse one; the two agree up to float32 rounding.
    """

    #: 'dense' or 'sparse' (set by the constructor from its ``rule_format``).
    rule_format = "dense"
    #: Fit-local memory of scored chromosomes (``_GenotypeMemo``); None outside :meth:`_memo_scope`.
    _memo = None

    def __init__(
        self,
        X,
        y,
        nRules: int,
        nAnts: int,
        linguistic_variables: list[fs.fuzzyVariable],
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
        y_mean: Optional[float] = None,
        consequent_type: str = "crisp",
        n_output_lvs: int = 3,
        n_universe_points: int = 101,
        rule_mode: str = "additive",
        tolerance: float = 0.0,
        unique_antecedents: bool = False,
        ordinal_conditions=False,
        compound_terms: Optional[dict] = None,
        rule_format: str = "auto",
    ) -> None:
        """Initialize the vectorized regression optimization problem."""
        self.X = _as_2d_float_array(X)
        self.y = _as_1d_float_array(y, expected_samples=self.X.shape[0])
        if not isinstance(nRules, (int, np.integer)) or nRules <= 0:
            raise ValueError("nRules must be a positive integer.")
        if not isinstance(nAnts, (int, np.integer)) or nAnts <= 0:
            raise ValueError("nAnts must be a positive integer.")
        if nAnts > self.X.shape[1]:
            raise ValueError("nAnts cannot exceed the number of input features.")
        if consequent_type not in ("crisp", "fuzzy"):
            raise ValueError("consequent_type must be either 'crisp' or 'fuzzy'.")
        if consequent_type == "fuzzy":
            if not isinstance(n_output_lvs, (int, np.integer)) or n_output_lvs < 2:
                raise ValueError("n_output_lvs must be an integer of at least two.")
            if not isinstance(n_universe_points, (int, np.integer)) or n_universe_points < 2:
                raise ValueError("n_universe_points must be an integer of at least two.")
        _validate_rule_mode(rule_mode, tolerance)
        _validate_linguistic_variables(linguistic_variables, self.X.shape[1])
        self.rule_mode = rule_mode
        self.tolerance = float(tolerance)
        self.unique_antecedents = _validate_unique_antecedents(unique_antecedents)
        self.consequent_type = consequent_type
        self.n_output_lvs = int(n_output_lvs)
        self.n_universe_points = int(n_universe_points)

        if fs.conditions_requested(ordinal_conditions, compound_terms):
            self.lvs = fs.enable_conditions(linguistic_variables, ordinal_conditions, compound_terms)
        else:
            self.lvs = linguistic_variables
        self.nRules = int(nRules)
        self.nAnts = int(nAnts)
        self.rule_format = rules.resolve_rule_format(rule_format, self.nRules, self.X.shape[1])
        # Term codes per feature: the terms, and with ordinal conditions the extra conditions after them.
        self.n_lv = np.array(
            [fs.condition_count(variable) for variable in self.lvs], dtype=int
        )
        self.y_min = float(np.min(self.y)) if y_min is None else float(y_min)
        self.y_max = float(np.max(self.y)) if y_max is None else float(y_max)
        self.y_mean = float(np.mean(self.y)) if y_mean is None else float(y_mean)
        if self.y_min > self.y_max:
            raise ValueError("y_min cannot be greater than y_max.")
        self.y_range = self.y_max - self.y_min

        antecedent_slots = self.nRules * self.nAnts
        if self.consequent_type == "fuzzy":
            consequent_bounds = [
                np.tile([0, self.n_output_lvs - 1], (self.nRules, 1)),
                np.tile([0, 100], (4 * self.n_output_lvs, 1)),
            ]
        else:
            consequent_bounds = [np.tile([0, 100], (self.nRules, 1))]
        bounds = np.concatenate(
            [
                np.tile([0, self.X.shape[1] - 1], (antecedent_slots, 1)),
                np.tile([-1, int(np.max(self.n_lv)) - 1], (antecedent_slots, 1)),
                *consequent_bounds,
            ],
            axis=0,
        )
        super().__init__(
            n_var=bounds.shape[0],
            n_obj=1,
            xl=bounds[:, 0],
            xu=bounds[:, 1],
            vtype=int,
        )
        self._precompute()

    def _precompute(self) -> None:
        """Precompute the membership table shared by all chromosomes."""
        n_samples, n_features = self.X.shape
        max_terms = int(np.max(self.n_lv))
        self._dont_care = max_terms

        # One row per (feature, term code), one column per sample: gathering a rule's condition is a row copy.
        # The don't-care column of the feature sits at term code ``max_terms``; padding rows stay zero, as unused.
        stride = max_terms + 1
        table = np.zeros((n_features * stride, n_samples), dtype=float)
        for feature, variable in enumerate(self.lvs):
            values = np.asarray(variable.compute_memberships(self.X[:, feature]), dtype=float)
            expected_shape = (self.n_lv[feature], n_samples)
            if values.shape != expected_shape:
                raise ValueError(
                    f"Memberships for feature {feature} have shape {values.shape}; "
                    f"expected {expected_shape}."
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Memberships for feature {feature} contain non-finite values.")
            table[feature * stride : feature * stride + self.n_lv[feature]] = values
            table[feature * stride + self._dont_care] = 1.0
        self._membership_table = table
        self._table_stride = stride
        self._target_ss = float(np.sum((self.y - self.y_mean) ** 2))
        # Output sets are scaled into the target range, so the range is exactly
        # the universe the centroid needs to integrate over.
        self._universe = (
            np.array([self.y_min])
            if self.y_range == 0
            else np.linspace(self.y_min, self.y_max, self.n_universe_points)
        )
        self._torch_tensor_cache = {}

    @property
    def _membership_array(self) -> np.ndarray:
        """The memberships as ``(samples, features, terms + 1)``: a view of the table, nothing is copied."""
        n_samples = self._membership_table.shape[1]
        return self._membership_table.T.reshape(n_samples, -1, self._table_stride)

    def _rule_term_matrix(self, chromosome: np.ndarray) -> np.ndarray:
        """Decode antecedent genes into a rule-by-feature term matrix."""
        chromosome = np.rint(np.asarray(chromosome)).astype(int)
        if chromosome.ndim != 1 or chromosome.shape[0] != self.n_var:
            raise ValueError(f"chromosome must have shape ({self.n_var},).")

        n_rules, n_ants, n_features = self.nRules, self.nAnts, self.X.shape[1]
        slot_count = n_rules * n_ants
        chosen_features = np.clip(
            chromosome[:slot_count].reshape(n_rules, n_ants), 0, n_features - 1
        )
        chosen_terms = chromosome[slot_count : 2 * slot_count].reshape(n_rules, n_ants)
        valid = (chosen_terms >= 0) & (chosen_terms < self.n_lv[chosen_features])

        rule_terms = np.full((n_rules, n_features), self._dont_care, dtype=int)
        rows = np.arange(n_rules)
        for slot in range(n_ants):
            valid_rows = valid[:, slot]
            rule_terms[rows[valid_rows], chosen_features[valid_rows, slot]] = chosen_terms[
                valid_rows, slot
            ]
        return rule_terms

    def _active_rule_mask(self, rule_terms: np.ndarray) -> np.ndarray:
        """Return which rules take part: not all don't-care and, if requested, not a repeat."""
        active_rules = np.any(rule_terms != self._dont_care, axis=1)
        if self.unique_antecedents:
            active_rules &= ~_repeated_rows(rule_terms)
        return active_rules

    def _slot_genes(self, chromosomes: np.ndarray) -> tuple:
        """
        The antecedent genes of rounded chromosomes ``(..., n_var)`` as ``(features, terms, valid)``.

        Each is ``(..., nRules, nAnts)``: the feature of a slot (clipped into range), its term gene, and whether
        that term exists for that feature.
        """
        n_rules, n_ants, n_features = self.nRules, self.nAnts, self.X.shape[1]
        slot_count = n_rules * n_ants
        shape = chromosomes.shape[:-1] + (n_rules, n_ants)
        chosen_features = np.clip(chromosomes[..., :slot_count].reshape(shape), 0, n_features - 1)
        chosen_terms = chromosomes[..., slot_count : 2 * slot_count].reshape(shape)
        valid = (chosen_terms >= 0) & (chosen_terms < self.n_lv[chosen_features])
        return chosen_features, chosen_terms, valid

    def _rule_conditions(self, chromosome: np.ndarray) -> rules._ConditionRows:
        """
        Decode antecedent genes into each rule's conditions, sorted by feature (``rules._ConditionRows``).

        The same rules as :meth:`_rule_term_matrix`, holding at most ``nAnts`` conditions per rule instead of
        a term per feature.
        """
        chromosome = np.rint(np.asarray(chromosome)).astype(int)
        if chromosome.ndim != 1 or chromosome.shape[0] != self.n_var:
            raise ValueError(f"chromosome must have shape ({self.n_var},).")

        n_features = self.X.shape[1]
        features, codes = _slot_conditions(*self._slot_genes(chromosome), n_features)
        return rules._ConditionRows(features, codes, n_features)

    def _condition_active_mask(self, conditions: rules._ConditionRows) -> np.ndarray:
        """:meth:`_active_rule_mask` for decoded conditions: equal rules have equal condition rows."""
        active_rules = conditions.features[:, 0] >= 0
        if self.unique_antecedents:
            active_rules &= ~_repeated_rows(np.concatenate((conditions.features, conditions.codes), axis=1))
        return active_rules

    def _condition_firing(self, conditions: rules._ConditionRows) -> np.ndarray:
        """
        Firing strength of every decoded rule on every training sample, ``(samples, rules)``.

        The memberships of the conditions are multiplied slot by slot, in increasing feature order, which is
        the order ``np.prod`` multiplies a row of the dense term matrix; the don't-cares it also multiplies
        are exact ones, and so are the empty slots here, so the values are the same.
        """
        present = conditions.features >= 0
        features = np.where(present, conditions.features, 0)
        codes = np.where(present, conditions.codes, self._dont_care)
        return self._gather_firing((features * self._table_stride + codes).T)

    def _gather_firing(self, slot_rows: np.ndarray) -> np.ndarray:
        """
        Product of the table rows ``slot_rows[slot]`` over the slots, as the transpose of a ``(rules, samples)`` buffer.

        Same multiplications in the same slot order as multiplying the memberships of the samples one column at a
        time, and the result is a transposed view of a C-ordered buffer (samples x rules, F-ordered): the row
        sums and products downstream add and multiply the rule columns in the order they always did.
        """
        table = self._membership_table
        firing = np.take(table, slot_rows[0], axis=0)
        for slot in range(1, slot_rows.shape[0]):
            firing *= np.take(table, slot_rows[slot], axis=0)
        return firing.T

    def _decode_consequents(self, chromosome: np.ndarray) -> np.ndarray:
        """Decode consequent genes (of one chromosome, or ``(..., n_var)`` of several) into the target range."""
        start = 2 * self.nRules * self.nAnts
        encoded = np.clip(np.rint(chromosome[..., start : start + self.nRules]), 0, 100)
        if self.y_range == 0:
            return np.full(encoded.shape, self.y_min, dtype=float)
        return self.y_min + (encoded / 100.0) * self.y_range

    def _decode_consequent_indices(self, chromosome: np.ndarray) -> np.ndarray:
        """Decode which output set each rule points at."""
        start = 2 * self.nRules * self.nAnts
        encoded = np.rint(chromosome[..., start : start + self.nRules]).astype(int)
        return np.clip(encoded, 0, self.n_output_lvs - 1)

    def _decode_output_sets(self, chromosome: np.ndarray) -> np.ndarray:
        """Decode the output trapezoids, sorted so each one is well formed."""
        start = 2 * self.nRules * self.nAnts + self.nRules
        encoded = np.clip(
            np.rint(chromosome[start : start + 4 * self.n_output_lvs]), 0, 100
        ).reshape(self.n_output_lvs, 4)
        return self.y_min + (np.sort(encoded, axis=1) / 100.0) * self.y_range

    def _decode_output_curves(self, chromosome: np.ndarray) -> np.ndarray:
        """Evaluate every decoded output set across the universe."""
        params = self._decode_output_sets(chromosome)
        return np.vstack(
            [
                np.asarray(fs.trapezoidal_membership(self._universe, params[ix]), dtype=float)
                for ix in range(self.n_output_lvs)
            ]
        )

    def _rounded_population(self, population) -> np.ndarray:
        """The genes of a population rounded to integers, ``(candidates, n_var)``."""
        population = np.asarray(population)
        if population.ndim == 1:
            population = population.reshape(1, -1)
        elif population.ndim == 0:
            iter(population)  # raises, as the loop over the candidates did
        rounded = np.rint(population).astype(int)
        if rounded.shape[0] == 0:
            return rounded.reshape(0, self.n_var)
        if rounded.ndim != 2 or rounded.shape[1] != self.n_var:
            raise ValueError(f"chromosome must have shape ({self.n_var},).")
        return rounded

    def _decode(self, rounded: np.ndarray) -> "_DecodedPopulation":
        """
        Decode a rounded population ``(candidates, n_var)`` at once.

        The conditions of every rule of every candidate come from one :func:`_slot_conditions` call; each
        candidate then uses the first ``widths[i]`` slots, the width it would have had alone (the others hold
        nothing and would multiply by exact ones).
        """
        n_features = self.X.shape[1]
        features, codes = _slot_conditions(*self._slot_genes(rounded), n_features)
        present = features >= 0
        # Table row of each slot, slots first: a candidate's block (width, rules) is contiguous.
        table_rows = (np.where(present, features, 0) * self._table_stride
                      + np.where(present, codes, self._dont_care)).transpose(0, 2, 1)
        decoded = _DecodedPopulation()
        decoded.rounded = rounded
        decoded.table_rows = np.ascontiguousarray(table_rows)
        decoded.widths = np.maximum(present.sum(axis=2).max(axis=1), 1)
        active = np.ascontiguousarray(present[:, :, 0])
        if self.unique_antecedents:
            active &= ~_repeated_rules_per_candidate(features, codes, self._table_stride, n_features)
        decoded.active = active
        if self.consequent_type == "fuzzy":
            decoded.consequent_ix = self._decode_consequent_indices(rounded)
        else:
            decoded.consequents = self._decode_consequents(rounded)
        return decoded

    def _predict_decoded(self, decoded: "_DecodedPopulation", ix: int) -> np.ndarray:
        """Predict all training samples with candidate ``ix`` of a decoded population."""
        active_rules = decoded.active[ix]
        firing = self._gather_firing(decoded.table_rows[ix, : decoded.widths[ix]])
        firing[:, ~active_rules] = 0.0

        if self.consequent_type == "fuzzy":
            firing = _apply_rule_mode(firing, self.rule_mode, self.tolerance)
            # Zeroed rules contribute min(curve, 0) = 0, so the max aggregation
            # already ignores them exactly as dropping them would.
            return _mamdani_defuzzify(
                firing,
                decoded.consequent_ix[ix],
                self._decode_output_curves(decoded.rounded[ix]),
                self._universe,
                self.y_mean,
            )

        if self.rule_mode == "sufficient" and self.y_range != 0:
            return self._sufficient_prediction(firing, decoded.consequents[ix], active_rules)
        # A constant target keeps the matrix: its consequents can be -0.0, and the sign of a zero product
        # depends on the BLAS call (and on the shape), which the vector form does not reproduce.
        firing = _apply_rule_mode(firing, self.rule_mode, self.tolerance)
        consequents = decoded.consequents[ix].copy()  # its own buffer: the product below is a BLAS call
        denominator = np.sum(firing, axis=1)
        prediction = np.full(self.X.shape[0], self.y_mean, dtype=float)
        covered = denominator > 1e-10
        prediction[covered] = (firing[covered] @ consequents) / denominator[covered]
        if np.any(covered):
            active_consequents = consequents[active_rules]
            prediction[covered] = np.clip(
                prediction[covered], active_consequents.min(), active_consequents.max()
            )
        return prediction

    def _sufficient_prediction(
        self, firing: np.ndarray, consequents: np.ndarray, active_rules: np.ndarray
    ) -> np.ndarray:
        """
        Crisp prediction of the ``sufficient`` mode: each sample takes the consequent of its strongest rule.

        Same numbers as scattering the winner into a samples x rules matrix, summing its rows and multiplying
        it by the consequents (what :func:`_apply_rule_mode` and the additive formula do), without the matrix.
        A row of that matrix holds one non-zero ``peak`` and exact zeros: its sum is ``peak`` and its product
        with the consequents is ``peak * consequent`` plus exact zeros, which any summation order and any
        BLAS kernel return as the one rounded product.  The division by ``peak`` stays, because
        ``(peak * c) / peak`` is not always ``c``.  ``firing`` has its inactive rules zeroed.
        """
        n_samples = firing.shape[0]
        strongest = firing.argmax(axis=1)
        peak = firing[np.arange(n_samples), strongest]
        covered = (peak > self.tolerance) & (peak > 1e-10)
        prediction = np.full(n_samples, self.y_mean, dtype=float)
        if np.any(covered):
            weight = peak[covered]
            active_consequents = consequents[active_rules]
            prediction[covered] = np.clip(
                (weight * consequents[strongest[covered]]) / weight,
                active_consequents.min(), active_consequents.max(),
            )
        return prediction

    def _fast_predict(self, chromosome: np.ndarray) -> np.ndarray:
        """Predict all training samples without constructing rule objects."""
        chromosome = np.rint(np.asarray(chromosome)).astype(int)
        if chromosome.ndim != 1 or chromosome.shape[0] != self.n_var:
            raise ValueError(f"chromosome must have shape ({self.n_var},).")
        return self._predict_decoded(self._decode(chromosome[None, :]), 0)

    def _fitness(self, prediction: np.ndarray) -> float:
        """Return full-training R-squared for a prediction vector."""
        if self._target_ss <= 0:
            return 1.0 if np.allclose(prediction, self.y) else 0.0
        residual_ss = float(np.sum((self.y - prediction) ** 2))
        return 1.0 - residual_ss / self._target_ss

    @contextmanager
    def _memo_scope(self, population_size: int):
        """
        Remember the objective of every chromosome scored inside the block, and forget it all on leaving it.

        The objective is a deterministic function of the rounded genes, so a repeat is answered from memory
        instead of scored again; nothing random is involved, and the memory holds at most four populations
        (at least 256 chromosomes).  The PyTorch objective does not use it.
        """
        self._memo = _GenotypeMemo(max(256, 4 * int(population_size)))
        try:
            yield self
        finally:
            self._memo = None

    def _evaluate(self, X: np.ndarray, out: dict, *args, **kwargs) -> None:
        """Score a Pymoo population using the vectorized rule-inference path."""
        rounded = self._rounded_population(X)
        fitness = np.empty(len(rounded), dtype=float)
        memo = self._memo
        if memo is None:
            to_score = range(len(rounded))
            repeats = ()
        else:
            # Each distinct chromosome is scored once: not at all when remembered, else at its first occurrence.
            keys = [row.tobytes() for row in rounded]
            to_score, repeats, first = [], [], {}
            for ix, key in enumerate(keys):
                remembered = memo.get(key)
                if remembered is not None:
                    fitness[ix] = remembered
                elif key in first:
                    repeats.append((ix, first[key]))
                else:
                    first[key] = ix
                    to_score.append(ix)
        if len(to_score):
            decoded = self._decode(rounded if memo is None else rounded[to_score])
            for position, ix in enumerate(to_score):
                fitness[ix] = self._fitness(self._predict_decoded(decoded, position))
                if memo is not None:
                    memo.put(keys[ix], float(fitness[ix]))
        for ix, source in repeats:
            fitness[ix] = fitness[source]
        out["F"] = -fitness[:, None]

    def _torch_chunk_sizes(self, population_size: int, device) -> tuple[int, int]:
        """Choose conservative population/sample chunks for GPU evaluation."""
        import torch

        n_samples, n_features = self.X.shape
        # The largest temporary tensors are antecedent memberships and, for
        # Mamdani inference, clipped output curves.  Include a generous factor
        # for reductions and allocator workspace.  Dense rules gather a
        # membership per rule and feature; sparse ones multiply one condition
        # slot at a time into a running product, next to the masked and
        # selected firing strengths.
        if self.rule_format == "sparse":
            floats_per_population_sample = self.nRules * 8
        else:
            floats_per_population_sample = self.nRules * (n_features + 2)
        if self.consequent_type == "fuzzy":
            floats_per_population_sample += self.n_output_lvs * (
                self.n_universe_points + 1
            )
        bytes_per_population_sample = max(1, 12 * floats_per_population_sample)

        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            try:
                free_memory, _ = torch.cuda.mem_get_info(device)
                memory_budget = int(free_memory * 0.35)
            except Exception:
                memory_budget = 256 * 1024**2
        else:
            memory_budget = 512 * 1024**2

        max_pairs = max(1, memory_budget // bytes_per_population_sample)
        population_batch = max(1, min(population_size, max_pairs // max(1, n_samples)))
        sample_batch = max(1, min(n_samples, max_pairs // population_batch))
        return population_batch, sample_batch

    def _torch_rule_terms(self, population, torch):
        """Decode a population into rule/feature term matrices on the GPU."""
        return self._torch_terms_of_rounded(torch.round(population).long(), torch)

    def _torch_terms_of_rounded(self, population, torch):
        """:meth:`_torch_rule_terms` for a population that is rounded and integer already."""
        population_size = population.shape[0]
        n_features = self.X.shape[1]
        slot_count = self.nRules * self.nAnts
        chosen_features = population[:, :slot_count].reshape(
            population_size, self.nRules, self.nAnts
        ).clamp(0, n_features - 1)
        chosen_terms = population[:, slot_count : 2 * slot_count].reshape(
            population_size, self.nRules, self.nAnts
        )
        n_lv = torch.as_tensor(self.n_lv, dtype=torch.long, device=population.device)
        valid = (chosen_terms >= 0) & (chosen_terms < n_lv[chosen_features])

        rule_terms = torch.full(
            (population_size, self.nRules, n_features),
            self._dont_care,
            dtype=torch.long,
            device=population.device,
        )
        # Assign slots in chromosome order so repeated features preserve the
        # NumPy scorer's documented "last valid slot wins" behavior.
        for slot in range(self.nAnts):
            valid_rows, valid_rules = torch.where(valid[:, :, slot])
            if valid_rows.numel() == 0:
                continue
            features = chosen_features[valid_rows, valid_rules, slot]
            rule_terms[valid_rows, valid_rules, features] = chosen_terms[
                valid_rows, valid_rules, slot
            ]
        return rule_terms

    def _torch_rule_conditions(self, population, torch):
        """
        Decode a population into each rule's conditions on its device: ``(kept, features, codes)``.

        Three ``(population, nRules, nAnts)`` tensors: the conditions of a rule
        come first, in increasing feature order, and ``kept`` marks them (the
        other slots hold feature and code 0).  The same rules as
        :meth:`_torch_rule_terms`, as :func:`_slot_conditions` decodes them.
        """
        return self._torch_conditions_of_rounded(torch.round(population).long(), torch)

    def _torch_conditions_of_rounded(self, population, torch):
        """:meth:`_torch_rule_conditions` for a population that is rounded and integer already."""
        from ._torch_fitness import _condition_slots

        population_size = population.shape[0]
        n_features = self.X.shape[1]
        slot_count = self.nRules * self.nAnts
        chosen_features = population[:, :slot_count].reshape(
            population_size, self.nRules, self.nAnts
        ).clamp(0, n_features - 1)
        chosen_terms = population[:, slot_count : 2 * slot_count].reshape(
            population_size, self.nRules, self.nAnts
        )
        n_lv = torch.as_tensor(self.n_lv, dtype=torch.long, device=population.device)
        valid = (chosen_terms >= 0) & (chosen_terms < n_lv[chosen_features])
        # Invalid slots write nothing: past every feature and coded -1, none is kept.
        return _condition_slots(
            torch.where(valid, chosen_features, n_features), torch.where(valid, chosen_terms, -1)
        )

    def _torch_tensors(self, device, torch):
        """Cache immutable training tensors on each evaluation device."""
        cache_key = str(device)
        cached = self._torch_tensor_cache.get(cache_key)
        if cached is None:
            cached = {
                # (features, terms + 1, samples): a sample chunk of a (feature, term) row is contiguous, and this
                # replaces the (samples, features, terms + 1) tensor, so the device holds the same number of bytes.
                "membership": torch.as_tensor(
                    self._membership_table.reshape(self.X.shape[1], self._table_stride, -1),
                    dtype=torch.float32, device=device,
                ),
                "target": torch.as_tensor(
                    self.y, dtype=torch.float32, device=device
                ),
                "universe": torch.as_tensor(
                    self._universe, dtype=torch.float32, device=device
                ),
                "feature_indices": torch.arange(
                    self.X.shape[1], device=device
                ).view(1, 1, -1),
            }
            self._torch_tensor_cache[cache_key] = cached
        return cached

    def _torch_output_curves(self, population, universe, torch):
        """Decode Mamdani output trapezoids entirely with PyTorch."""
        population_size = population.shape[0]
        start = 2 * self.nRules * self.nAnts + self.nRules
        encoded = torch.round(
            population[:, start : start + 4 * self.n_output_lvs]
        ).clamp(0, 100).reshape(population_size, self.n_output_lvs, 4)
        params = self.y_min + (
            torch.sort(encoded, dim=2).values.float() / 100.0
        ) * self.y_range
        a, b, c, d = params.unbind(dim=2)
        singleton = a == d
        epsilon = 10e-5
        adjusted_a = torch.where((b == a) & ~singleton, a - epsilon, a)
        adjusted_d = torch.where((c == d) & ~singleton, d + epsilon, d)
        # In float32 the shift is lost to rounding from |y| of about 2,048 up: then the next representable value.
        adjusted_a = torch.where((b == a) & ~singleton & (adjusted_a == a),
                                 torch.nextafter(a, torch.full_like(a, -float('inf'))), adjusted_a)
        adjusted_d = torch.where((c == d) & ~singleton & (adjusted_d == d),
                                 torch.nextafter(d, torch.full_like(d, float('inf'))), adjusted_d)
        points = universe.view(1, 1, -1)
        rising = (points - adjusted_a.unsqueeze(2)) / (
            b - adjusted_a
        ).unsqueeze(2)
        falling = (adjusted_d.unsqueeze(2) - points) / (
            adjusted_d - c
        ).unsqueeze(2)
        curves = torch.minimum(rising, falling).clamp(0.0, 1.0)
        singleton_curves = (points == a.unsqueeze(2)).float()
        return torch.where(singleton.unsqueeze(2), singleton_curves, curves)

    def _evaluate_torch_population(
        self,
        population,
        device="cuda",
        population_batch_size: Optional[int] = None,
        sample_batch_size: Optional[int] = None,
    ):
        """
        Return negative R-squared for a population using batched PyTorch.

        All chromosome decoding, membership lookup, fuzzy inference, and
        objective computation happen on ``device``.  Both the population and
        samples are chunked, so the same implementation works on modest GPUs
        and large datasets without materializing the full four-dimensional
        inference tensor at once.  Dense rules gather a membership per rule
        and feature; sparse ones (``rule_format``) only those of their
        conditions, so nothing grows with rules x features.
        """
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for EvoX regression. "
                "Install with: pip install ex-fuzzy[evox]"
            ) from exc

        device = torch.device(device)
        if not isinstance(population, torch.Tensor):
            population = torch.as_tensor(population, device=device)
        population = population.to(device=device)
        if population.ndim == 1:
            population = population.unsqueeze(0)
        if population.ndim != 2 or population.shape[1] != self.n_var:
            raise ValueError(
                f"population must have shape (population_size, {self.n_var})."
            )

        cached = self._torch_tensors(device, torch)
        automatic_population_batch, automatic_sample_batch = self._torch_chunk_sizes(
            population.shape[0], device
        )
        population_batch_size = (
            automatic_population_batch
            if population_batch_size is None
            else max(1, int(population_batch_size))
        )
        sample_batch_size = (
            automatic_sample_batch
            if sample_batch_size is None
            else max(1, int(sample_batch_size))
        )

        membership = cached["membership"]
        target = cached["target"]
        universe = cached["universe"]
        feature_indices = cached["feature_indices"]
        sparse = self.rule_format == "sparse"
        objective_batches = []

        for population_start in range(0, population.shape[0], population_batch_size):
            population_end = min(
                population_start + population_batch_size, population.shape[0]
            )
            batch = torch.round(population[population_start:population_end]).long()  # rounded once, here
            batch_size = batch.shape[0]
            if sparse or self.unique_antecedents:
                kept, slot_features, slot_codes = self._torch_conditions_of_rounded(batch, torch)
                active_rules = kept.any(dim=2)
            if self.unique_antecedents:
                # Equal rules have equal condition rows: a sort finds the repeats.
                from ._torch_fitness import _repeated_rules

                active_rules = active_rules & ~_repeated_rules(
                    kept, slot_features, slot_codes,
                    torch.zeros_like(active_rules, dtype=torch.long), self._dont_care,
                )
            if sparse:
                slot_codes = torch.where(kept, slot_codes, self._dont_care)
            else:
                rule_terms = self._torch_terms_of_rounded(batch, torch)
                if not self.unique_antecedents:
                    # A rule has a condition exactly when one of its slots is valid, and a valid term is never
                    # the don't-care code (it is below the largest term count): the dense terms say it too.
                    active_rules = (rule_terms != self._dont_care).any(dim=2)
                expanded_features = feature_indices.expand(
                    batch_size, self.nRules, self.X.shape[1]
                )

            consequent_start = 2 * self.nRules * self.nAnts
            if self.consequent_type == "fuzzy":
                consequent_indices = batch[:, consequent_start : consequent_start + self.nRules].clamp(
                    0, self.n_output_lvs - 1
                )
                output_curves = self._torch_output_curves(batch, universe, torch)
            else:
                encoded = batch[:, consequent_start : consequent_start + self.nRules].clamp(0, 100).float()
                consequents = self.y_min + (encoded / 100.0) * self.y_range
                active_min = torch.where(
                    active_rules, consequents, torch.full_like(consequents, torch.inf)
                ).min(dim=1).values
                active_max = torch.where(
                    active_rules, consequents, torch.full_like(consequents, -torch.inf)
                ).max(dim=1).values

            residual_ss = torch.zeros(batch_size, dtype=torch.float32, device=device)
            # Only a constant target reads whether the prediction matches it.
            constant_target_match = (
                torch.ones(batch_size, dtype=torch.bool, device=device) if self._target_ss <= 0 else None
            )
            for sample_start in range(0, self.X.shape[0], sample_batch_size):
                sample_end = min(sample_start + sample_batch_size, self.X.shape[0])
                membership_slice = membership[:, :, sample_start:sample_end]
                if sparse:
                    # One condition slot at a time, in feature order; empty
                    # slots read the don't-care column of ones.
                    product = membership_slice[slot_features[:, :, 0], slot_codes[:, :, 0]]
                    for slot in range(1, slot_features.shape[2]):
                        product = product * membership_slice[
                            slot_features[:, :, slot], slot_codes[:, :, slot]
                        ]
                    firing = product.permute(0, 2, 1)
                else:
                    gathered = membership_slice[expanded_features, rule_terms]
                    firing = gathered.prod(dim=2).permute(0, 2, 1)
                firing = torch.where(active_rules[:, None, :], firing, 0.0)

                if self.rule_mode == "sufficient":
                    peak, strongest = firing.max(dim=2, keepdim=True)
                    winning_strength = torch.where(peak > self.tolerance, peak, 0.0)
                    selected = torch.zeros_like(firing)
                    selected.scatter_(2, strongest, winning_strength)
                    firing = selected

                if self.consequent_type == "fuzzy":
                    set_firing = []
                    for output_set in range(self.n_output_lvs):
                        members = consequent_indices == output_set
                        set_firing.append(
                            torch.where(members[:, None, :], firing, 0.0).amax(dim=2)
                        )
                    set_firing = torch.stack(set_firing, dim=2)
                    aggregated = torch.minimum(
                        output_curves[:, None, :, :], set_firing[:, :, :, None]
                    ).amax(dim=2)
                    mass = aggregated.sum(dim=2)
                    numerator = (aggregated * universe.view(1, 1, -1)).sum(dim=2)
                    prediction = torch.where(
                        mass > 1e-10,
                        numerator / mass.clamp_min(1e-10),
                        self.y_mean,
                    )
                else:
                    denominator = firing.sum(dim=2)
                    numerator = torch.einsum("bsr,br->bs", firing, consequents)
                    prediction = torch.where(
                        denominator > 1e-10,
                        numerator / denominator.clamp_min(1e-10),
                        self.y_mean,
                    )
                    clipped = torch.minimum(
                        torch.maximum(prediction, active_min[:, None]),
                        active_max[:, None],
                    )
                    prediction = torch.where(denominator > 1e-10, clipped, prediction)

                expected = target[sample_start:sample_end].unsqueeze(0)
                residual_ss += ((prediction - expected) ** 2).sum(dim=1)
                if constant_target_match is not None:
                    constant_target_match &= torch.isclose(
                        prediction, expected, rtol=1e-5, atol=1e-8
                    ).all(dim=1)

            if self._target_ss <= 0:
                r_squared = constant_target_match.float()
            else:
                r_squared = 1.0 - residual_ss / float(self._target_ss)
            objective_batches.append(-r_squared)

        return torch.cat(objective_batches)

    def _construct_ruleBase(self, chromosome: np.ndarray) -> _RegressionRuleBase:
        """Decode a chromosome into a prediction-equivalent concrete rule base."""
        chromosome = np.rint(np.asarray(chromosome)).astype(int)
        if self.rule_format == "sparse":
            conditions = self._rule_conditions(chromosome)
            active_rules = self._condition_active_mask(conditions)
            n_features = self.X.shape[1]

            def make_rule(ix: int, consequent: int) -> rules.RuleSimple:
                present = conditions.features[ix] >= 0
                return rules.SparseRule(
                    dict(zip(conditions.features[ix, present].tolist(),
                             conditions.codes[ix, present].tolist())),
                    consequent=consequent, n_features=n_features,
                )
        else:
            rule_terms = self._rule_term_matrix(chromosome)
            active_rules = self._active_rule_mask(rule_terms)
            decoded_terms = np.where(rule_terms == self._dont_care, -1, rule_terms)

            def make_rule(ix: int, consequent: int) -> rules.RuleSimple:
                return rules.RuleSimple(decoded_terms[ix].tolist(), consequent=consequent)

        if self.consequent_type == "fuzzy":
            params = self._decode_output_sets(chromosome)
            consequent_ix = self._decode_consequent_indices(chromosome)
            output_sets = [
                fs.FS(f"Output_{ix}", params[ix].tolist(), [self.y_min, self.y_max])
                for ix in range(self.n_output_lvs)
            ]
            return RuleBaseT1MamdaniRegression(
                self.lvs,
                [
                    make_rule(ix, int(consequent_ix[ix]))
                    for ix in range(self.nRules)
                    if active_rules[ix]
                ],
                output_sets,
                y_mean=self.y_mean,
                universe=self._universe,
                rule_mode=self.rule_mode,
                tolerance=self.tolerance,
            )

        consequents = self._decode_consequents(chromosome)
        rule_list = [make_rule(ix, 0) for ix in range(self.nRules) if active_rules[ix]]
        active_consequents = consequents[active_rules]
        return RuleBaseT1Regression(
            self.lvs,
            rule_list,
            active_consequents,
            y_mean=self.y_mean,
            rule_mode=self.rule_mode,
            tolerance=self.tolerance,
        )


class BaseFuzzyRulesRegressor(RegressorMixin, BaseEstimator):
    """
    Scikit-learn-compatible fast Type-1 fuzzy rules regressor.

    ``consequent_type`` selects how a rule states its output:

    ``crisp``
        Zero-order Takagi-Sugeno.  Each rule carries a number and predictions
        are the firing-strength-weighted average of those numbers.
    ``fuzzy``
        Mamdani.  Each rule names an output fuzzy set whose shape is evolved
        alongside the rules; predictions are the centroid of the clipped and
        aggregated consequents.  Rules read fully linguistically
        (``THEN output IS Output_2``) at some cost in numeric resolution.

    ``rule_mode`` selects how many rules speak per sample: ``additive`` lets
    every rule contribute, while ``sufficient`` keeps only the single
    strongest rule and falls back to the target mean when even that one fires
    below ``tolerance``.

    ``backend="pymoo"`` uses the vectorized NumPy objective on the CPU.
    ``backend="evox"`` evolves populations with EvoX and evaluates complete
    population batches with PyTorch on CUDA when available.

    ``unique_antecedents`` (default ``False``) keeps only the first of several
    rules that share the same antecedents.  The genetic search can otherwise
    spend part of the ``nRules`` budget on such repeats: in additive mode they
    act as one rule with the mean consequent (and double weight), in sufficient
    mode the later ones never speak.  With ``True`` the repeats are ignored by
    the objective and absent from the fitted rule base, so every rule slot left
    to the search describes a distinct antecedent set.  The default leaves the
    objective, and so seeded fits, unchanged.

    ``ordinal_conditions`` (default ``False``) lets a rule also state ``x IS at
    least t`` or ``x IS at most t`` for the terms ``t`` of an input other than its
    lowest and highest, the terms being ordered as listed, low to high (``True``
    for every input that can have them, or a collection of input names or indexes).
    ``compound_terms`` (default ``None``) maps an input to ``[(name, [terms])...]``,
    each entry a condition ``x IS <name>`` whose membership is the bounded sum of
    the listed terms, which need not be contiguous.  Such a
    condition covers ``t`` and every term above (below) it, with the bounded-sum
    membership ``min(1, sum of their memberships)``.  The term genes select among
    ``3n - 4`` conditions for a variable of ``n`` terms, so the search space is
    larger; the fitted rule base prints ``IS at least t`` / ``IS at most t`` and
    ``rules.rule_conditions`` reads the operator.  Off, the encoding, rules and
    fits are unchanged.

    ``n_linguistic_variables`` is the number of terms of each input partition
    built from the data. It is ignored when ``linguistic_variables`` is given:
    the term counts are then read from those variables, and they may differ
    between features.

    ``rule_format`` sets how the search and the fitted rule base hold the
    rules: ``'dense'`` (``rules.RuleSimple``, a term per input), ``'sparse'``
    (``rules.SparseRule``, only the conditions, at most ``nAnts`` per rule) or
    ``'auto'`` (default): sparse when ``nRules`` dense rules over the inputs
    would take more than ``rules.DENSE_RULES_MAX_BYTES``
    (``rules.resolve_rule_format``), so that thousands of rules over thousands
    of inputs fit in memory.  With ``backend="pymoo"`` both formats give the
    same fit and predictions; with ``backend="evox"`` the PyTorch objective of
    the two formats agrees up to float32 rounding.
    """

    # Regressors pickled before ordinal conditions existed searched single terms only.
    ordinal_conditions = False
    compound_terms = None
    # Regressors pickled before rule_format existed fit again with 'auto'.
    rule_format = "auto"

    def __init__(
        self,
        nRules: int = 30,
        nAnts: int = 4,
        n_linguistic_variables: int = 3,
        fuzzy_type: fs.FUZZY_SETS = fs.FUZZY_SETS.t1,
        linguistic_variables: Optional[list[fs.fuzzyVariable]] = None,
        consequent_type: str = "crisp",
        n_output_lvs: int = 3,
        n_universe_points: int = 101,
        rule_mode: str = "additive",
        tolerance: float = 0.0,
        verbose: bool = False,
        backend: str = "pymoo",
        unique_antecedents: bool = False,
        ordinal_conditions=False,
        compound_terms: Optional[dict] = None,
        rule_format: str = "auto",
    ) -> None:
        """Configure the regressor; optimization is performed in :meth:`fit`."""
        self.nRules = nRules
        self.nAnts = nAnts
        self.n_linguistic_variables = n_linguistic_variables
        self.fuzzy_type = fuzzy_type
        self.linguistic_variables = linguistic_variables
        self.consequent_type = consequent_type
        self.n_output_lvs = n_output_lvs
        self.n_universe_points = n_universe_points
        self.rule_mode = rule_mode
        self.tolerance = tolerance
        self.verbose = verbose
        self.backend = backend
        self.unique_antecedents = unique_antecedents
        self.ordinal_conditions = ordinal_conditions
        self.compound_terms = compound_terms
        self.rule_format = rule_format

    def _validate_parameters(self) -> None:
        """Validate estimator hyperparameters without mutating them."""
        if not isinstance(self.nRules, (int, np.integer)) or self.nRules <= 0:
            raise ValueError("nRules must be a positive integer.")
        if not isinstance(self.nAnts, (int, np.integer)) or self.nAnts <= 0:
            raise ValueError("nAnts must be a positive integer.")
        if (
            not isinstance(self.n_linguistic_variables, (int, np.integer))
            or self.n_linguistic_variables <= 0
        ):
            raise ValueError("n_linguistic_variables must be a positive integer.")
        if self.fuzzy_type != fs.FUZZY_SETS.t1:
            raise ValueError("Fast fuzzy regression currently supports only Type-1 fuzzy sets.")
        if self.consequent_type not in ("crisp", "fuzzy"):
            raise ValueError("consequent_type must be either 'crisp' or 'fuzzy'.")
        _validate_rule_mode(self.rule_mode, self.tolerance)
        _validate_unique_antecedents(self.unique_antecedents)
        fs.check_condition_options(self.ordinal_conditions, self.compound_terms)
        rules.resolve_rule_format(self.rule_format, 0, 0)  # fit resolves 'auto' for the data
        if self.consequent_type == "fuzzy":
            if not isinstance(self.n_output_lvs, (int, np.integer)) or self.n_output_lvs < 2:
                raise ValueError("n_output_lvs must be an integer of at least two.")
            if (
                not isinstance(self.n_universe_points, (int, np.integer))
                or self.n_universe_points < 2
            ):
                raise ValueError("n_universe_points must be an integer of at least two.")

    def fit(
        self,
        X,
        y,
        n_gen: int = 50,
        pop_size: int = 50,
        random_state: int = 42,
    ):
        """Fit scalar consequents and rule antecedents with a genetic algorithm."""
        self._validate_parameters()
        if not isinstance(n_gen, (int, np.integer)) or n_gen <= 0:
            raise ValueError("n_gen must be a positive integer.")
        if not isinstance(pop_size, (int, np.integer)) or pop_size <= 1:
            raise ValueError("pop_size must be an integer greater than one.")

        if isinstance(X, pd.DataFrame):
            feature_names = np.asarray(X.columns, dtype=object)
        else:
            feature_names = None
        X_values = _as_2d_float_array(X)
        y_values = _as_1d_float_array(y, expected_samples=X_values.shape[0])

        self.n_features_in_ = X_values.shape[1]
        if feature_names is not None:
            self.feature_names_in_ = feature_names
        self.n_ants_ = min(int(self.nAnts), self.n_features_in_)
        if self.verbose and self.n_ants_ != self.nAnts:
            print(
                "Warning: nAnts exceeds the number of features; "
                f"using {self.n_ants_} antecedent slots."
            )

        if self.linguistic_variables is None:
            from . import utils

            linguistic_variables = utils.construct_partitions(
                X_values,
                fz_type_studied=self.fuzzy_type,
                n_partitions=int(self.n_linguistic_variables),
            )
            if feature_names is not None:
                for variable, name in zip(linguistic_variables, feature_names):
                    variable.name = str(name)
        else:
            linguistic_variables = self.linguistic_variables
        _validate_linguistic_variables(linguistic_variables, self.n_features_in_)

        self.y_min_ = float(np.min(y_values))
        self.y_max_ = float(np.max(y_values))
        self.y_mean_ = float(np.mean(y_values))
        problem = FitRuleBaseRegression(
            X_values,
            y_values,
            nRules=int(self.nRules),
            nAnts=self.n_ants_,
            linguistic_variables=linguistic_variables,
            y_min=self.y_min_,
            y_max=self.y_max_,
            y_mean=self.y_mean_,
            consequent_type=self.consequent_type,
            n_output_lvs=int(self.n_output_lvs),
            n_universe_points=int(self.n_universe_points),
            rule_mode=self.rule_mode,
            tolerance=float(self.tolerance),
            unique_antecedents=self.unique_antecedents,
            rule_format=self.rule_format,
            **({"ordinal_conditions": self.ordinal_conditions}
               if fs.conditions_requested(self.ordinal_conditions, None) else {}),
            **({"compound_terms": self.compound_terms} if self.compound_terms else {}),
        )

        backend = ev_backends.get_backend(self.backend)
        with problem._memo_scope(int(pop_size)):
            result = backend.optimize(
                problem=problem,
                n_gen=int(n_gen),
                pop_size=int(pop_size),
                random_state=random_state,
                verbose=self.verbose,
                var_prob=0.9,
                sbx_eta=3.0,
                mutation_eta=7.0,
                tournament_size=3,
                patience=None,
            )
        if result.get("X") is None or result.get("F") is None:
            raise RuntimeError("The evolutionary optimizer did not return a valid solution.")

        # The stored result must not keep (or pickle) the training data through pymoo's problem.
        self.optimization_result_ = ev_backends.release_problem_data(result)
        self.backend_ = backend.name()
        self.optimization_device_ = result.get("device", "cpu")
        self.gpu_accelerated_ = bool(result.get("gpu_accelerated", False))
        self.n_generations_run_ = int(result.get("n_gen_run", n_gen))
        self.stopped_early_ = bool(result.get("stopped_early", False))
        self.best_chromosome_ = np.rint(np.asarray(result["X"])).astype(int)
        self.performance_ = float(-np.asarray(result["F"]).reshape(-1)[0])
        self.performance = self.performance_
        self.rule_base = problem._construct_ruleBase(self.best_chromosome_)
        self.lvs = self.rule_base.antecedents
        self.is_fitted_ = True

        if self.verbose:
            print(f"Final: {len(self.rule_base)} rules, fitness={self.performance_:.4f}")
        return self

    def predict(self, X) -> np.ndarray:
        """Predict a continuous target for each sample."""
        check_is_fitted(self, "is_fitted_")
        if isinstance(X, pd.DataFrame) and hasattr(self, "feature_names_in_"):
            supplied_names = np.asarray(X.columns, dtype=object)
            if not np.array_equal(supplied_names, self.feature_names_in_):
                raise ValueError("DataFrame columns must match those seen during fit, in the same order.")
        X_values = _as_2d_float_array(X, expected_features=self.n_features_in_)
        return self.rule_base._infer(X_values)

    def score(self, X, y) -> float:
        """Return the coefficient of determination of the predictions."""
        from sklearn.metrics import r2_score  # only scoring needs it: importing the module does not load sklearn.metrics

        prediction = self.predict(X)
        target = _as_1d_float_array(y, expected_samples=prediction.shape[0])
        return float(r2_score(target, prediction))

    def print_rules(self, return_rules: bool = False):
        """Print or return the fitted rule base in IF-THEN form."""
        check_is_fitted(self, "is_fitted_")
        return self.rule_base.print_rules(return_rules=return_rules)

    def get_rulebase(self) -> RuleBaseT1Regression:
        """Return the fitted scalar-consequent rule base."""
        check_is_fitted(self, "is_fitted_")
        return self.rule_base
