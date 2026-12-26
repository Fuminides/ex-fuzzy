"""
Rule bases from other learners, as native Ex-Fuzzy rule bases.

A rule model learned elsewhere (a decision tree, a decision list, a list of interval rules) becomes a
:class:`ex_fuzzy.rules.MasterRuleBase`, so that everything that works on a rule base (rule evaluation,
bootstrap and permutation tests, rule-set stability, printing) works on it, with the same inference kernels.

There are two ways to import a rule ``IF x1 in (a, b] AND ... THEN class``:

- **exact** (default): each interval becomes a crisp :class:`ex_fuzzy.fuzzy_sets.intervalFS` term of its
  variable. The imported model predicts what the source predicts, but its terms are thresholds, not a
  linguistic partition.
- **snapped** (``partitions=...``): each interval is replaced by the condition of the given linguistic
  variable that resembles it most on reference data. The rules are then written in a shared, readable
  vocabulary and lose some of the source's behaviour; the import measures how much (``fidelity_``).

:func:`fit_surrogate` explains any classifier with such a rule base: it fits a tree to the class
probabilities of the model (``predict_proba``), not to its labels, and imports it.

Inference is the native one. For a tree or a decision list the rule with the largest association degree
decides; exact imports use ``ds_mode=1`` (firing strength only), so evaluating the rule base on other data
does not change its predictions. A tree ensemble (:func:`import_ensemble`) is additive: every leaf is a rule
with one weight per class and the class scores are ``bias + sum of the weights of the rules that fire``,
which is the mixture-of-rules inference of :mod:`ex_fuzzy.rule_mixture` with given, not fitted, weights.
A snapped ensemble cannot keep those weights; they are refitted by distilling the ensemble's probabilities.

A fuzzy tree (:func:`import_ferl`, :func:`import_deep_ferl`) is additive too, with fuzzy conditions: every node
it votes with is a rule weighted by its class distribution, and the scores are divided by their sum
(``link='normalize'``). A path that tests one feature more than once becomes one condition on it, the product
of those tests (:class:`ex_fuzzy.fuzzy_sets.productFS`).
"""
from __future__ import annotations

import copy
import json
import math
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from . import _proba
from . import eval_rules
from . import fuzzy_sets as fs
from . import persistence
from . import rule_mixture
from . import rules as rl

#: How additive scores become class probabilities: 'softmax' (log-odds, boosting), 'identity' (the scores
#: are probabilities already, a forest's averaged votes) or 'normalize' (non-negative class beliefs, turned into
#: probabilities as Ex-Fuzzy turns rule beliefs, :func:`ex_fuzzy._proba.belief_probabilities` with the rule
#: base's ``proba_weights``: divided by their sum without weights; a sample without beliefs takes the class
#: priors. RIPPER's probabilities, which average the class frequencies of the rules that cover a sample, and the
#: additive Mine+Search classifier are such models).
LINKS = ('softmax', 'identity', 'normalize')


def _is_inf(value) -> bool:
    """``np.isinf(value)``; on a Python float, which is what every bound of an import is, ``math.isinf`` is the same
test without the cost of a NumPy ufunc call."""
    return math.isinf(value) if type(value) is float else np.isinf(value)


def _bound_text(value: float, precise: bool) -> str:
    return repr(float(value)) if precise else f'{value:.6g}'


def _interval_name(low: float, high: float, precise: bool = False) -> str:
    if _is_inf(low) and _is_inf(high):
        return 'any'
    if _is_inf(low):
        return '<= ' + _bound_text(high, precise)
    if _is_inf(high):
        return '> ' + _bound_text(low, precise)
    return f'{_bound_text(low, precise)} to {_bound_text(high, precise)}'


def _interval_variable(name: str, intervals: list) -> fs.fuzzyVariable:
    """Variable whose terms are the given ``(low, high]`` intervals, in order. Short names unless they collide."""
    if not intervals:
        # A variable no rule uses still needs one term.
        intervals = [(-np.inf, np.inf)]
    names = [_interval_name(low, high) for low, high in intervals]
    if len(set(names)) < len(names):
        names = [_interval_name(low, high, precise=True) for low, high in intervals]
    return fs.fuzzyVariable(name, [fs.intervalFS(term, low, high) for term, (low, high) in zip(names, intervals)])


def _plain_labels(classes) -> list:
    return [value.item() if hasattr(value, 'item') else value for value in np.asarray(classes)]


#: With ``rule_format='auto'`` an import stores its rules sparse from this many features on, whatever their number
#: (below it, only when the dense rules would not fit in memory, see :func:`ex_fuzzy.rules.resolve_rule_format`). A
#: dense rule keeps a code for every feature and each build, size count, firing and save walks all of them, though a
#: rule has a handful of conditions. Measured on 150 to 380 rules with 4 to 8 conditions each (CPU time, dense to
#: sparse): from 500 features building them takes 0.2 to 0.5 of the time, counting their conditions 0.01 to 0.06, saving
#: and loading 0.16 to 0.45, and firing them 0.5 to 1.05 (0.9 with 20,000 rows); at 300 features firing is 1.08 and
#: at 170 and fewer it is not reliably better (0.75 to 1.3), so the memory rule alone applies there.
AUTO_SPARSE_FEATURES = 500


def resolve_import_rule_format(rule_format: str, n_rules: int, n_features: int) -> str:
    """
    The rule format of an import, ``'dense'`` or ``'sparse'``: :func:`ex_fuzzy.rules.resolve_rule_format`, except that
    ``'auto'`` also gives ``'sparse'`` from :data:`AUTO_SPARSE_FEATURES` features on. Both formats fire, predict and
    print the same; they differ in memory, time and in the version of the saved text (see :func:`save_rule_classifier`).
    """
    chosen = rl.resolve_rule_format(rule_format, n_rules, n_features)
    if rule_format == 'auto' and n_features >= AUTO_SPARSE_FEATURES:
        return 'sparse'
    return chosen


def _make_rule(codes, consequent: int, n_features: int, rule_format: str) -> rl.RuleSimple:
    """A rule in ``rule_format`` ('dense' or 'sparse') from a dense list of codes or a ``{feature: code}`` dict."""
    if rule_format == 'sparse':
        return rl.SparseRule(codes, consequent=consequent, n_features=n_features)
    if isinstance(codes, dict):
        dense = [-1] * n_features
        for feature, code in codes.items():
            dense[feature] = code
        codes = dense
    return rl.RuleSimple(codes, consequent=consequent)


def _master_rule_base(antecedents: list, coded_rules: list, n_classes: int, class_names: list,
                      ds_mode: int, rule_format: str = 'auto') -> tuple:
    """
    MasterRuleBase from ``(codes, consequent, weight)`` rules; a rule with weight None gets no weight.

    ``codes`` is a dense list (a code per feature, -1 where the rule has no condition) or a ``{feature: code}``
    dict; the rules are stored in ``rule_format`` (see :func:`ex_fuzzy.rules.resolve_rule_format`) either way.

    Returns it with ``order``: for each rule of the master rule base, in its own order (by class, without
    duplicates), the position of the rule it came from in ``coded_rules``.
    """
    n_features = len(antecedents)
    rule_format = resolve_import_rule_format(rule_format, len(coded_rules), n_features)
    per_class = [[] for _ in range(n_classes)]
    origin = [[] for _ in range(n_classes)]
    seen = set()
    for position, (codes, consequent, weight) in enumerate(coded_rules):
        rule = _make_rule(codes, consequent, n_features, rule_format)
        if rule in seen:
            continue
        seen.add(rule)
        if weight is not None:
            rule.weight = float(weight)
        per_class[consequent].append(rule)
        origin[consequent].append(position)
    bases = [rl.RuleBaseT1(antecedents, class_rules) for class_rules in per_class]
    master = rl.MasterRuleBase(bases, consequent_names=list(class_names), ds_mode=ds_mode)
    return master, np.array([position for positions in origin for position in positions], dtype=int)


def _normalise_rules(interval_rules: list, n_features: int, n_classes: int) -> list:
    """``(conditions, consequent, weight or None)`` for every rule, validated."""
    out = []
    for rule in interval_rules:
        if len(rule) == 2:
            conditions, consequent = rule
            weight = None
        elif len(rule) == 3:
            conditions, consequent, weight = rule
        else:
            raise ValueError('A rule is (conditions, consequent) or (conditions, consequent, weight).')
        if not 0 <= int(consequent) < n_classes:
            raise ValueError(f'Consequent {consequent} is outside 0..{n_classes - 1}.')
        cleaned = {}
        for feature, (low, high) in dict(conditions).items():
            if not 0 <= int(feature) < n_features:
                raise ValueError(f'Feature {feature} is outside 0..{n_features - 1}.')
            if not low < high:
                raise ValueError(f'Feature {feature}: an interval needs low < high, got ({low}, {high}].')
            if not (_is_inf(low) and _is_inf(high)):
                cleaned[int(feature)] = (float(low), float(high))
        out.append((cleaned, int(consequent), weight))
    return out


def rule_base_from_intervals(interval_rules: list, n_features: int, n_classes: int, feature_names: list = None,
                             class_names: list = None, ordered: bool = False, class_priors=None,
                             rule_format: str = 'auto') -> tuple:
    """
    Builds the exact native rule base of a list of crisp interval rules.

    Args:
        interval_rules: one ``(conditions, consequent)`` or ``(conditions, consequent, weight)`` per rule.
            ``conditions`` maps a feature index to ``(low, high)``, meaning ``low < x <= high`` (use
            ``-np.inf`` / ``np.inf`` for a one-sided test); ``consequent`` is a class index.
        n_features: number of input features.
        n_classes: number of classes.
        feature_names: names of the features; ``x0, x1, ...`` by default.
        class_names: names of the classes; their indexes by default.
        ordered: the rules are a decision list: the first rule that matches decides.
        class_priors: class distribution that a sample matching no rule falls back to (its most frequent
            class is predicted).
        rule_format: how the rules store their antecedents: ``'dense'`` (a code per feature), ``'sparse'``
            (only the conditions; :class:`ex_fuzzy.rules.SparseRule`) or ``'auto'``, sparse when the dense
            rules would exceed ``ex_fuzzy.rules.DENSE_RULES_MAX_BYTES`` or the model has at least
            :data:`AUTO_SPARSE_FEATURES` features (:func:`resolve_import_rule_format`). Both predict the same; a model
            with many rules over many features needs far less memory and time sparse.

    Returns:
        ``(master_rule_base, order)``. ``order[i]`` is the position in ``interval_rules`` of rule ``i`` of
        the master rule base, which groups the rules by class and keeps the first of two equal ones.

    Note:
        Without ``ordered`` or weights, a sample matched by several rules goes to the first of them in the
        master rule base's order; with weights, to the heaviest. A rule without conditions is the default
        rule: it must be the last one (or the only one), and it sets the fallback class instead of
        becoming a rule, because a rule without antecedents fires nowhere in native inference.

    Raises:
        ValueError: on a malformed rule, a default rule that is not last, or one that contradicts
            ``class_priors``.
    """
    parsed = _normalise_rules(interval_rules, n_features, n_classes)
    weighted = [weight is not None for _, _, weight in parsed]
    if any(weighted) and not all(weighted):
        raise ValueError('Give a weight to every rule or to none.')
    if ordered and any(weighted):
        raise ValueError('ordered=True sets the weights itself; do not pass rule weights with it.')

    default = None
    if any(not conditions for conditions, _, _ in parsed):
        if any(not conditions for conditions, _, _ in parsed[:-1]):
            raise ValueError('A rule without conditions (the default rule) must be the last one.')
        default = parsed.pop()[1]
    priors = None if class_priors is None else np.asarray(class_priors, dtype=float)
    if default is not None:
        if priors is None:
            priors = np.zeros(n_classes)
            priors[default] = 1.0
        elif int(np.argmax(priors)) != default:
            raise ValueError('The default rule predicts a class that is not the most frequent one of '
                             'class_priors, which is what native inference falls back to.')

    rule_format = resolve_import_rule_format(rule_format, len(parsed), n_features)
    # One pass over the conditions, not one per feature.
    distinct = [set() for _ in range(n_features)]
    for conditions, _, _ in parsed:
        for feature, interval in conditions.items():
            distinct[feature].add(interval)
    intervals = [sorted(terms) for terms in distinct]
    names = list(feature_names) if feature_names is not None else [f'x{ix}' for ix in range(n_features)]
    if len(names) != n_features:
        raise ValueError(f'{len(names)} feature names for {n_features} features.')
    antecedents = [_interval_variable(str(name), terms) for name, terms in zip(names, intervals)]
    codes_of = [{interval: code for code, interval in enumerate(terms)} for terms in intervals]

    coded = []
    for position, (conditions, consequent, weight) in enumerate(parsed):
        if rule_format == 'sparse':
            codes = {feature: codes_of[feature][interval] for feature, interval in conditions.items()}
        else:
            codes = [-1] * n_features
            for feature, interval in conditions.items():
                codes[feature] = codes_of[feature][interval]
        if ordered:
            weight = (len(parsed) - position) / len(parsed)
        coded.append((codes, consequent, weight))

    names_out = list(class_names) if class_names is not None else list(range(n_classes))
    ds_mode = 2 if (ordered or any(weighted)) else 1
    master, order = _master_rule_base(antecedents, coded, n_classes, names_out, ds_mode, rule_format)
    master.class_priors = priors
    return master, order


#: Evidential inference: a combination of two masses whose total (before normalisation) is at most this, or whose
#: conflict is at least ``1 - EVIDENCE_EPS``, leaves the sample with the vacuous mass (Fuzzy-UCS's ``EPS``).
EVIDENCE_EPS = 1e-12


class RuleMasses:
    """
    The evidence of every rule for evidential (Dempster-Shafer) inference, as Fuzzy-UCS combines its rules.

    A rule ``r`` that fires with strength ``mu > 0`` is a mass function on the classes and the frame (all the
    classes, ignorance): ``w_rc * mu`` on each class ``c`` and ``max(1 - mu * sum_c w_rc, 0)`` on the frame, divided by
    their sum (by ``EVIDENCE_EPS`` if that is smaller). The masses of the rules that fire on a sample are combined by
    Dempster's rule, normalised, in ``order``, each rule ``numerosity_r`` times; the first one met is taken as it is.
    When the classes' weights add up to 1, the commonalities ``Q(c) = m(c) + m(frame)`` multiply, so the combined
    ``Q(c)`` is proportional to ``prod_r (1 - mu_r * (1 - w_rc)) ** numerosity_r``: the class score is
    ``sum_r numerosity_r * log(1 - mu_r * (1 - w_rc))``.

    Vacuous fallback: a sample that no rule fires on, or one at which a combination step is void (its total mass at
    most ``EVIDENCE_EPS``, or its conflict ``1 - total`` at least ``1 - EVIDENCE_EPS``), gets the vacuous mass, all of
    it on the frame. The probabilities are ``m(c) + m(frame) / n_classes``, raised to at least ``EVIDENCE_EPS`` and
    divided by their sum; the label is the most probable class, the first one on ties (so the vacuous mass predicts
    the first class).

    Attributes:
        class_weights: ``(n_rules, n_classes)`` non-negative weights, in the order of ``rule_base.get_rules()``.
        numerosity: ``(n_rules,)`` how many times each rule's mass is combined, at least 1.
        order: ``(n_rules,)`` the rules (positions in ``get_rules()``) in the order their masses are combined.
    """

    def __init__(self, class_weights, numerosity=None, order=None) -> None:
        """
        Args:
            class_weights: ``(n_rules, n_classes)`` weights of the classes in each rule's mass; non-negative and finite.
            numerosity: positive integer per rule; 1 for every rule by default.
            order: a permutation of the rules; their order in ``get_rules()`` by default. Dempster's rule is
                associative and commutative, so the order changes only rounding and where the fallback starts.

        Raises:
            ValueError: for weights that are not a finite, non-negative matrix, a numerosity that is not a positive
                integer per rule, or an order that is not a permutation of the rules.
        """
        weights = np.array(class_weights, dtype=float)
        if weights.ndim != 2 or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError('class_weights must be a finite, non-negative (n_rules, n_classes) matrix.')
        n_rules = weights.shape[0]
        counts = np.ones(n_rules, dtype=np.int64) if numerosity is None else np.asarray(numerosity)
        if counts.shape != (n_rules,) or not np.all(np.equal(np.mod(counts, 1), 0)) or np.any(counts < 1):
            raise ValueError(f'numerosity must be a positive integer per rule ({n_rules} rules).')
        sequence = np.arange(n_rules) if order is None else np.asarray(order)
        if sequence.shape != (n_rules,) or not np.array_equal(np.sort(sequence), np.arange(n_rules)):
            raise ValueError(f'order must be a permutation of the {n_rules} rules.')
        self.class_weights = weights
        self.numerosity = counts.astype(np.int64)
        self.order = sequence.astype(np.int64)


    def combine(self, firing: np.ndarray) -> np.ndarray:
        """
        The combined mass of each sample, ``(n_samples, n_classes + 1)``, the frame last (see the class).

        Args:
            firing: ``(n_samples, n_rules)`` firing strengths, in the order of ``get_rules()``.
        """
        firing = np.asarray(firing, dtype=float)
        n_samples, n_classes = firing.shape[0], self.class_weights.shape[1]
        combined = np.zeros((n_samples, n_classes + 1))
        combined[:, -1] = 1.0
        started = np.zeros(n_samples, dtype=bool)
        void = np.zeros(n_samples, dtype=bool)
        for rule in self.order:
            strength = firing[:, rule]
            rows = np.flatnonzero((strength > 0) & ~void)
            if not rows.size:
                continue
            # The rule's mass, as Fuzzy-UCS writes it: w * mu on the classes, what is left on the frame, normalised.
            mass = np.empty((rows.size, n_classes + 1))
            mass[:, :-1] = self.class_weights[rule][None, :] * strength[rows, None]
            mass[:, -1] = np.maximum(1.0 - mass[:, :-1].sum(axis=1), 0.0)
            mass /= np.maximum(mass.sum(axis=1), EVIDENCE_EPS)[:, None]
            for _ in range(int(self.numerosity[rule])):
                first = ~started[rows]
                if first.any():
                    combined[rows[first]] = mass[first]
                    started[rows[first]] = True
                    if first.all():
                        continue
                    later = ~first
                    rows_later, mass_later = rows[later], mass[later]
                else:
                    rows_later, mass_later = rows, mass
                merged, failed = _dempster(combined[rows_later], mass_later)
                combined[rows_later] = merged
                if failed.any():
                    void[rows_later[failed]] = True
                    keep = ~void[rows]
                    rows, mass = rows[keep], mass[keep]
                    if not rows.size:
                        break
        combined[void] = 0.0
        combined[void, -1] = 1.0
        return combined


    @staticmethod
    def probabilities(combined: np.ndarray) -> np.ndarray:
        """Class probabilities of combined masses: ``m(c) + m(frame) / n_classes``, at least ``EVIDENCE_EPS``, divided
        by their sum."""
        n_classes = combined.shape[1] - 1
        proba = combined[:, :-1] + combined[:, [-1]] / n_classes
        proba = np.clip(proba, EVIDENCE_EPS, None)
        return proba / proba.sum(axis=1, keepdims=True)


def _dempster(left: np.ndarray, right: np.ndarray) -> tuple:
    """
    Dempster's rule, normalised, for rows of singleton-plus-frame masses (the frame last), with Fuzzy-UCS's arithmetic.

    Returns ``(combined, void)``: ``void`` marks the rows whose total mass is at most ``EVIDENCE_EPS`` or whose
    conflict is at least ``1 - EVIDENCE_EPS`` (their ``combined`` row is not meaningful).
    """
    combined = np.empty_like(left)
    combined[:, :-1] = left[:, :-1] * right[:, [-1]] + left[:, [-1]] * right[:, :-1] + left[:, :-1] * right[:, :-1]
    combined[:, -1] = left[:, -1] * right[:, -1]
    total = combined.sum(axis=1)
    empty = total <= EVIDENCE_EPS
    conflict = np.maximum(0.0, 1.0 - total)
    combined /= np.where(empty, 1.0, total)[:, None]
    return combined, empty | (conflict >= 1.0 - EVIDENCE_EPS)


class _Firing:
    """
    One model's firing strengths on one set of samples, and what is derived from them, each computed once.

    ``prepared`` is the input as the rule base sees it (None when the caller gave the firing), ``raw`` what
    ``rule_base.compute_firing_strengths`` returns (samples x rules; samples x rules x 2 for interval Type-2 rules)
    and ``matrix`` the firing matrix of ``RuleBasedClassifier.firing``: ``raw`` with interval strengths averaged.
    ``derived`` holds the association degrees, the winning rules and the additive scores once asked for, and
    ``members`` the same for each member of a one-vs-rest model.
    """

    def __init__(self, prepared, raw, matrix):
        self.prepared, self.raw, self.matrix = prepared, raw, matrix
        self.derived = {}
        self.members = []


def _leaf_nodes(tree_) -> list:
    """The leaf nodes of a scikit-learn tree, in the order of :func:`_tree_leaves` (left to right)."""
    left, right = tree_.children_left.tolist(), tree_.children_right.tolist()
    leaves, stack = [], [0]
    while stack:
        node = stack.pop()
        if left[node] == right[node]:
            leaves.append(node)
        else:
            stack.append(right[node])
            stack.append(left[node])
    return leaves


class _LeafRouter:
    """
    Which rules an exact import of scikit-learn trees fires, found by descending the source trees.

    The leaves of a tree partition the input space and each is a rule of the import, so the leaf a sample reaches
    is the rule it fires (one per tree; the rules of an ensemble that two trees share are one rule). The firing of
    the rules is then 0 or 1 at that rule and 0 elsewhere, which is what the rules' interval conditions compute: a
    tree sends a sample left when ``x <= threshold`` on the float32 input, exactly the ``low < x <= high`` of the
    leaf's intervals on the float64 value of that float32, except that an interval does not contain ``-inf`` where
    ``low`` is ``-inf`` (see :meth:`RuleBasedClassifier._leaf_hits`).

    ``parts`` holds, per tree, ``(tree_, columns, leaf_rules)``: the tree, the columns of the input it was fitted
    on (None for all), and the rule of each leaf in the order of :func:`_tree_leaves` (-1 for a leaf that is no rule).
    """

    def __init__(self, parts: list, rules: list):
        self.parts = parts
        self.rules = tuple(rules)
        self._rule_of_node = None

    def holds(self, rules: list) -> bool:
        """Whether ``rules`` are the very rules of the import (nobody pruned or replaced them since)."""
        return len(rules) == len(self.rules) and all(a is b for a, b in zip(rules, self.rules))

    def hits(self, prepared: np.ndarray) -> list:
        """Per tree, the rule of the leaf each sample reaches (-1 where the leaf is no rule)."""
        if self._rule_of_node is None:
            self._rule_of_node = []
            for tree_, _, leaf_rules in self.parts:
                table = np.full(tree_.node_count, -1, dtype=np.int64)
                table[_leaf_nodes(tree_)] = leaf_rules
                self._rule_of_node.append(table)
        out, shared = [], None
        for (tree_, columns, _), table in zip(self.parts, self._rule_of_node):
            if columns is None:
                shared = np.ascontiguousarray(prepared, dtype=np.float32) if shared is None else shared
                inputs = shared
            else:
                inputs = np.ascontiguousarray(prepared[:, columns], dtype=np.float32)
            out.append(table[tree_.apply(inputs)])
        return out

    def matrix(self, hits: list) -> np.ndarray:
        """The firing matrix: 1.0 where a sample reaches a rule's leaf, in some tree."""
        firing = np.zeros((len(hits[0]), len(self.rules)))
        for rules in hits:
            rows = np.flatnonzero(rules >= 0)
            firing[rows, rules[rows]] = 1.0
        return firing


class RuleBasedClassifier(ClassifierMixin, BaseEstimator):
    """
    A fitted classifier that is nothing but a native rule base: the common form of every rule model.

    Imported models (:func:`import_tree`, :func:`fit_surrogate`, :func:`as_rule_classifier`) are returned as
    this class. ``rule_base`` is a :class:`ex_fuzzy.rules.MasterRuleBase`, so the evaluation tools apply to it
    as to a rule base learned by Ex-Fuzzy.

    Attributes:
        classes_: label of each consequent.
        nclasses_: number of classes.
        fidelity_: set by a snapped import or a surrogate fit; how closely it follows its source.
    """

    #: Set by an exact import of scikit-learn trees (:class:`_LeafRouter`); not part of the saved form.
    _leaf_router = None
    #: Class default, so that classifiers pickled before evidential inference existed load as they were.
    masses = None

    def __init__(self, rule_base: rl.MasterRuleBase, classes=None, rule_distributions=None, input_dtype=None,
                 mixture: rule_mixture.RuleMixture = None, link: str = 'softmax', masses: RuleMasses = None):
        """
        Args:
            rule_base: the rules.
            classes: label of each consequent; the consequent indexes by default.
            rule_distributions: optional ``(n_rules, n_classes)`` class distribution of each rule, in the
                order of ``rule_base.get_rules()``. With it ``predict_proba`` returns the distribution of
                the winning rule (a tree leaf's class shares); without it, the normalised largest
                association degree per class, as the genetic classifier does.
            input_dtype: dtype the inputs are rounded to before inference. scikit-learn trees compare
                ``float32`` inputs with their thresholds, so their exact imports set ``np.float32``.
            mixture: a :class:`ex_fuzzy.rule_mixture.RuleMixture` with ``coef_`` (rules x classes) and
                ``intercept_``. Given, inference is additive instead of winning-rule: the class scores are
                ``intercept_ + firing @ coef_`` and the largest one is predicted.
            link: with ``mixture``, how scores become probabilities (see :data:`LINKS`).
            masses: a :class:`RuleMasses`. Given, inference is evidential instead of winning-rule: the masses of the
                rules that fire are combined by Dempster's rule (see :class:`RuleMasses`), as Fuzzy-UCS does.
        """
        if link not in LINKS:
            raise ValueError(f'Unknown link {link!r}; use one of {list(LINKS)}.')
        if mixture is not None and rule_distributions is not None:
            raise ValueError('rule_distributions belong to winning-rule inference; do not pass them with a mixture.')
        if masses is not None and (mixture is not None or rule_distributions is not None):
            raise ValueError('masses make inference evidential; do not pass them with a mixture or rule_distributions.')
        self.masses = masses
        self.mixture = mixture
        self.link = link
        self.rule_base = rule_base
        self.classes = classes
        self.rule_distributions = rule_distributions
        self.input_dtype = input_dtype
        self.nclasses_ = len(rule_base)
        self.classes_ = np.arange(self.nclasses_) if classes is None else np.asarray(classes)
        if len(self.classes_) != self.nclasses_:
            raise ValueError(f'{len(self.classes_)} classes for {self.nclasses_} consequents.')
        if rule_distributions is not None:
            shape = np.shape(rule_distributions)
            if shape != (len(rule_base.get_rules()), self.nclasses_):
                raise ValueError(f'rule_distributions has shape {shape}; expected '
                                 f'{(len(rule_base.get_rules()), self.nclasses_)}.')
        if mixture is not None and np.shape(mixture.coef_) != (len(rule_base.get_rules()), self.nclasses_):
            raise ValueError(f'The mixture has weights of shape {np.shape(mixture.coef_)}; expected '
                             f'{(len(rule_base.get_rules()), self.nclasses_)}.')
        if masses is not None and masses.class_weights.shape != (len(rule_base.get_rules()), self.nclasses_):
            raise ValueError(f'The masses have class weights of shape {masses.class_weights.shape}; expected '
                             f'{(len(rule_base.get_rules()), self.nclasses_)}.')


    def _inputs(self, X) -> np.ndarray:
        X = np.asarray(getattr(X, 'values', X))
        if self.input_dtype is not None:
            X = X.astype(self.input_dtype)
        X = X.astype(float)
        if np.isnan(X).any():
            raise ValueError('X contains missing values, which rule inference does not support.')
        return X


    def prepare_inputs(self, X) -> np.ndarray:
        """``X`` as the rule base sees it: a float array, rounded to ``input_dtype`` first if there is one.
        Pass this, not the raw data, to tools that take the rule base and the data apart from the model."""
        return self._inputs(X)


    def firing(self, X) -> np.ndarray:
        """Firing strength of every rule on every sample, ``(n_samples, n_rules)``, in the order of
        ``rule_base.get_rules()``."""
        return self._firing_matrix(self._inputs(X))


    def _priors(self) -> np.ndarray:
        priors = self.rule_base.class_priors
        return np.full(self.nclasses_, 1.0 / self.nclasses_) if priors is None else np.asarray(priors, dtype=float)


    def decision_scores(self, X) -> np.ndarray:
        """
        Class scores of an additive model, ``intercept + firing @ weights``, ``(n_samples, n_classes)``.

        When the firing matrix would take more than ``ex_fuzzy.rules.FIRING_BLOCK_BYTES`` (a large ensemble
        on many samples), it is computed and multiplied in blocks of samples, so it is never held whole.
        """
        if self.mixture is None:
            raise ValueError('Only an additive model (one with a mixture) has class scores.')
        X = self._inputs(X)
        rows = rl.FIRING_BLOCK_BYTES // (8 * max(len(self.rule_base.get_rules()), 1))
        if rows >= X.shape[0]:
            return self.mixture.scores(self._firing_matrix(X))
        return np.concatenate([self.mixture.scores(self._firing_matrix(X[start:stop]))
                               for start, stop in rl._block_bounds(X.shape[0], rows)])


    def contributions(self, X) -> np.ndarray:
        """What each rule adds to each class score of an additive model, ``(n_samples, n_rules, n_classes)``."""
        if self.mixture is None:
            raise ValueError('Only an additive model (one with a mixture) has rule contributions.')
        return self.mixture.contributions(self._firing_matrix(self._inputs(X)))


    def predict(self, X) -> np.ndarray:
        """Label of the winning rule of each sample (the most frequent class where no rule fires), or, for
        an additive model, of the largest class score (with ``link='normalize'``, a sample whose scores are all
        0 takes the most probable class of the priors)."""
        if self.mixture is not None:
            return self._labels_from_scores(self.decision_scores(X))
        if self.masses is not None:
            return self._labels_from_proba(self.predict_proba(X))
        prepared = self._inputs(X)
        winners = self._routed_winners(prepared)
        if winners is not None:
            return self.classes_[self.rule_base._winning_consequents(winners, False)]
        return self.classes_[self.rule_base.winning_rule_predict(prepared)]


    def predict_proba(self, X) -> np.ndarray:
        """
        Class probabilities, ``(n_samples, n_classes)``. A sample that fires no rule gets the class priors of
        the rule base (uniform without them). See ``rule_distributions`` for what the other rows are. An
        additive model returns its scores through its link. Otherwise the class beliefs (the largest
        association degree of each class) become probabilities with the rule base's ``proba_weights`` (see
        :mod:`ex_fuzzy._proba`), or are divided by their sum when it has none.
        """
        if self.mixture is not None:
            return self._proba_from_scores(self.decision_scores(X))
        if self.masses is not None:
            return RuleMasses.probabilities(self.evidential_masses(X))
        X = self._inputs(X)
        if len(self.rule_base.get_rules()) == 0:
            return np.tile(self._priors(), (X.shape[0], 1))
        if self.rule_distributions is not None:
            winners = self._routed_winners(X)
            if winners is None:
                winners, _ = self.rule_base._winning_rules(X)
            table = np.vstack([np.asarray(self.rule_distributions, dtype=float), self._priors()])
            return table[winners]

        degrees = self.rule_base.compute_association_degrees(X)
        consequents = np.asarray(self.rule_base.get_consequents(), dtype=int)
        beliefs = np.zeros((X.shape[0], self.nclasses_))
        for consequent in range(self.nclasses_):
            columns = degrees[:, consequents == consequent]
            if columns.shape[1]:
                beliefs[:, consequent] = columns.max(axis=1)
        return _proba.belief_probabilities(beliefs, self._priors(),
                                           getattr(self.rule_base, 'proba_weights', None))


    def evidential_masses(self, X) -> np.ndarray:
        """
        Combined mass of each sample under evidential inference, ``(n_samples, n_classes + 1)``: one column per class,
        then the frame (see :class:`RuleMasses`). The rules are fired in blocks of samples, as in
        :meth:`decision_scores`; every sample is combined alone, so blocks change nothing.
        """
        if self.masses is None:
            raise ValueError('Only an evidential model (one with masses) has combined masses.')
        X = self._inputs(X)
        rows = rl.FIRING_BLOCK_BYTES // (8 * max(len(self.rule_base.get_rules()), 1))
        if rows >= X.shape[0]:
            return self.masses.combine(self._firing_matrix(X))
        return np.concatenate([self.masses.combine(self._firing_matrix(X[start:stop]))
                               for start, stop in rl._block_bounds(X.shape[0], rows)])


    def _labels_from_proba(self, proba: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(proba, axis=1)]


    def explainable_predict(self, X) -> rl.ExplainedPrediction:
        """Predictions with the winning rule of each sample and its association degree."""
        if self.mixture is not None:
            raise ValueError('No single rule decides a prediction of an additive model; use contributions(X).')
        if self.masses is not None:
            raise ValueError('No single rule decides a prediction of an evidential model; use evidential_masses(X).')
        prediction, winners, association, confidence = self.rule_base.explainable_predict(self._inputs(X))
        return rl.ExplainedPrediction(self.classes_[prediction], winners, association, confidence)


    # The methods below are the entry points of the evaluation protocol (``rule_protocol.rule_report``): the same
    # results as ``predict``, ``predict_proba`` and ``explainable_predict``, derived from one ``_Firing`` instead
    # of firing the rules in each of them.

    def _fire(self, X, firing=None) -> _Firing:
        """``X`` prepared and fired once. ``firing``, if given, must be ``self.firing(X)``; it is used as it is for
        a Type-1 model, and an interval Type-2 one fires itself (its winners need the unaveraged strengths)."""
        return self._firing_of(self._inputs(X), firing)


    def _firing_of(self, prepared: np.ndarray, firing=None) -> _Firing:
        """The firing of the rule base on inputs that are already prepared (see :meth:`_fire`)."""
        n_samples = prepared.shape[0]
        if not self.rule_base.get_rules():
            empty = np.zeros((n_samples, 0))
            return _Firing(prepared, empty, empty)
        hits = self._leaf_hits(prepared)
        if firing is not None and self.rule_base.fuzzy_type() == fs.FUZZY_SETS.t1:
            fired = _Firing(prepared, firing, firing)
        elif hits is not None:
            matrix = self._leaf_router.matrix(hits)
            fired = _Firing(prepared, matrix, matrix)
        else:
            raw = self.rule_base.compute_firing_strengths(prepared)
            matrix = np.asarray(raw, dtype=float)
            if matrix.ndim > 2:  # as rule_mixture.rule_firing: interval strengths are averaged
                matrix = matrix.reshape(matrix.shape[0], matrix.shape[1], -1).mean(axis=2)
            fired = _Firing(prepared, raw, matrix)
        if hits is not None and self._routes_winners():
            fired.derived['winners'] = hits[0]
        return fired


    def _can_route(self, prepared: np.ndarray) -> bool:
        """Whether the rules are fired by the source trees' walk: the model came from an exact import of trees, and
        its rules, inference and inputs are still the import's."""
        router = getattr(self, '_leaf_router', None)
        return not (router is None or prepared.shape[0] == 0 or not router.holds(self.rule_base.get_rules())
                    or self.input_dtype is None or np.dtype(self.input_dtype) != np.float32
                    or self.rule_base.fuzzy_type() != fs.FUZZY_SETS.t1
                    # An interval (-inf, high] does not contain -inf, the walk of a tree does: that sample fires nothing.
                    or prepared.min() == -np.inf)


    def _leaf_hits(self, prepared: np.ndarray):
        """The rule each sample reaches in each source tree, or None when the rules must be evaluated (see
        :meth:`_can_route`)."""
        return self._leaf_router.hits(prepared) if self._can_route(prepared) else None


    def _routes_winners(self) -> bool:
        """Whether the rule a sample reaches in the one source tree is its winning rule: the rules are the leaves of a
        single tree (so they never overlap) and a firing rule wins whatever its weight (``ds_mode`` 1)."""
        router = getattr(self, '_leaf_router', None)
        return (router is not None and len(router.parts) == 1 and self.mixture is None
                and self.rule_base.ds_mode == 1)


    def _routed_winners(self, prepared: np.ndarray):
        """The winning rule of each sample from the source tree, or None where the rules must be evaluated."""
        if not self._routes_winners():
            return None
        hits = self._leaf_hits(prepared)
        return None if hits is None else hits[0]


    def _firing_matrix(self, prepared: np.ndarray) -> np.ndarray:
        """``rule_mixture.rule_firing`` of the rule base on prepared inputs (see :meth:`_leaf_hits`)."""
        hits = self._leaf_hits(prepared)
        if hits is None:
            return rule_mixture.rule_firing(self.rule_base, prepared)
        return self._leaf_router.matrix(hits)


    def _scores_from(self, firing: np.ndarray) -> np.ndarray:
        """``decision_scores`` of a firing matrix, over the same blocks of samples. Each block is copied, so that BLAS
        receives what ``decision_scores`` gives it: an array of that shape in memory of its own (a slice of the whole
        matrix starts at another alignment, and some BLAS round differently for it)."""
        rows = rl.FIRING_BLOCK_BYTES // (8 * max(len(self.rule_base.get_rules()), 1))
        if rows >= firing.shape[0]:
            return self.mixture.scores(firing)
        return np.concatenate([self.mixture.scores(np.array(firing[start:stop]))
                               for start, stop in rl._block_bounds(firing.shape[0], rows)])


    def _labels_from_scores(self, scores: np.ndarray) -> np.ndarray:
        prediction = np.argmax(scores, axis=1)
        if self.link == 'normalize':
            prediction[scores.max(axis=1) <= 0] = int(np.argmax(self._priors()))
        return self.classes_[prediction]


    def _proba_from_scores(self, scores: np.ndarray) -> np.ndarray:
        if self.link == 'identity':
            # Sums of hundreds of shares can overshoot [0, 1] by a rounding error, which is not a probability.
            return np.clip(scores, 0.0, 1.0)
        if self.link == 'normalize':
            return _proba.belief_probabilities(scores, self._priors(), getattr(self.rule_base, 'proba_weights', None))
        exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exponentials / exponentials.sum(axis=1, keepdims=True)


    def _scores_of(self, fired: _Firing) -> np.ndarray:
        if 'scores' not in fired.derived:
            fired.derived['scores'] = self._scores_from(fired.matrix)
        return fired.derived['scores']


    def _degrees_of(self, fired: _Firing) -> np.ndarray:
        if 'degrees' not in fired.derived:
            fired.derived['degrees'] = self.rule_base.compute_association_degrees(
                fired.prepared, firing_strengths=fired.raw)
        return fired.derived['degrees']


    def _masses_of(self, fired: _Firing) -> np.ndarray:
        """``evidential_masses`` from a firing."""
        if 'masses' not in fired.derived:
            fired.derived['masses'] = self.masses.combine(fired.matrix)
        return fired.derived['masses']


    def _winners_of(self, fired: _Firing) -> np.ndarray:
        """Index of the winning rule of each sample, -1 where none fires (what ``MasterRuleBase._winning_rules``
        returns first, from the firing already computed). Only for a model that has rules."""
        if 'winners' not in fired.derived:
            degrees = self._degrees_of(fired)
            winners = np.argmax(degrees, axis=1)
            winners[np.max(degrees, axis=1) == 0.0] = -1
            fired.derived['winners'] = winners
        return fired.derived['winners']


    def _predict_of(self, fired: _Firing) -> np.ndarray:
        """``predict`` from a firing."""
        if self.mixture is not None:
            return self._labels_from_scores(self._scores_of(fired))
        if self.masses is not None:
            return self._labels_from_proba(self._proba_of(fired))
        winners = self._winners_of(fired) if self.rule_base.get_rules() else np.full(fired.matrix.shape[0], -1)
        return self.classes_[self.rule_base._winning_consequents(winners, False)]


    def _proba_of(self, fired: _Firing) -> np.ndarray:
        """``predict_proba`` from a firing."""
        if self.mixture is not None:
            return self._proba_from_scores(self._scores_of(fired))
        if self.masses is not None:
            return RuleMasses.probabilities(self._masses_of(fired))
        if len(self.rule_base.get_rules()) == 0:
            return np.tile(self._priors(), (fired.matrix.shape[0], 1))
        if self.rule_distributions is not None:
            table = np.vstack([np.asarray(self.rule_distributions, dtype=float), self._priors()])
            return table[self._winners_of(fired)]

        degrees = self._degrees_of(fired)
        consequents = np.asarray(self.rule_base.get_consequents(), dtype=int)
        beliefs = np.zeros((degrees.shape[0], self.nclasses_))
        for consequent in range(self.nclasses_):
            columns = degrees[:, consequents == consequent]
            if columns.shape[1]:
                beliefs[:, consequent] = columns.max(axis=1)
        return _proba.belief_probabilities(beliefs, self._priors(),
                                           getattr(self.rule_base, 'proba_weights', None))


    def print_rules(self, return_rules: bool = False, bootstrap_results: bool = False):
        """Prints the rules, or returns their text; an additive model lists each rule with its class weights, an
        evidential one with the class weights and numerosity of its mass."""
        if self.masses is not None:
            names = [str(label) for label in self.classes_]
            lines = []
            for rule, weights, count in zip(self.rule_base.get_rules(), self.masses.class_weights,
                                            self.masses.numerosity):
                shares = ', '.join(f'{name}: {weight:.4g}' for name, weight in zip(names, weights))
                lines.append(f'{rl.antecedent_text(rule, self.rule_base.antecedents)} THEN mass ({shares}) '
                             f'x {int(count)}')
            text = '\n'.join(lines)
            if return_rules:
                return text
            print(text)
            return None
        if self.mixture is not None:
            text = self.mixture.describe(self.rule_base, class_names=[str(label) for label in self.classes_])
            if return_rules:
                return text
            print(text)
            return None
        return self.rule_base.print_rules(return_rules=return_rules, bootstrap_results=bootstrap_results)


    def complexity(self) -> dict:
        """
        Size of the model: ``n_rules``, ``n_conditions`` (antecedent conditions over all the rules),
        ``mean_rule_length`` and ``n_features_used``. Counted from the rules' conditions
        (:func:`ex_fuzzy.rules.rule_condition_arrays`), without a rules x features matrix.
        """
        rules_list = self.rule_base.get_rules()
        if not rules_list:
            return dict(n_rules=0, n_conditions=0, mean_rule_length=0.0, n_features_used=0)
        indptr, features, _ = rl.rule_condition_arrays(rules_list)
        lengths = np.diff(indptr)
        return dict(n_rules=len(rules_list), n_conditions=int(lengths.sum()),
                    mean_rule_length=float(lengths.mean()), n_features_used=int(np.unique(features).size))


def _relabeled(model: RuleBasedClassifier, classes) -> RuleBasedClassifier:
    """``model`` (sharing its rules) with other labels for its classes."""
    out = RuleBasedClassifier(model.rule_base, classes=np.asarray(classes), rule_distributions=model.rule_distributions,
                              input_dtype=model.input_dtype, mixture=model.mixture, link=model.link,
                              masses=model.masses)
    for name in ('source_', 'fidelity_', 'dropped_linear_terms_', '_leaf_router'):
        if hasattr(model, name):
            setattr(out, name, getattr(model, name))
    return out


def _union_rule_base(members: list, class_names: list) -> tuple:
    """
    The rules of every member in one rule base, those of member ``k`` under consequent ``k``.

    Crisp members (exact imports) are rewritten on shared interval variables; members with linguistic
    variables must share them. Returns ``(master, origin)``, ``origin[i] = (member, rule)`` for rule ``i``.
    """
    n_classes = len(members)
    rules_of = [member.rule_base.get_rules() for member in members]
    flat_origin = [(k, index) for k, rules_list in enumerate(rules_of) for index in range(len(rules_list))]
    n_features = len(members[0].rule_base.antecedents)
    if any(len(member.rule_base.antecedents) != n_features for member in members):
        raise ValueError('The members do not have the same number of features.')

    crisp = all(isinstance(term, fs.intervalFS) for member in members
                for variable in member.rule_base.antecedents for term in variable)
    coded = []
    if crisp:
        interval_rules = []
        for k, (member, rules_list) in enumerate(zip(members, rules_of)):
            indptr, features, codes = rl.rule_condition_arrays(rules_list)
            terms = [list(variable) for variable in member.rule_base.antecedents]
            for index in range(len(rules_list)):
                span = slice(indptr[index], indptr[index + 1])
                conditions = {int(feature): (terms[feature][code].low, terms[feature][code].high)
                              for feature, code in zip(features[span], codes[span])}
                interval_rules.append((conditions, k))
        if any(not conditions for conditions, _ in interval_rules):
            raise ValueError('A member has a rule without conditions, which no rule base holds.')
        names = [variable.name for variable in members[0].rule_base.antecedents]
        master, order = rule_base_from_intervals(interval_rules, n_features, n_classes, feature_names=names,
                                                 class_names=class_names)
    else:
        text = persistence.save_fuzzy_variables(members[0].rule_base.antecedents)
        if any(persistence.save_fuzzy_variables(member.rule_base.antecedents) != text for member in members[1:]):
            raise TypeError('Members with linguistic variables must share them to be combined.')
        for k, rules_list in enumerate(rules_of):
            indptr, features, codes = rl.rule_condition_arrays(rules_list)
            for index in range(len(rules_list)):
                span = slice(indptr[index], indptr[index + 1])
                coded.append(({int(f): int(c) for f, c in zip(features[span], codes[span])}, k, None))
        master, order = _master_rule_base(members[0].rule_base.antecedents, coded, n_classes, class_names, 1)
    return master, np.array([flat_origin[position] for position in order], dtype=int).reshape(-1, 2)


class OneVsRestRuleClassifier(RuleBasedClassifier):
    """
    One binary rule model per class, as one rule model: how binary-only rule learners (RuleFit, RIPPER, ...)
    classify more than two classes.

    Member ``k`` is a binary rule model whose second class stands for class ``k`` against the rest. The
    probability of class ``k`` is member ``k``'s probability of its second class divided by the sum over the
    members (uniform where every member gives 0), as scikit-learn's ``OneVsRestClassifier`` and the TabArena
    harness combine them; the label is the most probable class. Each member keeps its own inference, so the
    combination is exact for any members.

    ``rule_base`` holds the rules of every member, member ``k``'s under consequent ``k``, on shared variables:
    it is what the evaluation protocol reads (firing, conditions and the class of each rule, the class whose
    model holds it). It is not used to predict.

    Attributes:
        members: the binary members, :class:`RuleBasedClassifier` instances.
        member_rule_: ``(n_rules, 2)``, the member and the position in it of each rule of ``rule_base``.
    """

    def __init__(self, members, classes=None):
        """
        Args:
            members: one fitted binary rule model per class (anything :func:`as_rule_classifier` accepts).
            classes: label of each class; ``0..n-1`` by default.

        Raises:
            ValueError: for fewer than three members (a binary problem needs one model, see
                :func:`one_vs_rest_classifier`), a member that is not binary, or members that read their inputs
                at different precisions.
        """
        members = [as_rule_classifier(member) for member in members]
        if len(members) < 3:
            raise ValueError('A one-vs-rest model needs a member per class and at least three classes; a binary '
                             'problem is the single model for its second class.')
        if any(member.nclasses_ != 2 for member in members):
            raise ValueError('Every member must be a binary model.')
        dtypes = {None if member.input_dtype is None else np.dtype(member.input_dtype) for member in members}
        if len(dtypes) != 1:
            raise ValueError('The members read their inputs at different precisions, so their rules cannot share '
                             'one firing matrix.')
        labels = np.arange(len(members)) if classes is None else np.asarray(classes)
        if len(labels) != len(members):
            raise ValueError(f'{len(labels)} classes for {len(members)} members.')
        master, origin = _union_rule_base(members, _plain_labels(labels))
        super().__init__(master, classes=labels, input_dtype=members[0].input_dtype)
        self.members = members
        self.classes = classes
        self.member_rule_ = origin
        # Crisp members: the union's rule ``i`` is rule ``member_rule_[i]`` of its member, with the same conditions
        # (``_union_rule_base`` copies each ``(low, high)``), so it fires where that rule does. The rules themselves
        # are kept to tell, at each use, that nobody has replaced one of them since.
        crisp = all(isinstance(term, fs.intervalFS) for member in members
                    for variable in member.rule_base.antecedents for term in variable)
        self._union_basis = (tuple(self.rule_base.get_rules()),
                             tuple(tuple(member.rule_base.get_rules()) for member in members)) if crisp else None


    def _positive(self, X) -> np.ndarray:
        return np.column_stack([np.asarray(member.predict_proba(X), dtype=float)[:, 1] for member in self.members])


    def predict_proba(self, X) -> np.ndarray:
        """Each member's probability of its class, divided by their sum (uniform where all are 0)."""
        positive = self._positive(X)
        totals = positive.sum(axis=1, keepdims=True)
        return np.divide(positive, totals, out=np.full_like(positive, 1.0 / positive.shape[1]), where=totals > 0)


    def predict(self, X) -> np.ndarray:
        """The most probable class (the first one on ties)."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


    def explainable_predict(self, X):
        raise ValueError('No single rule decides a one-vs-rest prediction; read each member.')


    def rule_importance(self, X) -> tuple:
        """
        ``(name, values)``: the importance of every rule of ``rule_base`` within its member, as the protocol
        measures it for a member alone: the share of samples it decides for a winning-rule member
        (``'win_share'``), its coverage times its mean absolute weight for an additive one
        (``'mean_abs_contribution'``); ``'member_importance'`` when the members are of both kinds.
        """
        prepared = self._inputs(X)  # the members read their inputs as this model does (same input_dtype)
        return self._importance_of([member._firing_of(prepared) for member in self.members])


    def _importance_of(self, member_firings: list) -> tuple:
        per_member, kinds = [], set()
        for member, fired in zip(self.members, member_firings):
            n_rules = len(member.rule_base.get_rules())
            if member.mixture is not None:
                coverage = fired.matrix.mean(axis=0) if n_rules else np.zeros(0)
                per_member.append(coverage * np.abs(np.asarray(member.mixture.coef_, dtype=float)).mean(axis=1))
                kinds.add('mean_abs_contribution')
            else:
                winners = (member._winners_of(fired) if n_rules else np.full(fired.matrix.shape[0], -1)).astype(int)
                per_member.append(np.bincount(winners[winners >= 0], minlength=n_rules)[:n_rules] / len(winners))
                kinds.add('win_share')
        values = np.array([per_member[k][index] for k, index in self.member_rule_], dtype=float)
        return (kinds.pop() if len(kinds) == 1 else 'member_importance'), values


    def _members_hold(self) -> bool:
        """Whether the union's rules are the members' rules as :meth:`__init__` built them (crisp members, no rule
        replaced or removed since): the union then fires, column by column, as ``member_rule_`` says its members do."""
        if getattr(self, '_union_basis', None) is None:
            return False
        union_rules, member_rules = self._union_basis

        def same_rules(rules, kept):
            return len(rules) == len(kept) and all(a is b for a, b in zip(rules, kept))
        return (same_rules(self.rule_base.get_rules(), union_rules)
                and all(same_rules(member.rule_base.get_rules(), kept) for member, kept in zip(self.members, member_rules)))


    def _union_firing(self, member_matrices: list) -> np.ndarray:
        """The union's firing matrix from the members': column ``i`` is column ``member_rule_[i, 1]`` of member
        ``member_rule_[i, 0]``. Crisp strengths are 0.0 and 1.0, copied as they are into a new C-ordered
        ``(samples, rules)`` float64 array, the layout the rule base's own firing has."""
        out = np.empty((member_matrices[0].shape[0], len(self.member_rule_)))
        for k, matrix in enumerate(member_matrices):
            columns = np.flatnonzero(self.member_rule_[:, 0] == k)
            out[:, columns] = matrix[:, self.member_rule_[columns, 1]]
        return out


    def _firing_of(self, prepared: np.ndarray, firing=None) -> _Firing:
        """The firing of every member on the same inputs and of the union rule base (see ``_fire``), the latter from
        the members' columns where :meth:`_members_hold`."""
        members = [member._firing_of(prepared) for member in self.members]
        if (firing is None and prepared.shape[0] and self.rule_base.get_rules() and self._members_hold()
                and all(fired.raw.ndim == 2 and fired.raw.dtype == np.float64 and fired.raw is fired.matrix
                        for fired in members)):
            matrix = self._union_firing([fired.matrix for fired in members])
            fired = _Firing(prepared, matrix, matrix)
        else:
            fired = super()._firing_of(prepared, firing)
        fired.members = members
        return fired


    def _firing_matrix(self, prepared: np.ndarray) -> np.ndarray:
        """The union's firing matrix; from the members' routed trees where all of them route (a walk of each tree is
        cheaper than evaluating every rule), else by evaluating the union's rules."""
        if (self.rule_base.get_rules() and self._members_hold()
                and all(member._can_route(prepared) for member in self.members)):
            return self._union_firing([member._firing_matrix(prepared) for member in self.members])
        return super()._firing_matrix(prepared)


    def _positive_of(self, fired: _Firing) -> np.ndarray:
        if 'positive' not in fired.derived:
            fired.derived['positive'] = np.column_stack(
                [np.asarray(member._proba_of(member_fired), dtype=float)[:, 1]
                 for member, member_fired in zip(self.members, fired.members)])
        return fired.derived['positive']


    def _proba_of(self, fired: _Firing) -> np.ndarray:
        positive = self._positive_of(fired)
        totals = positive.sum(axis=1, keepdims=True)
        return np.divide(positive, totals, out=np.full_like(positive, 1.0 / positive.shape[1]), where=totals > 0)


    def _predict_of(self, fired: _Firing) -> np.ndarray:
        return self.classes_[np.argmax(self._proba_of(fired), axis=1)]


    def print_rules(self, return_rules: bool = False, bootstrap_results: bool = False):
        """The rules of each member, under the class it stands for."""
        parts = []
        for label, member in zip(self.classes_, self.members):
            parts.append(f'Class {label} against the rest:\n{member.print_rules(return_rules=True)}')
        text = '\n\n'.join(parts)
        if return_rules:
            return text
        print(text)
        return None


def one_vs_rest_classifier(members, classes) -> RuleBasedClassifier:
    """
    The rule model of a one-vs-rest combination of binary rule models (see :class:`OneVsRestRuleClassifier`).

    With two classes there is one member, for the second class, and the model is that member with the given
    labels (its probabilities are ``(1 - p, p)``, which a binary member already returns).

    Args:
        members: the binary members, one per class, or a single one for two classes.
        classes: the labels of the classes.
    """
    classes = np.asarray(classes)
    if len(classes) == 2:
        if len(members) != 1:
            raise ValueError('Two classes take a single member, for the second class.')
        member = as_rule_classifier(members[0])
        if member.nclasses_ != 2:
            raise ValueError('The member must be a binary model.')
        return _relabeled(member, classes)
    return OneVsRestRuleClassifier(members, classes=classes)


def _tree_leaves(tree_) -> tuple:
    """Leaves of a fitted scikit-learn tree: their interval conditions and their value vectors."""
    values = np.asarray(tree_.value, dtype=float)
    # A classifier holds (nodes, 1, classes); a multi-output regressor (nodes, outputs, 1).
    values = values[:, 0, :] if values.shape[1] == 1 else values[:, :, 0]
    left_of, right_of = tree_.children_left.tolist(), tree_.children_right.tolist()
    features, thresholds = tree_.feature.tolist(), tree_.threshold.tolist()
    conditions, leaf_values = [], []
    # One dict of bounds for the whole walk, edited on the way down and restored on the way up (a leaf keeps a copy).
    # An entry is ``(node, feature, interval)``: reaching a node sets ``feature``'s interval first (a node of -1 is the
    # restore of ``feature`` to ``interval``, None where it was not bounded), so keys keep the order of the path.
    bounds = {}
    stack = [(0, None, None)]
    while stack:
        node, feature, interval = stack.pop()
        if node < 0:
            if interval is None:
                del bounds[feature]
            else:
                bounds[feature] = interval
            continue
        previous = None
        if feature is not None:
            previous = bounds.get(feature)
            bounds[feature] = interval
        left, right = left_of[node], right_of[node]
        if left == right:  # a leaf
            conditions.append(dict(bounds))
            leaf_values.append(values[node])
            if feature is not None:
                stack.append((-1, feature, previous))
            continue
        split, threshold = features[node], thresholds[node]
        low, high = bounds.get(split, (-np.inf, np.inf))
        if feature is not None:
            stack.append((-1, feature, previous))
        # The right child goes first on the stack so that leaves come out left to right.
        stack.append((right, split, (max(low, threshold), high)))
        stack.append((left, split, (low, min(high, threshold))))
    return conditions, np.array(leaf_values), values[0]


def _distributions(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.atleast_2d(values), 0.0, None)
    totals = values.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return values / totals


class _Snapper:
    """
    The code of the condition of a linguistic variable closest to each interval of a feature, on reference data ``X``
    (fuzzy Jaccard), or None. The memberships of a variable on its feature do not depend on the interval, so they are
    computed once per feature; each distinct ``(feature, interval)`` is scored once, with the same operations as ever.
    """

    def __init__(self, partitions: list, X: np.ndarray):
        self.partitions, self.X = partitions, X
        self._memberships, self._codes = {}, {}

    def code(self, feature: int, interval: tuple):
        key = (feature, interval)
        if key not in self._codes:
            if feature not in self._memberships:
                x = self.X[:, feature]
                memberships = np.asarray(self.partitions[feature].compute_memberships(x), dtype=float)
                if memberships.ndim != 2:
                    raise ValueError('Snapping needs Type-1 linguistic variables.')
                self._memberships[feature] = (x, memberships)
            self._codes[key] = _snap_condition(*self._memberships[feature], *interval)
        return self._codes[key]


def _snap_condition(x: np.ndarray, memberships: np.ndarray, low: float, high: float):
    """Code of the condition with ``memberships`` (one row per condition, on ``x``) closest to ``low < x <= high``
    (fuzzy Jaccard), or None."""
    inside = ((x > low) & (x <= high)).astype(float)
    overlap = np.minimum(memberships, inside).sum(axis=1)
    union = np.maximum(memberships, inside).sum(axis=1)
    similarity = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    best = int(np.argmax(similarity))
    return best if similarity[best] > 0 else None


def _snapped_rule_base(conditions: list, consequents: np.ndarray, partitions: list, X: np.ndarray,
                       y_index: np.ndarray, n_classes: int, class_names: list) -> rl.MasterRuleBase:
    """The rules rewritten with the conditions of ``partitions``, scored on ``(X, y_index)``."""
    if len(partitions) != X.shape[1]:
        raise ValueError(f'{len(partitions)} linguistic variables for {X.shape[1]} features.')
    snapper = _Snapper(partitions, X)
    coded = []
    for rule_conditions, consequent in zip(conditions, consequents):
        codes = [-1] * X.shape[1]
        for feature, interval in rule_conditions.items():
            codes[feature] = snapper.code(feature, interval)
        # A condition that covers no reference sample has no counterpart: the rule is dropped.
        if rule_conditions and all(code is not None for code in codes):
            coded.append((codes, int(consequent), None))
    master, _ = _master_rule_base(partitions, coded, n_classes, class_names, ds_mode=0)
    master.class_priors = np.bincount(y_index, minlength=n_classes) / len(y_index)
    eval_rules.evalRuleBase(master, X, y_index).add_rule_weights()
    return master


def _import_leaves(tree_, classes, X, y, feature_names, class_names, partitions, source_predict) -> RuleBasedClassifier:
    conditions, leaf_values, root_values = _tree_leaves(tree_)
    distributions = _distributions(leaf_values)
    consequents = np.argmax(distributions, axis=1)
    n_classes = distributions.shape[1]
    n_features = int(tree_.n_features)
    classes = np.asarray(classes)
    if class_names is None:
        class_names = [value.item() if hasattr(value, 'item') else value for value in classes]

    if partitions is None:
        master, order = rule_base_from_intervals(
            list(zip(conditions, consequents)), n_features, n_classes, feature_names=feature_names,
            class_names=class_names, class_priors=_distributions(root_values)[0])
        model = RuleBasedClassifier(master, classes=classes, rule_distributions=distributions[order],
                                    input_dtype=np.float32)
        leaf_rules = np.full(len(conditions), -1, dtype=np.int64)
        leaf_rules[order] = np.arange(len(order))
        if len(order) and (leaf_rules >= 0).all():  # every leaf is a rule of its own
            model._router_parts = [(tree_, None, leaf_rules)]
        return model

    if X is None:
        raise ValueError('A snapped import needs reference data X: it decides which linguistic condition '
                         'is closest to each threshold, and scores the rules.')
    X = np.asarray(getattr(X, 'values', X), dtype=float)
    source = np.asarray(source_predict(X))
    if y is None:
        y_index = source
    else:
        lookup = {label: ix for ix, label in enumerate(classes.tolist())}
        try:
            y_index = np.array([lookup[label] for label in np.asarray(y).tolist()], dtype=int)
        except KeyError as error:
            raise ValueError(f'y has the label {error.args[0]!r}, which the source model does not know.') from None
    master = _snapped_rule_base(conditions, consequents, partitions, X, y_index, n_classes, class_names)
    model = RuleBasedClassifier(master, classes=classes)
    agreement = float(np.mean(master.winning_rule_predict(X) == source))
    model.fidelity_ = dict(agreement=agreement, n_rules_source=len(conditions),
                           n_rules=len(master.get_rules()))
    return model


def import_tree(tree, X=None, y=None, feature_names: list = None, class_names: list = None,
                partitions: list = None, rule_format: str = 'auto') -> RuleBasedClassifier:
    """
    Imports a fitted scikit-learn ``DecisionTreeClassifier`` as a native rule base, one rule per leaf.

    Args:
        tree: the fitted tree (single output).
        X: reference data, needed only with ``partitions``; normally the tree's training data.
        y: labels of ``X``, used to score the snapped rules; the tree's own predictions by default.
        feature_names: names of the features; the tree's ``feature_names_in_`` or ``x0, x1, ...`` by default.
        class_names: names of the consequents; the tree's class labels by default.
        partitions: linguistic variables, one per feature (e.g. ``utils.construct_partitions(X)``). Given,
            the import is snapped to their conditions (including ordinal and compound ones, if enabled);
            otherwise it is exact.
        rule_format: how the rules store their antecedents, ``'auto'``, ``'dense'`` or ``'sparse'`` (see
            :func:`rule_base_from_intervals`). It changes memory, not predictions.

    Returns:
        a :class:`RuleBasedClassifier`. Exact: it predicts the tree's labels and leaf probabilities.
        Snapped: several leaves may become the same rule and ``fidelity_`` reports the share of ``X``
        on which it still agrees with the tree (``agreement``) and the rule counts before and after.

    Raises:
        ValueError: for a multi-output tree, or a snapped import without ``X``.
    """
    rl.resolve_rule_format(rule_format, 0, 0)  # validates it before the import
    if not hasattr(getattr(tree, 'tree_', None), 'children_left') or not hasattr(tree, 'classes_'):
        raise ValueError('import_tree needs a fitted scikit-learn DecisionTreeClassifier.')
    if getattr(tree, 'n_outputs_', 1) != 1:
        raise ValueError('Multi-output trees are not supported.')
    if feature_names is None and hasattr(tree, 'feature_names_in_'):
        feature_names = list(tree.feature_names_in_)
    classes = np.asarray(tree.classes_)
    index_of = {label: ix for ix, label in enumerate(classes.tolist())}

    def source_predict(X_ref):
        return np.array([index_of[label] for label in tree.predict(X_ref).tolist()], dtype=int)

    return _with_rule_format(
        _import_leaves(tree.tree_, classes, X, y, feature_names, class_names, partitions, source_predict),
        rule_format)


def _with_rule_format(model: RuleBasedClassifier, rule_format: str) -> RuleBasedClassifier:
    """``model`` with its rules in ``rule_format``. The import already chose the format for 'auto'; an explicit
    one is applied afterwards: building the rules in 'auto' first costs no more, since 'auto' is dense only for
    a small model and sparse for a large one."""
    if rule_format != 'auto':
        model.rule_base.set_rule_format(rule_format)
    return _with_router(model)


def _with_router(model: RuleBasedClassifier) -> RuleBasedClassifier:
    """``model``, an exact import of trees, with the router that finds its rules by descending them. Called once its
    rules are final: the router is only used while they are the very rules it was made for."""
    parts = model.__dict__.pop('_router_parts', None)
    if parts is not None:
        model._leaf_router = _LeafRouter(parts, model.rule_base.get_rules())
    return model


def _given_mixture(coef: np.ndarray, intercept: np.ndarray, rule_base: rl.MasterRuleBase) -> rule_mixture.RuleMixture:
    """A RuleMixture that carries the given weights instead of fitted ones."""
    mixture = rule_mixture.RuleMixture(C=np.inf)
    mixture.coef_ = np.asarray(coef, dtype=float)
    mixture.intercept_ = np.asarray(intercept, dtype=float)
    mixture.duplicate_of_ = np.full(len(mixture.coef_), -1)
    mixture.rule_keys_ = rule_mixture.rule_keys(rule_base)
    return mixture


def additive_rule_classifier(weighted_rules: list, intercept, n_features: int, classes=None, link: str = 'softmax',
                             feature_names: list = None, input_dtype=None, rule_format: str = 'auto') -> RuleBasedClassifier:
    """
    Builds an exact additive rule model from crisp interval rules with one weight per class.

    Args:
        weighted_rules: one ``(conditions, weights)`` per rule: ``conditions`` as in
            :func:`rule_base_from_intervals` and ``weights`` a vector with one entry per class.
        intercept: bias of each class.
        n_features: number of input features.
        classes: label of each class; their indexes by default.
        link: how the scores become probabilities (see :data:`LINKS`).
        feature_names: names of the features.
        input_dtype: see :class:`RuleBasedClassifier`.
        rule_format: how the rules store their antecedents, ``'auto'``, ``'dense'`` or ``'sparse'`` (see
            :func:`rule_base_from_intervals`). It changes memory, not predictions.

    Returns:
        a :class:`RuleBasedClassifier` with additive inference. Rules with the same conditions are merged
        (their weights add up) and a rule without conditions goes into the bias, so the model can have
        fewer rules than were given. Each rule is filed under the class of its largest weight.
    """
    return _additive_with_origin(weighted_rules, intercept, n_features, classes, link, feature_names, input_dtype,
                                 rule_format)[0]


def _additive_with_origin(weighted_rules: list, intercept, n_features: int, classes, link: str, feature_names: list,
                          input_dtype, rule_format: str) -> tuple:
    """:func:`additive_rule_classifier`, and for each rule given the rule of the model it became (-1: the bias),
    which the router of an import of trees needs (-2: a rule that was dropped as a duplicate)."""
    intercept = np.array(intercept, dtype=float)
    n_classes = len(intercept)
    merged, position_of, positions = {}, {}, []  # positions: the merged rule each given rule went into, -1 for the bias
    for conditions, weights in weighted_rules:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (n_classes,):
            raise ValueError(f'A rule has weights of shape {weights.shape}; expected {(n_classes,)}.')
        conditions = {int(feature): (float(low), float(high)) for feature, (low, high) in dict(conditions).items()
                      if not (_is_inf(low) and _is_inf(high))}
        if not conditions:
            intercept = intercept + weights
            positions.append(-1)
            continue
        key = tuple(sorted(conditions.items()))
        positions.append(position_of.setdefault(key, len(position_of)))
        merged[key] = merged[key] + weights if key in merged else weights
    interval_rules = [(dict(key), int(np.argmax(weights))) for key, weights in merged.items()]
    class_names = None if classes is None else [value.item() if hasattr(value, 'item') else value
                                                for value in np.asarray(classes)]
    master, order = rule_base_from_intervals(interval_rules, n_features, n_classes, feature_names=feature_names,
                                             class_names=class_names, rule_format=rule_format)
    coef = np.array(list(merged.values()), dtype=float).reshape(len(merged), n_classes)[order]
    model = RuleBasedClassifier(master, classes=classes, input_dtype=input_dtype, link=link,
                                mixture=_given_mixture(coef, intercept, master))
    rule_of_position = np.full(len(merged), -1, dtype=np.int64)
    rule_of_position[order] = np.arange(len(order))
    positions = np.array(positions, dtype=np.int64)
    rule_of = rule_of_position[np.maximum(positions, 0)]
    return model, np.where(positions < 0, -1, np.where(rule_of < 0, -2, rule_of))  # -2: a rule dropped as a duplicate


#: Sets a rule-form variable holds as they are: they have no domain, so the variable does not clip its inputs.
_UNCLIPPED_SETS = (fs.intervalFS, fs.rampFS, fs.supportFS, fs.productFS, fs.unionFS)


def _unclipped(fuzzy_set) -> fs.FS:
    """The set itself, or, for a set with a domain, a product of it alone, which the variable does not clip."""
    return fuzzy_set if isinstance(fuzzy_set, _UNCLIPPED_SETS) else fs.productFS(fuzzy_set.name, [fuzzy_set])


def _float_key(value):
    """``float(value)`` as a dictionary key that is equal to another exactly when ``repr(float(...))`` is: -0.0 is not
    0.0 and every NaN is the same."""
    value = float(value)
    if value == 0.0:
        return '-0.0' if math.copysign(1.0, value) < 0 else 0.0
    return value if value == value else 'nan'


def _factor_key(fuzzy_set) -> tuple:
    """What :func:`ex_fuzzy.persistence._factor_text` prints for one set, as a tuple of its kind and every parameter."""
    if isinstance(fuzzy_set, fs.rampFS):
        if fuzzy_set.direction in fs.rampFS.DIRECTIONS:
            return ('ramp', _float_key(fuzzy_set.center), _float_key(fuzzy_set.h), fuzzy_set.direction)
    elif isinstance(fuzzy_set, fs.supportFS):
        return ('support', _float_key(fuzzy_set.low), _float_key(fuzzy_set.high), _float_key(fuzzy_set.margin))
    elif isinstance(fuzzy_set, fs.intervalFS):
        return ('interval', _float_key(fuzzy_set.low), _float_key(fuzzy_set.high))
    elif isinstance(fuzzy_set, fs.categoricalFS):
        if isinstance(fuzzy_set.category, (int, float, np.number)):
            return ('cat', _float_key(fuzzy_set.category))
    elif type(fuzzy_set) in _PLAIN_KINDS:
        domain = () if fuzzy_set.domain is None else tuple(_float_key(value) for value in fuzzy_set.domain)
        return (_PLAIN_KINDS[type(fuzzy_set)], tuple(_float_key(value) for value in fuzzy_set.membership_parameters),
                domain)
    # A set the text format cannot hold raises here, with its own message; anything else is keyed by its text.
    return ('text', persistence._factor_text(fuzzy_set))


_PLAIN_KINDS = {fs.gaussianFS: 'gauss', fs.triangularFS: 'tri', fs.FS: 'trap'}


def _term_key(fuzzy_set) -> tuple:
    """
    Two sets have the same key exactly when ``persistence._exact_set_line`` prints the same text for them once their
    names are left out (the text of the sets is what they were merged by): the same kind and parameters, floats told
    apart as their ``repr`` does. It is a tuple, not that text, which formats every parameter of every factor.
    """
    if isinstance(fuzzy_set, fs.productFS):
        body = ('product',) + tuple(_factor_key(factor) for factor in fuzzy_set.factors)
    elif isinstance(fuzzy_set, fs.unionFS):
        body = ('union',) + tuple(_factor_key(member) for member in fuzzy_set.members)
    else:
        body = _factor_key(fuzzy_set)
    name = f'{fuzzy_set.name}'
    # The text is cut at the first ';', which is the name's own if the name has one: what follows it is part of the key.
    return ('named', name.partition(';')[2], body) if ';' in name else body


def additive_fuzzy_rule_classifier(weighted_rules: list, n_features: int, classes=None, link: str = 'normalize',
                                   intercept=None, feature_names: list = None, input_dtype=None,
                                   rule_format: str = 'auto') -> RuleBasedClassifier:
    """
    Builds an exact additive rule model from rules whose conditions are Type-1 fuzzy sets.

    The firing of a rule is the product of its conditions' memberships (product t-norm), each evaluated on
    the raw feature value: a set with a domain is wrapped in a :class:`ex_fuzzy.fuzzy_sets.productFS` of it
    alone, so the variable does not clip the inputs to that domain.

    Args:
        weighted_rules: one ``(conditions, weights)`` per rule: ``conditions`` maps a feature index to a
            Type-1 fuzzy set (one per feature; combine several tests of a feature with a ``productFS``) and
            ``weights`` is a vector with one entry per class.
        n_features: number of input features.
        classes: label of each class; their indexes by default.
        link: how the scores become probabilities (see :data:`LINKS`); 'normalize' by default, for
            non-negative class votes divided by their sum.
        intercept: bias of each class; zeros by default.
        feature_names: names of the features.
        input_dtype: see :class:`RuleBasedClassifier`.
        rule_format: how the rules store their antecedents, ``'auto'``, ``'dense'`` or ``'sparse'``.

    Returns:
        a :class:`RuleBasedClassifier` with additive inference. Rules with the same conditions (the same
        sets, by their saved text) are merged, their weights added, and a rule without conditions goes into
        the bias. Each rule is filed under the class of its largest weight.

    Raises:
        ValueError: for a feature outside ``0..n_features - 1`` or weights of the wrong length.
    """
    if not weighted_rules and classes is None and intercept is None:
        raise ValueError('Give the classes or an intercept for a model without rules.')
    n_classes = (len(classes) if classes is not None
                 else len(intercept) if intercept is not None else len(weighted_rules[0][1]))
    intercept = np.zeros(n_classes) if intercept is None else np.array(intercept, dtype=float)
    terms = [dict() for _ in range(n_features)]
    merged = {}
    for conditions, weights in weighted_rules:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (n_classes,):
            raise ValueError(f'A rule has weights of shape {weights.shape}; expected {(n_classes,)}.')
        keyed = {}
        for feature, fuzzy_set in dict(conditions).items():
            feature = int(feature)
            if not 0 <= feature < n_features:
                raise ValueError(f'Feature {feature} is outside 0..{n_features - 1}.')
            fuzzy_set = _unclipped(fuzzy_set)
            # The saved text without the name: two sets that compute the same are one term.
            key = _term_key(fuzzy_set)
            terms[feature].setdefault(key, fuzzy_set)
            keyed[feature] = key
        if not keyed:
            intercept = intercept + weights
            continue
        rule_key = tuple(sorted(keyed.items()))
        merged[rule_key] = merged[rule_key] + weights if rule_key in merged else weights
    names = list(feature_names) if feature_names is not None else [f'x{ix}' for ix in range(n_features)]
    if len(names) != n_features:
        raise ValueError(f'{len(names)} feature names for {n_features} features.')
    antecedents, codes_of = [], []
    for name, keyed_sets in zip(names, terms):
        sets = list(keyed_sets.values())
        seen = {}
        for fuzzy_set in sets:
            # Term names are what rules print: keep them distinct within a variable.
            count = seen.get(fuzzy_set.name, 0)
            seen[fuzzy_set.name] = count + 1
            if count:
                fuzzy_set.name = f'{fuzzy_set.name} #{count + 1}'
        antecedents.append(fs.fuzzyVariable(str(name), sets or [fs.intervalFS('any')]))
        codes_of.append({key: code for code, key in enumerate(keyed_sets)})
    coded = [({feature: codes_of[feature][key] for feature, key in rule_key}, int(np.argmax(weights)), None)
             for rule_key, weights in merged.items()]
    class_names = (list(range(n_classes)) if classes is None
                   else [value.item() if hasattr(value, 'item') else value for value in np.asarray(classes)])
    master, order = _master_rule_base(antecedents, coded, n_classes, class_names, ds_mode=1,
                                      rule_format=rule_format)
    coef = np.array(list(merged.values()), dtype=float).reshape(len(merged), n_classes)[order]
    return RuleBasedClassifier(master, classes=classes, input_dtype=input_dtype, link=link,
                               mixture=_given_mixture(coef, intercept, master))


def evidential_rule_classifier(evidential_rules: list, n_features: int, classes=None, feature_names: list = None,
                               input_dtype=None, rule_format: str = 'auto') -> RuleBasedClassifier:
    """
    Builds an exact evidential rule model (Dempster-Shafer inference, :class:`RuleMasses`) from fuzzy rules.

    The firing of a rule is the product of its conditions' memberships (product t-norm), each evaluated on the raw
    feature value (a set with a domain is wrapped in a :class:`ex_fuzzy.fuzzy_sets.productFS` of it alone, as in
    :func:`additive_fuzzy_rule_classifier`). The masses are combined in the order of ``evidential_rules``.

    Args:
        evidential_rules: one ``(conditions, class_weights, numerosity)`` per rule, in the order their masses are
            combined: ``conditions`` maps a feature index to a Type-1 fuzzy set (one per feature), ``class_weights``
            has one non-negative entry per class and ``numerosity`` is a positive integer.
        n_features: number of input features.
        classes: label of each class; their indexes by default.
        feature_names: names of the features.
        input_dtype: see :class:`RuleBasedClassifier`.
        rule_format: how the rules store their antecedents, ``'auto'``, ``'dense'`` or ``'sparse'``.

    Returns:
        a :class:`RuleBasedClassifier` with evidential inference. Each rule is filed under the class of its largest
        weight (the first on ties). Rules are never merged: a rule with the same conditions and class as an earlier
        one gets a copy of the term of its first condition, named ``'<term> #k'``, so that the rule base keeps both
        masses; a rule without conditions, which holds everywhere, gets the condition ``any`` on the first feature,
        an interval set that holds for every finite value.

    Raises:
        ValueError: for a feature outside ``0..n_features - 1``, weights of the wrong length, or a bad numerosity.
    """
    if not evidential_rules and classes is None:
        raise ValueError('Give the classes for a model without rules.')
    n_classes = len(classes) if classes is not None else len(evidential_rules[0][1])
    if n_features < 1:
        raise ValueError('An evidential rule model needs at least one feature.')
    terms = [dict() for _ in range(n_features)]
    keyed_rules, weights_list, counts = [], [], []
    for conditions, class_weights, numerosity in evidential_rules:
        class_weights = np.asarray(class_weights, dtype=float)
        if class_weights.shape != (n_classes,):
            raise ValueError(f'A rule has class weights of shape {class_weights.shape}; expected {(n_classes,)}.')
        keyed = {}
        for feature, fuzzy_set in dict(conditions).items():
            feature = int(feature)
            if not 0 <= feature < n_features:
                raise ValueError(f'Feature {feature} is outside 0..{n_features - 1}.')
            fuzzy_set = _unclipped(fuzzy_set)
            key = _term_key(fuzzy_set)
            terms[feature].setdefault(key, fuzzy_set)
            keyed[feature] = key
        if not keyed:
            key = ('evidential-any',)
            terms[0].setdefault(key, fs.intervalFS('any'))
            keyed[0] = key
        keyed_rules.append(keyed)
        weights_list.append(class_weights)
        counts.append(numerosity)
    # A rule equal to an earlier one (conditions and class) would be dropped by the rule base: give it its own term.
    seen = {}
    for keyed, class_weights in zip(keyed_rules, weights_list):
        identity = (tuple(sorted(keyed.items())), int(np.argmax(class_weights)))
        copies = seen.get(identity, 0)
        seen[identity] = copies + 1
        if copies:
            feature = min(keyed)
            original = terms[feature][keyed[feature]]
            key = ('evidential-copy', keyed[feature], copies)
            duplicate = copy.copy(original)
            duplicate.name = f'{original.name} #{copies + 1}'
            terms[feature][key] = duplicate
            keyed[feature] = key
    names = list(feature_names) if feature_names is not None else [f'x{ix}' for ix in range(n_features)]
    if len(names) != n_features:
        raise ValueError(f'{len(names)} feature names for {n_features} features.')
    antecedents = [fs.fuzzyVariable(str(name), list(keyed_sets.values()) or [fs.intervalFS('any')])
                   for name, keyed_sets in zip(names, terms)]
    codes_of = [{key: code for code, key in enumerate(keyed_sets)} for keyed_sets in terms]
    coded = [({feature: codes_of[feature][key] for feature, key in keyed.items()}, int(np.argmax(class_weights)), None)
             for keyed, class_weights in zip(keyed_rules, weights_list)]
    class_names = list(range(n_classes)) if classes is None else _plain_labels(classes)
    master, origin = _master_rule_base(antecedents, coded, n_classes, class_names, ds_mode=1, rule_format=rule_format)
    if len(origin) != len(coded):
        raise ValueError('Two evidential rules are the same rule.')   # cannot happen: duplicates got their own term
    weights = np.array(weights_list, dtype=float).reshape(len(coded), n_classes)
    masses = RuleMasses(weights[origin], np.asarray(counts)[origin] if counts else np.zeros(0, dtype=np.int64),
                        np.argsort(origin, kind='stable'))
    return RuleBasedClassifier(master, classes=classes, input_dtype=input_dtype, masses=masses)


def _short(value: float) -> str:
    return f'{float(value):.4g}'


def _ramp_set(center: float, h: float, direction: str) -> fs.rampFS:
    word = 'below' if direction == 'below' else 'above'
    return fs.rampFS(f'{word} {_short(center)}', center, h, direction)


def _condition(factors: list) -> fs.FS:
    """One condition from the tests of a feature along a path, in path order."""
    if len(factors) == 1:
        return _unclipped(factors[0])
    return fs.productFS(' and '.join(factor.name for factor in factors), factors)


def import_ferl(model, feature_names: list = None) -> RuleBasedClassifier:
    """
    The exact rule form of a fitted :class:`ex_fuzzy.ferl.FERL` with ``prediction_mode='soft'``.

    Soft inference is ``P(c|x) = sum_k m_k(x) p_k(c) / sum_k m_k(x)`` over every node but the root, ``m_k``
    the product of the memberships along the node's path and ``p_k`` its class distribution. Each such node
    becomes a rule with ``p_k`` as its weights, and the model uses ``link='normalize'``; a sample no rule
    fires gets the uniform distribution, as in FERL. Learned splits become :class:`ex_fuzzy.fuzzy_sets.rampFS`
    terms and the tests of one feature along a path one :class:`ex_fuzzy.fuzzy_sets.productFS` condition.
    Predictions and probabilities are FERL's up to the rounding of the products' order. The rule form takes
    complete inputs: FERL's ``observed_mask`` has no counterpart.

    Args:
        model: a fitted FERL.
        feature_names: names of the features; those of the fit, or of the model's partitions, by default.

    Raises:
        TypeError: for another prediction mode, whose gates or winner-take-all are not additive.
    """
    mode = getattr(model, 'prediction_mode', 'soft')
    if mode != 'soft':
        raise TypeError(f"Only FERL's 'soft' prediction is an additive rule model, not {mode!r}.")
    if not hasattr(model, '_cached_all_nodes'):
        model._cached_all_nodes = model._extract_all_nodes()
    partitions = model.fuzzy_partitions_
    n_classes = len(model.classes_)

    def exact(fuzzy_set):
        if type(fuzzy_set).__name__ == 'LearnedRampSet':
            return _ramp_set(fuzzy_set.center, fuzzy_set.h, fuzzy_set.direction)
        return fuzzy_set

    weighted = []
    for node in model._cached_all_nodes:
        if node['path_length'] == 0:
            continue
        probabilities = model.node_dict_access[node['name']].get('class_probabilities')
        if probabilities is None or len(probabilities) != n_classes:
            # FERL's soft vote skips such nodes too.
            continue
        if not np.isclose(np.sum(probabilities), 1.0):
            # FERL divides by the total firing, the link by the total score: the same only for distributions.
            raise ValueError(f"Node {node['name']}'s class probabilities add up to {np.sum(probabilities)}, not 1.")
        tests = {}
        for feature, term in zip(node['path_features'], node['path_fuzzy_sets']):
            tests.setdefault(int(feature), []).append(exact(partitions[feature][term]))
        weighted.append(({feature: _condition(factors) for feature, factors in tests.items()},
                         np.asarray(probabilities, dtype=float)))
    if feature_names is None:
        feature_names = getattr(model, 'feature_names_in_', None)
    if feature_names is None:
        feature_names = [variable.name for variable in partitions]
    return additive_fuzzy_rule_classifier(weighted, len(partitions), classes=model.classes_, link='normalize',
                                          feature_names=[str(name) for name in feature_names])


def import_deep_ferl(model, feature_names: list = None) -> RuleBasedClassifier:
    """
    The exact rule form of a fitted :class:`ex_fuzzy.ferl_deep.DeepFERL`.

    Its probabilities are the leaves' class distributions weighted by their routing mass, divided by its
    sum. Each leaf becomes a rule with its distribution as weights (``link='normalize'``): its conditions are
    the ramps along its path (:class:`ex_fuzzy.fuzzy_sets.rampFS`), each with the node's bounded-support gate
    (:class:`ex_fuzzy.fuzzy_sets.supportFS`) when ``bounded_support`` is on, the tests of one feature
    multiplied into one :class:`ex_fuzzy.fuzzy_sets.productFS`. DeepFERL gives the uniform distribution to a
    sample whose routing mass is at most ``1e-9``; the rule form only to one whose mass is 0, so the two can
    differ on samples that reach the leaves with a mass in (0, 1e-9]. Elsewhere they agree up to the rounding
    of the products' order. The rule form takes complete inputs: ``observed_mask`` has no counterpart.

    Args:
        model: a fitted DeepFERL.
        feature_names: names of the features; ``x0, x1, ...`` by default.
    """
    from .ferl_deep import EPS

    weighted = []

    def walk(node, tests):
        if node['leaf']:
            weighted.append(({feature: _condition(factors) for feature, factors in tests.items()},
                             np.asarray(node['dist'], dtype=float)))
            return
        feature = int(node['f'])
        gate = None
        if model.bounded_support:
            low, high = node['lo'], node['hi']
            gate = fs.supportFS(f'within [{_short(low)}, {_short(high)}]', low, high,
                                model.oob_margin * (high - low) + EPS)
        for direction, child in (('below', node['L']), ('above', node['R'])):
            factors = [_ramp_set(node['center'], node['h'], direction)] + ([gate] if gate is not None else [])
            branch = {key: list(value) for key, value in tests.items()}
            branch.setdefault(feature, []).extend(factors)
            walk(child, branch)

    walk(model.root_, {})
    return additive_fuzzy_rule_classifier(weighted, int(model.n_features_in_), classes=model.classes_,
                                          link='normalize', feature_names=feature_names)



def _snapped_ensemble(conditions: list, classes: np.ndarray, partitions: list, X, source, mixture_C: float,
                      non_negative: bool) -> RuleBasedClassifier:
    """The leaves of an ensemble rewritten with the conditions of ``partitions``, with weights distilled from
    the ensemble's probabilities on ``X``."""
    if X is None:
        raise ValueError('A snapped import needs reference data X: it decides which linguistic condition '
                         'is closest to each threshold, and the rule weights are fitted on it.')
    X = np.asarray(getattr(X, 'values', X), dtype=float)
    if len(partitions) != X.shape[1]:
        raise ValueError(f'{len(partitions)} linguistic variables for {X.shape[1]} features.')
    n_classes = len(classes)
    # The ensemble's own probabilities are the targets (distillation): its columns follow ``classes``.
    targets = np.asarray(source.predict_proba(X), dtype=float)

    snapper, distinct = _Snapper(partitions, X), {}
    for rule_conditions in conditions:
        codes = [-1] * X.shape[1]
        for feature, interval in rule_conditions.items():
            codes[feature] = snapper.code(feature, interval)
        if rule_conditions and all(code is not None for code in codes):
            distinct.setdefault(tuple(codes), None)
    names = [value.item() if hasattr(value, 'item') else value for value in classes]

    # The weights decide the class a rule is filed under, so they are fitted before the final rule base exists.
    draft, _ = _master_rule_base(partitions, [(list(codes), 0, None) for codes in distinct], n_classes, names, 1)
    fitted = rule_mixture.RuleMixture(C=mixture_C, non_negative=non_negative).fit(
        rule_mixture.rule_firing(draft, X), targets, n_classes)
    consequents = np.argmax(fitted.coef_, axis=1) if len(distinct) else np.zeros(0, dtype=int)
    master, order = _master_rule_base(
        partitions, [(list(codes), int(consequent), None) for codes, consequent in zip(distinct, consequents)],
        n_classes, names, 1)
    master.class_priors = targets.mean(axis=0)
    mixture = _given_mixture(fitted.coef_[order], fitted.intercept_, master)
    mixture.C, mixture.non_negative = mixture_C, non_negative
    model = RuleBasedClassifier(master, classes=classes, mixture=mixture, link='softmax')
    model.fidelity_ = dict(n_rules_source=len(conditions), n_rules=len(master.get_rules()),
                           **surrogate_fidelity(model, source, X))
    return model


def adaboost_rules(model, regions) -> tuple:
    """
    The rules of a fitted SAMME ``AdaBoostClassifier`` (scikit-learn's), as additive weights.

    AdaBoost adds ``w`` to the score of the class an estimator predicts and ``-w / (K - 1)`` to the others,
    divides by the sum of the weights, and takes a softmax of the scores (halved differences for two classes,
    scores over ``K - 1`` for more): every step is linear, so each region where an estimator predicts one
    label is a rule with a fixed weight vector.

    Args:
        model: the fitted ensemble, with ``estimators_``, ``estimator_weights_`` and ``classes_``.
        regions: ``regions(estimator) -> (pieces, rest)``: ``pieces`` a list of ``(conditions, label)`` for
            the regions where the estimator predicts ``label``, ``rest`` the label it predicts everywhere
            else, or None when the pieces cover the whole input space (a tree's leaves).

    Returns:
        ``(weighted_rules, intercept)`` for :func:`additive_rule_classifier` with ``link='softmax'``.
        A label is compared with ``classes_`` as AdaBoost compares it, so an estimator whose labels match no
        class adds only its constant ``-w / (K - 1)``.
    """
    if getattr(model, 'algorithm', 'SAMME') != 'SAMME':
        raise TypeError(f"AdaBoost with algorithm={model.algorithm!r} is not supported; only 'SAMME'.")
    classes = np.asarray(model.classes_)
    n_classes = len(classes)
    if n_classes < 2:
        raise TypeError('An AdaBoost model with a single class has no rules.')
    weights = np.asarray(model.estimator_weights_, dtype=float)
    total = weights.sum()
    if not total > 0:
        raise ValueError('The AdaBoost model has no positive estimator weight.')

    def contribution(label, weight: float) -> np.ndarray:
        votes = np.where(classes == label, weight, -weight / (n_classes - 1)) / total
        if n_classes == 2:
            difference = votes[1] - votes[0]
            return np.array([-difference / 2, difference / 2])
        return votes / (n_classes - 1)

    weighted, intercept = [], np.zeros(n_classes)
    for estimator, weight in zip(model.estimators_, weights):
        pieces, rest = regions(estimator)
        base = np.zeros(n_classes) if rest is None else contribution(rest, weight)
        intercept = intercept + base
        for conditions, label in pieces:
            weighted.append((conditions, contribution(label, weight) - base))
    return weighted, intercept


def _tree_regions(estimator) -> tuple:
    """A scikit-learn classification tree as AdaBoost sees it: its leaves and the label each predicts."""
    if not (hasattr(estimator, 'tree_') and hasattr(estimator, 'classes_')):
        raise TypeError(f'AdaBoost over {type(estimator).__name__} is not supported; it needs decision trees.')
    conditions, leaf_values, _ = _tree_leaves(estimator.tree_)
    labels = np.asarray(estimator.classes_)[np.argmax(leaf_values, axis=1)]
    return list(zip(conditions, labels)), None


def _bagged_shares(tree, features, n_classes: int, n_trees: int) -> list:
    """The leaves of one tree of a forest or bagging ensemble with their class shares over all the classes:
    a tree fitted on a sample that misses a class has fewer columns, and a bagged tree sees a subset of the
    features, which ``features`` maps back to the input's columns."""
    conditions, leaf_values, _ = _tree_leaves(tree.tree_)
    shares = _distributions(leaf_values)
    columns = np.asarray(tree.classes_).astype(int)
    out = []
    for rule_conditions, rule_shares in zip(conditions, shares):
        weights = np.zeros(n_classes)
        weights[columns] = rule_shares / n_trees
        if features is not None:
            rule_conditions = {int(features[feature]): interval for feature, interval in rule_conditions.items()}
        out.append((rule_conditions, weights))
    return out


def import_ensemble(model, feature_names: list = None, X=None, partitions: list = None,
                    mixture_C: float = 1.0, non_negative: bool = False, rule_format: str = 'auto') -> RuleBasedClassifier:
    """
    Imports a fitted scikit-learn ``RandomForestClassifier``, ``ExtraTreesClassifier``,
    ``GradientBoostingClassifier``, ``AdaBoostClassifier`` of trees or ``BaggingClassifier`` of trees as an exact
    additive rule model: one rule per distinct leaf.

    With ``partitions`` the import is snapped instead: every leaf is rewritten with the closest linguistic
    conditions on ``X`` (see :func:`import_tree`), leaves that become the same rule are merged, and, since the
    ensemble's weights no longer belong to the changed rules, one weight per rule and class is refitted as a
    mixture of rules (:class:`ex_fuzzy.rule_mixture.RuleMixture`, ``link='softmax'``). The refit distils the
    ensemble: its targets are the ensemble's ``predict_proba`` on ``X``, not labels, so the rules learn the
    ensemble's confidence as well as its decisions.

    A forest's rule weights are the class shares of the leaf divided by the number of trees, so the scores
    are the forest's probabilities (``link='identity'``); a bagging ensemble's are the same, over the features
    each tree saw. A boosting model's rule weights are its leaf values times the learning rate, in log-odds,
    and its bias is the model's initial prediction (``link='softmax'``); a binary one has all its weights on
    the second class. AdaBoost's are its estimator weights (see :func:`adaboost_rules`).

    Args:
        model: the fitted ensemble.
        feature_names: names of the features; the model's ``feature_names_in_`` or ``x0, x1, ...``. Not
            used by a snapped import, whose variables are ``partitions``.
        X: reference data of a snapped import, on which the weights are distilled; normally the training data.
            It need not be labelled.
        partitions: Type-1 linguistic variables, one per feature; given, the import is snapped.
        mixture_C: inverse L2 strength of the weight refit of a snapped import.
        non_negative: constrain the refitted weights to be >= 0.
        rule_format: how the rules store their antecedents, ``'auto'``, ``'dense'`` or ``'sparse'`` (see
            :func:`rule_base_from_intervals`). It changes memory, not predictions. An exact import of a forest on many
            features is the case 'auto' switches to sparse for.

    Returns:
        a :class:`RuleBasedClassifier`. Exact: its labels equal the ensemble's and its probabilities equal
        them up to floating-point rounding; it is as large as the ensemble, so read ``complexity()`` before
        calling it interpretable. Snapped: usually far smaller, with ``fidelity_``
        (:func:`surrogate_fidelity` against the ensemble on ``X``, and the rule counts before and after).

    Raises:
        TypeError: for another kind of model.
        ValueError: for a boosting model whose initial prediction depends on the input.
    """
    rl.resolve_rule_format(rule_format, 0, 0)  # validates it before the import
    trees = getattr(model, 'estimators_', None)
    if trees is None or not hasattr(model, 'classes_') or getattr(model, 'n_outputs_', 1) != 1:
        raise TypeError('import_ensemble needs a fitted single-output scikit-learn forest or gradient boosting '
                        'classifier.')
    classes = np.asarray(model.classes_)
    n_classes, n_features = len(classes), int(model.n_features_in_)
    if feature_names is None and hasattr(model, 'feature_names_in_'):
        feature_names = list(model.feature_names_in_)

    weighted, grown = [], []  # grown: ``(tree_, columns)`` of each tree whose leaves were added to ``weighted``, in order
    if hasattr(model, 'estimator_weights_'):
        weighted, intercept = adaboost_rules(model, _tree_regions)
        grown = [(estimator.tree_, None) for estimator in model.estimators_]
        link = 'softmax'
    elif hasattr(model, 'learning_rate') and isinstance(trees, np.ndarray):
        # Boosting: estimators_[stage, k] adds learning_rate * leaf value to the raw score of class k.
        columns = [1] if trees.shape[1] == 1 else list(range(n_classes))
        if len(columns) != trees.shape[1]:
            raise TypeError('Unsupported gradient boosting layout.')
        staged = np.zeros((2, n_classes))
        probe = _probe_inputs(n_features).astype(np.float32)  # what a tree's predict hands its tree_
        for stage in trees:
            for column, tree in zip(columns, stage):
                conditions, leaf_values, _ = _tree_leaves_raw(tree.tree_)
                grown.append((tree.tree_, None))
                for rule_conditions, value in zip(conditions, leaf_values):
                    weights = np.zeros(n_classes)
                    weights[column] = model.learning_rate * value
                    weighted.append((rule_conditions, weights))
                staged[:, column] += model.learning_rate * _regressor_values(tree.tree_, probe)
        raw = np.asarray(model.decision_function(_probe_inputs(n_features)), dtype=float)
        full = np.zeros((2, n_classes))
        full[:, columns] = raw.reshape(2, len(columns))
        baseline = full - staged
        if not np.allclose(baseline[0], baseline[1]):
            raise ValueError('The initial prediction of this boosting model depends on the input (a custom '
                             'init estimator), so it has no constant bias.')
        intercept, link = baseline[0], 'softmax'
    elif all(hasattr(tree, 'tree_') and hasattr(tree, 'predict_proba') for tree in trees):
        subsets = getattr(model, 'estimators_features_', None)
        for position, tree in enumerate(trees):
            features = None if subsets is None else np.asarray(subsets[position])
            weighted += _bagged_shares(tree, features, n_classes, len(trees))
            grown.append((tree.tree_, features))
        intercept, link = np.zeros(n_classes), 'identity'
    else:
        raise TypeError(f'{type(model).__name__} is not a supported ensemble.')

    if partitions is not None:
        return _with_rule_format(_snapped_ensemble([conditions for conditions, _ in weighted], classes, partitions,
                                                   X, model, mixture_C, non_negative), rule_format)
    imported, rule_of_given = _additive_with_origin(weighted, intercept, n_features, classes, link, feature_names,
                                                    np.float32, rule_format)
    imported._router_parts = _ensemble_router_parts(grown, rule_of_given)
    return _with_router(imported)


def _ensemble_router_parts(grown: list, rule_of_given: np.ndarray):
    """``(tree_, columns, leaf_rules)`` of each tree of an exact ensemble import (see :class:`_LeafRouter`), or None
    when the leaves of the trees are not the rules given, in order."""
    if sum(tree_.n_leaves for tree_, _ in grown) != len(rule_of_given) or (rule_of_given < -1).any():
        return None
    parts, start = [], 0
    for tree_, columns in grown:
        parts.append((tree_, columns, rule_of_given[start:start + tree_.n_leaves]))
        start += tree_.n_leaves
    return parts


def _regressor_values(tree_, probe: np.ndarray) -> np.ndarray:
    """``DecisionTreeRegressor.predict`` on float32 ``probe`` from the fitted tree itself, without the per-call input
validation of scikit-learn (the probe is finite, float32 and has the model's number of features)."""
    values = tree_.predict(probe)
    return values[:, 0] if values.ndim == 2 else values[:, :, 0]


def _probe_inputs(n_features: int) -> np.ndarray:
    """Two different inputs, to read a boosting model's constant initial prediction off its public API."""
    return np.vstack([np.zeros(n_features), np.ones(n_features)])


def _tree_leaves_raw(tree_) -> tuple:
    """Leaves of a single-output regression tree, with scalar values."""
    conditions, leaf_values, root = _tree_leaves(tree_)
    return conditions, leaf_values[:, 0], root


def as_rule_classifier(model, **kwargs) -> RuleBasedClassifier:
    """
    The given rule model as a :class:`RuleBasedClassifier`.

    Accepts a ``RuleBasedClassifier`` (returned as it is), a ``MasterRuleBase``, an Ex-Fuzzy classifier with
    a ``rule_base``, with winning-rule or mixture inference, a fitted scikit-learn decision tree (``kwargs``
    go to :func:`import_tree`, ``rule_format`` included), a fitted scikit-learn forest, bagging, gradient
    boosting or AdaBoost classifier (:func:`import_ensemble`), the rule models of imodels and wittgenstein
    (:func:`ex_fuzzy.rule_adapters.import_imodels`, :func:`ex_fuzzy.rule_adapters.import_wittgenstein`), a
    scikit-learn ``OneVsRestClassifier`` of any of these (:func:`one_vs_rest_classifier`), and any object with a
    ``to_rule_classifier()`` method, which returns its own rule form (``kwargs`` are not passed to it). Native rule bases and mixtures are shared with the model, not copied,
    so their rule format is left as it is (``MasterRuleBase.set_rule_format`` changes it).

    Raises:
        TypeError: for a model with no rule form here.
    """
    if isinstance(model, RuleBasedClassifier):
        return model
    if isinstance(model, rl.MasterRuleBase):
        return RuleBasedClassifier(model)
    if callable(getattr(model, 'to_rule_classifier', None)):
        return model.to_rule_classifier()
    if type(model).__name__ == 'OneVsRestClassifier' and hasattr(model, 'estimators_'):
        if getattr(model, 'multilabel_', False):
            raise TypeError('A multilabel OneVsRestClassifier has no single-label rule form.')
        return one_vs_rest_classifier([as_rule_classifier(estimator, **kwargs) for estimator in model.estimators_],
                                      model.classes_)
    library = type(model).__module__.split('.')[0]
    if library in ('imodels', 'wittgenstein'):
        from . import rule_adapters
        importer = rule_adapters.import_imodels if library == 'imodels' else rule_adapters.import_wittgenstein
        return importer(model, **kwargs)
    if hasattr(model, 'tree_'):
        return import_tree(model, **kwargs)
    if hasattr(model, 'estimators_'):
        return import_ensemble(model, **kwargs)
    rule_base = getattr(model, 'rule_base', None)
    if not isinstance(rule_base, rl.MasterRuleBase):
        # The mining classifiers keep their fitted rule base under the scikit-learn name.
        rule_base = getattr(model, 'rule_base_', None)
    if isinstance(rule_base, rl.MasterRuleBase):
        mixture = model._fitted_mixture() if getattr(model, 'inference', None) == 'mixture' else None
        return RuleBasedClassifier(rule_base, classes=getattr(model, 'classes_', None), mixture=mixture)
    raise TypeError(f'{type(model).__name__} has no rule form: pass a rule base, an Ex-Fuzzy classifier, a '
                    'scikit-learn tree, forest, bagging, gradient boosting or AdaBoost model, or an imodels or '
                    'wittgenstein rule model, or explain it with fit_surrogate.')


def surrogate_fidelity(surrogate, model, X) -> dict:
    """
    How closely ``surrogate`` follows ``model`` on ``X``.

    Returns:
        dict with ``agreement``, the share of samples with the same predicted label, and, when both give
        probabilities with the same classes, ``mean_total_variation``: the mean over the samples of half the
        L1 distance between the two class distributions (0 identical, 1 disjoint).
    """
    out = dict(agreement=float(np.mean(np.asarray(surrogate.predict(X)) == np.asarray(model.predict(X)))))
    if hasattr(model, 'predict_proba') and hasattr(surrogate, 'predict_proba'):
        ours, theirs = surrogate.predict_proba(X), np.asarray(model.predict_proba(X), dtype=float)
        if ours.shape == theirs.shape:
            out['mean_total_variation'] = float(np.mean(0.5 * np.abs(ours - theirs).sum(axis=1)))
    return out


def fit_surrogate(model, X, max_leaf_nodes: int = 8, partitions: list = None, feature_names: list = None,
                  random_state=None, rule_format: str = 'auto', **tree_params) -> RuleBasedClassifier:
    """
    Explains a fitted classifier with a small rule base that imitates its class probabilities.

    A regression tree is fitted to ``model.predict_proba(X)`` (one output per class), so the rules follow
    how sure the model is, not only which class it picks; each rule keeps the mean probabilities of its
    region and predicts its largest one. A model without ``predict_proba`` is imitated from its labels,
    with a warning.

    Args:
        model: the fitted classifier to explain (``predict_proba`` or ``predict``, and ``classes_`` if any).
        X: data on which the model is imitated; it need not be labelled.
        max_leaf_nodes: number of rules of the surrogate before snapping.
        partitions: linguistic variables to snap the rules to (see :func:`import_tree`); exact otherwise.
        feature_names: names of the features; the columns of a DataFrame ``X``, or ``x0, x1, ...``.
        random_state: seed of the tree.
        rule_format: how the rules store their antecedents, ``'auto'``, ``'dense'`` or ``'sparse'`` (see
            :func:`rule_base_from_intervals`). It changes memory, not predictions.
        **tree_params: other ``DecisionTreeRegressor`` parameters.

    Returns:
        a :class:`RuleBasedClassifier` with ``fidelity_``: :func:`surrogate_fidelity` on ``X`` (measure it on
        held-out data too), plus the rule counts of a snapped import.
    """
    from sklearn.tree import DecisionTreeRegressor

    rl.resolve_rule_format(rule_format, 0, 0)  # validates it before the fit
    if feature_names is None and hasattr(X, 'columns'):
        feature_names = [str(column) for column in X.columns]
    X_array = np.asarray(getattr(X, 'values', X), dtype=float)

    if hasattr(model, 'predict_proba'):
        target = np.asarray(model.predict_proba(X), dtype=float)
        classes = np.asarray(getattr(model, 'classes_', np.arange(target.shape[1])))
    else:
        warnings.warn('The model has no predict_proba: the surrogate imitates its labels.', stacklevel=2)
        labels = np.asarray(model.predict(X))
        classes = np.asarray(getattr(model, 'classes_', np.unique(labels)))
        target = (labels[:, None] == classes[None, :]).astype(float)
    if target.ndim != 2 or target.shape[1] < 2:
        raise ValueError('The model must give at least two classes.')

    tree = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=random_state, **tree_params)
    tree.fit(X_array, target)

    def source_predict(X_ref):
        return np.argmax(tree.predict(X_ref), axis=1)

    surrogate = _with_rule_format(_import_leaves(tree.tree_, classes, X_array if partitions is not None else None,
                                                 None, feature_names, None, partitions, source_predict), rule_format)
    snapped = getattr(surrogate, 'fidelity_', {})
    surrogate.fidelity_ = {**{key: value for key, value in snapped.items() if key != 'agreement'},
                           **surrogate_fidelity(surrogate, model, X)}
    return surrogate


def _plain(value):
    """A NumPy scalar or array as plain Python data, for JSON."""
    if value is None:
        return None
    return np.asarray(value).tolist()


def save_rule_classifier(model) -> str:
    """
    A :class:`RuleBasedClassifier` (or anything :func:`as_rule_classifier` accepts) as JSON text.

    Everything that decides its predictions is kept: the linguistic variables (in the text format of
    :mod:`ex_fuzzy.persistence`, crisp interval sets included), the rules as condition codes with their
    scores and weights, the inference mode, the class priors and labels, the probability weights, the rule
    distributions, and the weights of an additive model. Floats are written exactly, so the loaded model predicts the same.
    Bootstrap and permutation statistics of the rules are not kept.

    Every rule is written as version 2, with the ``[feature, code]`` pairs of its conditions (``conditions``), so
    the text grows with the conditions, not with rules x features, whatever the format of the rules in memory; the
    format (``rule_format``, ``'dense'`` or ``'sparse'``, see ``ex_fuzzy.rules.RULE_FORMATS``) is written with them
    and :func:`load_rule_classifier` gives it back. Versions of the library before 2 reject the text with a clear
    error. A :class:`OneVsRestRuleClassifier` is written as version 3, its members as documents of their own
    (each as a version 2 document, written and read as a dict, not as text). An evidential model (one with
    :class:`RuleMasses`) is written as version 4: a version 2 document with ``evidence`` (the class weights,
    numerosities and order of the masses), so that a library that does not know evidential inference rejects it
    instead of reading a winning-rule model.

    Raises:
        ValueError: for general Type-2 variables, which the text format does not hold.
    """
    return json.dumps(_classifier_document(as_rule_classifier(model)))


def _classifier_document(model) -> dict:
    """The document of :func:`save_rule_classifier` for a classifier, as a dict."""
    if isinstance(model, OneVsRestRuleClassifier):
        # Version 3: the members, each a document of its own; the shared rule base is rebuilt from them.
        return dict(format='ex_fuzzy.rule_classifier', version=3, kind='one_vs_rest', classes=_plain(model.classes_),
                    members=[_classifier_document(as_rule_classifier(member)) for member in model.members])
    master = model.rule_base
    if master.fuzzy_type() == fs.FUZZY_SETS.gt2:
        raise ValueError('General Type-2 rule bases cannot be saved.')
    rule_format = 'dense' if master.rule_format == 'dense' else 'sparse'  # rules of both formats are saved as sparse

    rule_bases = []
    for base in master.get_rulebases():
        rule_bases.append([dict(conditions=[[int(feature), int(code)] for feature, code in zip(*rule.used_antecedents())],
                                modifiers=_plain(rule.modifiers),
                                **{name: _plain(getattr(rule, name)) for name in ('score', 'weight', 'accuracy')
                                   if hasattr(rule, name)})
                           for rule in base.get_rules()])
    mixture = model.mixture
    document = dict(
        format='ex_fuzzy.rule_classifier', version=2, fuzzy_type=master.fuzzy_type().name,
        variables=persistence.save_fuzzy_variables(master.antecedents), rule_bases=rule_bases,
        consequent_names=[_plain(name) for name in master.get_consequents_names()], ds_mode=int(master.ds_mode),
        allow_unknown=bool(master.allow_unknown), class_priors=_plain(master.class_priors),
        proba_weights=_plain(getattr(master, 'proba_weights', None)),
        classes=_plain(model.classes_), rule_distributions=_plain(model.rule_distributions),
        input_dtype=None if model.input_dtype is None else np.dtype(model.input_dtype).name, link=model.link,
        mixture=None if mixture is None else dict(coef=_plain(mixture.coef_), intercept=_plain(mixture.intercept_),
                                                  C=float(mixture.C), non_negative=bool(mixture.non_negative)))
    document['rule_format'] = rule_format
    if model.masses is not None:
        document['version'] = 4
        document['evidence'] = dict(class_weights=_plain(model.masses.class_weights),
                                    numerosity=_plain(model.masses.numerosity), order=_plain(model.masses.order))
    return document


def load_rule_classifier(text: str, rule_format: str = None) -> RuleBasedClassifier:
    """
    The :class:`RuleBasedClassifier` written by :func:`save_rule_classifier`.

    Args:
        text: the JSON text.
        rule_format: format of the loaded rules: None (default) keeps the saved one (the ``rule_format`` of a
            version 2 or 3 document; dense for a version 1 one, which has none), or ``'auto'``, ``'dense'``,
            ``'sparse'`` (see :func:`resolve_import_rule_format`). Sparse rules are built from the saved
            conditions without a dense list.

    Raises:
        ValueError: if the text is not such a document, or for an unknown ``rule_format``.
    """
    return _classifier_of(json.loads(text), rule_format)


def _classifier_of(document, rule_format: str = None) -> RuleBasedClassifier:
    """The classifier that a document written by :func:`save_rule_classifier` (read as a dict) holds."""
    if not isinstance(document, dict) or document.get('format') != 'ex_fuzzy.rule_classifier':
        raise ValueError('Not a rule classifier written by save_rule_classifier.')
    if document.get('version') not in (1, 2, 3, 4):
        raise ValueError(f"Unknown rule classifier version {document.get('version')!r}.")
    if document['version'] == 3:
        if document.get('kind') != 'one_vs_rest':
            raise ValueError(f"Unknown rule classifier kind {document.get('kind')!r}.")
        members = [_classifier_of(member, rule_format) for member in document['members']]
        return OneVsRestRuleClassifier(members, classes=np.array(document['classes']))
    variables = persistence.load_fuzzy_variables(document['variables'])
    fuzzy_type = fs.FUZZY_SETS[document['fuzzy_type']]
    n_features = len(variables)
    if rule_format is None:
        rule_format = document.get('rule_format', 'dense')
    rule_format = resolve_import_rule_format(rule_format, sum(len(saved) for saved in document['rule_bases']), n_features)
    bases = []
    for consequent, saved_rules in enumerate(document['rule_bases']):
        rules_list = []
        for saved in saved_rules:
            modifiers = saved.get('modifiers')
            codes = ({int(feature): int(code) for feature, code in saved['conditions']} if 'conditions' in saved
                     else saved['antecedents'])
            rule = _make_rule(codes, consequent, n_features, rule_format)
            rule.modifiers = None if modifiers is None else np.array(modifiers)
            for name in ('score', 'weight', 'accuracy'):
                if name in saved:
                    value = saved[name]
                    setattr(rule, name, np.array(value) if isinstance(value, list) else value)
            rules_list.append(rule)
        bases.append(persistence._build_rule_base(fuzzy_type, variables, rules_list))
    master = rl.MasterRuleBase(bases, consequent_names=document['consequent_names'], ds_mode=document['ds_mode'],
                               allow_unknown=document['allow_unknown'])
    if document['class_priors'] is not None:
        master.class_priors = np.array(document['class_priors'], dtype=float)
    if document.get('proba_weights') is not None:
        master.proba_weights = tuple(float(weight) for weight in document['proba_weights'])
    mixture = None
    if document['mixture'] is not None:
        saved = document['mixture']
        n_classes = len(document['rule_bases'])
        mixture = _given_mixture(np.array(saved['coef'], dtype=float).reshape(-1, n_classes), saved['intercept'],
                                 master)
        mixture.C, mixture.non_negative = saved['C'], saved['non_negative']
    distributions = document['rule_distributions']
    masses = None
    if document['version'] == 4:
        saved = document['evidence']
        masses = RuleMasses(np.array(saved['class_weights'], dtype=float).reshape(-1, len(document['rule_bases'])),
                            np.array(saved['numerosity'], dtype=np.int64), np.array(saved['order'], dtype=np.int64))
    return RuleBasedClassifier(
        master, classes=np.array(document['classes']), mixture=mixture, link=document['link'], masses=masses,
        # reshaped: a base with no rules is saved as [], which would read back with shape (0,)
        rule_distributions=None if distributions is None else np.array(distributions, dtype=float).reshape(
            -1, len(document['rule_bases'])),
        input_dtype=None if document['input_dtype'] is None else np.dtype(document['input_dtype']).type)
