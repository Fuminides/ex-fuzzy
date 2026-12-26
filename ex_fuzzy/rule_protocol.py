"""
A standard interpretability evaluation protocol for any rule model.

Every function takes whatever :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts (a scikit-learn tree,
forest or gradient boosting model, an Ex-Fuzzy classifier, a ``MasterRuleBase``, a ``RuleBasedClassifier``)
and returns plain data: dicts of Python floats, ints, strings and lists, which ``json.dumps`` accepts.

- :func:`rule_report`: one fitted model on one evaluation set: size, predictive quality, coverage and
  overlap of the rules, and a row per rule.
- :func:`stability_report`: one learner refitted on resamples of the data, compared at three levels:
  predictions, the regions the rules cover (*spatial* stability) and the rules as written (*symbolic*
  stability). :func:`model_set_stability` does the comparison for models that are already fitted.
- :func:`spatial_similarity` and :func:`match_rules`: the spatial comparison of two rule models.
- :func:`rule_evidence`: whether the region each rule covers holds more of its class than chance, as a
  permutation test per rule: valid on held-out data, *naive* on the training data, where the search that chose
  the rules is not accounted for.
- :func:`label_null_report` and :func:`null_calibration`: the learner refitted on shuffled labels, which
  calibrates the naive evidence for that search (a null model in the sense of Méloux et al., "The Dead Salmons
  of AI Interpretability", arXiv 2512.18792); :func:`calibrated_p_values` does the comparison from stored
  numbers.
- :func:`random_rule_base`: a rule model of the same shape with random conditions, the control of what a rule
  base of that size and form scores without having learned anything; :func:`random_rule_vocabulary` says how
  many conditions it can draw from.

Definitions used throughout
---------------------------
*Firing matrix* ``F``: ``F[n, r]`` in ``[0, 1]`` is the firing strength of rule ``r`` (in the order of
``rule_base.get_rules()``) on sample ``n``, as :func:`ex_fuzzy.rule_mixture.rule_firing` computes it; interval
Type-2 strengths are averaged. It is 0 or 1 for a crisp rule (an exact import). Rule weights and dominance
scores are not part of it.

*Class of a rule*: for a winning-rule model, the label of its consequent. For an additive model, the label of
the class with its largest weight (``argmax`` of its row of ``mixture.coef_``, the first on ties), which is
the class the rule pushes towards most when it fires. For a one-vs-rest model, the class whose binary model
holds the rule; a rule of an additive member that pushes that member towards "the rest" (its largest weight is
on the rest) speaks *against* its class, and its support, confidence and evidence are measured for the other
labels (``for_class`` is False in its rows).

*Spatial similarity of two rules* (the region each covers on reference data, not their term names): 0 if
their classes differ, otherwise the fuzzy Jaccard index of their firing vectors ``a`` and ``b``,
``sum_n min(a_n, b_n) / sum_n max(a_n, b_n)``. For crisp rules this is the number of reference samples both
cover divided by the number either covers. Two rules of the same class that fire on no reference sample
cannot be told apart there and get 1.

*Spatial similarity of two rule sets* ``A`` and ``B``: the largest total similarity of a one-to-one matching
of rules of ``A`` with rules of ``B`` (``scipy.optimize.linear_sum_assignment``), divided by
``max(|A|, |B|)``. It is 1 exactly when every rule has a counterpart that covers the same reference samples
with the same strengths and class; every rule left without a counterpart in the larger set counts as a
similarity of 0, so extra rules are penalised. Two empty rule sets get 1, an empty and a non-empty one 0.
It is symmetric and does not depend on the order of the rules.

*Coverage-weighted spatial similarity of two rule sets*: the same matching, with every rule counted in
proportion to its coverage ``w`` (the sum of its firing vector, i.e. how many reference samples it fires on)
instead of once: ``sum over the matched pairs (i, j) of s_ij * (w_i + w_j)``, divided by the total coverage of
all the rules of both sets. A rule left without a counterpart adds its coverage to the denominator only. The
unweighted value asks whether every rule is reproduced, which is what a reader of a small rule base sees; the
weighted one asks whether the part of the model that covers most samples is, and is the fairer of the two for
a large ensemble, whose many small leaves vary between fits while its predictions hardly change. When no
rule fires on any reference sample the weights say nothing and it equals the unweighted value.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import eval_rules
from . import fuzzy_sets as fs
from . import rule_import
from . import rules as rl

#: Largest number of float64 entries of a temporary array in the rule-by-rule comparison (128 MB).
_CHUNK_ELEMENTS = 2 ** 24

RESAMPLES = ('bootstrap', 'subsample')

#: Default number of label permutations of the Monte Carlo test of fuzzy rules in :func:`rule_evidence`.
EVIDENCE_PERMUTATIONS = 1999


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _array(X) -> np.ndarray:
    X = np.asarray(getattr(X, 'values', X))
    if X.ndim != 2:
        raise ValueError(f'X must have two dimensions (samples x features), got {X.ndim}.')
    return X


def _firing(model: rule_import.RuleBasedClassifier, X) -> np.ndarray:
    """Firing matrix of the model on ``X``, with the model's own input conversion."""
    return model.firing(X)


def _rule_class_indexes(model: rule_import.RuleBasedClassifier) -> np.ndarray:
    """Consequent index that stands for the class of each rule (see the module docstring)."""
    if model.mixture is not None:
        coef = np.asarray(model.mixture.coef_, dtype=float)
        return np.argmax(coef, axis=1).astype(int) if len(coef) else np.zeros(0, dtype=int)
    return np.asarray(model.rule_base.get_consequents(), dtype=int)


def _rule_for_class(model: rule_import.RuleBasedClassifier) -> np.ndarray:
    """Whether each rule speaks for its class (True) or against it (False, see the module docstring)."""
    n_rules = len(model.rule_base.get_rules())
    if not isinstance(model, rule_import.OneVsRestRuleClassifier) or n_rules == 0:
        return np.ones(n_rules, dtype=bool)
    # Within member k, class 1 is class k and class 0 the rest.
    member_classes = [_rule_class_indexes(member) for member in model.members]
    return np.array([member_classes[k][position] == 1 for k, position in model.member_rule_], dtype=bool)


def _target_matrix(y_index: np.ndarray, class_indexes: np.ndarray, for_class: np.ndarray) -> np.ndarray:
    """``samples x rules``: 1 where the sample's label is what the rule speaks for (its class, or any other
    label for a rule against its class; an unknown label is not the class)."""
    match = y_index[:, None] == class_indexes[None, :]
    return np.where(for_class[None, :], match, ~match).astype(float)


def _inference_kind(model: rule_import.RuleBasedClassifier) -> str:
    if isinstance(model, rule_import.OneVsRestRuleClassifier):
        return 'one_vs_rest'
    if getattr(model, 'masses', None) is not None:
        return 'evidential'
    return 'winning_rule' if model.mixture is None else 'additive'


def _terms_kind(model: rule_import.RuleBasedClassifier) -> str:
    sets = [fuzzy_set for variable in model.rule_base.antecedents for fuzzy_set in variable.linguistic_variables]
    return 'crisp' if sets and all(isinstance(fuzzy_set, fs.intervalFS) for fuzzy_set in sets) else 'fuzzy'


def _equal_like_python(a: np.dtype, b: np.dtype) -> bool:
    """Whether NumPy's ``==`` and sort order on items of these two dtypes agree with Python's on their values: both
    strings, both integers or booleans (not a signed with an unsigned 64-bit one, which NumPy compares as floats),
    both floats, or a float and an integer that a float holds exactly."""
    if a.kind == b.kind == 'U':
        return True
    if a.kind not in 'biuf' or b.kind not in 'biuf':
        return False
    if a.kind == 'f' and b.kind == 'f':
        return True
    if a.kind != 'f' and b.kind != 'f':
        return np.result_type(a, b).kind != 'f'
    integer = b if a.kind == 'f' else a
    return integer.kind == 'b' or integer.itemsize <= 4


def _class_index_of(classes: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Position in ``classes`` of each label of ``y``, -1 for a label that is not one: what a dict of
    ``classes.tolist()`` gives label by label (the last position of a repeated class). Found by binary search when
    NumPy compares the labels as Python does (no NaN matches, as in a dict of fresh floats), else by the dict."""
    classes = np.asarray(classes)
    if len(classes) and _equal_like_python(classes.dtype, y.dtype):
        order = np.argsort(classes, kind='stable')
        ordered = classes[order]
        if not (ordered[1:] == ordered[:-1]).any():
            position = np.minimum(np.searchsorted(ordered, y), len(ordered) - 1)
            return np.where(ordered[position] == y, order[position], -1).astype(int)
    lookup = {label: index for index, label in enumerate(classes.tolist())}
    return np.array([lookup.get(label, -1) for label in y.tolist()], dtype=int)


def _summary(values: list) -> dict:
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), sd=float(values.std()), min=float(values.min()),
                max=float(values.max()), n_pairs=int(len(values)), pairs=[float(value) for value in values])


# ----------------------------------------------------------------------------------------------------------
# One model on one evaluation set
# ----------------------------------------------------------------------------------------------------------

def _predictive(model: rule_import.RuleBasedClassifier, fired, y: np.ndarray, y_index: np.ndarray) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    classes = model.classes_
    predicted = np.asarray(model._predict_of(fired))
    proba = np.asarray(model._proba_of(fired), dtype=float)
    known = y_index >= 0
    present = [c for c in range(len(classes)) if np.any(y_index == c)]

    correct = predicted == y
    recalls = [float(correct[y_index == c].mean()) for c in present]
    # A label the model does not know is its own class, with recall 0.
    unknown_labels = sorted({_plain(label) for label in y[~known].tolist()}, key=str)
    recalls += [0.0] * len(unknown_labels)

    if known.all():
        order = np.argsort(classes)
        loss = float(log_loss(y, proba[:, order], labels=classes[order]))
    else:
        # The model gives probability 0 to a label it does not know: clipped as scikit-learn clips.
        epsilon = np.finfo(float).eps
        rows = proba / proba.sum(axis=1, keepdims=True)
        true = np.where(known, rows[np.arange(len(y)), np.where(known, y_index, 0)], 0.0)
        loss = float(-np.mean(np.log(np.clip(true, epsilon, 1 - epsilon))))

    def one_vs_rest(c):
        positive = y_index == c
        return float(roc_auc_score(positive, proba[:, c])) if 0 < positive.sum() < len(y) else None

    if len(classes) == 2:
        auc = one_vs_rest(1)
        auc_classes = [] if auc is None else [_plain(classes[1])]
    else:
        per_class = {c: one_vs_rest(c) for c in present}
        scored = [c for c, value in per_class.items() if value is not None]
        auc = float(np.mean([per_class[c] for c in scored])) if scored else None
        auc_classes = [_plain(classes[c]) for c in scored]

    return dict(accuracy=float(correct.mean()), balanced_accuracy=float(np.mean(recalls)), log_loss=loss,
                roc_auc=auc, roc_auc_classes=auc_classes,
                classes_absent_from_y=[_plain(classes[c]) for c in range(len(classes)) if c not in present],
                labels_unknown_to_model=unknown_labels)


def _coverage(firing: np.ndarray) -> dict:
    n_samples = firing.shape[0]
    if firing.shape[1] == 0:
        return dict(coverage=0.0, overlap=0.0, fuzzy_coverage=0.0, fuzzy_overlap=0.0)
    fired = firing > 0
    covered = fired.any(axis=1)
    n_covered = int(covered.sum())
    return dict(
        coverage=n_covered / n_samples,
        overlap=float(fired.sum(axis=1)[covered].mean()) if n_covered else 0.0,
        fuzzy_coverage=float(firing.max(axis=1).mean()),
        fuzzy_overlap=float(firing.sum(axis=1)[covered].mean()) if n_covered else 0.0)


class _FiredRuleBase:
    """A rule base whose firing strengths on the samples under evaluation are already computed: what
    ``eval_rules.evalRuleBase`` asks it to fire it gets from them, and everything else from the rule base."""

    def __init__(self, rule_base, raw_firing: np.ndarray):
        self._rule_base, self._raw_firing = rule_base, raw_firing

    def compute_firing_strengths(self, X, precomputed_truth=None) -> np.ndarray:
        return self._raw_firing

    def __getattr__(self, name):
        return getattr(self._rule_base, name)


def _crisp_support_confidence(firing: np.ndarray, y_index: np.ndarray, class_indexes: np.ndarray,
                              for_class: np.ndarray, n_classes: int) -> tuple:
    """Support and confidence of rules whose firing is 0 or 1 on every sample, from counts: sums of 0/1 values are
    integers, exact in any order (``evalRuleBase`` and the matrix form below sum the same integers). A rule against its
    class speaks for every other label, an unknown one included."""
    n_samples, n_rules = firing.shape
    known = np.flatnonzero(y_index >= 0)
    onehot = np.zeros((n_samples, n_classes))
    onehot[known, y_index[known]] = 1.0
    of_class = (firing.T @ onehot)[np.arange(n_rules), class_indexes]
    totals = firing.sum(axis=0)
    matched = np.where(for_class, of_class, totals - of_class)
    return matched / n_samples, np.divide(matched, totals, out=np.zeros_like(matched), where=totals > 0)


def _fuzzy_support_confidence(firing: np.ndarray, y_index: np.ndarray, consequents: np.ndarray) -> tuple:
    """``evalRuleBase.compute_pattern_support`` and ``compute_pattern_confidence`` of a Type-1 firing matrix, forming
    each rule's sums as they do: the mean of the firing times the 0/1 match, a sum of the firing and a sum of the
    firing of the matching samples, each a pairwise sum of one contiguous vector (the rule's row of the transposed
    matrix, which holds the same values as its strided column)."""
    n_samples, n_rules = firing.shape
    rows = np.ascontiguousarray(firing.T)
    matches = {}
    support, confidence = np.zeros(n_rules), np.zeros(n_rules)
    for index in range(n_rules):
        label = int(consequents[index])
        if label not in matches:
            hit = y_index == label
            matches[label] = hit, hit.astype(float)
        hit, weight = matches[label]
        row = rows[index]
        support[index] = np.mean(row * weight)
        total = np.sum(row)
        if total != 0:
            confidence[index] = np.sum(row[hit]) / total
    return support, confidence


def _rule_rows(model: rule_import.RuleBasedClassifier, fired, y_index: np.ndarray) -> list:
    rules_list = model.rule_base.get_rules()
    if not rules_list:
        return []
    firing = fired.matrix
    additive = model.mixture is not None
    consequents = np.asarray(model.rule_base.get_consequents(), dtype=int)
    class_indexes = _rule_class_indexes(model)

    for_class = _rule_for_class(model)

    coverage = firing.mean(axis=0)
    by_evaluator = np.array_equal(class_indexes, consequents) and for_class.all()
    # evalRuleBase's own arithmetic is reproduced for Type-1 strengths held as float64 (an interval Type-2 rule base
    # averages its two bounds, and strengths of another dtype are summed in it): those keep its route.
    raw = fired.raw
    reproduced = not by_evaluator or (model.rule_base.fuzzy_type() == fs.FUZZY_SETS.t1 and raw.ndim == 2
                                      and raw.dtype == np.float64)
    if reproduced and np.all((firing == 0) | (firing == 1)):
        support, confidence = _crisp_support_confidence(firing, y_index, class_indexes, for_class, int(model.nclasses_))
    elif by_evaluator and reproduced:
        support, confidence = _fuzzy_support_confidence(firing, y_index, consequents)
    elif by_evaluator:
        evaluator = eval_rules.evalRuleBase(_FiredRuleBase(model.rule_base, fired.raw), fired.prepared, y_index)
        support = np.asarray(evaluator.compute_pattern_support(), dtype=float)
        confidence = np.asarray(evaluator.compute_pattern_confidence(), dtype=float)
    else:
        # An additive rule filed under another class than that of its largest weight, or a one-vs-rest rule
        # against its class: evalRuleBase's definitions, with what the rule speaks for in place of its consequent.
        match = _target_matrix(y_index, class_indexes, for_class)
        matched = (firing * match).sum(axis=0)
        totals = firing.sum(axis=0)
        support = matched / firing.shape[0]
        confidence = np.divide(matched, totals, out=np.zeros_like(matched), where=totals > 0)

    if isinstance(model, rule_import.OneVsRestRuleClassifier):
        importance_name, importance = model._importance_of(fired.members)
    elif additive:
        importance = coverage * np.abs(np.asarray(model.mixture.coef_, dtype=float)).mean(axis=1)
        importance_name = 'mean_abs_contribution'
    elif getattr(model, 'masses', None) is not None:
        # The mass a rule puts on its own class, w_rc * mu, before combination: mean firing times that weight.
        weights = model.masses.class_weights[np.arange(len(rules_list)), class_indexes]
        importance = coverage * weights
        importance_name = 'mean_class_mass'
    else:
        winners = model._winners_of(fired)
        importance = np.bincount(winners[winners >= 0], minlength=len(rules_list)) / firing.shape[0]
        importance_name = 'win_share'

    # Both read the rules' conditions only, so a sparse rule over thousands of features costs its conditions.
    n_conditions = np.diff(rl.rule_condition_arrays(rules_list)[0])
    rows = []
    for index, rule in enumerate(rules_list):
        rows.append({
            'index': index,
            'rule': rl.antecedent_text(rule, model.rule_base.antecedents),
            'class': _plain(model.classes_[class_indexes[index]]),
            'for_class': bool(for_class[index]),
            'n_conditions': int(n_conditions[index]),
            'coverage': float(coverage[index]),
            'support': float(support[index]),
            'confidence': float(confidence[index]),
            importance_name: float(importance[index]),
        })
    return rows


def rule_report(model, X, y, per_rule: bool = True, firing=None) -> dict:
    """
    Size, predictive quality, coverage and per-rule evaluation of one fitted rule model on ``(X, y)``.

    Args:
        model: anything :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts.
        X: evaluation samples (samples x features), an array or a DataFrame.
        y: their labels, in the model's label space (``classes_``).
        per_rule: if False, the ``rules`` list is left out (it has one row per rule, which is long for an
            imported ensemble).
        firing: the model's firing matrix on ``X``, if the caller has it (``RuleBasedClassifier.firing(X)`` of the
            model given, which must then be a ``RuleBasedClassifier``): the report uses it instead of firing the
            rules. It must be exactly what that call returns; the report is the same either way.

    Returns:
        dict with:

        - ``inference``: ``'winning_rule'`` (the rule with the largest association degree decides),
          ``'additive'`` (class scores are a bias plus the weighted firing of every rule), ``'evidential'``
          (the masses of the rules that fire are combined by Dempster's rule, ``rule_import.RuleMasses``) or
          ``'one_vs_rest'``
          (one binary rule model per class, see ``rule_import.OneVsRestRuleClassifier``; the class of a rule is
          the class whose model holds it, and its importance is measured within that model); ``link``: for an
          additive model, how scores become probabilities, else None; ``terms``: ``'crisp'`` when every term
          is a ``fuzzy_sets.intervalFS`` (an exact import), else ``'fuzzy'`` (linguistic terms: a snapped
          import or a native model).
        - ``n_samples``, ``n_classes``.
        - ``size``: ``RuleBasedClassifier.complexity()``: ``n_rules``, ``n_conditions``,
          ``mean_rule_length``, ``n_features_used``.
        - ``predictive``, from the model's ``predict`` and ``predict_proba``:

          - ``accuracy``: share of samples with the right label.
          - ``balanced_accuracy``: mean recall over the classes present in ``y``.
          - ``log_loss``: mean negative log-probability of the true class (natural logarithm), as
            ``sklearn.metrics.log_loss`` with the model's classes as labels.
          - ``roc_auc``: two classes: area under the ROC curve of the probability of the second class
            (``classes_[1]``). More: one-vs-rest area of each class, averaged with equal weights (macro)
            over the classes in ``roc_auc_classes``.
          - Classes of the model that do not occur in ``y`` (``classes_absent_from_y``) have no recall and
            no ROC curve: they are left out of both averages, and ``roc_auc`` is None when no class can be
            scored (``y`` holds a single class). Labels of ``y`` that the model does not know
            (``labels_unknown_to_model``) are always errors: each is a class with recall 0 in
            ``balanced_accuracy``, and its samples enter ``log_loss`` with the smallest probability that
            scikit-learn's clipping allows.

        - ``coverage``, from the firing matrix (see the module docstring):

          - ``coverage``: share of samples that fire at least one rule (firing > 0).
          - ``overlap``: mean number of rules with firing > 0, over the covered samples (1 for a tree).
          - ``fuzzy_coverage``: mean over all the samples of the largest firing strength.
          - ``fuzzy_overlap``: mean over the covered samples of the sum of the firing strengths.
            For crisp rules the two fuzzy values equal the two crisp ones.

        - ``rules``: one dict per rule, in ``rule_base.get_rules()`` order: ``index``; ``rule`` (its
          antecedent as text); ``class`` (see the module docstring); ``for_class`` (False for a one-vs-rest
          rule against its class, which is then measured on the other labels); ``n_conditions``; ``coverage``,
          the mean firing strength; ``support``, the mean of firing times [label = class of the rule];
          ``confidence``, the firing-weighted share of the rule's own class among what it fires on (0 for a
          rule that never fires), the last two as ``eval_rules.evalRuleBase`` computes them; and

          - winning-rule models: ``win_share``, the share of samples whose prediction this rule decides
            (they add up to ``coverage`` at most);
          - additive models: ``mean_abs_contribution``, the mean over samples and classes of
            ``|contributions(X)[n, rule, class]|``, that is mean firing times the mean absolute weight.
          - evidential models: ``mean_class_mass``, the mean over samples of the mass the rule puts on its class
            before combination, mean firing times its weight of that class.

    Raises:
        ValueError: if ``X`` and ``y`` disagree in length or are empty.
        TypeError: for a model with no rule form (see ``as_rule_classifier``).
    """
    model = rule_import.as_rule_classifier(model)
    y = np.asarray(getattr(y, 'values', y)).ravel()
    n_samples = _array(X).shape[0]
    if n_samples == 0 or len(y) != n_samples:
        raise ValueError(f'X has {n_samples} samples and y {len(y)}; both must be the same, and not empty.')
    y_index = _class_index_of(model.classes_, y)

    # The rules fire once, and the predictions, probabilities, coverage, support, confidence and importance of the
    # rules are derived from that one firing.
    fired = model._fire(X, _checked_firing(model, firing, n_samples))
    report = dict(
        inference=_inference_kind(model),
        link=model.link if model.mixture is not None else None,
        terms=_terms_kind(model),
        n_samples=int(n_samples),
        n_classes=int(model.nclasses_),
        size=model.complexity(),
        predictive=_predictive(model, fired, y, y_index),
        coverage=_coverage(fired.matrix))
    if per_rule:
        report['rules'] = _rule_rows(model, fired, y_index)
    return report


# ----------------------------------------------------------------------------------------------------------
# Evidence for each rule: is the region it covers enriched in its class?
# ----------------------------------------------------------------------------------------------------------

def _labels_index(model: rule_import.RuleBasedClassifier, y) -> np.ndarray:
    return _class_index_of(model.classes_, np.asarray(getattr(y, 'values', y)).ravel())


def _checked_firing(model: rule_import.RuleBasedClassifier, firing, n_samples: int):
    """The firing matrix a caller gave, as an array, or None; it must have a row per sample and a column per rule."""
    if firing is None:
        return None
    firing = np.asarray(firing, dtype=float)
    shape = (n_samples, len(model.rule_base.get_rules()))
    if firing.shape != shape:
        raise ValueError(f'firing has shape {firing.shape}; this model and these samples give {shape}.')
    # Row-major and in one piece, as the model's own firing is: the matrix products then take the same route.
    return np.ascontiguousarray(firing)


def _firing_blocks(model: rule_import.RuleBasedClassifier, X, firing=None):
    """The firing matrix in blocks of samples of about ``rules.FIRING_BLOCK_BYTES``: ``(start, stop, block)``.
    A ``firing`` matrix already computed is cut into the same blocks instead of firing the rules; a block that is
    not the whole matrix is copied, so that it lies in memory of its own as a block that was just fired does."""
    X = _array(X)
    rows = max(1, rl.FIRING_BLOCK_BYTES // (8 * max(len(model.rule_base.get_rules()), 1)))
    for start in range(0, X.shape[0], rows):
        stop = min(start + rows, X.shape[0])
        if firing is None:
            block = np.asarray(_firing(model, X[start:stop]), dtype=float)
        else:
            block = firing if stop - start == X.shape[0] else np.array(firing[start:stop])
        yield start, stop, block


def _enrichment_sums(model: rule_import.RuleBasedClassifier, X, y_index: np.ndarray, keep: np.ndarray = None,
                     keep_fuzzy: bool = False, keep_fired: bool = False, firing=None) -> dict:
    """The sums the enrichment statistics need, accumulated over blocks of samples.

    ``keep`` marks the rules whose firing columns are kept whole (for the Monte Carlo test); ``keep_fuzzy`` keeps the
    whole firing matrix, but only if some rule is not crisp (and then ``keep_fired`` is implied). With ``keep_fired``
    the samples x rules matrix of ``firing > 0`` is kept too (one byte per entry)."""
    n_rules = len(model.rule_base.get_rules())
    n_classes = int(model.nclasses_)
    class_indexes = _rule_class_indexes(model)
    for_class = _rule_for_class(model)
    keep_fired = keep_fired or keep_fuzzy
    by_class = np.zeros((n_rules, n_classes))
    total, squares = np.zeros(n_rules), np.zeros(n_rules)
    covered = np.zeros(n_rules, dtype=np.int64)
    crisp = np.ones(n_rules, dtype=bool)
    kept, fired = [], []
    for start, stop, block in _firing_blocks(model, X, firing):
        labels = y_index[start:stop]
        onehot = np.zeros((stop - start, n_classes))
        known = labels >= 0
        onehot[np.flatnonzero(known), labels[known]] = 1.0
        by_class += block.T @ onehot
        positive = block > 0
        crisp_block = np.all((block == 0) | (block == 1), axis=0)
        if crisp_block.all():
            # 0/1 values: the three sums are one count, an integer that is exact whatever the order of the additions
            count = positive.sum(axis=0)
            total += count
            squares += count
            covered += count
        else:
            total += block.sum(axis=0)
            squares += np.square(block).sum(axis=0)
            covered += positive.sum(axis=0)
        crisp &= crisp_block
        if keep_fuzzy and not crisp.all():
            if not kept:
                # The blocks before this one were crisp in every column: they hold 0 and 1, which is what ``fired`` holds.
                kept.extend(earlier.astype(float) for earlier in fired)
            kept.append(block)
        elif keep is not None and keep.any():
            kept.append(block[:, keep])
        if keep_fired:
            fired.append(positive)
    of_class = by_class[np.arange(n_rules), class_indexes] if n_rules else np.zeros(0)
    # A rule against its class speaks for every other label (unknown labels included).
    observed = np.where(for_class, of_class, total - of_class)
    # The columns of chosen rules are concatenated as before (that array's memory layout is what the Monte Carlo test's
    # products have always received); the whole matrix of a single block is not copied.
    if keep_fuzzy:
        kept_matrix = kept[0] if len(kept) == 1 else np.concatenate(kept) if kept else None
    else:
        kept_matrix = np.concatenate(kept) if kept else None
    return dict(class_indexes=class_indexes, for_class=for_class, observed=observed, total=total, squares=squares,
                covered=covered, crisp=crisp, kept=kept_matrix,
                fired=fired[0] if len(fired) == 1 else np.concatenate(fired) if fired else None)


def _enrichment_z(observed: np.ndarray, total: np.ndarray, squares: np.ndarray, n_class: np.ndarray,
                  n_samples: int) -> np.ndarray:
    """Standardised firing-weighted count of each rule's class, with the exact mean and variance of its
    distribution under a random permutation of the labels."""
    n = float(n_samples)
    expected = n_class / n * total
    if n_samples < 2:
        return np.zeros_like(observed)
    spread = np.clip(squares - np.square(total) / n, 0.0, None)  # sum of (f_i - mean f)^2
    variance = n_class * (n - n_class) / (n * (n - 1.0)) * spread
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(variance > 0, (observed - expected) / np.sqrt(variance), 0.0)
    return z


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    if m == 0:
        return p_values
    order = np.argsort(p_values)
    ranked = p_values[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def _holm(p_values: np.ndarray) -> np.ndarray:
    """Holm's step-down adjusted p-values: ``max_{j <= i} (m - j + 1) p_(j)`` for the ``i``-th smallest, capped at 1."""
    m = len(p_values)
    if m == 0:
        return p_values
    order = np.argsort(p_values)
    ranked = p_values[order] * (m - np.arange(m))
    out = np.empty(m)
    out[order] = np.clip(np.maximum.accumulate(ranked), 0.0, 1.0)
    return out


def _monte_carlo_log10_p(kept: np.ndarray, kept_classes: np.ndarray, kept_for_class: np.ndarray,
                         observed: np.ndarray, y_index: np.ndarray, n_permutations: int,
                         rng: np.random.Generator) -> np.ndarray:
    """One-sided Monte Carlo p-values (log10) of the firing-weighted class counts of the kept rules: the share
    of label permutations, the observed labels counted as one, whose count is at least the observed one."""
    n_samples = len(y_index)
    at_least = np.zeros(len(observed))
    tolerance = 1e-9 * np.maximum(1.0, np.abs(observed))
    chunk = max(1, min(int(n_permutations), _CHUNK_ELEMENTS // 8 // max(n_samples, 1)))
    # The firing columns and thresholds of each (label, direction) group are the same in every chunk.
    groups = []
    for label in np.unique(kept_classes):
        by_direction = []
        for direction in (True, False):
            rules_of = np.flatnonzero((kept_classes == label) & (kept_for_class == direction))
            if len(rules_of):
                by_direction.append((direction, rules_of, kept[:, rules_of].T,
                                     (observed[rules_of] - tolerance[rules_of])[:, None]))
        groups.append((label, by_direction))
    # The labels themselves are shuffled, as int64 (NumPy's shuffle has a fast path for 8-byte items). Generator.permuted
    # draws one bounded integer per element whatever the items are, so this is the permutation of an index matrix
    # followed by a gather, with the same stream (the generator ends in the same state).
    rows = np.tile(np.asarray(y_index, dtype=np.int64), (chunk, 1))
    done = 0
    while done < n_permutations:
        size = min(chunk, int(n_permutations) - done)
        permuted = rng.permuted(rows[:size], axis=1)  # size x samples
        for label, by_direction in groups:
            is_label = permuted == label
            for direction, rules_of, columns, threshold in by_direction:
                target = is_label if direction else ~is_label
                counts = columns @ target.T.astype(float)  # rules x permutations
                at_least[rules_of] += (counts >= threshold).sum(axis=1)
        done += size
    return np.log10((1.0 + at_least) / (int(n_permutations) + 1.0))


def rule_evidence(model, X, y, alpha: float = 0.05, n_permutations: int = EVIDENCE_PERMUTATIONS,
                  max_kept_entries: int = _CHUNK_ELEMENTS, random_state=None, firing=None) -> dict:
    """
    Tests, for every rule, whether the samples it fires on hold more of its class than chance would give.

    The statistic of a rule ``r`` of class ``c`` is its firing-weighted count of class ``c``,
    ``S_r = sum_n F[n, r] * [y_n = c]``, and the null hypothesis is that the labels are exchangeable with respect
    to the rule's firing: the p-value is the probability that a random permutation of ``y`` gives a count of
    at least ``S_r``. For a crisp rule (firing 0 or 1 on every sample, as every exact import) that is the exact
    hypergeometric tail; for a fuzzy one it is a Monte Carlo estimate over ``n_permutations`` permutations,
    which is a valid p-value at any number of permutations but cannot go below ``1 / (n_permutations + 1)``.
    Both test the same hypothesis, so their decisions can be compared.

    Read the result according to the data:

    - On data the model was not fitted on, the p-values are valid: they say whether each rule's region is
      enriched in its class on new data.
    - On the training data they are the *naive* p-values a reader would compute from the rule base. They do
      not account for the search that chose the rules from many candidates, and a learner fitted to shuffled
      labels also returns rules with small naive p-values. :func:`label_null_report` calibrates them.

    Args:
        model: anything :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts.
        X: samples (samples x features).
        y: their labels, in the model's label space. Labels the model does not know count as no class.
        alpha: level of the counts of significant rules.
        n_permutations: permutations of the Monte Carlo test of fuzzy rules.
        max_kept_entries: largest ``samples x fuzzy rules`` firing matrix kept for the Monte Carlo test;
            above it the fuzzy rules get no p-value (``p_method`` 'none') and the result says why.
        random_state: seed of the permutations.
        firing: the model's firing matrix on ``X``, if the caller has it (``RuleBasedClassifier.firing(X)`` of the
            model given, which must then be a ``RuleBasedClassifier``): the test uses it instead of firing the
            rules. It must be exactly what that call returns; the result is the same either way.

    Returns:
        dict with:

        - ``n_samples``, ``n_rules``, ``n_rules_firing`` (rules with firing > 0 on some sample: only these are
          tested), ``alpha``, ``n_permutations``.
        - ``n_significant``: rules whose Benjamini--Hochberg adjusted p-value (``q_value``) is at most ``alpha``
          among the rules tested; ``share_significant``: that count over ``n_rules``;
          ``coverage_significant``: share of samples that fire at least one of those rules.
        - ``n_significant_holm``, ``share_significant_holm``, ``coverage_significant_holm``: the same with Holm's
          step-down adjusted p-values (``holm_value``), which bound the chance of any false rule (family-wise
          error) instead of their expected share among those found: a sensitivity analysis of the default.
        - ``max_z``: the largest ``z`` of any rule (None without rules); the statistic that
          :func:`label_null_report` compares with refits on shuffled labels.
        - ``monte_carlo_skipped``: why fuzzy rules got no p-value, or None.
        - ``rules``: one dict per rule, in ``rule_base.get_rules()`` order: ``index``, ``class``, ``for_class``
          (False for a one-vs-rest rule against its class: then the labels it speaks for are all the others,
          and ``base_rate`` and ``confidence`` are theirs), ``n_covered``
          (samples with firing > 0), ``firing_total`` (``sum_n F[n, r]``), ``n_effective`` (Kish's effective
          number of samples, ``firing_total ** 2 / sum_n F[n, r] ** 2``, ``n_covered`` for a crisp rule),
          ``confidence`` (``S_r / firing_total``), ``base_rate`` (share of class ``c`` in ``y``), ``lift``
          (``confidence / base_rate``), ``z`` (``S_r`` standardised with its exact mean and variance under
          permutation), ``log10_p_value``, ``p_value``, ``p_method`` ('exact', 'monte_carlo', or 'none' for a
          rule that never fires), ``q_value`` and ``holm_value``. Values that do not exist are None.

    Raises:
        ValueError: if ``X`` and ``y`` disagree in length or are empty, or for a bad argument.
    """
    from scipy.stats import hypergeom

    if not 0.0 < alpha < 1.0:
        raise ValueError(f'alpha must be in (0, 1), got {alpha}.')
    if int(n_permutations) < 1:
        raise ValueError(f'n_permutations must be at least 1, got {n_permutations}.')
    model = rule_import.as_rule_classifier(model)
    y_index = _labels_index(model, y)
    n_samples = _array(X).shape[0]
    if n_samples == 0 or len(y_index) != n_samples:
        raise ValueError(f'X has {n_samples} samples and y {len(y_index)}; both must be the same, and not empty.')
    rules_list = model.rule_base.get_rules()
    n_rules = len(rules_list)
    firing = _checked_firing(model, firing, n_samples)

    # The Monte Carlo test needs the whole firing column of every fuzzy rule. When every column fits, one pass
    # keeps them all; otherwise a first pass finds the fuzzy rules and a second keeps theirs, if they fit.
    keep_all = n_samples * n_rules <= max_kept_entries
    # The samples covered by a significant rule are read off the first pass's ``firing > 0``, a byte per entry, which
    # is kept when it takes no more bytes than ``max_kept_entries`` floats; above that a last pass fires the model again.
    keep_fired = n_samples * n_rules <= 8 * max_kept_entries
    sums = _enrichment_sums(model, X, y_index, keep_fuzzy=keep_all, keep_fired=keep_fired, firing=firing)
    fired_matrix = sums['fired']
    fuzzy = ~sums['crisp'] & (sums['covered'] > 0)
    skipped = None
    if keep_all:
        if sums['kept'] is not None:
            sums['kept'] = sums['kept'][:, fuzzy]
    elif fuzzy.any() and n_samples * int(fuzzy.sum()) > max_kept_entries:
        skipped = (f'{int(fuzzy.sum())} fuzzy rules on {n_samples} samples exceed max_kept_entries='
                   f'{max_kept_entries}: their Monte Carlo test was not run.')
        fuzzy = np.zeros(n_rules, dtype=bool)
    elif fuzzy.any():
        sums = _enrichment_sums(model, X, y_index, keep=fuzzy, firing=firing)
    kept_rules = fuzzy

    class_indexes, for_class = sums['class_indexes'], sums['for_class']
    class_counts = np.bincount(y_index[y_index >= 0], minlength=int(model.nclasses_)).astype(float)
    n_class = class_counts[class_indexes] if n_rules else np.zeros(0)
    n_class = np.where(for_class, n_class, n_samples - n_class)  # samples with a label the rule speaks for
    observed, total = sums['observed'], sums['total']
    z = _enrichment_z(observed, total, sums['squares'], n_class, n_samples)

    log10_p = np.full(n_rules, np.nan)
    method = np.array(['none'] * n_rules, dtype=object)
    exact = sums['crisp'] & (sums['covered'] > 0)
    if exact.any():
        successes = np.rint(observed[exact]).astype(np.int64)
        draws = np.rint(total[exact]).astype(np.int64)
        log10_p[exact] = hypergeom.logsf(successes - 1, n_samples, n_class[exact].astype(np.int64), draws) / np.log(10)
        method[exact] = 'exact'
    if kept_rules.any():
        rng = np.random.default_rng(random_state)
        log10_p[kept_rules] = _monte_carlo_log10_p(sums['kept'], class_indexes[kept_rules], for_class[kept_rules],
                                                   observed[kept_rules], y_index, n_permutations, rng)
        method[kept_rules] = 'monte_carlo'
    log10_p = np.minimum(log10_p, 0.0)  # rounding of the hypergeometric tail

    tested = np.flatnonzero(method != 'none')
    q_values = np.full(n_rules, np.nan)
    q_values[tested] = _benjamini_hochberg(np.power(10.0, log10_p[tested]))
    significant = tested[q_values[tested] <= alpha]
    holm_values = np.full(n_rules, np.nan)
    holm_values[tested] = _holm(np.power(10.0, log10_p[tested]))
    significant_holm = tested[holm_values[tested] <= alpha]

    def coverage_of(rules: np.ndarray) -> float:
        """Share of samples that fire at least one of ``rules``."""
        if not len(rules):
            return 0.0
        if fired_matrix is not None:
            return float(fired_matrix[:, rules].any(axis=1).mean())
        fired = np.zeros(n_samples, dtype=bool)
        for start, stop, block in _firing_blocks(model, X, firing):
            fired[start:stop] = (block[:, rules] > 0).any(axis=1)
        return float(fired.mean())

    coverage_significant = coverage_of(significant)
    # Holm's rules are a subset of Benjamini--Hochberg's: the same coverage when both sets are equal.
    coverage_significant_holm = coverage_significant if len(significant_holm) == len(significant) \
        else coverage_of(significant_holm)

    def number(value):
        return None if value is None or not np.isfinite(value) else float(value)

    base_rates = n_class / n_samples
    rows = []
    for index in range(n_rules):
        fired_total = float(total[index])
        confidence = observed[index] / fired_total if fired_total > 0 else None
        rows.append(dict(
            index=index, **{'class': _plain(model.classes_[class_indexes[index]])},
            for_class=bool(for_class[index]),
            n_covered=int(sums['covered'][index]), firing_total=fired_total,
            n_effective=fired_total ** 2 / sums['squares'][index] if sums['squares'][index] > 0 else 0.0,
            confidence=number(confidence), base_rate=float(base_rates[index]),
            lift=number(confidence / base_rates[index]) if confidence is not None and base_rates[index] > 0 else None,
            z=float(z[index]), log10_p_value=number(log10_p[index]),
            p_value=number(np.power(10.0, log10_p[index])) if np.isfinite(log10_p[index]) else None,
            p_method=str(method[index]), q_value=number(q_values[index]),
            holm_value=number(holm_values[index])))
    return dict(n_samples=int(n_samples), n_rules=int(n_rules), n_rules_firing=int(len(tested)), alpha=float(alpha),
                n_permutations=int(n_permutations), n_significant=int(len(significant)),
                share_significant=float(len(significant) / n_rules) if n_rules else 0.0,
                coverage_significant=coverage_significant,
                n_significant_holm=int(len(significant_holm)),
                share_significant_holm=float(len(significant_holm) / n_rules) if n_rules else 0.0,
                coverage_significant_holm=coverage_significant_holm,
                max_z=float(z.max()) if n_rules else None, monte_carlo_skipped=skipped, rules=rows)


def calibrated_p_values(observed_z, null_max_z) -> list:
    """
    Selection-aware p-values of rules from refits on shuffled labels (the single-step max-T method).

    Args:
        observed_z: the ``z`` of every rule of the fitted model on its training data (:func:`rule_evidence`).
        null_max_z: for every refit of the same learner on the same data with shuffled labels, the largest
            ``z`` of its rules on that data and those labels (``max_z``); None for a refit without rules.

    Returns:
        one p-value per rule, ``(1 + #{draws whose max_z >= z}) / (draws + 1)``. Each is valid for its rule
        whatever the number of draws, and comparing every rule with the null maximum controls the chance of
        any false discovery in the rule base (family-wise), so no further correction is needed. The smallest
        attainable value is ``1 / (draws + 1)``.

    Raises:
        ValueError: without draws.
    """
    null = np.array([-np.inf if value is None else float(value) for value in null_max_z])
    if len(null) == 0:
        raise ValueError('At least one refit on shuffled labels is needed.')
    observed = np.asarray(observed_z, dtype=float)
    at_least = (null[None, :] >= observed[:, None]).sum(axis=1) if len(observed) else np.zeros(0)
    return [float(value) for value in (1.0 + at_least) / (len(null) + 1.0)]


def permuted_labels(y, random_state):
    """``y`` in a random order (an array, or a Series with the original index), the class counts kept."""
    rng = np.random.default_rng(random_state)
    values = np.asarray(getattr(y, 'values', y)).ravel()
    shuffled = values[rng.permutation(len(values))]
    if hasattr(y, 'index') and hasattr(y, 'iloc'):
        return type(y)(shuffled, index=y.index, name=getattr(y, 'name', None))
    return shuffled


def _refit_evidence_and_prediction(null_model: rule_import.RuleBasedClassifier, X, labels, prepared: dict,
                                   **evidence_arguments) -> tuple:
    """``(rule_evidence(null_model, X, labels), null_model.predict(X))``, firing the rules once and preparing ``X`` once
    for all the refits that read their inputs at the same precision (``prepared`` holds the arrays by dtype).

    The firing is shared when it is one block of samples (as a model's own firing is then); a larger one is computed
    in blocks by each of the two calls, as it always was, and so is anything that ``rule_evidence`` would reject."""
    n_samples = _array(X).shape[0]
    rows = max(1, rl.FIRING_BLOCK_BYTES // (8 * max(len(null_model.rule_base.get_rules()), 1)))
    if n_samples == 0 or len(np.asarray(getattr(labels, 'values', labels)).ravel()) != n_samples or rows < n_samples:
        return rule_evidence(null_model, X, labels, **evidence_arguments), null_model.predict(X)
    dtype = None if null_model.input_dtype is None else np.dtype(null_model.input_dtype)
    if dtype not in prepared:
        prepared[dtype] = null_model._inputs(X)
    firing = null_model._firing_matrix(prepared[dtype])
    fired = null_model._firing_of(prepared[dtype], firing)
    return rule_evidence(null_model, X, labels, firing=firing, **evidence_arguments), null_model._predict_of(fired)


def null_calibration(model, X, y, null_models: list, null_labels: list, alpha: float = 0.05,
                     n_permutations: int = EVIDENCE_PERMUTATIONS, random_state=None) -> dict:
    """
    Compares a fitted rule model with refits of its learner on shuffled labels: the dead-salmon test of a
    rule base.

    A learner run on data whose labels carry no information still returns rules, and some of them look
    significant on the data they were chosen on. The refits measure how much in-sample evidence the learner's
    search produces on such data, and every rule of the real model is compared with that.

    Args:
        model: the rule model fitted on ``(X, y)`` (anything ``as_rule_classifier`` accepts).
        X: its training samples.
        y: its training labels.
        null_models: the same learner, run the same way, on ``(X, null_labels[b])``.
        null_labels: the shuffled labels of every refit (:func:`permuted_labels`), in the same order.
        alpha: level of the counts.
        n_permutations: permutations of the naive Monte Carlo test of fuzzy rules (:func:`rule_evidence`).
        random_state: seed of those permutations.

    Returns:
        dict with:

        - ``n_draws``, ``alpha``.
        - ``naive``: :func:`rule_evidence` of the model on its training data, the p-values a reader would
          compute, each rule's ``calibrated_p_value`` added to its row.
        - ``n_naive_significant``: rules significant by the naive test (adjusted for the number of rules);
          ``n_calibrated_significant``: rules whose calibrated p-value is at most ``alpha``.
        - ``null_max_z``: the largest ``z`` of each refit (None for one without rules); ``observed_max_z``.
        - ``null_n_naive_significant``: for each refit, how many of its rules the naive test calls
          significant on the shuffled labels it was fitted on: the false discoveries a reader would make.
        - ``balanced_accuracy``: the model's balanced accuracy on its training data, ``null_balanced_accuracy``
          that of each refit on its own shuffled labels, and ``balanced_accuracy_p_value``, the Monte Carlo
          p-value of the first among them. Balanced accuracy (decided with the user, 2026-12-13) because its
          chance level is 1/K whatever the class balance, so it compares across tasks, and it favours no
          learner's training objective; any statistic gives a valid p-value.

    Raises:
        ValueError: if the numbers of refits and label vectors differ, or there are none.
    """
    if len(null_models) != len(null_labels) or not null_models:
        raise ValueError(f'{len(null_models)} refits and {len(null_labels)} label vectors; they must match and '
                         'not be empty.')
    from sklearn.metrics import balanced_accuracy_score

    model = rule_import.as_rule_classifier(model)
    rng = np.random.default_rng(random_state)
    naive = rule_evidence(model, X, y, alpha=alpha, n_permutations=n_permutations, random_state=rng)
    null_max, null_found, null_accuracy = [], [], []
    prepared = {}
    for null_model, labels in zip(null_models, null_labels):
        null_model = rule_import.as_rule_classifier(null_model)
        evidence, predicted = _refit_evidence_and_prediction(null_model, X, labels, prepared, alpha=alpha,
                                                             n_permutations=n_permutations, random_state=rng)
        null_max.append(evidence['max_z'])
        null_found.append(evidence['n_significant'])
        null_accuracy.append(float(balanced_accuracy_score(np.asarray(getattr(labels, 'values', labels)).ravel(),
                                                           predicted)))
    calibrated = calibrated_p_values([row['z'] for row in naive['rules']], null_max)
    for row, value in zip(naive['rules'], calibrated):
        row['calibrated_p_value'] = value
    accuracy = float(balanced_accuracy_score(np.asarray(getattr(y, 'values', y)).ravel(), model.predict(X)))
    return dict(n_draws=len(null_models), alpha=float(alpha), naive=naive,
                n_naive_significant=naive['n_significant'],
                n_calibrated_significant=int(sum(value <= alpha for value in calibrated)),
                observed_max_z=naive['max_z'], null_max_z=null_max, null_n_naive_significant=null_found,
                balanced_accuracy=accuracy, null_balanced_accuracy=null_accuracy,
                balanced_accuracy_p_value=float((1 + sum(value >= accuracy for value in null_accuracy))
                                                / (len(null_accuracy) + 1)))


def label_null_report(fit: Callable, X, y, n_draws: int = 19, model=None, alpha: float = 0.05,
                      n_permutations: int = EVIDENCE_PERMUTATIONS, random_state=None) -> dict:
    """
    Refits a learner on ``n_draws`` shufflings of the labels and calibrates its rules against them
    (:func:`null_calibration`).

    Args:
        fit: ``fit(X_train, y_train)`` returns a fitted rule model (anything ``as_rule_classifier`` accepts).
            It must run the learner exactly as it produced ``model``: same settings, same search budget, same
            seed policy; only the labels change.
        X: training samples.
        y: training labels.
        n_draws: refits on shuffled labels. 19 is the smallest number that can give a p-value below 0.05.
        model: the model fitted on ``(X, y)``; ``fit(X, y)`` by default.
        alpha: level of the counts.
        n_permutations: permutations of the naive Monte Carlo test of fuzzy rules.
        random_state: seed of the shufflings and the permutations. The learner's own seed is the business of
            ``fit``.

    Returns:
        the dict of :func:`null_calibration`.
    """
    if int(n_draws) < 1:
        raise ValueError(f'n_draws must be at least 1, got {n_draws}.')
    seeds = np.random.SeedSequence(random_state).spawn(int(n_draws) + 1)
    if model is None:
        model = fit(X, y)
    labels = [permuted_labels(y, seed) for seed in seeds[1:]]
    null_models = [fit(X, shuffled) for shuffled in labels]
    return null_calibration(model, X, y, null_models, labels, alpha=alpha, n_permutations=n_permutations,
                            random_state=seeds[0])


# ----------------------------------------------------------------------------------------------------------
# Spatial comparison of rule sets
# ----------------------------------------------------------------------------------------------------------

class _Regions:
    """Where the rules of one fit fire on the reference samples, and what the comparisons with other fits reuse: the
    class of each rule (``labels``), the columns of each class and their sums.

    The firing is either a matrix (``samples x rules``; single precision when it is 0/1, as the exact counts of
    samples allow) or, for the exact import of a tree or trees whose rules each belong to one tree, the rule each
    sample reaches in each tree (``trees``): every tree partitions the samples, so the samples that two rules share are
    counted by a ``bincount`` over the pair of rules a sample reaches, one per pair of trees."""

    def __init__(self, labels: list, firing: np.ndarray = None, trees: list = None, hits: list = None,
                 n_samples: int = 0):
        self.labels, self.trees, self.hits, self.n_samples = labels, trees, hits, n_samples
        self._firing, self._totals = firing, None
        self._of, self._columns = {}, {}

    @property
    def n_rules(self) -> int:
        return len(self.labels)

    @property
    def firing(self) -> np.ndarray:
        if self._firing is None:  # a matrix wanted of a fit held as the rules its samples reach
            self._firing = np.zeros((self.n_samples, self.n_rules), dtype=np.float32)
            for rules in self.hits:
                rows = np.flatnonzero(rules >= 0)
                self._firing[rows, rules[rows]] = 1.0
        return self._firing

    @property
    def totals(self) -> np.ndarray:
        """The firing of each rule summed over the samples (counts, for 0/1 firing)."""
        if self._totals is None:
            if self._firing is None:
                self._totals = sum(np.bincount(rules[rules >= 0], minlength=self.n_rules)
                                   for rules in self.hits).astype(float)
            else:
                self._totals = self._firing.sum(axis=0, dtype=float)
        return self._totals

    def rules_of(self, label) -> np.ndarray:
        if label not in self._of:
            self._of[label] = np.flatnonzero([other == label for other in self.labels])
        return self._of[label]

    def columns(self, label) -> tuple:
        """The columns of the rules of a class, copied out of the matrix once, and their sums."""
        if label not in self._columns:
            block = self.firing[:, self.rules_of(label)]
            self._columns[label] = block, block.sum(axis=0, dtype=float)
        return self._columns[label]

    def shared_with(self, other: '_Regions') -> np.ndarray:
        """``rules x rules`` counts of the samples that a rule of this fit and one of ``other`` both fire on."""
        shared = np.zeros((self.n_rules, other.n_rules))
        for rules_a, local_a in self.trees:
            for rules_b, local_b in other.trees:
                width = len(rules_b) + 1  # the last position of each tree stands for no rule
                counts = np.bincount(local_a * width + local_b, minlength=(len(rules_a) + 1) * width)
                shared[np.ix_(rules_a, rules_b)] = counts.reshape(len(rules_a) + 1, width)[:-1, :-1]
        return shared


#: Cost of the samples shared by a pair of trees, counted by ``bincount``, in units of one pair of rules in a matrix
#: product: ``_TREE_PAIR_COST + _TREE_PAIR_FIXED / samples`` (a fixed time per pair of trees, and a time per sample).
#: Measured; either route gives the same integers.
_TREE_PAIR_COST = 110
_TREE_PAIR_FIXED = 270000


def _routed_trees(model: rule_import.RuleBasedClassifier, hits: list) -> Optional[list]:
    """Per source tree ``(its rules, the position among them of the rule each sample reaches, or past the last)``, for
    an import whose every rule belongs to one tree; None where a rule is shared by two trees (it fires on the samples
    that reach it in either, which the counts per pair of trees would add twice)."""
    n_rules = len(model.rule_base.get_rules())
    owned = []
    for _, _, leaf_rules in model._leaf_router.parts:
        leaf_rules = np.asarray(leaf_rules, dtype=np.int64)
        owned.append(np.unique(leaf_rules[leaf_rules >= 0]))
    everyone = np.concatenate(owned)
    if len(np.unique(everyone)) != len(everyone):
        return None
    trees = []
    for rules, reached in zip(owned, hits):
        position = np.full(n_rules + 1, len(rules), dtype=np.int64)  # reached = -1 reads the last entry
        position[rules] = np.arange(len(rules))
        trees.append((rules, position[reached]))
    return trees


def _fit_regions(model: rule_import.RuleBasedClassifier, X, predict: bool) -> tuple:
    """``(regions of the model on X, its predictions or None)``: the rules fire once for both."""
    prepared = model._inputs(X)
    n_samples = prepared.shape[0]
    n_rules = len(model.rule_base.get_rules())
    labels = [_plain(label) for label in model.classes_[_rule_class_indexes(model)]] if n_rules else []
    # A crisp matrix is held in single precision where its counts are exact (below 2**24 samples).
    hits = model._leaf_hits(prepared) if n_rules and n_samples < 2 ** 24 else None
    trees = _routed_trees(model, hits) if hits is not None else None
    if trees is not None:
        if not predict:
            predicted = None
        elif model._routes_winners():
            predicted = model.classes_[model.rule_base._winning_consequents(hits[0], False)]
        else:
            predicted = model._predict_of(model._firing_of(prepared))
        return _Regions(labels, trees=trees, hits=hits, n_samples=n_samples), predicted
    if predict:
        fired = model._firing_of(prepared)
        firing, predicted = fired.matrix, np.asarray(model._predict_of(fired))
    else:
        firing, predicted = model._firing_matrix(prepared), None
    if firing.size and firing.shape[0] < 2 ** 24 and np.all((firing == 0) | (firing == 1)):
        firing = firing.astype(np.float32)
    return _Regions(labels, firing=firing, n_samples=n_samples), predicted


def _regions(model: rule_import.RuleBasedClassifier, X) -> _Regions:
    """The regions the rules of the model cover on ``X``."""
    return _fit_regions(model, X, False)[0]


def _jaccard(intersection: np.ndarray, totals_a: np.ndarray, totals_b: np.ndarray) -> np.ndarray:
    """Fuzzy Jaccard index of every pair of rules from the sum of their minima and the sum of each one's firing."""
    union = totals_a[:, None] + totals_b[None, :] - intersection
    similarity = np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0)
    return np.clip(similarity, 0.0, 1.0)


def _fuzzy_jaccard(A: np.ndarray, B: np.ndarray, totals_a: np.ndarray = None, totals_b: np.ndarray = None) -> np.ndarray:
    """Fuzzy Jaccard index of every column of ``A`` with every column of ``B`` (samples x rules each); the sums of the
    columns, if the caller has them."""
    n_samples, n_a = A.shape
    n_b = B.shape[1]
    totals_a = A.sum(axis=0, dtype=float) if totals_a is None else totals_a
    totals_b = B.sum(axis=0, dtype=float) if totals_b is None else totals_b
    if A.dtype == np.float32 and B.dtype == np.float32:
        # Crisp columns: min(a, b) = a * b, so one matrix product counts the shared samples.
        intersection = (A.T @ B).astype(float)
    else:
        A, B = A.astype(float, copy=False), B.astype(float, copy=False)
        intersection = np.empty((n_a, n_b))
        step = max(1, _CHUNK_ELEMENTS // max(1, n_samples * n_b))
        for start in range(0, n_a, step):
            block = A[:, start:start + step, None]
            intersection[start:start + step] = np.minimum(block, B[:, None, :]).sum(axis=0)
    return _jaccard(intersection, totals_a, totals_b)


def _match(regions_a: _Regions, regions_b: _Regions) -> tuple:
    """Optimal one-to-one matching of two rule sets: ``(similarity, coverage-weighted similarity,
    [(rule of a, rule of b, similarity)])``."""
    from scipy.optimize import linear_sum_assignment

    n_a, n_b = regions_a.n_rules, regions_b.n_rules
    if max(n_a, n_b) == 0:
        return 1.0, 1.0, []
    # Two trees' worth of rules whose samples are counted by pairs of trees, if that is cheaper than the product.
    counted = (regions_a.trees is not None and regions_b.trees is not None
               and n_a * n_b <= _CHUNK_ELEMENTS
               and (_TREE_PAIR_COST + _TREE_PAIR_FIXED / regions_a.n_samples) * len(regions_a.trees)
               * len(regions_b.trees) <= n_a * n_b)
    shared = regions_a.shared_with(regions_b) if counted else None
    pairs = []
    # Rules of different classes have similarity 0, so the matching splits into one problem per class.
    for label in set(regions_a.labels) & set(regions_b.labels):
        of_a, of_b = regions_a.rules_of(label), regions_b.rules_of(label)
        if counted:
            similarity = _jaccard(shared[np.ix_(of_a, of_b)], regions_a.totals[of_a], regions_b.totals[of_b])
        else:
            (columns_a, totals_a), (columns_b, totals_b) = regions_a.columns(label), regions_b.columns(label)
            similarity = _fuzzy_jaccard(columns_a, columns_b, totals_a, totals_b)
        rows, columns = linear_sum_assignment(similarity, maximize=True)
        pairs += [(int(of_a[row]), int(of_b[column]), float(similarity[row, column]))
                  for row, column in zip(rows, columns) if similarity[row, column] > 0]
    pairs.sort()
    similarity = float(sum(value for _, _, value in pairs) / max(n_a, n_b))
    coverage_a, coverage_b = regions_a.totals, regions_b.totals
    total = float(coverage_a.sum() + coverage_b.sum())
    if total == 0:
        return similarity, similarity, pairs
    weighted = sum(value * (coverage_a[row] + coverage_b[column]) for row, column, value in pairs) / total
    return similarity, float(min(1.0, weighted)), pairs


def _reference(X, max_samples: Optional[int], random_state) -> np.ndarray:
    X = _array(X)
    if X.shape[0] == 0:
        raise ValueError('The reference data is empty.')
    if max_samples is not None:
        if int(max_samples) < 1:
            raise ValueError(f'max_samples must be at least 1, got {max_samples}.')
        if X.shape[0] > max_samples:
            rows = np.random.default_rng(random_state).choice(X.shape[0], size=int(max_samples), replace=False)
            X = X[np.sort(rows)]
    return X


def match_rules(model_a, model_b, X, max_samples: int = None, random_state=None) -> dict:
    """
    Matches the rules of two models by the regions they cover on the reference data ``X``.

    See the module docstring for the similarity of two rules and of two rule sets.

    Args:
        model_a: a rule model (anything ``as_rule_classifier`` accepts).
        model_b: another one, over the same features. The two need not share terms, variables or size.
        X: reference samples (samples x features). Unlabelled; the comparison only sees where rules fire
            on these samples, so regions with no reference sample do not count.
        max_samples: if given and smaller than the number of rows, a random subset of that many rows is
            used. Time and memory grow with samples x rules: the firing matrices hold
            ``samples x (rules of a + rules of b)`` numbers, crisp rule sets need a further
            ``rules of a x rules of b`` matrix per class, and fuzzy ones are compared in blocks of at most
            128 MB.
        random_state: seed of that subset.

    Returns:
        dict with ``similarity`` (in [0, 1]: the total similarity of the matched pairs divided by the
        larger number of rules), ``weighted_similarity`` (the coverage-weighted one, see the module
        docstring), ``n_rules_a``, ``n_rules_b``, ``n_matched`` (pairs with similarity above 0),
        ``mean_matched_similarity`` (None without pairs) and ``pairs``: one ``[rule of a, rule of b,
        similarity]`` per matched pair, with indexes in the order of each ``rule_base.get_rules()``.
    """
    model_a, model_b = rule_import.as_rule_classifier(model_a), rule_import.as_rule_classifier(model_b)
    X = _reference(X, max_samples, random_state)
    similarity, weighted, pairs = _match(_regions(model_a, X), _regions(model_b, X))
    return dict(similarity=similarity, weighted_similarity=weighted, n_rules_a=len(model_a.rule_base.get_rules()),
                n_rules_b=len(model_b.rule_base.get_rules()), n_matched=len(pairs),
                mean_matched_similarity=float(np.mean([value for _, _, value in pairs])) if pairs else None,
                pairs=[list(pair) for pair in pairs])


def spatial_similarity(model_a, model_b, X, max_samples: int = None, random_state=None,
                       weighted: bool = False) -> float:
    """
    Similarity in [0, 1] of two rule models by the regions their rules cover on the reference data ``X``.

    Each rule is its firing vector on ``X``; two rules of the same class are as similar as the fuzzy Jaccard
    index of their vectors, rules of different classes not at all; the rule sets are matched one to one so
    that the total similarity is largest, and that total is divided by the larger number of rules (see the
    module docstring). Term names and thresholds play no part, so it compares exact imports of different
    fits, or a tree with a fuzzy rule base. It is :func:`match_rules` without the matching.

    Args:
        model_a: a rule model (anything ``as_rule_classifier`` accepts).
        model_b: another one, over the same features.
        X: reference samples (samples x features).
        max_samples: optional size of a random subset of ``X`` to use (see :func:`match_rules` for the cost).
        random_state: seed of that subset.
        weighted: count every rule in proportion to its coverage instead of once (the coverage-weighted
            similarity of the module docstring).

    Returns:
        the similarity: 1 for rule sets that cover the same reference samples with the same classes.
    """
    matched = match_rules(model_a, model_b, X, max_samples=max_samples, random_state=random_state)
    return matched['weighted_similarity' if weighted else 'similarity']


# ----------------------------------------------------------------------------------------------------------
# Stability across fits
# ----------------------------------------------------------------------------------------------------------

def _symbolic(models: list, pi: Optional[float]) -> tuple:
    from . import pattern_stability

    rule_bases = [model.rule_base for model in models]
    try:
        pattern_stability.check_shared_variables(rule_bases)
    except pattern_stability.UndescribedSetError as error:
        return None, str(error)
    except ValueError:
        return None, ('The fits do not share linguistic variables (same names, terms, fuzzy sets and conditions), '
                      'so their rules cannot be compared by name. Exact imports have their own thresholds in every '
                      'fit: snap them onto shared partitions to get this level.')
    try:
        return pattern_stability.rule_set_stability_summary(rule_bases, pi=pi), None
    except ValueError as error:
        return None, str(error)


def model_set_stability(models: list, reference_X, max_reference_samples: int = None, pi: float = None,
                        random_state=None) -> dict:
    """
    Stability of a set of fitted rule models (normally refits of one learner) at three levels.

    Args:
        models: at least two rule models (anything ``as_rule_classifier`` accepts) over the same features.
        reference_X: samples on which predictions and rule regions are compared. Unlabelled.
        max_reference_samples: optional size of a random subset of ``reference_X`` to use. Each fit keeps a
            ``samples x rules`` firing matrix while the pairs are compared (4 bytes per entry for crisp
            rules, 8 otherwise), so set it for large ensembles.
        pi: optional consensus threshold passed to ``pattern_stability.rule_set_stability_summary``.
        random_state: seed of that subset.

    Returns:
        dict with:

        - ``n_fits``; ``n_reference`` (reference samples used); ``pairs``: the ``[i, j]`` (``i < j``) pairs
          of fits, in the order of every per-pair list below; ``n_rules`` and ``inference``, one entry per fit.
        - ``prediction``: agreement of two fits = share of reference samples to which both give the same
          label. ``mean`` over the pairs, ``sd`` (population standard deviation; the pairs are not
          independent), ``min``, ``max``, ``n_pairs`` and the per-pair values ``pairs``.
        - ``spatial``: the same summary of :func:`spatial_similarity` of every pair of fits.
        - ``spatial_weighted``: the same summary of the coverage-weighted spatial similarity. Read both: the
          unweighted one counts every rule once, the weighted one counts rules by the samples they cover.
        - ``symbolic``: ``pattern_stability.rule_set_stability_summary`` of the rule bases (selection
          frequency of each rule as written, Jaccard index of the rule sets), or None when the fits do not
          share linguistic variables, as exact imports never do; ``symbolic_reason`` then says why (None
          otherwise).

    Raises:
        ValueError: with fewer than two models.
    """
    if len(models) < 2:
        raise ValueError('At least two models are needed to measure stability.')
    models = [rule_import.as_rule_classifier(model) for model in models]
    X = _reference(reference_X, max_reference_samples, random_state)

    fits = [_fit_regions(model, X, True) for model in models]
    regions, predictions = [fit[0] for fit in fits], [fit[1] for fit in fits]
    pairs = [(i, j) for i in range(len(models)) for j in range(i + 1, len(models))]
    agreement = [float(np.mean(predictions[i] == predictions[j])) for i, j in pairs]
    matched = [_match(regions[i], regions[j]) for i, j in pairs]
    spatial, spatial_weighted = [values[0] for values in matched], [values[1] for values in matched]
    symbolic, reason = _symbolic(models, pi)
    return dict(n_fits=len(models), n_reference=int(X.shape[0]), pairs=[list(pair) for pair in pairs],
                n_rules=[fit.n_rules for fit in regions],
                inference=[_inference_kind(model) for model in models],
                prediction=_summary(agreement), spatial=_summary(spatial),
                spatial_weighted=_summary(spatial_weighted),
                symbolic=symbolic, symbolic_reason=reason)


def _resample_rows(y: np.ndarray, resample: str, subsample_fraction: float, stratify: bool,
                   rng: np.random.Generator) -> np.ndarray:
    groups = [np.flatnonzero(y == label) for label in np.unique(y)] if stratify else [np.arange(len(y))]
    rows = []
    for group in groups:
        if resample == 'bootstrap':
            rows.append(rng.choice(group, size=len(group), replace=True))
        else:
            size = min(len(group), max(1, int(round(subsample_fraction * len(group)))))
            rows.append(rng.choice(group, size=size, replace=False))
    return np.sort(np.concatenate(rows))


def stability_report(fit: Callable, X, y, n_resamples: int = 10, reference_X=None, resample: str = 'bootstrap',
                     subsample_fraction: float = 0.8, stratify: bool = True, max_reference_samples: int = None,
                     pi: float = None, random_state=None) -> dict:
    """
    Refits a learner on resamples of ``(X, y)`` and reports how stable its rule model is.

    Args:
        fit: ``fit(X_train, y_train)`` returns a fitted rule model: anything ``as_rule_classifier`` accepts,
            so a snapped import is returned already imported (``import_tree(tree, X=..., partitions=...)``
            with partitions shared by every call). ``X_train`` is a row subset of ``X`` of the same kind
            (array or DataFrame).
        X: training samples.
        y: their labels.
        n_resamples: number of refits (at least 2); ``n_resamples * (n_resamples - 1) / 2`` pairs are compared.
        reference_X: samples on which the fits are compared; ``X`` by default. Use held-out or pooled
            data to measure stability where the model will be used.
        resample: ``'bootstrap'`` (as many rows as the data, with replacement) or ``'subsample'``
            (``subsample_fraction`` of the rows, without replacement).
        subsample_fraction: share of rows of each subsample, in (0, 1).
        stratify: resample within each class, so every resample keeps the class sizes (and every class).
        max_reference_samples: optional size of a random subset of the reference data (see
            :func:`model_set_stability` for the memory cost).
        pi: optional consensus threshold of the symbolic level.
        random_state: seed of the resamples and of the reference subset. The learner's own seed is the
            business of ``fit``.

    Returns:
        the dict of :func:`model_set_stability` (``prediction``, ``spatial``, ``spatial_weighted``, ``symbolic`` and
        ``symbolic_reason``, defined there), plus ``resample``, ``n_resamples``, ``stratify`` and, for
        subsamples, ``subsample_fraction``.

    Raises:
        ValueError: on a bad argument.
    """
    if resample not in RESAMPLES:
        raise ValueError(f'Unknown resample {resample!r}; use one of {list(RESAMPLES)}.')
    if int(n_resamples) < 2:
        raise ValueError(f'n_resamples must be at least 2, got {n_resamples}.')
    if resample == 'subsample' and not 0.0 < subsample_fraction < 1.0:
        raise ValueError(f'subsample_fraction must be in (0, 1), got {subsample_fraction}.')
    y_array = np.asarray(getattr(y, 'values', y)).ravel()
    n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
    if n_samples == 0 or len(y_array) != n_samples:
        raise ValueError(f'X has {n_samples} samples and y {len(y_array)}; both must be the same, and not empty.')

    def take(data, rows):
        return data.iloc[rows] if hasattr(data, 'iloc') else np.asarray(data)[rows]

    rng = np.random.default_rng(random_state)
    models = []
    for _ in range(int(n_resamples)):
        rows = _resample_rows(y_array, resample, subsample_fraction, stratify, rng)
        models.append(rule_import.as_rule_classifier(fit(take(X, rows), take(y, rows))))

    report = model_set_stability(models, X if reference_X is None else reference_X,
                                 max_reference_samples=max_reference_samples, pi=pi, random_state=rng)
    report.update(resample=resample, n_resamples=int(n_resamples), stratify=bool(stratify))
    if resample == 'subsample':
        report['subsample_fraction'] = float(subsample_fraction)
    return report


# ----------------------------------------------------------------------------------------------------------
# A random rule base of the same shape: the rule-model version of a randomly initialised network.
# ----------------------------------------------------------------------------------------------------------

#: Points at which a term that holds everywhere (an imported ``(-inf, inf)`` placeholder) is recognised.
_EVERYWHERE = np.array([-1e300, -1e6, -1.0, 0.0, 1.0, 1e6, 1e300])

#: Draws of the conditions of one random rule before it is given up as impossible to make new.
_RULE_DRAWS = 1000

#: Attempts at a random rule base that loads (a draw can make a rule the loader rejects, such as a condition that
#: covers a whole domain in a one-vs-rest member).
RANDOM_RULE_BASE_ATTEMPTS = 20


def _restricting_codes(document: dict) -> list:
    """
    For every linguistic variable of a saved (single, version 2) rule classifier, the codes of its terms that
    restrict something. A term whose membership is 1 everywhere (the ``Any`` placeholder of an imported member)
    would make a condition that always holds, which is no condition.
    """
    from . import persistence

    out = []
    for variable in persistence.load_fuzzy_variables(document['variables']):
        codes = []
        for code in range(len(variable)):
            try:
                everywhere = bool(np.all(np.asarray(variable[code].membership(_EVERYWHERE), dtype=float) >= 1.0))
            except Exception:  # a term that cannot be evaluated at these points is kept
                everywhere = False
            if not everywhere:
                codes.append(code)
        out.append(codes)
    return out


def _random_rule_document(document: dict, rng: np.random.Generator) -> dict:
    """A copy of a saved rule classifier (as a dict) whose rules keep their class, length, scores, weights and
    modifiers but get random features (distinct within a rule) and a random restricting term of each. A rule
    without conditions (a default rule) is kept as it is. The members of a one-vs-rest document are randomised
    one by one."""
    if document.get('version') == 3:
        return dict(document, members=[_random_rule_document(member, rng) for member in document['members']])
    codes = _restricting_codes(document)
    usable = np.array([feature for feature, allowed in enumerate(codes) if allowed], dtype=int)
    seen, bases = set(), []  # the loader merges identical rules, so every random rule must be new
    for base in document['rule_bases']:
        rules_list = []
        for rule in base:
            k = min(len(rule['conditions']), len(usable))
            if k == 0:
                rules_list.append(rule)
                continue
            for _ in range(_RULE_DRAWS):
                features = np.sort(rng.choice(usable, size=k, replace=False))
                conditions = tuple((int(f), int(rng.choice(codes[f]))) for f in features)
                if conditions not in seen:
                    break
            else:
                raise ValueError(f'No new random rule with {k} conditions after {_RULE_DRAWS} draws.')
            seen.add(conditions)
            rules_list.append(dict(rule, conditions=[list(condition) for condition in conditions]))
        bases.append(rules_list)
    return dict(document, rule_bases=bases)


def _with_variables(document: dict, variables: list) -> dict:
    """A saved rule classifier (as a dict) whose linguistic variables are ``variables``; its rules are unchanged."""
    from . import persistence

    if document.get('version') == 3:
        return dict(document, members=[_with_variables(member, variables) for member in document['members']])
    n_features = len(persistence.load_fuzzy_variables(document['variables']))
    if len(variables) != n_features:
        raise ValueError(f'variables has {len(variables)} linguistic variables; the model has {n_features} features.')
    kinds = {variable.fuzzy_type().name for variable in variables}
    if kinds != {document['fuzzy_type']}:
        raise ValueError(f"variables are of type {sorted(kinds)}; the model's are {document['fuzzy_type']}.")
    return dict(document, variables=persistence.save_fuzzy_variables(variables))


def random_rule_vocabulary(model, variables: list = None) -> dict:
    """
    How much room a random rule base of ``model`` has: the ``(feature, term)`` conditions it can draw from.

    A rule form can hold only the terms its rules use (FERL's, or an exact import's interval per leaf); then
    :func:`random_rule_base` can only give the model's own conditions to other rules, and the control says less.

    Args:
        model: anything :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts.
        variables: linguistic variables to draw terms from instead of the model's, as in :func:`random_rule_base`.

    Returns:
        dict with ``n_conditions_available`` (restricting ``(feature, term)`` pairs, summed over the members of a
        one-vs-rest model), ``n_conditions_used`` (distinct pairs in the model's rules) and ``n_conditions_new``
        (available pairs the model does not use; 0 means the random bases only reassign the model's conditions).
    """
    document = rule_import._classifier_document(rule_import.as_rule_classifier(model))
    if variables is not None:
        document = _with_variables(document, variables)
    available = used = new = 0
    for single in (document['members'] if document.get('version') == 3 else [document]):
        pairs = {(feature, code) for feature, codes in enumerate(_restricting_codes(single)) for code in codes}
        if variables is None:
            in_rules = {tuple(condition) for base in single['rule_bases'] for rule in base
                        for condition in rule['conditions']}
        else:
            in_rules = set()  # other variables: no term of the model's rules is among them
        available += len(pairs)
        used += len({tuple(condition) for base in single['rule_bases'] for rule in base
                     for condition in rule['conditions']})
        new += len(pairs - in_rules)
    return dict(n_conditions_available=int(available), n_conditions_used=int(used), n_conditions_new=int(new))


def random_rule_base(model, random_state=None, variables: list = None,
                     max_attempts: int = RANDOM_RULE_BASE_ATTEMPTS) -> rule_import.RuleBasedClassifier:
    """
    A rule model of the same shape as ``model`` whose rules say nothing learned: a control for its evidence.

    It is the rule-model version of a randomly initialised network (the null models of Méloux et al., "The Dead
    Salmons of AI Interpretability", arXiv 2512.18792). Kept from ``model``: its linguistic variables (unless
    ``variables`` is given), the number of rules of each class, the number of conditions of every rule, the rule
    scores, weights and modifiers, the inference (winning rule, additive with its coefficients and intercept,
    one-vs-rest), the class priors and labels.
    Drawn at random: the features of every rule (distinct within the rule, uniformly among the features that have a
    term that restricts something) and the term of each (uniformly among that feature's restricting terms; a term
    that holds everywhere, as an imported placeholder, is never drawn). Every random rule differs from the others.
    A rule without conditions is kept as it is.

    What such a rule base scores on coverage, overlap, accuracy and :func:`rule_evidence` is what a model of that
    size and form gets without having learned anything from the labels.

    Args:
        model: anything :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts, whose rule form
            :func:`ex_fuzzy.rule_import.save_rule_classifier` can write (not general Type-2).
        random_state: seed or ``numpy.random.Generator`` of the draws.
        variables: optional linguistic variables, one per feature and of the model's fuzzy type (as
            ``utils.construct_partitions`` gives), whose terms the random rules use instead of the model's own. A
            rule form that holds only the terms its rules use (see :func:`random_rule_vocabulary`) otherwise lets
            the random bases only reassign the model's own conditions.
        max_attempts: random rule bases drawn until one loads; a draw can make a rule the loader rejects.

    Returns:
        a :class:`ex_fuzzy.rule_import.RuleBasedClassifier`, with ``random_attempts_``: the number of draws that
        did not load before it.

    Raises:
        ValueError: if no random rule base of this shape loads in ``max_attempts`` draws (as when a model has more
            rules of some length than distinct conditions of that length exist), for a general Type-2 model, for
            ``variables`` that do not match the model's features or fuzzy type, or for ``max_attempts`` below 1.
    """
    if int(max_attempts) < 1:
        raise ValueError(f'max_attempts must be at least 1, got {max_attempts}.')
    rng = np.random.default_rng(random_state)
    document = rule_import._classifier_document(rule_import.as_rule_classifier(model))
    if variables is not None:
        document = _with_variables(document, variables)
    last_error = None
    for attempt in range(int(max_attempts)):
        try:
            randomised = rule_import._classifier_of(_random_rule_document(document, rng))
        except ValueError as error:
            last_error = error
            continue
        randomised.random_attempts_ = attempt
        return randomised
    raise ValueError(f'No random rule base of this shape loaded in {max_attempts} attempts: {last_error}')
