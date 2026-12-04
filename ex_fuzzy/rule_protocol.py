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

Definitions used throughout
---------------------------
*Firing matrix* ``F``: ``F[n, r]`` in ``[0, 1]`` is the firing strength of rule ``r`` (in the order of
``rule_base.get_rules()``) on sample ``n``, as :func:`ex_fuzzy.rule_mixture.rule_firing` computes it; interval
Type-2 strengths are averaged. It is 0 or 1 for a crisp rule (an exact import). Rule weights and dominance
scores are not part of it.

*Class of a rule*: for a winning-rule model, the label of its consequent. For an additive model, the label of
the class with its largest weight (``argmax`` of its row of ``mixture.coef_``, the first on ties), which is
the class the rule pushes towards most when it fires. For a one-vs-rest model, the class whose binary model
holds the rule.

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


def _inference_kind(model: rule_import.RuleBasedClassifier) -> str:
    if isinstance(model, rule_import.OneVsRestRuleClassifier):
        return 'one_vs_rest'
    return 'winning_rule' if model.mixture is None else 'additive'


def _terms_kind(model: rule_import.RuleBasedClassifier) -> str:
    sets = [fuzzy_set for variable in model.rule_base.antecedents for fuzzy_set in variable.linguistic_variables]
    return 'crisp' if sets and all(isinstance(fuzzy_set, fs.intervalFS) for fuzzy_set in sets) else 'fuzzy'


def _summary(values: list) -> dict:
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), sd=float(values.std()), min=float(values.min()),
                max=float(values.max()), n_pairs=int(len(values)), pairs=[float(value) for value in values])


# ----------------------------------------------------------------------------------------------------------
# One model on one evaluation set
# ----------------------------------------------------------------------------------------------------------

def _predictive(model: rule_import.RuleBasedClassifier, X, y: np.ndarray, y_index: np.ndarray) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    classes = model.classes_
    predicted = np.asarray(model.predict(X))
    proba = np.asarray(model.predict_proba(X), dtype=float)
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


def _rule_rows(model: rule_import.RuleBasedClassifier, X, y_index: np.ndarray, firing: np.ndarray) -> list:
    rules_list = model.rule_base.get_rules()
    if not rules_list:
        return []
    additive = model.mixture is not None
    consequents = np.asarray(model.rule_base.get_consequents(), dtype=int)
    class_indexes = _rule_class_indexes(model)

    coverage = firing.mean(axis=0)
    if np.array_equal(class_indexes, consequents):
        evaluator = eval_rules.evalRuleBase(model.rule_base, model.prepare_inputs(X), y_index)
        support = np.asarray(evaluator.compute_pattern_support(), dtype=float)
        confidence = np.asarray(evaluator.compute_pattern_confidence(), dtype=float)
    else:
        # An additive rule filed under another class than that of its largest weight: evalRuleBase's
        # definitions, with the class of the rule in place of its consequent.
        match = (y_index[:, None] == class_indexes[None, :]).astype(float)
        matched = (firing * match).sum(axis=0)
        totals = firing.sum(axis=0)
        support = matched / firing.shape[0]
        confidence = np.divide(matched, totals, out=np.zeros_like(matched), where=totals > 0)

    if isinstance(model, rule_import.OneVsRestRuleClassifier):
        importance_name, importance = model.rule_importance(X)
    elif additive:
        importance = coverage * np.abs(np.asarray(model.mixture.coef_, dtype=float)).mean(axis=1)
        importance_name = 'mean_abs_contribution'
    else:
        winners = np.asarray(model.explainable_predict(X)[1], dtype=int)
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
            'n_conditions': int(n_conditions[index]),
            'coverage': float(coverage[index]),
            'support': float(support[index]),
            'confidence': float(confidence[index]),
            importance_name: float(importance[index]),
        })
    return rows


def rule_report(model, X, y, per_rule: bool = True) -> dict:
    """
    Size, predictive quality, coverage and per-rule evaluation of one fitted rule model on ``(X, y)``.

    Args:
        model: anything :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts.
        X: evaluation samples (samples x features), an array or a DataFrame.
        y: their labels, in the model's label space (``classes_``).
        per_rule: if False, the ``rules`` list is left out (it has one row per rule, which is long for an
            imported ensemble).

    Returns:
        dict with:

        - ``inference``: ``'winning_rule'`` (the rule with the largest association degree decides),
          ``'additive'`` (class scores are a bias plus the weighted firing of every rule) or ``'one_vs_rest'``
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
          antecedent as text); ``class`` (see the module docstring); ``n_conditions``; ``coverage``, the mean
          firing strength; ``support``, the mean of firing times [label = class of the rule];
          ``confidence``, the firing-weighted share of the rule's own class among what it fires on (0 for a
          rule that never fires), the last two as ``eval_rules.evalRuleBase`` computes them; and

          - winning-rule models: ``win_share``, the share of samples whose prediction this rule decides
            (they add up to ``coverage`` at most);
          - additive models: ``mean_abs_contribution``, the mean over samples and classes of
            ``|contributions(X)[n, rule, class]|``, that is mean firing times the mean absolute weight.

    Raises:
        ValueError: if ``X`` and ``y`` disagree in length or are empty.
        TypeError: for a model with no rule form (see ``as_rule_classifier``).
    """
    model = rule_import.as_rule_classifier(model)
    y = np.asarray(getattr(y, 'values', y)).ravel()
    n_samples = _array(X).shape[0]
    if n_samples == 0 or len(y) != n_samples:
        raise ValueError(f'X has {n_samples} samples and y {len(y)}; both must be the same, and not empty.')
    lookup = {label: index for index, label in enumerate(model.classes_.tolist())}
    y_index = np.array([lookup.get(label, -1) for label in y.tolist()], dtype=int)

    firing = _firing(model, X)
    report = dict(
        inference=_inference_kind(model),
        link=model.link if model.mixture is not None else None,
        terms=_terms_kind(model),
        n_samples=int(n_samples),
        n_classes=int(model.nclasses_),
        size=model.complexity(),
        predictive=_predictive(model, X, y, y_index),
        coverage=_coverage(firing))
    if per_rule:
        report['rules'] = _rule_rows(model, X, y_index, firing)
    return report


# ----------------------------------------------------------------------------------------------------------
# Spatial comparison of rule sets
# ----------------------------------------------------------------------------------------------------------

def _regions(model: rule_import.RuleBasedClassifier, X) -> tuple:
    """Firing matrix of the model on ``X`` and the class label of each rule."""
    firing = _firing(model, X)
    if firing.size and firing.shape[0] < 2 ** 24 and np.all((firing == 0) | (firing == 1)):
        # Crisp regions: single precision holds them, and the sample counts, exactly.
        firing = firing.astype(np.float32)
    labels = [_plain(label) for label in model.classes_[_rule_class_indexes(model)]] if firing.shape[1] else []
    return firing, labels


def _fuzzy_jaccard(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fuzzy Jaccard index of every column of ``A`` with every column of ``B`` (samples x rules each)."""
    n_samples, n_a = A.shape
    n_b = B.shape[1]
    totals_a, totals_b = A.sum(axis=0, dtype=float), B.sum(axis=0, dtype=float)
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
    union = totals_a[:, None] + totals_b[None, :] - intersection
    similarity = np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0)
    return np.clip(similarity, 0.0, 1.0)


def _match(regions_a: tuple, regions_b: tuple) -> tuple:
    """Optimal one-to-one matching of two rule sets: ``(similarity, coverage-weighted similarity,
    [(rule of a, rule of b, similarity)])``."""
    from scipy.optimize import linear_sum_assignment

    (firing_a, labels_a), (firing_b, labels_b) = regions_a, regions_b
    n_a, n_b = len(labels_a), len(labels_b)
    if max(n_a, n_b) == 0:
        return 1.0, 1.0, []
    pairs = []
    # Rules of different classes have similarity 0, so the matching splits into one problem per class.
    for label in set(labels_a) & set(labels_b):
        of_a = np.flatnonzero([other == label for other in labels_a])
        of_b = np.flatnonzero([other == label for other in labels_b])
        similarity = _fuzzy_jaccard(firing_a[:, of_a], firing_b[:, of_b])
        rows, columns = linear_sum_assignment(similarity, maximize=True)
        pairs += [(int(of_a[row]), int(of_b[column]), float(similarity[row, column]))
                  for row, column in zip(rows, columns) if similarity[row, column] > 0]
    pairs.sort()
    similarity = float(sum(value for _, _, value in pairs) / max(n_a, n_b))
    coverage_a, coverage_b = firing_a.sum(axis=0, dtype=float), firing_b.sum(axis=0, dtype=float)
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
    except ValueError:
        return None, ('The fits do not share linguistic variables (same names, terms and membership '
                      'parameters), so their rules cannot be compared by name. Exact imports have their own '
                      'thresholds in every fit: snap them onto shared partitions to get this level.')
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

    predictions = [np.asarray(model.predict(X)) for model in models]
    regions = [_regions(model, X) for model in models]
    pairs = [(i, j) for i in range(len(models)) for j in range(i + 1, len(models))]
    agreement = [float(np.mean(predictions[i] == predictions[j])) for i, j in pairs]
    matched = [_match(regions[i], regions[j]) for i, j in pairs]
    spatial, spatial_weighted = [values[0] for values in matched], [values[1] for values in matched]
    symbolic, reason = _symbolic(models, pi)
    return dict(n_fits=len(models), n_reference=int(X.shape[0]), pairs=[list(pair) for pair in pairs],
                n_rules=[len(labels) for _, labels in regions],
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
