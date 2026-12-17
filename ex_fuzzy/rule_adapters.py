"""
Rule models of other libraries as native Ex-Fuzzy rule bases: imodels and wittgenstein.

Each importer reads the fitted model's own rules and rebuilds them as crisp interval rules
(:func:`ex_fuzzy.rule_import.rule_base_from_intervals`), with the inference that reproduces the model's
``predict_proba``: a decision list is a winning-rule model whose first matching rule decides, a weighted rule
set or a sum of trees is an additive model (:func:`ex_fuzzy.rule_import.additive_rule_classifier`). The result
is a :class:`ex_fuzzy.rule_import.RuleBasedClassifier`, so the evaluation protocol of
:mod:`ex_fuzzy.rule_protocol` measures these models exactly as it measures Ex-Fuzzy's own.
:func:`ex_fuzzy.rule_import.as_rule_classifier` calls these importers for any model of the two libraries.

Every comparison a source makes (``<=``, ``<``, ``>``, ``>=``, ``==`` on a float64 input) becomes an interval
``low < x <= high``: a strict upper or inclusive lower bound moves to the next float below it
(``numpy.nextafter``), which on float64 inputs is the same test. Imported probabilities equal the source's up
to floating-point rounding of sums, and labels are the ``argmax`` of the probabilities, as in the sources.

Supported (the classifiers of imodels 3.x and wittgenstein 0.3):

=================================== ============================================================
imodels ``RuleFitClassifier``       additive softmax over ``(1 - f, f)``; linear terms only with
                                    ``drop_linear=True`` (they are not rules), which makes it inexact
imodels ``SkopeRulesClassifier``    additive, identity: the precision-weighted share of rules that fire
imodels ``BoostedRulesClassifier``  AdaBoost of trees (:func:`ex_fuzzy.rule_import.adaboost_rules`)
imodels ``SlipperClassifier``       AdaBoost of single rules, the rule's complement in the bias
imodels ``GreedyRuleListClassifier``, ``OneRClassifier``, ``FastFrugalTreeClassifier``
                                    decision lists: the first matching rule decides
imodels ``FIGSClassifier``          sum of trees: additive softmax over the leaf values
imodels ``HSTreeClassifier``, ``TaoTreeClassifier``, ``GreedyTreeClassifier``
                                    a scikit-learn tree inside (:func:`ex_fuzzy.rule_import.import_tree`);
                                    HSTree's probabilities as imodels 3 gives them (see below)
wittgenstein ``RIPPER``, ``IREP``   rule sets: the class frequencies of the covering rules averaged
                                    (``link='normalize'``), the uncovered frequencies elsewhere
=================================== ============================================================

imodels before version 3 returns HSTree's shrunk leaf values from ``predict_proba`` as they are; with
scikit-learn 1.3 or later, whose trees store class fractions, its rows then do not sum to one. The import
gives the probabilities imodels 3 gives (the values clipped to [0, 1] and normalized) and the same labels.

Other models of these libraries (C4.5 trees, Bayesian rule lists and sets, FP-growth rule sets) raise a
``TypeError``; :func:`ex_fuzzy.rule_import.fit_surrogate` explains them instead.
"""
from __future__ import annotations

import numpy as np

from . import rule_import
from . import rules as rl

_STRICT_BELOW = -np.inf


def _below(value: float) -> float:
    """The largest float64 smaller than ``value``: ``x < value`` is ``x <= _below(value)`` on float64 inputs."""
    return float(np.nextafter(float(value), _STRICT_BELOW))


def interval_of(operator: str, value: float) -> tuple:
    """
    The interval ``(low, high]`` of the test ``x <operator> value`` on float64 inputs.

    Raises:
        ValueError: for an unknown operator.
    """
    value = float(value)
    if operator == '<=':
        return -np.inf, value
    if operator == '<':
        return -np.inf, _below(value)
    if operator == '>':
        return value, np.inf
    if operator == '>=':
        return _below(value), np.inf
    if operator in ('==', '='):
        return _below(value), value
    raise ValueError(f'Unknown comparison {operator!r}.')


def conjunction(tests) -> dict:
    """
    The conditions ``{feature: (low, high)}`` of a conjunction of ``(feature, operator, value)`` tests, or
    None when no input satisfies it (two tests on one feature that exclude each other).
    """
    conditions = {}
    for feature, operator, value in tests:
        low, high = interval_of(operator, value)
        old_low, old_high = conditions.get(int(feature), (-np.inf, np.inf))
        conditions[int(feature)] = (max(low, old_low), min(high, old_high))
    if any(not low < high for low, high in conditions.values()):
        return None
    return conditions


def _plain_labels(classes) -> list:
    return [value.item() if hasattr(value, 'item') else value for value in np.asarray(classes)]


def _feature_names(model, n_features: int):
    names = getattr(model, 'feature_names_', None)
    if names is None or len(names) != n_features:
        return None
    return [str(name) for name in names]


def _finish(model: rule_import.RuleBasedClassifier, rule_format: str, source) -> rule_import.RuleBasedClassifier:
    model.source_ = f'{type(source).__module__.split(".")[0]}.{type(source).__name__}'
    if rule_format != 'auto':
        model.rule_base.set_rule_format(rule_format)
    return model


# ---------------------------------------------------------------------------------------------------- imodels

def _placeholder_index(model) -> dict:
    """Column of each placeholder name (``X_0``, ...) in imodels' rule strings."""
    placeholders = list(getattr(model, 'feature_placeholders', []))
    if not placeholders:
        placeholders = [f'X_{index}' for index in range(int(model.n_features_in_))]
    return {str(name): index for index, name in enumerate(placeholders)}


def _rule_set_tests(rule, columns: dict) -> list:
    """The ``(feature, operator, value)`` tests of an imodels ``Rule`` (its ``agg_dict``): none for the rule
    that always holds, which imodels writes as ``X_0 == X_0`` (the only leaf of a tree that did not split)."""
    tests = []
    for (name, operator), value in rule.agg_dict.items():
        if name not in columns:
            raise ValueError(f'The rule {rule} tests {name!r}, which is not a feature of the model.')
        if operator == '==' and value == name:
            continue
        try:
            number = float(value)
        except ValueError:
            raise TypeError(f'The rule {rule} compares {name!r} with {value!r}, which is not a number; only '
                            'numeric tests can be imported.') from None
        tests.append((columns[name], operator, number))
    return tests


def _binary_classes(model) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if len(classes) != 2:
        raise TypeError(f'{type(model).__name__} is a binary classifier; this one has {len(classes)} classes.')
    return classes


def _import_rulefit(model, drop_linear: bool) -> rule_import.RuleBasedClassifier:
    classes = _binary_classes(model)
    n_features = int(model.n_features_in_)
    linear = np.asarray(model.coef[:n_features], dtype=float) if getattr(model, 'include_linear', False) \
        else np.zeros(0)
    if np.any(linear != 0) and not drop_linear:
        raise ValueError(f'This RuleFit model has {int(np.sum(linear != 0))} linear terms, which are not rules, '
                         'so it has no exact rule form. Fit it with include_linear=False, or pass '
                         'drop_linear=True to import its rules alone (an approximation).')
    columns = _placeholder_index(model)
    weighted = []
    bias = float(np.ravel(model.intercept)[0])
    for rule in model.rules_without_feature_names_:
        weight = float(rule.args[0])
        conditions = conjunction(_rule_set_tests(rule, columns))
        if conditions == {}:  # it fires on every sample: a constant, not a rule
            bias += weight
        elif weight != 0 and conditions is not None:
            weighted.append((conditions, np.array([-weight, weight])))
    # predict_proba is softmax((1 - f, f)) with f = bias + the weights of the rules that fire (+ linear terms).
    imported = rule_import.additive_rule_classifier(
        weighted, [1.0 - bias, bias], n_features, classes=classes, link='softmax',
        feature_names=_feature_names(model, n_features))
    imported.dropped_linear_terms_ = int(np.sum(linear != 0))
    return imported


def _import_skope(model) -> rule_import.RuleBasedClassifier:
    classes = _binary_classes(model)
    n_features = int(model.n_features_in_)
    columns = _placeholder_index(model)
    rules_list = list(model.rules_without_feature_names_)
    total = float(np.sum([rule.args[0] for rule in rules_list])) if rules_list else 0.0
    weighted, constant = [], 0.0
    if total != 0:
        for rule in rules_list:
            share = float(rule.args[0]) / total
            conditions = conjunction(_rule_set_tests(rule, columns))
            if conditions == {}:  # it fires on every sample: a constant, not a rule
                constant += share
            elif share != 0 and conditions is not None:
                weighted.append((conditions, np.array([-share, share])))
    # predict_proba is (1 - s, s), s the summed weights of the rules that fire over all the weights.
    return rule_import.additive_rule_classifier(
        weighted, [1.0 - constant, constant], n_features, classes=classes, link='identity',
        feature_names=_feature_names(model, n_features))


def _slipper_regions(estimator) -> tuple:
    """A SLIPPER base estimator: label 1 where its rule holds, 0 elsewhere."""
    tests = [(condition['feature'], condition['operator'], condition['pivot']) for condition in estimator.rule]
    conditions = conjunction(tests)
    if conditions is None:
        return [], 0.0
    if not conditions:  # the empty (default) rule holds everywhere
        return [({}, 1.0)], None
    return [(conditions, 1.0)], 0.0


def _import_adaboost(model) -> rule_import.RuleBasedClassifier:
    n_features = int(model.n_features_in_)
    estimators = list(model.estimators_)
    if estimators and all(hasattr(estimator, 'rule') for estimator in estimators):
        regions, input_dtype = _slipper_regions, None  # SLIPPER tests float64 inputs
    else:
        regions, input_dtype = rule_import._tree_regions, np.float32  # scikit-learn trees round to float32
    weighted, intercept = rule_import.adaboost_rules(model, regions)
    return rule_import.additive_rule_classifier(
        weighted, intercept, n_features, classes=np.asarray(model.classes_), link='softmax',
        feature_names=_feature_names(model, n_features), input_dtype=input_dtype)


def _rule_list_tests(rule: dict, strict_above: bool) -> tuple:
    """The test of one entry of an imodels rule list. GreedyRuleList and OneR send ``x >= cutoff`` (``x <
    cutoff`` when flipped) to the entry; FastFrugalTree sends ``x > cutoff`` (``x <= cutoff`` when flipped)."""
    if strict_above:
        operator = '<=' if rule['flip'] else '>'
    else:
        operator = '<' if rule['flip'] else '>='
    return int(rule['index_col']), operator, float(rule['cutoff'])


def _import_rule_list(model, strict_above: bool) -> rule_import.RuleBasedClassifier:
    classes = _binary_classes(model)
    n_features = int(model.n_features_in_)
    entries = list(model.rules_)
    if not entries:
        raise ValueError(f'The {type(model).__name__} has no rules; is it fitted?')
    # GreedyRuleList's predict_proba gives the last entry's 'val' to every sample no entry took, whatever the
    # entry is; FastFrugalTree's last entry is its catch-all. Either way the last 'val' is the default.
    if strict_above:
        # FastFrugalTree stops at its first catch-all; without one, undecided samples keep probability 0.
        stop = next((index for index, entry in enumerate(entries) if 'col' not in entry), len(entries))
        body = entries[:stop]
        default = entries[stop]['val'] if stop < len(entries) else 0.0
    else:
        body, default = entries[:-1], entries[-1]['val']
    if default is None or not np.isfinite(default):
        raise ValueError(f'The {type(model).__name__} has no finite default probability.')
    interval_rules, distributions = [], []
    for entry in body:
        conditions = conjunction([_rule_list_tests(entry, strict_above)])
        if conditions is None:
            continue
        positive = float(entry['val_right'])
        distribution = np.array([1.0 - positive, positive])
        interval_rules.append((conditions, int(np.argmax(distribution))))
        distributions.append(distribution)
    priors = np.array([1.0 - float(default), float(default)])
    master, order = rule_import.rule_base_from_intervals(
        interval_rules, n_features, 2, feature_names=_feature_names(model, n_features),
        class_names=_plain_labels(classes), ordered=True, class_priors=priors)
    distributions = np.array(distributions, dtype=float).reshape(-1, 2)[order]
    return rule_import.RuleBasedClassifier(master, classes=classes, rule_distributions=distributions)


def _figs_leaves(node, bounds: dict, out: list) -> None:
    left, right = node.left, node.right
    if left is None and right is None:
        out.append((bounds, np.asarray(node.value, dtype=float).ravel()))
        return
    feature, threshold = int(node.feature), float(node.threshold)
    low, high = bounds.get(feature, (-np.inf, np.inf))
    # A split with one child left predicts its own value on the missing side.
    for child, interval in ((left, (low, min(high, threshold))), (right, (max(low, threshold), high))):
        if not interval[0] < interval[1]:
            continue
        side = {**bounds, feature: interval}
        if child is None:
            out.append((side, np.asarray(node.value, dtype=float).ravel()))
        else:
            _figs_leaves(child, side, out)


def _import_figs(model) -> rule_import.RuleBasedClassifier:
    if hasattr(model, '_encoder'):
        raise TypeError('This FIGS model one-hot encodes categorical features internally; its splits are on the '
                        'encoded columns, which are not inputs of the model.')
    n_features = int(model.n_features_in_)
    n_outputs = int(model.n_outputs)
    classes = np.array([model._class_map[index] for index in range(n_outputs)])
    weighted = []
    for root in model.trees_:
        leaves = []
        _figs_leaves(root, {}, leaves)
        weighted += leaves
    # predict_proba is the softmax of the summed leaf values of all the trees.
    return rule_import.additive_rule_classifier(
        weighted, np.zeros(n_outputs), n_features, classes=classes, link='softmax',
        feature_names=_feature_names(model, n_features))


def _hs_distributions(values: np.ndarray) -> np.ndarray:
    """HSTree's probabilities of shrunk leaf values: clipped to [0, 1], normalized, uniform if all zero."""
    values = np.clip(np.atleast_2d(values), 0.0, 1.0)
    totals = values.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(totals > 0, values / totals, 1.0 / values.shape[1])


def _import_inner_tree(model, tree, hierarchical_shrinkage: bool) -> rule_import.RuleBasedClassifier:
    """A model whose predictions are those of a scikit-learn tree inside it, with labels ``model.classes_``."""
    if not hasattr(tree, 'tree_'):
        raise TypeError(f'{type(model).__name__} over {type(tree).__name__} is not supported; it needs a '
                        'decision tree.')
    classes = np.asarray(model.classes_)
    conditions, leaf_values, root_values = rule_import._tree_leaves(tree.tree_)
    if leaf_values.shape[1] != len(classes):
        raise TypeError(f'The inner tree has {leaf_values.shape[1]} classes, the model {len(classes)}.')
    if hierarchical_shrinkage:
        distributions, priors = _hs_distributions(leaf_values), _hs_distributions(root_values)[0]
    else:
        distributions, priors = rule_import._distributions(leaf_values), rule_import._distributions(root_values)[0]
    # The inner tree predicts the argmax of its raw values; HSTree's probabilities clip them first.
    consequents = np.argmax(leaf_values, axis=1)
    n_features = int(tree.tree_.n_features)
    master, order = rule_import.rule_base_from_intervals(
        list(zip(conditions, consequents)), n_features, len(classes),
        feature_names=_feature_names(model, n_features), class_names=_plain_labels(classes), class_priors=priors)
    return rule_import.RuleBasedClassifier(master, classes=classes, rule_distributions=distributions[order],
                                           input_dtype=np.float32)


def import_imodels(model, drop_linear: bool = False, rule_format: str = 'auto') -> rule_import.RuleBasedClassifier:
    """
    Imports a fitted imodels classifier as an exact native rule model (see the module's table).

    Args:
        model: the fitted classifier.
        drop_linear: RuleFit only: import the rules of a model that also has linear terms, without them. The
            result then predicts differently from the source; ``dropped_linear_terms_`` says how many were left
            out.
        rule_format: ``'auto'``, ``'dense'`` or ``'sparse'`` (see
            :func:`ex_fuzzy.rule_import.rule_base_from_intervals`); it changes memory, not predictions.

    Returns:
        a :class:`ex_fuzzy.rule_import.RuleBasedClassifier` with ``source_`` naming the imported class.

    Raises:
        TypeError: for an imodels model without a rule form here, or one fitted in a way that has none (a FIGS
            model with categorical encoding, a multiclass model of a binary-only learner).
        ValueError: for a RuleFit model with linear terms, unless ``drop_linear``.
    """
    rl.resolve_rule_format(rule_format, 0, 0)
    name = type(model).__name__
    if not hasattr(model, 'classes_'):
        raise TypeError(f'{name} is not a fitted imodels classifier.')
    if name in ('RuleFitClassifier',):
        imported = _import_rulefit(model, drop_linear)
    elif name in ('SkopeRulesClassifier',):
        imported = _import_skope(model)
    elif hasattr(model, 'estimator_weights_'):  # BoostedRulesClassifier, SlipperClassifier
        imported = _import_adaboost(model)
    elif name in ('GreedyRuleListClassifier', 'OneRClassifier'):
        imported = _import_rule_list(model, strict_above=False)
    elif name == 'FastFrugalTreeClassifier':
        imported = _import_rule_list(model, strict_above=True)
    elif hasattr(model, 'trees_'):  # FIGS
        imported = _import_figs(model)
    elif name.startswith('HSTree') and hasattr(model, 'estimator_'):
        imported = _import_inner_tree(model, model.estimator_, hierarchical_shrinkage=True)
    elif hasattr(model, 'model') and hasattr(getattr(model, 'model'), 'tree_'):  # TaoTree
        imported = _import_inner_tree(model, model.model, hierarchical_shrinkage=False)
    elif hasattr(getattr(model, 'tree_', None), 'children_left'):  # GreedyTreeClassifier: a scikit-learn tree
        imported = rule_import.import_tree(model)
    else:
        raise TypeError(f'imodels {name} has no rule form here; explain it with '
                        'ex_fuzzy.rule_import.fit_surrogate instead.')
    return _finish(imported, rule_format, model)


# ---------------------------------------------------------------------------------------------- wittgenstein

def _bin_interval(transformer, feature, label: str) -> tuple:
    """The interval ``(low, high]`` of a bin label of wittgenstein's ``BinTransformer``."""
    thresholds = getattr(transformer, 'thresholds_', None) or {}
    if feature in thresholds and len(thresholds[feature]):
        # np.digitize: bin k holds thresholds[k] <= x < thresholds[k + 1]; the outer bins are open-ended.
        cuts = np.asarray(thresholds[feature], dtype=float)
        bins = list(transformer.bins_[feature])
        k = bins.index(label)
        low = -np.inf if k == 0 else _below(cuts[k])
        high = np.inf if k == len(bins) - 1 else _below(cuts[k + 1])
        return low, high
    # pandas.cut over the intervals written in the labels, closed on the right.
    return tuple(float(bound) for bound in transformer._str_to_floor_ceil(label, feature))


def import_wittgenstein(model, classes=None, rule_format: str = 'auto') -> rule_import.RuleBasedClassifier:
    """
    Imports a fitted wittgenstein ``RIPPER`` or ``IREP`` model as an exact native rule model.

    The rules all speak for the positive class. Their probabilities are the source's: a sample covered by
    some rules gets the mean of their (smoothed) class frequencies, an uncovered one the frequencies of the
    uncovered training samples. In the rule base each rule votes with its class frequencies and
    ``link='normalize'`` averages the votes; the uncovered frequencies are the class priors. A numeric feature
    that wittgenstein discretized is tested on the interval of its bin; a feature it kept discrete, by
    equality.

    The labels are the ``argmax`` of the probabilities, as the harness and scikit-learn ensembles use them.
    wittgenstein's own ``predict`` calls every covered sample positive, which differs only where all the
    covering rules have a positive frequency below one half.

    Args:
        model: the fitted model.
        classes: labels of the negative and the positive class; ``[False, True]`` (what the source's
            ``predict`` returns) by default.
        rule_format: ``'auto'``, ``'dense'`` or ``'sparse'``; it changes memory, not predictions.

    Raises:
        TypeError: for another kind of model, or a rule that tests a non-numeric value.
        ValueError: for a rule without class frequencies.
    """
    rl.resolve_rule_format(rule_format, 0, 0)
    ruleset = getattr(model, 'ruleset_', None)
    if ruleset is None or not hasattr(model, 'trainset_features_'):
        raise TypeError(f'{type(model).__name__} is not a fitted wittgenstein classifier.')
    features = list(model.trainset_features_)
    column_of = {feature: index for index, feature in enumerate(features)}
    transformer = getattr(model, 'bin_transformer_', None)
    binned = set(getattr(transformer, 'bins_', None) or {})
    weighted = []
    for rule in ruleset.rules:
        bounds = {}
        for condition in rule.conds:
            if condition.feature not in column_of:
                raise TypeError(f'The rule {rule} tests {condition.feature!r}, which is not a training feature.')
            if condition.feature in binned:
                interval = _bin_interval(transformer, condition.feature, condition.val)
            elif isinstance(condition.val, (int, float, np.number)) and not isinstance(condition.val, bool):
                interval = interval_of('==', condition.val)
            else:
                raise TypeError(f'The rule {rule} tests {condition.feature!r} == {condition.val!r}; only numeric '
                                'features can be imported.')
            column = column_of[condition.feature]
            low, high = bounds.get(column, (-np.inf, np.inf))
            bounds[column] = (max(low, interval[0]), min(high, interval[1]))
        if any(not low < high for low, high in bounds.values()):
            continue  # no input satisfies the rule
        frequencies = getattr(rule, 'smoothed_class_freqs_', None)
        if frequencies is None:
            raise ValueError(f'The rule {rule} has no class frequencies; was the model fitted?')
        weighted.append((bounds, np.asarray(frequencies, dtype=float)))
    if any(not conditions for conditions, _ in weighted):
        raise ValueError('The rule set covers every sample (a rule without conditions); its probabilities are '
                         'a constant, not a rule model.')
    labels = np.array([False, True]) if classes is None else np.asarray(classes)
    if len(labels) != 2:
        raise ValueError('classes needs the negative and the positive label.')
    imported = rule_import.additive_rule_classifier(weighted, np.zeros(2), len(features), classes=labels,
                                                    link='normalize',
                                                    feature_names=[str(feature) for feature in features])
    uncovered = np.asarray(ruleset.smoothed_uncovered_class_freqs_, dtype=float)
    imported.rule_base.class_priors = uncovered / uncovered.sum()
    return _finish(imported, rule_format, model)
