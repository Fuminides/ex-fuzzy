"""
Bootstrap Statistical Testing Module for Ex-Fuzzy Library

This module provides comprehensive bootstrap statistical testing capabilities for evaluating
the performance and reliability of fuzzy rules and fuzzy rule-based classifiers.
Bootstrap methods are essential for assessing the statistical significance of fuzzy model
performance and for providing confidence intervals for various metrics.

Main Components:
    - Bootstrap sample generation: Create resampled datasets for statistical testing
    - Performance evaluation: Assess classifier performance with confidence intervals
    - Rule validation: Statistical testing of individual fuzzy rules
    - Comparative analysis: Compare multiple fuzzy models with statistical significance
    - Membership function validation: Bootstrap testing of fuzzy set parameters

Key Features:
    - Stratified bootstrap sampling for balanced class representation
    - Confidence interval computation for performance metrics
    - Statistical significance testing for model comparisons
    - Bootstrap validation of fuzzy rule accuracy and coverage
    - Support for both Type-1 and Type-2 fuzzy systems

The module is designed to provide robust statistical validation for fuzzy systems,
ensuring that performance claims are statistically sound and that model comparisons
are meaningful in research and practical applications.
"""

import sys

import numpy as np

from . import rules
from . import fuzzy_sets as fs


def _is_sklearn_classifier(classifier) -> bool:
    """Whether ``classifier`` is a scikit-learn classifier (a ``ClassifierMixin``): none can exist before the module that
    defines the mixin has been imported, so it is not imported here."""
    base = sys.modules.get('sklearn.base')
    return base is not None and isinstance(classifier, base.ClassifierMixin)


def generate_bootstrap_samples(X: np.array, y: np.array, n_samples: int):
    """
    Generates bootstrap samples from the given dataset.
    
    This function creates multiple bootstrap samples by randomly sampling with replacement
    from the original dataset. Each bootstrap sample has the same size as the original
    dataset and is used for statistical testing and confidence interval estimation.
    
    Args:
        X (np.array): Feature data to sample from with shape (n_samples, n_features)
        y (np.array): Target labels corresponding to X with shape (n_samples,)
        n_samples (int): Number of bootstrap samples to generate
        
    Returns:
        list: List of tuples, each containing (X_bootstrap, y_bootstrap) where:
            - X_bootstrap: Bootstrap sample of features
            - y_bootstrap: Bootstrap sample of corresponding labels
            
    Example:
        >>> X = np.array([[1, 2], [3, 4], [5, 6]])
        >>> y = np.array([0, 1, 0])
        >>> bootstrap_samples = generate_bootstrap_samples(X, y, n_samples=100)
        >>> print(len(bootstrap_samples))  # 100
        >>> print(bootstrap_samples[0][0].shape)  # (3, 2) - same as original
        
    Note:
        Bootstrap sampling is performed with replacement, so the same data points
        may appear multiple times in a single bootstrap sample.
    """
    samples = []
    for idx in bootstrap_indices(X.shape[0], n_samples):
        samples.append((X[idx], y[idx]))

    return samples


def bootstrap_indices(n_rows: int, n_samples: int):
    """
    Row indexes of ``n_samples`` bootstrap samples of ``n_rows`` rows, drawn one sample at a time.

    These are the draws of :func:`generate_bootstrap_samples`, in the same order from NumPy's global generator,
    without the resampled copies of the data.
    """
    for _ in range(n_samples):
        yield np.random.choice(n_rows, n_rows, replace=True)


def generate_random_rules(nAnts: int, nRules: int, n_linguistic_variables: int, class_names: np.array):
    """
    Generates random rules for the given parameters.

    Antecedent ``j`` of a rule is drawn from ``-1`` (the variable is not used) to the last term of variable ``j``,
    each of those values equally likely, and the consequent from ``class_names``.

    Args:
        nAnts: number of ants in the classifier: the antecedents of a rule, one per input variable.
        nRules: number of rules in the classifier.
        n_linguistic_variables: number of terms of each linguistic variable, not the number of variables: a list
            of integers with one count per variable (``nAnts`` of them), or one integer for all the variables.
        class_names: classes in the classifier.

    Returns:
        a list with the antecedents and consequents of the rules, as tuples.

    Raises:
        ValueError: if the counts differ and there are not ``nAnts`` of them.
    """
    rules = []
    bound = _term_bound(n_linguistic_variables)
    bounds = _term_bounds(n_linguistic_variables, nAnts) if bound is None and nAnts > 0 and nRules > 0 else None
    for i in range(nRules):
        if bound is not None and nAnts > 0:
            # One draw per antecedent used to be one call each; the legacy generator gives the same values, and
            # leaves the same state, for a batch of nAnts as for nAnts calls of size 1 (tests/test_evaluation_speedups.py).
            # With one count for every variable this is the draw the call has always made.
            antecedents = list(np.random.randint(-1, bound, size=nAnts))
        elif bounds is not None:
            # Antecedent j below its own variable's count: the high bound is broadcast against the draws.
            antecedents = list(np.random.randint(-1, bounds, size=nAnts))
        else:
            antecedents = []
            for j in range(nAnts):
                antecedents.append(np.random.randint(-1, n_linguistic_variables, size=1)[0])

        consequent = np.random.choice(class_names)
        rules.append((antecedents, consequent))

    return rules


def _is_count(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _term_bound(n_linguistic_variables):
    """
    The exclusive upper bound that every antecedent draws below when the variables all have the same number of
    terms: the number itself, or the common entry of a list of integer counts. None for anything else (counts that
    differ, which :func:`_term_bounds` reads, or values that are not integer counts).
    """
    if np.ndim(n_linguistic_variables) == 0:
        bound = n_linguistic_variables
    elif np.ndim(n_linguistic_variables) == 1 and len(n_linguistic_variables) > 0:
        bound = n_linguistic_variables[0]
        if not all(_is_count(count) and count == bound for count in n_linguistic_variables):
            return None
    else:
        return None

    return bound if _is_count(bound) else None


def _term_bounds(n_linguistic_variables, n_ants: int):
    """
    The exclusive upper bound of each antecedent, as an array, for a list of integer counts that differ: the number
    of terms of variable ``j`` bounds antecedent ``j``. None for anything else.

    Raises:
        ValueError: if there are not ``n_ants`` counts.
    """
    if (np.ndim(n_linguistic_variables) != 1 or len(n_linguistic_variables) == 0
            or not all(_is_count(count) for count in n_linguistic_variables)):
        return None
    if len(n_linguistic_variables) != n_ants:
        raise ValueError(f'{len(n_linguistic_variables)} term counts were given for {n_ants} antecedents: '
                         'give one count per variable.')
    return np.asarray(n_linguistic_variables, dtype=np.int64)


def membership_randomrule(rule, X: np.array, fuzzy_variables: list[fs.fuzzyVariable]):
    """
    Computes the membership of the given data to the rule.

    Args:
        rule: rule to evaluate.
        X: data to evaluate.
        fuzzy_variables: fuzzy variables of the classifier.

    Returns:
        the membership of the data to the rule.
    """
    return _membership_of_rule(rule, X, fuzzy_variables, lambda i, code: _condition_membership(X, fuzzy_variables, i, code))


def _condition_membership(X: np.array, fuzzy_variables: list[fs.fuzzyVariable], i: int, code: int):
    """The membership of the values of feature ``i`` in its condition ``code``."""
    if fs.has_extra_conditions(fuzzy_variables[i]) and code >= len(fuzzy_variables[i]):
        # An at-least / at-most / compound condition: the bounded sum of the terms it covers.
        return fuzzy_variables[i].compute_memberships(X[:, i])[code]
    return fuzzy_variables[i][code].membership(X[:, i])


def _membership_of_rule(rule, X: np.array, fuzzy_variables: list[fs.fuzzyVariable], condition):
    """The membership of the data to the rule, the product of its conditions' memberships (``condition(i, code)``)."""
    if fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.t1:
        membership = np.zeros(X.shape[0]) + 1
    elif fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.t2:
        membership = np.zeros((X.shape[0], 2)) + 1
    elif fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.gt2:
        membership = np.zeros((X.shape[0], len(fuzzy_variables[0][0].alpha_cuts), 2)) + 1

    else:
        raise ValueError('Fuzzy type not supported')
    
    for i in range(len(rule[0])):
        if rule[0][i] != -1:
            membership = membership * condition(i, rule[0][i])
    
    return membership


def quality_metric_rule(rule, X: np.array, y: np.array, fuzzy_variables: list[fs.fuzzyVariable]):
    """
    Computes the quality of the rule as the percentage of samples of the consequent class that have more membership to the rule than to the other classes.

    Args:
        rule: rule to evaluate.
        X: data to evaluate.
        y: labels to evaluate.
        fuzzy_variables: fuzzy variables of the classifier.
        class_names: classes in the classifier.

    Returns:
        the cross entropy of the rule.
    """
    membership = membership_randomrule(rule, X, fuzzy_variables)
    class_samples = np.where(y == rule[1])[0]
    non_class_samples = np.where(y != rule[1])[0]

    return _quality_from_membership(membership, class_samples, non_class_samples, fuzzy_variables)


def _quality_from_membership(membership, class_samples, non_class_samples, fuzzy_variables):
    """The quality of a rule from its membership and the samples of its class and of the other classes."""
    if fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.t1:
        membership_class = np.mean(membership[class_samples])
    elif fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.t2:
        membership_class = np.mean(membership[class_samples], axis=0).mean()
    else:
        membership_class = fuzzy_variables[0][0].alpha_reduction(membership[class_samples])
        membership_class = membership_class.mean(axis=1).mean()

    if fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.t1:
        membership_non_class = np.mean(membership[non_class_samples])
    elif fuzzy_variables[0].fuzzy_type() == fs.FUZZY_SETS.t2:
        membership_non_class = np.mean(membership[non_class_samples], axis=0).mean()
    else:
        membership_non_class = fuzzy_variables[0][0].alpha_reduction(membership[non_class_samples])
        membership_non_class = membership_non_class.mean(axis=1).mean()


    quality_metric = membership_class - membership_non_class

    return quality_metric 


#: Most the memberships of one set of random rules may keep, in bytes (what is over is recomputed each time).
_MEMBERSHIP_CACHE_BYTES = 128 * 2 ** 20


class _NullRuleCache:
    """
    What the random rules of one null distribution share: the membership of each (feature, code) condition they
    ask for, computed once the first time, and the samples of each class.

    A condition's membership depends on neither the rule nor the labels, so it is the same array in every rule that
    holds it, and the product of a rule multiplies the same arrays in the same feature order. Only conditions some
    rule asked for are stored, and no more than ``max_bytes`` of them: on wide data the rest is computed as before.
    """

    def __init__(self, X: np.array, y: np.array, fuzzy_variables: list, max_bytes: int = None):
        self.X = X
        self.y = y
        self.fuzzy_variables = fuzzy_variables
        self.max_bytes = _MEMBERSHIP_CACHE_BYTES if max_bytes is None else max_bytes
        self.nbytes = 0
        self.conditions = {}
        self.classes = {}

    def condition(self, i: int, code: int):
        key = (i, code)
        if key in self.conditions:
            return self.conditions[key]
        value = _condition_membership(self.X, self.fuzzy_variables, i, code)
        size = max(value.nbytes, value.base.nbytes if value.base is not None else 0)
        if self.nbytes + size <= self.max_bytes:
            self.conditions[key] = value
            self.nbytes += size
        return value

    def quality(self, rule):
        """``quality_metric_rule(rule, X, y, fuzzy_variables)`` from the stored arrays."""
        membership = _membership_of_rule(rule, self.X, self.fuzzy_variables, self.condition)
        if rule[1] not in self.classes:
            self.classes[rule[1]] = (np.where(self.y == rule[1])[0], np.where(self.y != rule[1])[0])
        class_samples, non_class_samples = self.classes[rule[1]]

        return _quality_from_membership(membership, class_samples, non_class_samples, self.fuzzy_variables)


def generate_null_distribution(classifier, X: np.array, y: np.array, n_samples:int, nRules: int):
    """
    Generates the null distribution of the classifier.

    Args:
        classifier: classifier to evaluate.
        X: data to evaluate.
        y: labels to evaluate.
        n_samples: number of samples to generate.
        nRules: number of rules to bootstrap.

    Returns:
        a list with the cross entropy of the rules in the null distribution.
    """
    null_distribution = []
    nAnts = X.shape[1]
    class_names = np.unique(y)
    lvs = [fv for fv in classifier.lvs] if _is_sklearn_classifier(classifier) else [fv for fv in classifier[0].antecedents]
    
    n_linguistic_variables = [len(fv) for fv in lvs]
    
    shared = _NullRuleCache(X, y, lvs)
    for i in range(n_samples):
        rules = generate_random_rules(nAnts, nRules, n_linguistic_variables, class_names)
        qualities_metric = []
        for rule in rules:
            qualities_metric.append(shared.quality(rule))
        null_distribution.append(qualities_metric)
    
    return np.array(null_distribution)


def _aux_compute_rule_p_value(rule, X: np.array, y: np.array, fuzzy_variables: list[fs.fuzzyVariable], null_distribution: np.array):
    """
    Computes the p-value of the rule.

    Args:
        rule: rule to evaluate.
        X: data to evaluate.
        y: labels to evaluate.
        fuzzy_variables: fuzzy variables of the classifier.
        null_distribution: null distribution of the classifier.

    Returns:
        the p-value of the rule.
    """
    quality_metric = quality_metric_rule(rule, X, y, fuzzy_variables)
    # Select randomly one column per row
    chosen_columns = np.random.randint(0, null_distribution.shape[1], size=(null_distribution.shape[0], 1))
    chosen_population = null_distribution[np.arange(null_distribution.shape[0]), chosen_columns.flatten()]
    p_value = np.mean(quality_metric < chosen_population)

    return p_value


def compute_rule_p_value(classifier, X: np.array, y: np.array, nSamples: int=100, nRules: int=10):
    """
    Computes the p-value of the rules in the classifier.

    Args:
        classifier: classifier to evaluate.
        X: data to evaluate.
        y: labels to evaluate.

    Returns:
        a list with the p-value of the rules.
    """
    null_distribution = generate_null_distribution(classifier, X, y, nSamples, nRules)
    p_values = []

    if _is_sklearn_classifier(classifier):
        crules = classifier.rule_base.get_rules()
        lvs = classifier.lvs
        rconsequents = classifier.rule_base.get_consequents()
    else:
        crules = classifier.get_rules()
        lvs = classifier[0].antecedents
        rconsequents = classifier.get_consequents()
    
    for ix, rule in enumerate(crules):
        p_values.append(_aux_compute_rule_p_value([rule, rconsequents[ix]], X, y, lvs, null_distribution))
    
    return np.array(p_values)
